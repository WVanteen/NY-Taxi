"""最终本地测试集评价与误差分析框架（C 模块）。

职责
----
1. 在最终阶段读取 B 的最终模型对**本地留出测试集**（``split == 'test'``）
   的预测结果，按 ``id`` 与特征表中的真实 ``trip_duration`` 对齐；
2. 调用 ``src.metrics.evaluate`` 计算测试集 RMSE / MAE / R²，并保存结果；
3. 输出预测明细、分组误差、最大误差样本，以及误差分析图。

注意
----
- 本模块只应在 B 完成调参并确定最终模型后运行一次；
- 本地测试集来自 ``artifacts/features_v1.parquet`` 中 ``split == 'test'``
  的样本（带真实标签），不是没有标签的 ``dataset/test/test.csv``；
- B 的预测文件约定为包含 ``id`` 与 ``prediction`` 两列的 CSV / parquet
  （也兼容 ``pred`` 等常见列名，可用 ``--prediction-col`` 明确指定）。

运行示例
--------
::

    python src/final_test.py \
        --features artifacts/features_v1.parquet \
        --predictions results/tuning/final_test_predictions.csv \
        --output-dir results/final_test \
        --figure-dir reports/figures/evaluation
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:  # 兼容脚本直接运行与模块运行
    from src.metrics import evaluate
    from src.linear_model import META_COLUMNS, TEST_SPLIT, read_table
except ImportError:  # pragma: no cover
    from metrics import evaluate
    from linear_model import META_COLUMNS, TEST_SPLIT, read_table


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES = PROJECT_ROOT / "artifacts" / "features_v1.parquet"
DEFAULT_PREDICTIONS = (
    PROJECT_ROOT / "results" / "tuning" / "final_test_predictions.csv"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "final_test"
DEFAULT_FIGURE_DIR = PROJECT_ROOT / "reports" / "figures" / "evaluation"

_ID_CANDIDATES = ("id", "ID", "Id")
_PREDICTION_CANDIDATES = (
    "prediction",
    "pred",
    "predicted_trip_duration",
    "trip_duration_pred",
    "y_pred",
    "prediction_trip_duration",
)

# 自动识别常见的分组特征列；A 的实际列名不同时可通过 group_specs 显式指定。
_DEFAULT_GROUP_CANDIDATES: dict[str, list[str]] = {
    "hour": ["pickup_hour", "hour", "pickup_hour_of_day"],
    "weekday": ["pickup_weekday", "weekday", "dayofweek", "day_of_week"],
    "is_weekend": ["is_weekend", "weekend"],
    "is_peak": ["is_peak_hour", "is_peak", "is_rush_hour", "rush_hour"],
    "distance": [
        "haversine_distance",
        "haversine_distance_km",
        "distance_km",
        "distance",
        "manhattan_distance",
    ],
    "passenger_count": [
        "passenger_count",
        "passenger_count_clean",
        "passengers",
        "passenger_num",
    ],
}


def _require_columns(df: pd.DataFrame, required: set[str], name: str) -> None:
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{name} 缺少必要列：{missing}")


def _find_id_column(df: pd.DataFrame, name: str) -> str:
    for candidate in _ID_CANDIDATES:
        if candidate in df.columns:
            return candidate
    raise ValueError(f"{name} 缺少 id 列。")


def _normalize_ids(series: pd.Series) -> pd.Series:
    if series.isna().any():
        raise ValueError("id 列中存在缺失值。")
    return series.astype(str)


def normalize_predictions(
    predictions: pd.DataFrame,
    prediction_col: str | None = None,
) -> pd.DataFrame:
    """把预测结果规范为 ``id, prediction`` 两列。"""
    if not isinstance(predictions, pd.DataFrame):
        raise TypeError("predictions 必须是 pandas.DataFrame。")
    if predictions.empty:
        raise ValueError("预测结果为空。")

    id_col = _find_id_column(predictions, "预测结果")

    if prediction_col is not None:
        if prediction_col not in predictions.columns:
            raise ValueError(
                f"预测结果中不存在指定列 {prediction_col!r}；"
                f"现有列：{list(predictions.columns)}"
            )
        pred_col = prediction_col
    else:
        pred_col = next(
            (column for column in _PREDICTION_CANDIDATES if column in predictions.columns),
            None,
        )
        if pred_col is None:
            remaining = [column for column in predictions.columns if column != id_col]
            if len(remaining) == 1:
                pred_col = remaining[0]
            else:
                raise ValueError(
                    "无法自动识别预测列；请用 --prediction-col 指定。"
                    f"现有列：{list(predictions.columns)}"
                )

    normalized = pd.DataFrame(
        {
            "id": _normalize_ids(predictions[id_col]),
            "prediction": pd.to_numeric(predictions[pred_col], errors="raise"),
        }
    )
    duplicated = normalized["id"].duplicated()
    if duplicated.any():
        example = normalized.loc[duplicated, "id"].head(5).tolist()
        raise ValueError(f"预测结果中存在重复 id，例如：{example}")
    return normalized


def load_predictions(
    path: str | Path,
    prediction_col: str | None = None,
) -> pd.DataFrame:
    """读取预测文件并规范为 ``id, prediction``。"""
    return normalize_predictions(read_table(path), prediction_col=prediction_col)


def evaluate_final_model(
    features_df: pd.DataFrame,
    predictions: pd.DataFrame | str | Path,
    *,
    prediction_col: str | None = None,
    model_name: str = "final_model",
    feature_version: str = "v1",
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """在本地留出测试集上计算最终指标并保存预测明细。"""
    if not isinstance(features_df, pd.DataFrame):
        raise TypeError("features_df 必须是 pandas.DataFrame。")
    _require_columns(features_df, {"id", "split", "trip_duration"}, "特征表")

    test_df = features_df.loc[
        features_df["split"] == TEST_SPLIT, ["id", "trip_duration"]
    ].copy()
    if test_df.empty:
        raise ValueError("特征表中没有 split == 'test' 的样本。")
    if test_df["trip_duration"].isna().any():
        raise ValueError("本地 test 划分的 trip_duration 中存在缺失值。")
    test_df["id"] = _normalize_ids(test_df["id"])

    if isinstance(predictions, (str, Path)):
        pred_df = load_predictions(predictions, prediction_col=prediction_col)
    else:
        pred_df = normalize_predictions(predictions, prediction_col=prediction_col)

    merged = test_df.merge(
        pred_df,
        on="id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    missing_mask = merged["_merge"] != "both"
    if missing_mask.any():
        missing_count = int(missing_mask.sum())
        example = merged.loc[missing_mask, "id"].head(5).tolist()
        raise ValueError(
            f"本地 test 划分共 {len(test_df)} 条，预测文件缺少 {missing_count} 条，"
            f"例如：{example}。请确认 B 的预测文件对应 split == 'test' 的样本，"
            "并确认 id 格式一致。"
        )
    merged = merged.drop(columns=["_merge"])

    y_true = merged["trip_duration"].to_numpy(dtype=np.float64)
    y_pred = merged["prediction"].to_numpy(dtype=np.float64)
    metrics = evaluate(y_true, y_pred)

    detail = merged.loc[:, ["id", "trip_duration", "prediction"]].copy()
    detail["residual"] = detail["trip_duration"] - detail["prediction"]
    detail["abs_error"] = detail["residual"].abs()

    result: dict[str, Any] = {
        "model": model_name,
        "feature_version": feature_version,
        "eval_split": TEST_SPLIT,
        "n": int(metrics["n"]),
        "rmse": float(metrics["rmse"]),
        "mae": float(metrics["mae"]),
        "r2": float(metrics["r2"]),
    }

    if output_dir is not None:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([result]).to_csv(
            directory / "final_metrics.csv", index=False, encoding="utf-8"
        )
        detail.to_csv(
            directory / "final_predictions.csv", index=False, encoding="utf-8"
        )

    return {"metrics": result, "predictions": detail}


def detect_group_columns(
    features_df: pd.DataFrame,
    group_specs: dict[str, str] | None = None,
) -> dict[str, str]:
    """检测可用于误差分析的分组列，返回 ``{分组名: 列名}``。"""
    if group_specs is not None:
        missing = [
            column for column in group_specs.values() if column not in features_df.columns
        ]
        if missing:
            raise ValueError(f"指定的分组列在特征表中不存在：{missing}")
        return dict(group_specs)

    detected: dict[str, str] = {}
    for group_name, candidates in _DEFAULT_GROUP_CANDIDATES.items():
        for candidate in candidates:
            if candidate in features_df.columns:
                detected[group_name] = candidate
                break
    return detected


def _distance_bins(values: pd.Series) -> pd.Series:
    """把连续距离切成最多 5 个分位数区间；失败时保留原值。"""
    if not pd.api.types.is_numeric_dtype(values):
        return values
    valid = values.dropna()
    if valid.nunique() <= 5:
        return values
    try:
        return pd.qcut(values, q=5, duplicates="drop")
    except (ValueError, TypeError):
        return values


def run_error_analysis(
    predictions_detail: pd.DataFrame,
    features_df: pd.DataFrame,
    *,
    group_specs: dict[str, str] | None = None,
    output_dir: str | Path | None = None,
    figure_dir: str | Path | None = None,
    top_n: int = 20,
    seed: int = 42,
) -> pd.DataFrame:
    """输出分组误差表、最大误差样本和误差分析图，返回分组误差表。"""
    _require_columns(
        predictions_detail,
        {"id", "trip_duration", "prediction", "residual", "abs_error"},
        "预测明细",
    )
    _require_columns(features_df, {"id"}, "特征表")

    detail = predictions_detail.copy()
    detail["id"] = _normalize_ids(detail["id"])
    feature_info = features_df.copy()
    feature_info["id"] = _normalize_ids(feature_info["id"])

    group_cols = detect_group_columns(feature_info, group_specs)
    if group_cols:
        selected_columns = ["id", *dict.fromkeys(group_cols.values())]
        extra = feature_info.loc[:, selected_columns].drop_duplicates(subset=["id"])
        merged = detail.merge(extra, on="id", how="left", validate="many_to_one")
    else:
        warnings.warn(
            "未识别到可用于误差分析的分组列；仍会输出整体残差图和最大误差样本。",
            stacklevel=2,
        )
        merged = detail.copy()

    # 距离这类连续变量自动分箱，其余（hour/weekday/flag）保持原值。
    resolved_group_cols: dict[str, str] = {}
    for group_name, column in group_cols.items():
        if group_name == "distance":
            binned_column = f"{column}_bin"
            merged[binned_column] = _distance_bins(merged[column])
            resolved_group_cols[group_name] = binned_column
        else:
            resolved_group_cols[group_name] = column

    group_rows: list[dict[str, Any]] = []
    total_abs_error = float(detail["abs_error"].sum())
    for group_name, column in resolved_group_cols.items():
        valid = merged.dropna(subset=[column])
        for group_value, subset in valid.groupby(column, observed=True, sort=True):
            metrics = evaluate(
                subset["trip_duration"].to_numpy(dtype=np.float64),
                subset["prediction"].to_numpy(dtype=np.float64),
            )
            group_abs_error = float(subset["abs_error"].sum())
            error_share = (
                group_abs_error / total_abs_error * 100.0
                if total_abs_error > 0
                else 0.0
            )
            group_rows.append(
                {
                    "group_name": group_name,
                    "group_column": column,
                    "group_value": str(group_value),
                    "n": int(metrics["n"]),
                    "rmse": float(metrics["rmse"]),
                    "mae": float(metrics["mae"]),
                    "r2": float(metrics["r2"]),
                    "mean_residual": float(subset["residual"].mean()),
                    "error_share": float(error_share),
                }
            )

    group_table = pd.DataFrame(
        group_rows,
        columns=[
            "group_name",
            "group_column",
            "group_value",
            "n",
            "rmse",
            "mae",
            "r2",
            "mean_residual",
            "error_share",
        ],
    )

    largest_errors = (
        merged.sort_values("abs_error", ascending=False)
        .head(max(1, int(top_n)))
        .copy()
    )
    output_columns = ["id", "trip_duration", "prediction", "residual", "abs_error"]
    for column in resolved_group_cols.values():
        if column in largest_errors.columns and column not in output_columns:
            output_columns.append(column)
    largest_errors = largest_errors.loc[:, output_columns]

    if output_dir is not None:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        if not group_table.empty:
            group_table.to_csv(
                directory / "error_by_group.csv", index=False, encoding="utf-8"
            )
        largest_errors.to_csv(
            directory / "largest_errors.csv", index=False, encoding="utf-8"
        )

    if figure_dir is not None:
        _save_error_figures(
            merged,
            group_table,
            figure_dir=Path(figure_dir),
            seed=seed,
        )

    return group_table


def _save_error_figures(
    analysis_df: pd.DataFrame,
    group_table: pd.DataFrame,
    *,
    figure_dir: Path,
    seed: int = 42,
) -> None:
    """保存预测-真实散点图、残差直方图和分组 RMSE 柱状图。"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        warnings.warn("未安装 matplotlib，跳过误差分析图绘制。", stacklevel=2)
        return

    figure_dir.mkdir(parents=True, exist_ok=True)

    # 1) 预测值 vs 真实值（样本过多时固定种子抽样绘图）
    if len(analysis_df) > 20_000:
        scatter_df = analysis_df.sample(n=20_000, random_state=seed)
    else:
        scatter_df = analysis_df

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(
        scatter_df["trip_duration"],
        scatter_df["prediction"],
        s=6,
        alpha=0.25,
        edgecolors="none",
    )
    low = float(
        min(scatter_df["trip_duration"].min(), scatter_df["prediction"].min())
    )
    high = float(
        max(scatter_df["trip_duration"].max(), scatter_df["prediction"].max())
    )
    ax.plot([low, high], [low, high], color="red", linestyle="--", linewidth=1)
    ax.set_xlabel("Actual trip_duration (seconds)")
    ax.set_ylabel("Predicted trip_duration (seconds)")
    ax.set_title("Final Test Set: Prediction vs Actual")
    fig.tight_layout()
    fig.savefig(figure_dir / "pred_vs_true.png", dpi=150)
    plt.close(fig)

    # 2) 残差分布
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.hist(analysis_df["residual"], bins=50, color="#4C72B0", alpha=0.85)
    ax.axvline(0.0, color="red", linestyle="--", linewidth=1)
    ax.set_xlabel("Residual = Actual - Prediction (seconds)")
    ax.set_ylabel("Count")
    ax.set_title("Final Test Set: Residual Distribution")
    fig.tight_layout()
    fig.savefig(figure_dir / "residual_hist.png", dpi=150)
    plt.close(fig)

    # 3) 各分组 RMSE 柱状图
    if not group_table.empty:
        for group_name in group_table["group_name"].drop_duplicates().tolist():
            subset = group_table[group_table["group_name"] == group_name]
            labels = subset["group_value"].astype(str).tolist()
            values = subset["rmse"].to_numpy(dtype=np.float64)
            width = max(6.0, min(14.0, 0.45 * len(labels) + 2.0))
            fig, ax = plt.subplots(figsize=(width, 4.5))
            ax.bar(labels, values, color="#4C72B0")
            ax.set_xlabel(group_name)
            ax.set_ylabel("RMSE (seconds)")
            ax.set_title(f"Final Test Set: RMSE by {group_name}")
            if len(labels) > 8 or max((len(str(x)) for x in labels), default=0) > 6:
                ax.tick_params(axis="x", rotation=45)
            fig.tight_layout()
            safe_name = "".join(
                char if char.isalnum() or char in "_-" else "_"
                for char in str(group_name)
            )
            fig.savefig(figure_dir / f"rmse_by_{safe_name}.png", dpi=150)
            plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="最终本地测试集评价与误差分析。"
    )
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument(
        "--predictions",
        type=Path,
        default=DEFAULT_PREDICTIONS,
        help=(
            "B 的最终模型对本地 test 划分的预测文件，需包含 id 与 prediction 列"
            f"（默认：{DEFAULT_PREDICTIONS}）。"
        ),
    )
    parser.add_argument(
        "--prediction-col",
        type=str,
        default=None,
        help="预测列名；不指定时会自动识别 prediction/pred 等常见列名。",
    )
    parser.add_argument("--model-name", type=str, default="final_model")
    parser.add_argument("--feature-version", type=str, default="v1")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        features_df = read_table(args.features)
        result = evaluate_final_model(
            features_df,
            args.predictions,
            prediction_col=args.prediction_col,
            model_name=args.model_name,
            feature_version=args.feature_version,
            output_dir=args.output_dir,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[错误] 最终测试集评价失败：{exc}")
        return 1

    metrics = result["metrics"]
    print(f"最终测试集指标已保存：{args.output_dir / 'final_metrics.csv'}")
    print(
        "RMSE={rmse:.4f}s  MAE={mae:.4f}s  R2={r2:.6f}  n={n}".format(**metrics)
    )

    group_table = run_error_analysis(
        result["predictions"],
        features_df,
        output_dir=args.output_dir,
        figure_dir=args.figure_dir,
        top_n=args.top_n,
        seed=args.seed,
    )
    print(f"误差分析已完成：分组误差表 {len(group_table)} 行，图表目录 {args.figure_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
