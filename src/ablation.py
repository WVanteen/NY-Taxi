"""消融实验框架（C 模块）。

实验原则
--------
- 固定同一份 ``train / validation`` 划分、同一个验证集和相同随机种子；
- 每次只改变一个因素：移除一个特征组、关闭标准化，或调整训练样本比例；
- 消融阶段不对模型重新调参；主消融使用 B 提供的冻结基线配置；
- 所有结果以基线为参照，记录指标、差值、耗时和说明。

B 的冻结基线配置约定
--------------------
``results/tuning/baseline_config.json`` 建议包含::

    {
      "model": "lightgbm",
      "params": {"learning_rate": 0.1, ...}
    }

也兼容 ``model_name`` / ``best_params`` / ``algorithm`` 等常见字段名。
加载时优先调用 ``src/models.py`` 中的 ``make_model(name, **params)``，
也兼容 ``MODEL_REGISTRY[name](**params)`` 或 registry 中的 estimator 实例。

运行示例
--------
::

    # 正式主消融（需要 B 的基线配置与 src/models.py）
    python src/ablation.py --drop-groups distance,time --learning-curve 0.25,0.5

    # Ridge 关闭标准化消融（无需等 B 的配置）
    python src/ablation.py --include-standardization

绘图输出
--------
运行上述命令后会自动在 ``reports/figures/evaluation/`` 下生成：

- ``ablation_feature_groups.png``：特征组剔除后验证集 ``ΔRMSE`` 对比图
- ``ablation_learning_curve.png``：训练样本量学习曲线
- ``ablation_standardization.png``：Ridge 标准化开关对比图

也可直接调用 :func:`plot_ablation_results` 对已有的 CSV 结果补画图；
使用 ``--skip-plots`` 可跳过绘图。
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

try:  # 兼容脚本直接运行与模块运行
    from src.metrics import evaluate
    from src.linear_model import (
        META_COLUMNS,
        TRAIN_SPLIT,
        VALIDATION_SPLIT,
        build_ridge_pipeline,
        load_feature_columns,
        read_table,
        validate_features,
    )
except ImportError:  # pragma: no cover
    from metrics import evaluate
    from linear_model import (
        META_COLUMNS,
        TRAIN_SPLIT,
        VALIDATION_SPLIT,
        build_ridge_pipeline,
        load_feature_columns,
        read_table,
        validate_features,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES = PROJECT_ROOT / "artifacts" / "features_v1.parquet"
DEFAULT_SCHEMA = PROJECT_ROOT / "artifacts" / "feature_schema.json"
DEFAULT_GROUPS = PROJECT_ROOT / "artifacts" / "feature_groups.json"
DEFAULT_BASELINE_CONFIG = PROJECT_ROOT / "results" / "tuning" / "baseline_config.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "ablation"
DEFAULT_FIGURE_DIR = PROJECT_ROOT / "reports" / "figures" / "evaluation"

ModelFactory = Callable[[pd.DataFrame], Any]


def load_feature_groups(path: str | Path) -> dict[str, list[str]]:
    """读取 A 的 ``feature_groups.json``，返回 ``{组名: [列名, ...]}``。"""
    group_path = Path(path)
    if not group_path.exists():
        raise FileNotFoundError(f"特征分组文件不存在：{group_path}")

    raw = json.loads(group_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("groups"), dict):
        raw = raw["groups"]
    if not isinstance(raw, dict):
        raise ValueError(
            "feature_groups.json 应为 {组名: [列名, ...]} 形式的 JSON 对象。"
        )

    groups: dict[str, list[str]] = {}
    for group_name, columns in raw.items():
        if not isinstance(columns, list):
            raise ValueError(
                f"特征组 {group_name!r} 的值应为列名列表，实际为 {type(columns).__name__}。"
            )
        groups[str(group_name)] = [str(column) for column in columns]
    if not groups:
        raise ValueError("feature_groups.json 中没有特征组。")
    return groups


def _run_experiment(
    features_df: pd.DataFrame,
    feature_columns: list[str],
    model_factory: ModelFactory,
    *,
    train_ratio: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """在给定特征列和训练样本比例下训练并评价一次。"""
    if not feature_columns:
        raise ValueError("实验特征列不能为空。")
    if not (0.0 < train_ratio <= 1.0):
        raise ValueError(f"train_ratio 必须在 (0, 1] 内，当前为 {train_ratio}。")

    missing_columns = [
        column for column in feature_columns if column not in features_df.columns
    ]
    if missing_columns:
        raise ValueError(f"特征表中不存在这些列：{missing_columns}")

    train_df = features_df[features_df["split"] == TRAIN_SPLIT]
    val_df = features_df[features_df["split"] == VALIDATION_SPLIT]
    if train_df.empty or val_df.empty:
        raise ValueError("特征表必须同时包含 train 和 validation 样本。")
    if train_df["trip_duration"].isna().any() or val_df["trip_duration"].isna().any():
        raise ValueError("train / validation 的 trip_duration 中存在缺失值。")

    if train_ratio < 1.0:
        n_take = max(1, int(round(len(train_df) * train_ratio)))
        train_df = train_df.sample(n=n_take, random_state=seed)

    X_train = train_df[feature_columns]
    y_train = train_df["trip_duration"].to_numpy(dtype=np.float64)
    X_val = val_df[feature_columns]
    y_val = val_df["trip_duration"].to_numpy(dtype=np.float64)

    estimator = model_factory(X_train)

    fit_start = time.perf_counter()
    estimator.fit(X_train, y_train)
    train_time_sec = time.perf_counter() - fit_start

    predict_start = time.perf_counter()
    val_pred = estimator.predict(X_val)
    predict_time_sec = time.perf_counter() - predict_start

    metrics = evaluate(y_val, val_pred)
    return {
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_features": int(len(feature_columns)),
        "rmse": float(metrics["rmse"]),
        "mae": float(metrics["mae"]),
        "r2": float(metrics["r2"]),
        "n": int(metrics["n"]),
        "train_time_sec": float(train_time_sec),
        "predict_time_sec": float(predict_time_sec),
    }


def _assemble_table(
    raw_experiments: list[dict[str, Any]],
    baseline_raw: dict[str, Any],
    *,
    model_name: str,
    baseline_setting: str,
    feature_version: str,
    seed: int,
) -> pd.DataFrame:
    """把原始实验结果整理成“基线 + 对照”消融对照表。"""
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(raw_experiments):
        raw = item["raw"]
        is_baseline = index == 0
        delta_rmse = raw["rmse"] - baseline_raw["rmse"]
        delta_mae = raw["mae"] - baseline_raw["mae"]
        delta_r2 = raw["r2"] - baseline_raw["r2"]

        if is_baseline:
            explanation = "基线：全部特征、完整训练集、固定验证集，未做任何消融改动。"
        else:
            explanation = (
                f"唯一改动：{item['change']}；验证集 RMSE 相对基线变化 "
                f"{delta_rmse:+.4f} 秒（正值为变差），MAE 变化 {delta_mae:+.4f} 秒。"
            )

        rows.append(
            {
                "experiment_id": item["experiment_id"],
                "baseline_setting": baseline_setting,
                "change": item["change"],
                "model": model_name,
                "feature_version": feature_version,
                "random_state": int(seed),
                "n_train": raw["n_train"],
                "n_val": raw["n_val"],
                "n_features": raw["n_features"],
                "baseline_rmse": float(baseline_raw["rmse"]),
                "baseline_mae": float(baseline_raw["mae"]),
                "baseline_r2": float(baseline_raw["r2"]),
                "baseline_train_time_sec": float(baseline_raw["train_time_sec"]),
                "rmse": raw["rmse"],
                "mae": raw["mae"],
                "r2": raw["r2"],
                "delta_rmse": float(delta_rmse),
                "delta_mae": float(delta_mae),
                "delta_r2": float(delta_r2),
                "train_time_sec": raw["train_time_sec"],
                "predict_time_sec": raw["predict_time_sec"],
                "explanation": explanation,
            }
        )
    return pd.DataFrame(rows)


def _save_outputs(
    table: pd.DataFrame,
    output_dir: str | Path,
    *,
    filename: str,
    meta_filename: str,
    metadata: dict[str, Any],
) -> Path:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    output_path = directory / filename
    table.to_csv(output_path, index=False, encoding="utf-8")
    meta_path = directory / meta_filename
    meta_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return output_path


def run_ablation(
    features_df: pd.DataFrame,
    feature_groups: dict[str, list[str]],
    model_factory: ModelFactory,
    *,
    feature_columns: list[str] | None = None,
    model_name: str = "baseline_model",
    baseline_config: dict[str, Any] | None = None,
    groups_to_drop: list[str] | None = None,
    learning_curve_ratios: list[float] | None = None,
    seed: int = 42,
    feature_version: str = "v1",
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """运行特征组移除与训练样本量消融。

    Parameters
    ----------
    features_df:
        包含 ``id, split, trip_duration`` 和全部特征列的 DataFrame。
    feature_groups:
        ``{组名: [列名, ...]}``，通常来自 ``artifacts/feature_groups.json``。
    model_factory:
        接收 ``X_train`` 并返回未拟合估计器的函数（sklearn 风格 fit/predict）。
        例如 B 的冻结 LightGBM 基线或 Ridge Pipeline。
    groups_to_drop:
        要移除的特征组名；``None`` 表示移除 ``feature_groups`` 中的全部组。
    learning_curve_ratios:
        训练集抽样比例列表，例如 ``[0.1, 0.25, 0.5]``；只对训练集抽样，
        验证集不变。每个比例算一个独立对照实验（只改变训练样本量）。
    output_dir:
        若提供，则写出 ``ablation.csv`` 和 ``ablation_config.json``。
    """
    validate_features(features_df)
    if not feature_groups:
        raise ValueError("feature_groups 不能为空。")

    columns = (
        list(feature_columns)
        if feature_columns is not None
        else [column for column in features_df.columns if column not in META_COLUMNS]
    )
    if not columns:
        raise ValueError("没有可用的特征列。")
    missing_columns = [column for column in columns if column not in features_df.columns]
    if missing_columns:
        raise ValueError(f"特征表中不存在这些列：{missing_columns}")

    if groups_to_drop is None:
        selected_groups = list(feature_groups.keys())
    else:
        selected_groups = list(groups_to_drop)
        unknown_groups = [
            group for group in selected_groups if group not in feature_groups
        ]
        if unknown_groups:
            raise ValueError(
                f"要移除的特征组不存在：{unknown_groups}；"
                f"可用组：{list(feature_groups.keys())}"
            )

    ratios = list(learning_curve_ratios or [])
    for ratio in ratios:
        if not (0.0 < float(ratio) <= 1.0):
            raise ValueError(f"learning_curve_ratios 必须在 (0, 1] 内，当前为 {ratio}。")

    baseline_setting = (
        f"{model_name} | all features ({len(columns)}) | "
        f"feature_version={feature_version}"
    )

    raw_experiments: list[dict[str, Any]] = []

    baseline_raw = _run_experiment(
        features_df,
        columns,
        model_factory,
        train_ratio=1.0,
        seed=seed,
    )
    raw_experiments.append(
        {
            "experiment_id": "baseline",
            "change": "none (all features, full training set)",
            "raw": baseline_raw,
        }
    )

    for group in selected_groups:
        group_columns = set(feature_groups[group])
        present_group_columns = [column for column in columns if column in group_columns]
        if not present_group_columns:
            raise ValueError(
                f"特征组 {group!r} 中的列在特征表或 feature_columns 中均不存在。"
            )
        remaining_columns = [
            column for column in columns if column not in group_columns
        ]
        if not remaining_columns:
            raise ValueError(f"移除特征组 {group!r} 后没有剩余特征，无法训练。")

        raw = _run_experiment(
            features_df,
            remaining_columns,
            model_factory,
            train_ratio=1.0,
            seed=seed,
        )
        raw_experiments.append(
            {
                "experiment_id": f"drop_{group}",
                "change": (
                    f"remove feature group '{group}' "
                    f"({len(present_group_columns)} columns removed)"
                ),
                "raw": raw,
            }
        )

    for ratio in ratios:
        ratio = float(ratio)
        if np.isclose(ratio, 1.0):
            warnings.warn(
                "learning_curve_ratios 中的 1.0 与基线相同，已跳过。",
                stacklevel=2,
            )
            continue
        raw = _run_experiment(
            features_df,
            columns,
            model_factory,
            train_ratio=ratio,
            seed=seed,
        )
        raw_experiments.append(
            {
                "experiment_id": f"train_ratio_{ratio:g}",
                "change": (
                    f"training sample ratio={ratio:g} "
                    "(only training rows subsampled with fixed seed)"
                ),
                "raw": raw,
            }
        )

    table = _assemble_table(
        raw_experiments,
        baseline_raw,
        model_name=model_name,
        baseline_setting=baseline_setting,
        feature_version=feature_version,
        seed=seed,
    )

    if output_dir is not None:
        metadata = {
            "model_name": model_name,
            "feature_version": feature_version,
            "random_state": int(seed),
            "baseline_setting": baseline_setting,
            "baseline_config": baseline_config,
            "feature_columns": columns,
            "groups_to_drop": selected_groups,
            "learning_curve_ratios": ratios,
            "output_file": "ablation.csv",
        }
        _save_outputs(
            table,
            output_dir,
            filename="ablation.csv",
            meta_filename="ablation_config.json",
            metadata=metadata,
        )

    return table


def run_standardization_ablation(
    features_df: pd.DataFrame,
    *,
    alpha: float = 1.0,
    feature_columns: list[str] | None = None,
    seed: int = 42,
    feature_version: str = "v1",
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Ridge 标准化开关消融：只改变 StandardScaler 是否启用。"""
    validate_features(features_df)

    columns = (
        list(feature_columns)
        if feature_columns is not None
        else [column for column in features_df.columns if column not in META_COLUMNS]
    )
    if not columns:
        raise ValueError("没有可用的特征列。")
    missing_columns = [column for column in columns if column not in features_df.columns]
    if missing_columns:
        raise ValueError(f"特征表中不存在这些列：{missing_columns}")

    def make_factory(standardize: bool) -> ModelFactory:
        def factory(X_train: pd.DataFrame) -> Any:
            return build_ridge_pipeline(
                X_train,
                alpha=alpha,
                standardize=standardize,
            )

        return factory

    baseline_raw = _run_experiment(
        features_df,
        columns,
        make_factory(True),
        train_ratio=1.0,
        seed=seed,
    )
    control_raw = _run_experiment(
        features_df,
        columns,
        make_factory(False),
        train_ratio=1.0,
        seed=seed,
    )

    raw_experiments = [
        {
            "experiment_id": "baseline",
            "change": "none (StandardScaler enabled)",
            "raw": baseline_raw,
        },
        {
            "experiment_id": "no_standardization",
            "change": "disable standardization in Ridge pipeline (StandardScaler removed)",
            "raw": control_raw,
        },
    ]
    baseline_setting = (
        f"ridge(alpha={alpha:g}) | all features ({len(columns)}) | "
        f"feature_version={feature_version} | standardization=True"
    )
    table = _assemble_table(
        raw_experiments,
        baseline_raw,
        model_name="ridge",
        baseline_setting=baseline_setting,
        feature_version=feature_version,
        seed=seed,
    )

    if output_dir is not None:
        metadata = {
            "model_name": "ridge",
            "alpha": float(alpha),
            "feature_version": feature_version,
            "random_state": int(seed),
            "baseline_setting": baseline_setting,
            "feature_columns": columns,
            "factor": "standardization",
            "output_file": "ablation_standardization.csv",
        }
        _save_outputs(
            table,
            output_dir,
            filename="ablation_standardization.csv",
            meta_filename="ablation_standardization_config.json",
            metadata=metadata,
        )

    return table


def load_model_factory_from_config(
    config_path: str | Path,
) -> tuple[ModelFactory, dict[str, Any]]:
    """从 B 的冻结基线 JSON 构造模型工厂。

    尝试导入 ``src/models.py``（或脚本运行时的 ``models.py``），并调用
    ``make_model(model_name, **params)``；也兼容 ``MODEL_REGISTRY`` 字典。
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"基线配置文件不存在：{path}")
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("baseline_config.json 应为 JSON 对象。")

    model_name = (
        config.get("model")
        or config.get("model_name")
        or config.get("algorithm")
        or config.get("name")
    )
    if not model_name:
        raise ValueError(
            "baseline_config 中缺少模型名（可用字段：model / model_name / algorithm / name）。"
        )
    params = (
        config.get("params")
        or config.get("best_params")
        or config.get("model_params")
        or {}
    )
    if not isinstance(params, dict):
        raise ValueError("baseline_config 中的 params 应为 JSON 对象。")

    models_module: Any = None
    try:
        from src import models as models_module  # type: ignore
    except ImportError:
        try:
            import models as models_module  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "未找到 B 的 src/models.py，暂时无法加载冻结基线模型；"
                "请等待 B 交付 models.py，或直接调用 run_ablation 传入自定义 model_factory。"
            ) from exc

    if not hasattr(models_module, "make_model") and not hasattr(
        models_module, "MODEL_REGISTRY"
    ):
        raise AttributeError(
            "src/models.py 中需要提供 make_model(name, **params) 或 MODEL_REGISTRY。"
        )

    def factory(X_train: pd.DataFrame) -> Any:  # noqa: ARG001 - 保持统一接口
        if hasattr(models_module, "make_model"):
            return models_module.make_model(model_name, **params)
        registry = models_module.MODEL_REGISTRY
        if model_name not in registry:
            raise KeyError(
                f"MODEL_REGISTRY 中没有模型 {model_name!r}；可用：{list(registry.keys())}"
            )
        entry = registry[model_name]
        return entry(**params) if callable(entry) else entry

    return factory, config


def _get_pyplot() -> Any | None:
    """延迟导入 matplotlib 并尽量配置可用的中文字体。"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import font_manager
        import matplotlib.pyplot as plt
    except ImportError:
        warnings.warn("未安装 matplotlib，跳过消融实验图绘制。", stacklevel=2)
        return None

    installed_fonts = {font.name for font in font_manager.fontManager.ttflist}
    for candidate in (
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Noto Sans SC",
        "WenQuanYi Zen Hei",
        "PingFang SC",
    ):
        if candidate in installed_fonts:
            matplotlib.rcParams["font.sans-serif"] = [candidate, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            break
    return plt


def _coerce_result_table(
    table: pd.DataFrame | str | Path,
    *,
    name: str,
) -> pd.DataFrame:
    if isinstance(table, pd.DataFrame):
        frame = table.copy()
    else:
        path = Path(table)
        if not path.exists():
            raise FileNotFoundError(f"{name} 结果文件不存在：{path}")
        frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"{name} 结果表为空，无法绘图。")
    return frame


def _require_columns(
    frame: pd.DataFrame,
    columns: set[str],
    *,
    function_name: str,
) -> None:
    missing = sorted(column for column in columns if column not in frame.columns)
    if missing:
        raise ValueError(
            f"{function_name} 缺少必要列：{missing}；实际列为：{list(frame.columns)}"
        )


def plot_feature_group_ablation(
    table: pd.DataFrame | str | Path,
    output_dir: str | Path = DEFAULT_FIGURE_DIR,
    *,
    filename: str = "ablation_feature_groups.png",
    dpi: int = 150,
) -> Path | None:
    """绘制特征组剔除消融图（按验证集 ΔRMSE 排序的水平柱状图）。

    ``ΔRMSE = RMSE(移除该组) - RMSE(基线)``：正值表示移除后误差变大，
    即该特征组有贡献；负值表示移除后误差反而下降。
    """
    frame = _coerce_result_table(table, name="主消融")
    _require_columns(
        frame,
        {"experiment_id", "rmse", "mae", "r2", "delta_rmse"},
        function_name="plot_feature_group_ablation",
    )

    drop_df = frame[
        frame["experiment_id"].astype(str).str.startswith("drop_")
    ].copy()
    if drop_df.empty:
        warnings.warn("结果中没有 drop_* 特征组剔除实验，跳过特征组消融图。", stacklevel=2)
        return None

    drop_df["group"] = (
        drop_df["experiment_id"].astype(str).str.replace("^drop_", "", regex=True)
    )
    drop_df = drop_df.sort_values("delta_rmse", ascending=True)
    values = drop_df["delta_rmse"].to_numpy(dtype=np.float64)
    labels = drop_df["group"].astype(str).tolist()
    colors = ["#D55E00" if value > 0 else "#0072B2" for value in values]

    plt = _get_pyplot()
    if plt is None:
        return None

    max_label_len = max((len(label) for label in labels), default=8)
    fig_width = max(7.5, min(13.0, 5.5 + 0.12 * max_label_len))
    fig_height = max(4.5, min(14.0, 0.55 * len(labels) + 2.0))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    bars = ax.barh(labels, values, color=colors, alpha=0.9)
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.bar_label(
        bars,
        labels=[f"{value:+.2f}" for value in values],
        padding=3,
        fontsize=8,
    )

    model_name = ""
    if "model" in drop_df.columns and not drop_df["model"].isna().all():
        model_name = f" ({drop_df['model'].iloc[0]})"
    ax.set_xlabel("Delta RMSE vs baseline (seconds); positive = worse after removal")
    ax.set_ylabel("Removed feature group")
    ax.set_title(f"Feature Group Ablation{model_name}: Validation Delta RMSE")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    output_path = directory / filename
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def plot_learning_curve(
    table: pd.DataFrame | str | Path,
    output_dir: str | Path = DEFAULT_FIGURE_DIR,
    *,
    filename: str = "ablation_learning_curve.png",
    dpi: int = 150,
) -> Path | None:
    """绘制训练样本量学习曲线（验证集 RMSE 随训练样本比例的变化）。"""
    frame = _coerce_result_table(table, name="主消融")
    _require_columns(
        frame,
        {"experiment_id", "rmse", "mae", "r2", "n_train"},
        function_name="plot_learning_curve",
    )

    baseline = frame[frame["experiment_id"].astype(str) == "baseline"]
    curve_rows = frame[
        frame["experiment_id"].astype(str).str.startswith("train_ratio_")
    ].copy()
    if baseline.empty or curve_rows.empty:
        warnings.warn(
            "结果中缺少 train_ratio_* 学习曲线实验，跳过学习曲线绘制。",
            stacklevel=2,
        )
        return None

    full_n_train = int(baseline.iloc[0]["n_train"])
    if full_n_train <= 0:
        raise ValueError(f"基线 n_train 必须为正数，当前为 {full_n_train}。")

    curve_rows["ratio"] = curve_rows["n_train"].astype(float) / full_n_train
    if baseline["n_train"].notna().any():
        baseline_point = baseline.iloc[[0]].copy()
        baseline_point["ratio"] = 1.0
        curve_rows = pd.concat(
            [curve_rows[["ratio", "rmse", "mae", "r2", "n_train"]],
             baseline_point[["ratio", "rmse", "mae", "r2", "n_train"]]],
            ignore_index=True,
        )
    points = (
        curve_rows.sort_values("ratio")
        .drop_duplicates(subset="ratio", keep="last")
        .reset_index(drop=True)
    )

    plt = _get_pyplot()
    if plt is None:
        return None

    ratios = points["ratio"].to_numpy(dtype=np.float64)
    rmse_values = points["rmse"].to_numpy(dtype=np.float64)
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    ax.plot(
        ratios,
        rmse_values,
        marker="o",
        linewidth=2.0,
        markersize=7,
        color="#0072B2",
        label="Validation RMSE",
    )
    for ratio, rmse_value in zip(ratios, rmse_values):
        ax.annotate(
            f"{rmse_value:.2f}",
            xy=(ratio, rmse_value),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )

    baseline_rmse = float(baseline.iloc[0]["rmse"])
    ax.axhline(
        baseline_rmse,
        color="gray",
        linestyle="--",
        linewidth=1.0,
        label="Full training baseline",
    )
    ax.set_xticks(ratios)
    ax.set_xticklabels([f"{ratio * 100:.0f}%" for ratio in ratios])
    ax.set_xlabel(f"Training sample ratio (full n_train = {full_n_train:,})")
    ax.set_ylabel("Validation RMSE (seconds)")
    ax.set_title("Learning Curve: Validation RMSE vs Training Sample Ratio")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    output_path = directory / filename
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def plot_standardization_ablation(
    table: pd.DataFrame | str | Path,
    output_dir: str | Path = DEFAULT_FIGURE_DIR,
    *,
    filename: str = "ablation_standardization.png",
    dpi: int = 150,
) -> Path | None:
    """绘制 Ridge 标准化开关单因素消融图（验证集 RMSE 与 MAE 对比）。"""
    frame = _coerce_result_table(table, name="标准化消融")
    _require_columns(
        frame,
        {"experiment_id", "rmse", "mae", "r2"},
        function_name="plot_standardization_ablation",
    )

    ids = frame["experiment_id"].astype(str)
    on_rows = frame[ids == "baseline"]
    off_rows = frame[ids != "baseline"]
    if on_rows.empty or off_rows.empty:
        warnings.warn(
            "标准化消融结果需要同时包含基线（启用标准化）与关闭标准化两行，"
            "跳过标准化消融图绘制。",
            stacklevel=2,
        )
        return None

    on_row = on_rows.iloc[0]
    off_row = off_rows.iloc[0]

    plt = _get_pyplot()
    if plt is None:
        return None

    settings = ["StandardScaler ON", "StandardScaler OFF"]
    colors = ["#4C72B0", "#DD8452"]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2))
    for ax, metric, label in (
        (axes[0], "rmse", "Validation RMSE (seconds)"),
        (axes[1], "mae", "Validation MAE (seconds)"),
    ):
        values = [float(on_row[metric]), float(off_row[metric])]
        bars = ax.bar(settings, values, color=colors, width=0.55, alpha=0.9)
        ax.bar_label(
            bars,
            labels=[f"{value:.2f}" for value in values],
            padding=3,
            fontsize=9,
        )
        ax.set_ylabel(label)
        ax.set_title(label.replace("Validation ", ""))
        ax.tick_params(axis="x", rotation=10)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Ridge Standardization Ablation (Validation)")
    fig.tight_layout()
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    output_path = directory / filename
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def plot_ablation_results(
    ablation_table: pd.DataFrame | str | Path | None = None,
    standardization_table: pd.DataFrame | str | Path | None = None,
    *,
    output_dir: str | Path = DEFAULT_FIGURE_DIR,
    dpi: int = 150,
) -> dict[str, Path]:
    """根据消融结果表绘制图片并返回 ``{图名: 路径}``。"""
    figures: dict[str, Path] = {}
    if ablation_table is not None:
        path = plot_feature_group_ablation(
            ablation_table,
            output_dir=output_dir,
            dpi=dpi,
        )
        if path is not None:
            figures["feature_groups"] = path
        path = plot_learning_curve(
            ablation_table,
            output_dir=output_dir,
            dpi=dpi,
        )
        if path is not None:
            figures["learning_curve"] = path
    if standardization_table is not None:
        path = plot_standardization_ablation(
            standardization_table,
            output_dir=output_dir,
            dpi=dpi,
        )
        if path is not None:
            figures["standardization"] = path
    return figures


def _parse_float_list(value: str | None) -> list[float] | None:
    if value is None or str(value).strip() == "":
        return None
    return [float(item.strip()) for item in str(value).split(",") if item.strip()]


def _parse_name_list(value: str | None) -> list[str] | None:
    if value is None or str(value).strip() == "" or value.strip().lower() == "all":
        return None
    return [item.strip() for item in str(value).split(",") if item.strip()]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行 C 模块的消融实验。")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument("--groups", type=Path, default=DEFAULT_GROUPS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--baseline-config",
        type=Path,
        default=DEFAULT_BASELINE_CONFIG,
        help="B 提供的冻结基线配置 JSON。",
    )
    parser.add_argument(
        "--drop-groups",
        type=str,
        default=None,
        help="要移除的特征组，逗号分隔；不填或 all 表示全部特征组。",
    )
    parser.add_argument(
        "--learning-curve",
        type=str,
        default=None,
        help="训练样本量消融比例，逗号分隔，例如 0.1,0.25,0.5。",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--feature-version", type=str, default="v1")
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="标准化消融中 Ridge 的 alpha。",
    )
    parser.add_argument(
        "--include-standardization",
        action="store_true",
        help="同时运行 Ridge 关闭标准化消融（不依赖 B 的基线配置）。",
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=DEFAULT_FIGURE_DIR,
        help="消融实验图的输出目录。",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="只保存 CSV/JSON 结果，不绘制消融实验图。",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        features_df = read_table(args.features)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"[错误] 读取特征表失败：{exc}")
        return 1

    columns = load_feature_columns(features_df, args.schema)
    groups = load_feature_groups(args.groups)

    ran_any = False
    ablation_table: pd.DataFrame | None = None
    standardization_table: pd.DataFrame | None = None

    if args.include_standardization:
        standardization_table = run_standardization_ablation(
            features_df,
            alpha=args.alpha,
            feature_columns=columns,
            seed=args.seed,
            feature_version=args.feature_version,
            output_dir=args.output_dir,
        )
        print(f"标准化消融完成，结果已保存到：{args.output_dir / 'ablation_standardization.csv'}")
        print(
            standardization_table[
                ["experiment_id", "rmse", "mae", "r2", "delta_rmse"]
            ].to_string(index=False)
        )
        ran_any = True

    if args.baseline_config.exists():
        try:
            factory, baseline_config = load_model_factory_from_config(args.baseline_config)
            ablation_table = run_ablation(
                features_df,
                groups,
                factory,
                feature_columns=columns,
                model_name=str(
                    baseline_config.get("model")
                    or baseline_config.get("model_name")
                    or "baseline"
                ),
                baseline_config=baseline_config,
                groups_to_drop=_parse_name_list(args.drop_groups),
                learning_curve_ratios=_parse_float_list(args.learning_curve),
                seed=args.seed,
                feature_version=args.feature_version,
                output_dir=args.output_dir,
            )
            print(f"主消融完成，结果已保存到：{args.output_dir / 'ablation.csv'}")
            print(
                ablation_table[
                    [
                        "experiment_id",
                        "n_train",
                        "n_features",
                        "rmse",
                        "mae",
                        "r2",
                        "delta_rmse",
                        "train_time_sec",
                    ]
                ].to_string(index=False)
            )
            ran_any = True
        except Exception as exc:  # 给出清晰提示，方便等 B 交付后重试
            print(f"[错误] 主消融运行失败：{exc}")
            return 1
    else:
        print(
            f"[提示] 未找到 B 的冻结基线配置：{args.baseline_config}，已跳过主消融。"
            "可以把 --baseline-config 指向实际配置文件；"
            "或先使用 --include-standardization 运行 Ridge 标准化消融。"
        )

    if not args.skip_plots and (ablation_table is not None or standardization_table is not None):
        try:
            figures = plot_ablation_results(
                ablation_table,
                standardization_table,
                output_dir=args.figure_dir,
            )
            for figure_path in figures.values():
                print(f"已生成图：{figure_path}")
        except Exception as exc:
            print(f"[警告] 消融实验图绘制失败：{exc}")

    return 0 if ran_any else 1


if __name__ == "__main__":
    raise SystemExit(main())
