"""C 模块合成数据快速自测。

该脚本不依赖 A 的特征产物和 B 的模型实现，用合成数据串联验证：

1. Ridge 验证集训练与结果保存；
2. 特征组消融、训练样本量学习曲线与 Ridge 标准化消融；
3. 消融结果绘图；
4. 最终测试集评价、分组误差、典型失败样本与误差图。

运行方式（项目根目录）::

    python src/smoke_test_c.py

默认在临时目录中运行并自动清理；若需要保留结果排查问题::

    python src/smoke_test_c.py --output-dir temp/smoke_c

成功时输出 ``C_SMOKE_TEST_OK``。
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ablation import (  # noqa: E402
    plot_ablation_results,
    run_ablation,
    run_standardization_ablation,
)
from src.final_test import evaluate_final_model, run_error_analysis  # noqa: E402
from src.linear_model import (  # noqa: E402
    build_ridge_pipeline,
    run_ridge,
    save_ridge_result,
)


def make_synthetic_features(seed: int = 42) -> tuple[pd.DataFrame, list[str]]:
    """生成带固定 train/validation/test 划分的合成特征表。"""
    rng = np.random.default_rng(seed)
    n_train, n_val, n_test = 240, 40, 40
    n = n_train + n_val + n_test

    pickup_hour = rng.integers(0, 24, n)
    is_weekend = rng.integers(0, 2, n)
    distance = rng.uniform(0.3, 18.0, n)
    passenger_count = rng.integers(1, 5, n)
    vendor_id = rng.choice(["A", "B"], n)
    store_and_fwd_flag = rng.choice(["Y", "N"], n, p=[0.02, 0.98])

    trip_duration = (
        300.0
        + 35.0 * distance
        + 25.0 * passenger_count
        + 45.0 * np.sin(pickup_hour / 24.0 * 2.0 * np.pi)
        + 20.0 * is_weekend
        + rng.normal(0.0, 40.0, n)
    ).clip(60.0, None)

    features = pd.DataFrame(
        {
            "id": [f"smoke_{i:04d}" for i in range(n)],
            "split": ["train"] * n_train
            + ["validation"] * n_val
            + ["test"] * n_test,
            "trip_duration": trip_duration,
            "pickup_hour": pickup_hour,
            "is_weekend": is_weekend,
            "haversine_distance": distance,
            "passenger_count": passenger_count,
            "vendor_id": vendor_id,
            "store_and_fwd_flag": store_and_fwd_flag,
        }
    )
    # 少量缺失值用于验证 Ridge Pipeline 的填补逻辑。
    features.loc[features.index[::37], "haversine_distance"] = np.nan

    feature_columns = [
        "pickup_hour",
        "is_weekend",
        "haversine_distance",
        "passenger_count",
        "vendor_id",
        "store_and_fwd_flag",
    ]
    return features, feature_columns


def _run_smoke(output_dir: Path, seed: int) -> None:
    features, feature_columns = make_synthetic_features(seed=seed)
    groups = {
        "time": ["pickup_hour", "is_weekend"],
        "distance": ["haversine_distance"],
        "passenger": ["passenger_count"],
        "category": ["vendor_id", "store_and_fwd_flag"],
    }

    schema_path = output_dir / "feature_schema.json"
    groups_path = output_dir / "feature_groups.json"
    schema_path.parent.mkdir(parents=True, exist_ok=True)
    schema_path.write_text(
        json.dumps({"features": feature_columns}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    groups_path.write_text(
        json.dumps(groups, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 1) Ridge 验证集基线
    ridge_result = run_ridge(
        features,
        schema_path=schema_path,
        seed=seed,
    )
    ridge_path = save_ridge_result(
        ridge_result,
        output_dir / "results" / "linear" / "ridge_validation.csv",
    )
    assert ridge_path.exists()
    assert {"rmse", "mae", "r2", "train_time_sec", "predict_time_sec"} <= set(
        ridge_result
    )

    # 2) 特征组消融 + 学习曲线
    def model_factory(X_train: pd.DataFrame):
        return build_ridge_pipeline(X_train, alpha=1.0, standardize=True)

    ablation_dir = output_dir / "results" / "ablation"
    ablation_table = run_ablation(
        features,
        groups,
        model_factory,
        feature_columns=feature_columns,
        model_name="ridge",
        groups_to_drop=list(groups),
        learning_curve_ratios=[0.25, 0.5],
        seed=seed,
        output_dir=ablation_dir,
    )
    assert (ablation_dir / "ablation.csv").exists()
    assert (ablation_dir / "ablation_config.json").exists()
    assert {"baseline", "drop_time", "train_ratio_0.25"} <= set(
        ablation_table["experiment_id"]
    )

    # 3) Ridge 标准化消融
    standardization_table = run_standardization_ablation(
        features,
        alpha=1.0,
        seed=seed,
        output_dir=ablation_dir,
    )
    assert (ablation_dir / "ablation_standardization.csv").exists()
    assert set(standardization_table["experiment_id"]) == {
        "baseline",
        "no_standardization",
    }

    # 4) 消融结果绘图（matplotlib 缺失时自动跳过）
    figure_dir = output_dir / "reports" / "figures" / "evaluation"
    figures = plot_ablation_results(
        ablation_dir / "ablation.csv",
        ablation_dir / "ablation_standardization.csv",
        output_dir=figure_dir,
    )
    for figure_path in figures.values():
        assert figure_path.exists() and figure_path.stat().st_size > 0

    # 5) 最终测试集预测、正式评价与误差分析
    train_df = features[features["split"] == "train"]
    test_df = features[features["split"] == "test"]
    final_model = build_ridge_pipeline(
        train_df[feature_columns],
        alpha=1.0,
        standardize=True,
    )
    final_model.fit(
        train_df[feature_columns],
        train_df["trip_duration"].to_numpy(dtype=np.float64),
    )
    test_prediction = final_model.predict(test_df[feature_columns])
    prediction_path = output_dir / "results" / "tuning" / "final_test_predictions.csv"
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"id": test_df["id"].to_numpy(), "prediction": test_prediction}
    ).to_csv(prediction_path, index=False, encoding="utf-8")

    final_dir = output_dir / "results" / "final_test"
    final_result = evaluate_final_model(
        features,
        prediction_path,
        model_name="smoke_ridge",
        output_dir=final_dir,
    )
    assert final_result["metrics"]["n"] == len(test_df)
    assert (final_dir / "final_metrics.csv").exists()
    assert (final_dir / "final_predictions.csv").exists()

    group_table = run_error_analysis(
        final_result["predictions"],
        features,
        output_dir=final_dir,
        figure_dir=figure_dir,
        top_n=10,
        seed=seed,
    )
    assert not group_table.empty
    assert {"error_share", "mean_residual"}.issubset(group_table.columns)
    assert (final_dir / "error_by_group.csv").exists()
    assert (final_dir / "largest_errors.csv").exists()

    print(
        "合成数据自测完成："
        f"Ridge RMSE={ridge_result['rmse']:.2f}s，"
        f"最终测试 RMSE={final_result['metrics']['rmse']:.2f}s，"
        f"分组误差 {len(group_table)} 行，消融图 {len(figures)} 张。"
    )
    print(f"输出目录：{output_dir}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="C 模块合成数据快速自测。")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="保留自测输出的目录；不指定时使用临时目录并自动清理。",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.output_dir is None:
        with tempfile.TemporaryDirectory() as tmp:
            _run_smoke(Path(tmp), args.seed)
    else:
        _run_smoke(Path(args.output_dir), args.seed)
    print("C_SMOKE_TEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
