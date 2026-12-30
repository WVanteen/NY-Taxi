"""角色 B：按验证集最优配置训练最终模型并生成本地测试集预测。

职责与防泄漏纪律
----------------
1. 读取 ``results/tuning/best_params.json`` 中由验证集 RMSE 选出的最终模型与超参数，
   核验配置模式、特征版本与样本规模；
2. 仅在完整训练集（``split == 'train'``）上训练最终模型（不合并验证集，保证第 5 章
   验证集与测试集的泛化对比来自完全相同的模型实例）；
3. 核验该模型在验证集上的 RMSE 与调参记录一致；
4. 使用 Parquet 列投影（``columns=['id', *feature_columns]``）仅读取本地测试集
   （``split == 'test'``）的 ``id`` 与特征列，**不将测试集 ``trip_duration`` 读入内存**；
5. 严格校验原始 ID 无缺失、唯一且与 ``split.parquet`` 的测试集 ID 集合完全一致后，
   原子导出 ``results/tuning/final_test_predictions.csv``（``id,prediction``）交付 C 跑最终评价。

运行示例
--------
::

    python src/train_final.py
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:  # 兼容 ``python src/train_final.py`` 与 ``python -m src.train_final``
    from src.features import load_features
    from src.metrics import evaluate
    from src.models import make_model
    from src.tune import (
        DEFAULT_OUTPUT_DIR,
        is_path_within,
        load_schema_columns,
        write_csv_atomic,
        write_json,
    )
except ImportError:  # pragma: no cover
    from features import load_features
    from metrics import evaluate
    from models import make_model
    from tune import (
        DEFAULT_OUTPUT_DIR,
        is_path_within,
        load_schema_columns,
        write_csv_atomic,
        write_json,
    )

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES = PROJECT_ROOT / "artifacts" / "features_v1.parquet"
DEFAULT_SCHEMA = PROJECT_ROOT / "artifacts" / "feature_schema.json"
DEFAULT_SPLIT = PROJECT_ROOT / "artifacts" / "split.parquet"
DEFAULT_BEST_PARAMS = DEFAULT_OUTPUT_DIR / "best_params.json"
DEFAULT_OUTPUT_PRED = DEFAULT_OUTPUT_DIR / "final_test_predictions.csv"
DEFAULT_OUTPUT_SUMMARY = DEFAULT_OUTPUT_DIR / "final_model_summary.json"


def _to_portable_path(path: Path) -> str:
    """项目内路径存为相对项目根目录的 POSIX 字符串，避免写入本机绝对路径。"""
    resolved = path.resolve()
    root = PROJECT_ROOT.resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return resolved.as_posix()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="角色 B：训练最终模型并导出本地测试集预测。")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--best-params", type=Path, default=DEFAULT_BEST_PARAMS)
    parser.add_argument(
        "--output-predictions",
        type=Path,
        default=None,
        help="测试集预测输出 CSV（full 默认 results/tuning/final_test_predictions.csv；quick 隔离至配置同级目录）。",
    )
    parser.add_argument(
        "--output-summary",
        type=Path,
        default=None,
        help="最终模型摘要 JSON（full 默认 results/tuning/final_model_summary.json；quick 隔离至配置同级目录）。",
    )
    parser.add_argument(
        "--rmse-tol",
        type=float,
        default=1e-3,
        help="验证集复现 RMSE 允许的最大绝对容差（秒）。",
    )
    parser.add_argument(
        "--allow-quick-config",
        action="store_true",
        help="允许使用 quick 模式生成的 best_params.json（仅限链路自测，且禁止写入正式目录）。",
    )
    return parser.parse_args(argv)


def _resolve_outputs(args: argparse.Namespace, run_mode: str) -> tuple[Path, Path]:
    if run_mode == "full":
        out_pred = args.output_predictions if args.output_predictions is not None else DEFAULT_OUTPUT_PRED
        out_sum = args.output_summary if args.output_summary is not None else DEFAULT_OUTPUT_SUMMARY
        return out_pred, out_sum

    # 非 full 模式默认隔离至 best_params 所在目录，并禁止写入正式 results/tuning 目录
    base_dir = args.best_params.resolve().parent
    out_pred = (
        args.output_predictions
        if args.output_predictions is not None
        else base_dir / "final_test_predictions.csv"
    )
    out_sum = (
        args.output_summary
        if args.output_summary is not None
        else base_dir / "final_model_summary.json"
    )
    if is_path_within(out_pred, DEFAULT_OUTPUT_DIR) or is_path_within(out_sum, DEFAULT_OUTPUT_DIR):
        raise ValueError(
            f"安全拦截：{run_mode!r} 模式配置禁止向正式目录 {DEFAULT_OUTPUT_DIR} 写入最终预测或摘要。"
        )
    return out_pred, out_sum


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if not args.best_params.exists():
        raise FileNotFoundError(
            f"未找到最优参数文件：{args.best_params}；请先运行 python src/tune.py。"
        )
    best_cfg: dict[str, Any] = json.loads(args.best_params.read_text(encoding="utf-8"))

    # 校验关键元数据字段存在
    required_keys = (
        "run_mode",
        "feature_version",
        "n_train",
        "n_val",
        "n_features",
        "selected_final_model",
        "selected_model_params",
        "selected_validation_metrics",
    )
    missing_keys = [k for k in required_keys if k not in best_cfg]
    if missing_keys:
        raise ValueError(f"best_params.json 缺少必要字段：{missing_keys}")

    run_mode = str(best_cfg["run_mode"])
    if run_mode != "full" and not args.allow_quick_config:
        raise ValueError(
            f"best_params.json 来自 {run_mode!r} 模式而非正式 full 模式；"
            "正式交付请先运行完整版 python src/tune.py（自测请显式传入 --allow-quick-config）。"
        )

    output_predictions, output_summary = _resolve_outputs(args, run_mode)

    model_name = str(best_cfg["selected_final_model"])
    model_params = dict(best_cfg["selected_model_params"])
    expected_val_metrics = best_cfg["selected_validation_metrics"]
    if "rmse" not in expected_val_metrics:
        raise ValueError("best_params.json 的 selected_validation_metrics 缺少 rmse 字段。")

    feature_cols, feature_version = load_schema_columns(args.schema)
    if str(best_cfg["feature_version"]) != feature_version:
        raise ValueError(
            f"特征版本不一致：配置为 {best_cfg['feature_version']!r}，schema 为 {feature_version!r}。"
        )
    if int(best_cfg["n_features"]) != len(feature_cols):
        raise ValueError(
            f"特征数不一致：配置为 {best_cfg['n_features']}，schema 为 {len(feature_cols)}。"
        )

    # 1. 加载完整 train 与 validation 划分
    train_df = load_features(path=args.features, split="train")
    val_df = load_features(path=args.features, split="validation")

    if run_mode == "full":
        if len(train_df) != int(best_cfg["n_train"]) or len(val_df) != int(best_cfg["n_val"]):
            raise ValueError(
                f"样本规模不一致：配置 train={best_cfg['n_train']}, val={best_cfg['n_val']}；"
                f"实际 train={len(train_df)}, val={len(val_df)}。"
            )

    X_train = train_df[feature_cols]
    y_train = train_df["trip_duration"].to_numpy(dtype=np.float64)
    X_val = val_df[feature_cols]
    y_val = val_df["trip_duration"].to_numpy(dtype=np.float64)

    print(
        f"最终训练：model={model_name}，train={len(X_train):,}，validation={len(X_val):,}，"
        f"n_features={len(feature_cols)}"
    )

    # 2. 仅在训练集上拟合最终模型
    estimator = make_model(model_name, **model_params)
    t0 = time.perf_counter()
    estimator.fit(X_train, y_train)
    train_time_sec = float(time.perf_counter() - t0)

    # 3. 核验同一模型实例的验证集指标
    t1 = time.perf_counter()
    val_pred = estimator.predict(X_val)
    val_predict_time_sec = float(time.perf_counter() - t1)
    val_metrics = evaluate(y_val, val_pred)
    # 仅在验证集上比较预测下界，测试集仍导出模型原始输出。
    validation_clipping = [
        {
            "lower_bound_sec": lower,
            "n_changed": int(np.count_nonzero(val_pred < lower)),
            "rmse": evaluate(y_val, np.maximum(val_pred, lower))["rmse"],
        }
        for lower in (0, 30)
    ]
    print(
        f"最终模型验证集核验：RMSE={val_metrics['rmse']:.4f}s，"
        f"MAE={val_metrics['mae']:.4f}s，R²={val_metrics['r2']:.5f}，"
        f"train={train_time_sec:.2f}s，val_pred={val_predict_time_sec:.3f}s"
    )

    if run_mode == "full":
        rmse_diff = abs(float(val_metrics["rmse"]) - float(expected_val_metrics["rmse"]))
        if rmse_diff > args.rmse_tol:
            raise RuntimeError(
                f"最终模型验证集 RMSE ({val_metrics['rmse']:.6f}) 与调参记录 "
                f"({float(expected_val_metrics['rmse']):.6f}) 差异过大：{rmse_diff:.6f} > {args.rmse_tol}"
            )

    # 4. 使用 Parquet 列投影读取本地测试集特征，测试集标签 trip_duration 不进入内存
    test_df = pd.read_parquet(
        args.features,
        columns=["id", *feature_cols],
        filters=[("split", "=", "test")],
    )
    if "trip_duration" in test_df.columns:
        raise AssertionError("安全校验失败：测试集加载中不应包含 trip_duration 列。")

    # 先在字符串转换前校验原始 ID 无缺失，再检查唯一性与集合完整一致
    split_df = pd.read_parquet(args.split_file)
    raw_expected_ids = split_df.loc[split_df["split"] == "test", "id"]
    raw_actual_ids = test_df["id"]

    if raw_expected_ids.isna().any():
        raise ValueError("split.parquet 中的 test id 存在缺失值。")
    if raw_actual_ids.isna().any():
        raise ValueError("本地测试集特征表中的 id 存在缺失值。")

    expected_test_ids = raw_expected_ids.astype(str)
    actual_test_ids = raw_actual_ids.astype(str)

    if not actual_test_ids.is_unique:
        raise ValueError("本地测试集 id 存在重复。")
    if len(actual_test_ids) != len(expected_test_ids):
        raise ValueError(
            f"本地测试集行数不匹配：{len(actual_test_ids)} != {len(expected_test_ids)}。"
        )
    if set(actual_test_ids.tolist()) != set(expected_test_ids.tolist()):
        raise ValueError("本地测试集 id 集合与 split.parquet 不一致。")

    # 5. 生成并校验测试集预测（保持与 test_df 同序，不提前取整）
    t2 = time.perf_counter()
    test_pred = np.asarray(estimator.predict(test_df[feature_cols]), dtype=np.float64)
    test_predict_time_sec = float(time.perf_counter() - t2)

    if test_pred.ndim != 1 or len(test_pred) != len(test_df):
        raise ValueError(f"预测结果维度或长度异常：{test_pred.shape}")
    if not np.all(np.isfinite(test_pred)):
        raise ValueError("测试集预测结果包含 NaN 或无穷值。")

    pred_table = pd.DataFrame(
        {
            "id": actual_test_ids.to_numpy(),
            "prediction": test_pred,
        }
    )
    write_csv_atomic(pred_table, output_predictions)

    # 6. 记录摘要（仅含验证集指标与测试预测分布自检，不含任何测试集真实标签统计）
    summary = {
        "model": model_name,
        "params": model_params,
        "feature_version": feature_version,
        "run_mode": run_mode,
        "random_state": int(model_params.get("random_state", 42)),
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_test": int(len(pred_table)),
        "n_features": int(len(feature_cols)),
        "validation_metrics": {k: float(v) if k != "n" else int(v) for k, v in val_metrics.items()},
        "validation_clipping": validation_clipping,
        "train_time_sec": train_time_sec,
        "val_predict_time_sec": val_predict_time_sec,
        "test_predict_time_sec": test_predict_time_sec,
        "test_prediction_stats": {
            "min": float(np.min(test_pred)),
            "p05": float(np.percentile(test_pred, 5)),
            "median": float(np.median(test_pred)),
            "mean": float(np.mean(test_pred)),
            "p95": float(np.percentile(test_pred, 95)),
            "max": float(np.max(test_pred)),
            "std": float(np.std(test_pred)),
            "n_non_positive": int(np.sum(test_pred <= 0)),
        },
        "output_predictions_file": _to_portable_path(output_predictions),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output_summary, summary)
    print(
        f"已导出本地测试集预测：{output_predictions}（{len(pred_table):,} 行，"
        f"pred_time={test_predict_time_sec:.3f}s）"
    )
    print(f"已导出最终模型摘要：{output_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
