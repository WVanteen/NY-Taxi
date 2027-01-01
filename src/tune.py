"""角色 B：基线评估、冻结基线快照、两阶段超参数搜索与建模可视化。

职责
----
1. 在固定 ``train / validation`` 划分上评估 RandomForest（预设资源约束基线）与 LightGBM 基线；
2. 立即冻结 LightGBM 基线配置至 ``results/tuning/baseline_config.json`` 供 C 跑消融实验；
3. 对 RandomForest（两阶段 14 组）与 LightGBM（两阶段 24 组，带参数联动约束与早停）
   执行超参数搜索，统一调用 ``src.metrics.evaluate`` 并以验证集 RMSE 选优；
4. 对最优 LightGBM 使用固定最佳迭代轮次在纯训练集上无早停重训，严格核验数值一致性并记录干净耗时；
5. 汇入 C 提供的 Ridge 验证结果（仅在 full 模式且数据口径一致时）生成统一对比表，
   导出调参日志、最优配置、最优树模型特征重要性与 3 张图表。

安全与恢复保证
--------------
- 全程不读取、不接触本地测试集（``split == 'test'``）；
- ``--mode quick`` 默认输出至系统临时目录，并严格禁止写入正式 ``results/tuning`` 或
  ``reports/figures/modeling``；
- 所有 CSV/JSON 写入均使用临时文件原子替换；支持 ``--resume`` 从中断批次恢复已完成试验。

运行示例
--------
::

    # 完整正式实验
    python src/tune.py

    # 从中断的正式实验中恢复
    python src/tune.py --resume

    # 仅跑基线，结果写入输出目录下的 baseline_only/，不替换正式快照
    python src/tune.py --only-baseline

    # 快速小样本链路自测（自动隔离至临时目录）
    python src/tune.py --mode quick
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import tempfile
import time
from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

try:  # 兼容 ``python src/tune.py`` 与 ``python -m src.tune``
    from src.features import FEATURE_GROUPS, get_feature_columns, load_features
    from src.metrics import evaluate
    from src.models import (
        DEFAULT_N_JOBS,
        DEFAULT_SEED,
        extract_feature_importance,
        get_baseline_params,
        make_model,
    )
except ImportError:  # pragma: no cover
    from features import FEATURE_GROUPS, get_feature_columns, load_features
    from metrics import evaluate
    from models import (
        DEFAULT_N_JOBS,
        DEFAULT_SEED,
        extract_feature_importance,
        get_baseline_params,
        make_model,
    )

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES = PROJECT_ROOT / "artifacts" / "features_v1.parquet"
DEFAULT_SCHEMA = PROJECT_ROOT / "artifacts" / "feature_schema.json"
DEFAULT_GROUPS = PROJECT_ROOT / "artifacts" / "feature_groups.json"
DEFAULT_RIDGE_CSV = PROJECT_ROOT / "results" / "linear" / "ridge_validation.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "tuning"
DEFAULT_FIGURE_DIR = PROJECT_ROOT / "reports" / "figures" / "modeling"
DEFAULT_QUICK_ROOT = Path(tempfile.gettempdir()) / "ny_taxi_smoke_b"

FORBIDDEN_COLUMNS = {"id", "split", "trip_duration", "dropoff_datetime", "store_and_fwd_flag"}
REFIT_RMSE_TOL = 1e-3

# RandomForest 两阶段搜索空间（均在完整训练集样本池上通过 max_samples 控时）
RF_SEARCH_SPACE: dict[str, list[Any]] = {
    "n_estimators": [80, 100, 160, 200],
    "max_depth": [12, 16, 20, 24],
    "min_samples_leaf": [5, 10, 20, 40],
    "max_features": [0.4, 0.6, 0.8, 1.0],
    "max_samples": [0.2, 0.3, 0.4, 0.5],
}

# LightGBM 两阶段搜索空间（带联动约束：subsample<1 必配 subsample_freq>0；num_leaves <= 2^max_depth）
LGBM_SEARCH_SPACE: dict[str, list[Any]] = {
    "num_leaves": [31, 63, 127, 255],
    "max_depth": [-1, 8, 10, 12],
    "learning_rate": [0.03, 0.05, 0.08, 0.1],
    "min_child_samples": [20, 50, 100, 200],
    "subsample_pair": [(1.0, 0), (0.9, 1), (0.8, 1), (0.8, 5)],
    "colsample_bytree": [0.8, 0.9, 1.0],
    "reg_alpha": [0.0, 0.1, 1.0],
    "reg_lambda": [0.0, 1.0, 5.0, 10.0],
}

# Nature/NPG 低饱和科研色盲安全配色（灰度下亦有明度梯度），用于特征组着色与模型对比
GROUP_PALETTE: dict[str, str] = {
    "distance": "#2B5C8F",     # 深钢蓝
    "time": "#2E8B7D",         # 青松绿
    "coord": "#C44E52",        # 学术砖红
    "spatial": "#7B68A6",      # 灰紫
    "interaction": "#D9822B",  # 琥珀橙
    "category": "#6C7A89",     # 中性石板灰
    "unknown": "#8C8C8C",
}

GROUP_LABELS_EN: dict[str, str] = {
    "distance": "Distance",
    "time": "Time",
    "coord": "Coordinates",
    "spatial": "Spatial",
    "interaction": "Interaction",
    "category": "Category",
    "unknown": "Other",
}


def is_path_within(path: Path, parent: Path) -> bool:
    """判断解析后的 path 是否等于或在 parent 目录内。"""
    resolved_path = path.resolve()
    resolved_parent = parent.resolve()
    return resolved_path == resolved_parent or resolved_parent in resolved_path.parents


def write_json(path: Path, data: Any) -> None:
    """原子写出 JSON 文件，避免中断造成半截文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    """原子写出 CSV 文件，避免中断损坏已完成的调参日志。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    df.to_csv(tmp_path, index=False, encoding="utf-8")
    os.replace(tmp_path, path)


def load_schema_columns(schema_path: Path) -> tuple[list[str], str]:
    """从 feature_schema.json 读取有序特征列名及特征版本号，并核查无泄漏列。"""
    if schema_path.exists():
        raw = json.loads(schema_path.read_text(encoding="utf-8"))
        version = str(raw.get("version", "v1")) if isinstance(raw, dict) else "v1"
        features_raw = raw.get("features", raw) if isinstance(raw, dict) else raw
        cols = [
            item["name"] if isinstance(item, dict) else str(item)
            for item in features_raw
        ]
    else:
        cols = get_feature_columns()
        version = "v1"

    leaked = sorted(set(cols) & FORBIDDEN_COLUMNS)
    if leaked:
        raise ValueError(f"特征列中包含禁止/泄漏字段：{leaked}")
    if not cols or len(cols) != len(set(cols)):
        raise ValueError("特征列为空或包含重复列名。")
    return cols, version


def load_groups(groups_path: Path) -> dict[str, list[str]]:
    if groups_path.exists():
        raw = json.loads(groups_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("groups"), dict):
            raw = raw["groups"]
        return {str(k): [str(c) for c in v] for k, v in raw.items()}
    return deepcopy(FEATURE_GROUPS)


def collect_env_info(
    seed: int,
    n_jobs: int,
    run_mode: str,
    feature_version: str,
    n_train: int,
    n_val: int,
    n_features: int,
) -> dict[str, Any]:
    """采集当前软硬件环境与关键依赖版本，供第 4 章复现与断点恢复核验使用。"""
    ram_gb: float | None = None
    try:
        if platform.system() == "Windows":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                ram_gb = round(stat.ullTotalPhys / (1024**3), 2)
    except Exception:
        ram_gb = None

    packages = ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "pyarrow", "matplotlib")
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = pkg_version(pkg)
        except Exception:
            versions[pkg] = "unknown"

    os_name = platform.platform()
    if platform.system() == "Windows":
        version = sys.getwindowsversion()
        if version.product_type == 1 and version.build >= 22000:
            os_name = f"Windows 11 (Build {version.build})"
    return {
        "os": os_name,
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "ram_gb": ram_gb,
        "python": platform.python_version(),
        "versions": versions,
        "feature_version": feature_version,
        "n_train": int(n_train),
        "n_val": int(n_val),
        "n_features": int(n_features),
        "random_state": int(seed),
        "n_jobs": int(n_jobs),
        "run_mode": run_mode,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def _params_signature(params: dict[str, Any], keys: list[str]) -> tuple[Any, ...]:
    sig: list[Any] = []
    for k in keys:
        val = params.get(k)
        if isinstance(val, (np.floating, float)):
            sig.append(round(float(val), 8))
        elif isinstance(val, (np.integer, int)):
            sig.append(int(val))
        else:
            sig.append(val)
    return tuple(sig)


def _evaluate_fit(
    model_name: str,
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> tuple[dict[str, float | int], float, float, Any]:
    """用给定参数构造全新模型、训练并在验证集评价。"""
    estimator = make_model(model_name, **params)
    t0 = time.perf_counter()
    estimator.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    val_pred = estimator.predict(X_val)
    predict_time = time.perf_counter() - t1

    metrics = evaluate(y_val, val_pred)
    return metrics, float(train_time), float(predict_time), estimator


def _load_resume_cache(
    log_path: Path,
    sig_keys: list[str],
) -> dict[tuple[Any, ...], dict[str, Any]]:
    """从已有调参日志加载已完成的试验记录（按参数签名索引）。"""
    if not log_path.exists():
        return {}
    df = pd.read_csv(log_path)
    if df.empty or not set(sig_keys).issubset(df.columns):
        return {}
    cache: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in df.to_dict(orient="records"):
        cache[_params_signature(row, sig_keys)] = row
    return cache


def _sample_rf_stage1(
    rng: np.random.Generator,
    n_trials: int,
    seen: set[tuple[Any, ...]],
    sig_keys: list[str],
    *,
    n_estimators: int,
    seed: int,
    n_jobs: int,
) -> list[dict[str, Any]]:
    """采样 RF 第 1 阶段树结构探索配置（控单轮最大耗时避免资源爆炸）。"""
    configs: list[dict[str, Any]] = []
    attempts = 0
    while len(configs) < n_trials and attempts < 3000:
        attempts += 1
        max_depth = int(rng.choice(RF_SEARCH_SPACE["max_depth"]))
        min_samples_leaf = int(rng.choice(RF_SEARCH_SPACE["min_samples_leaf"]))
        max_features = float(rng.choice(RF_SEARCH_SPACE["max_features"]))
        max_samples = float(rng.choice(RF_SEARCH_SPACE["max_samples"]))
        # 第 1 阶段限制单棵树计算密度，避免高特征比例与大抽样比例叠加导致单轮超时
        if max_features * max_samples > 0.42:
            continue
        candidate = {
            "n_estimators": int(n_estimators),
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "max_features": max_features,
            "max_samples": max_samples,
            "random_state": int(seed),
            "n_jobs": int(n_jobs),
        }
        sig = _params_signature(candidate, sig_keys)
        if sig in seen:
            continue
        seen.add(sig)
        configs.append(candidate)
    if len(configs) < n_trials:
        print(f"[警告] RF 第 1 阶段仅生成 {len(configs)}/{n_trials} 组不重复候选。")
    return configs


def _build_rf_stage2(
    stage1_rows: list[dict[str, Any]],
    n_trials: int,
    seen: set[tuple[Any, ...]],
    sig_keys: list[str],
    *,
    scale_estimators: tuple[int, int],
    seed: int,
    n_jobs: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """围绕第 1 阶段 Top-2 树结构按配额扩展树数并局部微调（参数保持在既定搜索空间内）。"""
    ranked = sorted(stage1_rows, key=lambda r: r["rmse"])
    est_mid, est_hi = scale_estimators
    max_allowed_depth = max(RF_SEARCH_SPACE["max_depth"])
    min_allowed_leaf = min(RF_SEARCH_SPACE["min_samples_leaf"])
    max_allowed_sample = max(RF_SEARCH_SPACE["max_samples"])

    def _base(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "max_depth": int(row["max_depth"]),
            "min_samples_leaf": int(row["min_samples_leaf"]),
            "max_features": float(row["max_features"]),
            "max_samples": float(row["max_samples"]),
            "random_state": int(seed),
            "n_jobs": int(n_jobs),
        }

    # 显式配额顺序：先保 Top-1 扩树与 Top-2 扩树，再做 Top-1 高树数与局部细化
    candidates: list[dict[str, Any]] = []
    if ranked:
        b1 = _base(ranked[0])
        candidates.append({**b1, "n_estimators": est_mid})
    if len(ranked) >= 2:
        b2 = _base(ranked[1])
        candidates.append({**b2, "n_estimators": est_mid})
    if ranked:
        b1 = _base(ranked[0])
        candidates.append({**b1, "n_estimators": est_hi})
        higher_sample = min(max_allowed_sample, round(b1["max_samples"] + 0.1, 2))
        if higher_sample > b1["max_samples"]:
            candidates.append({**b1, "n_estimators": est_mid, "max_samples": higher_sample})
        finer_leaf = max(min_allowed_leaf, b1["min_samples_leaf"] // 2)
        if finer_leaf < b1["min_samples_leaf"]:
            candidates.append({**b1, "n_estimators": est_mid, "min_samples_leaf": finer_leaf})
        deeper = min(max_allowed_depth, b1["max_depth"] + 4)
        if deeper > b1["max_depth"]:
            candidates.append({**b1, "n_estimators": est_mid, "max_depth": deeper})
    if len(ranked) >= 2:
        b2 = _base(ranked[1])
        candidates.append({**b2, "n_estimators": est_hi})

    selected: list[dict[str, Any]] = []
    for cand in candidates:
        sig = _params_signature(cand, sig_keys)
        if sig in seen:
            continue
        seen.add(sig)
        selected.append(cand)
        if len(selected) >= n_trials:
            return selected

    # 兜底补齐：从合法未搜索空间按 est_mid 随机补齐至 n_trials
    attempts = 0
    while len(selected) < n_trials and attempts < 1000:
        attempts += 1
        cand = {
            "n_estimators": int(est_mid),
            "max_depth": int(rng.choice(RF_SEARCH_SPACE["max_depth"])),
            "min_samples_leaf": int(rng.choice(RF_SEARCH_SPACE["min_samples_leaf"])),
            "max_features": float(rng.choice(RF_SEARCH_SPACE["max_features"])),
            "max_samples": float(rng.choice(RF_SEARCH_SPACE["max_samples"])),
            "random_state": int(seed),
            "n_jobs": int(n_jobs),
        }
        if cand["max_features"] * cand["max_samples"] > 0.42:
            continue
        sig = _params_signature(cand, sig_keys)
        if sig in seen:
            continue
        seen.add(sig)
        selected.append(cand)

    if len(selected) < n_trials:
        print(f"[警告] RF 第 2 阶段仅生成 {len(selected)}/{n_trials} 组不重复候选。")
    return selected


def run_rf_tuning(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    baseline_row: dict[str, Any],
    *,
    output_dir: Path,
    seed: int,
    n_jobs: int,
    quick: bool,
    resume: bool,
) -> tuple[pd.DataFrame, dict[str, Any], float]:
    """执行 RandomForest 两阶段调参，支持每轮原子落盘与断点恢复。"""
    sig_keys = ["n_estimators", "max_depth", "min_samples_leaf", "max_features", "max_samples"]
    log_path = output_dir / "rf_tuning_log.csv"
    resume_cache = _load_resume_cache(log_path, sig_keys) if resume else {}

    seen: set[tuple[Any, ...]] = {_params_signature(baseline_row, sig_keys)}
    rows: list[dict[str, Any]] = [baseline_row]
    write_csv_atomic(pd.DataFrame(rows), log_path)

    rng = np.random.default_rng(seed)
    n_stage1 = 2 if quick else 10
    n_stage2 = 1 if quick else 4
    stage1_trees = 12 if quick else 80
    scale_trees = (20, 24) if quick else (160, 200)

    stage1_configs = _sample_rf_stage1(
        rng, n_stage1, seen, sig_keys, n_estimators=stage1_trees, seed=seed, n_jobs=n_jobs
    )

    trial_id = 0
    stage1_rows: list[dict[str, Any]] = []

    def _run_or_restore(stage_name: str, cfg: dict[str, Any]) -> dict[str, Any]:
        nonlocal trial_id
        trial_id += 1
        sig = _params_signature(cfg, sig_keys)
        if sig in resume_cache:
            cached = dict(resume_cache[sig])
            row = {
                "trial_id": trial_id,
                "stage": stage_name,
                **{k: cfg[k] for k in sig_keys},
                "rmse": float(cached["rmse"]),
                "mae": float(cached["mae"]),
                "r2": float(cached["r2"]),
                "train_time_sec": float(cached["train_time_sec"]),
                "predict_time_sec": float(cached["predict_time_sec"]),
            }
            print(
                f"[RF {stage_name} #{trial_id:02d} 恢复] RMSE={row['rmse']:.4f}s "
                f"time={row['train_time_sec']:.1f}s"
            )
        else:
            metrics, train_sec, pred_sec, est = _evaluate_fit(
                "random_forest", cfg, X_train, y_train, X_val, y_val
            )
            del est
            gc.collect()
            row = {
                "trial_id": trial_id,
                "stage": stage_name,
                **{k: cfg[k] for k in sig_keys},
                "rmse": float(metrics["rmse"]),
                "mae": float(metrics["mae"]),
                "r2": float(metrics["r2"]),
                "train_time_sec": train_sec,
                "predict_time_sec": pred_sec,
            }
            print(
                f"[RF {stage_name} #{trial_id:02d}] RMSE={row['rmse']:.4f}s "
                f"MAE={row['mae']:.4f}s R2={row['r2']:.5f} time={train_sec:.1f}s "
                f"(trees={cfg['n_estimators']}, depth={cfg['max_depth']}, "
                f"leaf={cfg['min_samples_leaf']}, feat={cfg['max_features']}, samp={cfg['max_samples']})"
            )
        rows.append(row)
        write_csv_atomic(pd.DataFrame(rows), log_path)
        return row

    for cfg in stage1_configs:
        stage1_rows.append(_run_or_restore("stage1_broad", cfg))

    stage2_configs = _build_rf_stage2(
        stage1_rows,
        n_stage2,
        seen,
        sig_keys,
        scale_estimators=scale_trees,
        seed=seed,
        n_jobs=n_jobs,
        rng=rng,
    )
    for cfg in stage2_configs:
        _run_or_restore("stage2_refine", cfg)

    log_df = pd.DataFrame(rows)
    # 累计搜索耗时采用所有搜索轮次（不含基线）训练+预测耗时之和，保证断点恢复后口径一致
    search_rows = log_df[log_df["trial_id"] > 0]
    search_total_sec = float(
        (search_rows["train_time_sec"] + search_rows["predict_time_sec"]).sum()
    )
    best_row = log_df.loc[log_df["rmse"].idxmin()].to_dict()
    return log_df, best_row, search_total_sec


def _is_valid_lgbm_candidate(cfg: dict[str, Any]) -> bool:
    """检查 LightGBM 参数联动合法性。"""
    max_depth = int(cfg["max_depth"])
    num_leaves = int(cfg["num_leaves"])
    if max_depth > 0 and num_leaves > (2**max_depth):
        return False
    subsample = float(cfg["subsample"])
    subsample_freq = int(cfg["subsample_freq"])
    if subsample < 1.0 and subsample_freq <= 0:
        return False
    if subsample >= 1.0 and subsample_freq > 0:
        return False
    return True


def _sample_lgbm_stage1(
    rng: np.random.Generator,
    n_trials: int,
    seen: set[tuple[Any, ...]],
    sig_keys: list[str],
) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    attempts = 0
    while len(configs) < n_trials and attempts < 4000:
        attempts += 1
        pair_idx = int(rng.integers(0, len(LGBM_SEARCH_SPACE["subsample_pair"])))
        subsample, subsample_freq = LGBM_SEARCH_SPACE["subsample_pair"][pair_idx]
        candidate = {
            "num_leaves": int(rng.choice(LGBM_SEARCH_SPACE["num_leaves"])),
            "max_depth": int(rng.choice(LGBM_SEARCH_SPACE["max_depth"])),
            "learning_rate": float(rng.choice(LGBM_SEARCH_SPACE["learning_rate"])),
            "min_child_samples": int(rng.choice(LGBM_SEARCH_SPACE["min_child_samples"])),
            "subsample": float(subsample),
            "subsample_freq": int(subsample_freq),
            "colsample_bytree": float(rng.choice(LGBM_SEARCH_SPACE["colsample_bytree"])),
            "reg_alpha": float(rng.choice(LGBM_SEARCH_SPACE["reg_alpha"])),
            "reg_lambda": float(rng.choice(LGBM_SEARCH_SPACE["reg_lambda"])),
        }
        if not _is_valid_lgbm_candidate(candidate):
            continue
        sig = _params_signature(candidate, sig_keys)
        if sig in seen:
            continue
        seen.add(sig)
        configs.append(candidate)
    if len(configs) < n_trials:
        print(f"[警告] LightGBM 第 1 阶段仅生成 {len(configs)}/{n_trials} 组不重复候选。")
    return configs


def _step_choice(options: list[Any], current: Any, delta: int) -> Any:
    if current not in options:
        return options[0]
    idx = options.index(current)
    new_idx = min(max(idx + delta, 0), len(options) - 1)
    return options[new_idx]


def _build_lgbm_stage2(
    stage1_rows: list[dict[str, Any]],
    rng: np.random.Generator,
    n_trials: int,
    seen: set[tuple[Any, ...]],
    sig_keys: list[str],
) -> list[dict[str, Any]]:
    """围绕第 1 阶段 Top-2 配置进行局部邻域细化搜索。"""
    ranked = sorted(stage1_rows, key=lambda r: r["rmse"])
    seeds = ranked[:2] if len(ranked) >= 2 else ranked
    if not seeds:
        return []

    proposals: list[dict[str, Any]] = []
    # 交替加入 Top-1 / Top-2 的邻域候选，确保两者均获覆盖
    per_seed_lists: list[list[dict[str, Any]]] = []
    for base_row in seeds:
        base = {
            "num_leaves": int(base_row["num_leaves"]),
            "max_depth": int(base_row["max_depth"]),
            "learning_rate": float(base_row["learning_rate"]),
            "min_child_samples": int(base_row["min_child_samples"]),
            "subsample": float(base_row["subsample"]),
            "subsample_freq": int(base_row["subsample_freq"]),
            "colsample_bytree": float(base_row["colsample_bytree"]),
            "reg_alpha": float(base_row["reg_alpha"]),
            "reg_lambda": float(base_row["reg_lambda"]),
        }
        per_seed_lists.append(
            [
                {**base, "num_leaves": _step_choice(LGBM_SEARCH_SPACE["num_leaves"], base["num_leaves"], +1)},
                {
                    **base,
                    "learning_rate": _step_choice(
                        LGBM_SEARCH_SPACE["learning_rate"], base["learning_rate"], -1
                    ),
                },
                {
                    **base,
                    "min_child_samples": _step_choice(
                        LGBM_SEARCH_SPACE["min_child_samples"], base["min_child_samples"], -1
                    ),
                },
                {**base, "reg_lambda": _step_choice(LGBM_SEARCH_SPACE["reg_lambda"], base["reg_lambda"], +1)},
                {
                    **base,
                    "colsample_bytree": _step_choice(
                        LGBM_SEARCH_SPACE["colsample_bytree"], base["colsample_bytree"], -1
                    ),
                },
                {**base, "max_depth": -1},
            ]
        )

    max_len = max(len(lst) for lst in per_seed_lists)
    for idx in range(max_len):
        for lst in per_seed_lists:
            if idx < len(lst):
                proposals.append(lst[idx])

    selected: list[dict[str, Any]] = []
    for cand in proposals:
        if not _is_valid_lgbm_candidate(cand):
            continue
        sig = _params_signature(cand, sig_keys)
        if sig in seen:
            continue
        seen.add(sig)
        selected.append(cand)
        if len(selected) >= n_trials:
            return selected

    attempts = 0
    while len(selected) < n_trials and attempts < 2000:
        attempts += 1
        base_row = seeds[int(rng.integers(0, len(seeds)))]
        cand = {
            "num_leaves": int(
                _step_choice(
                    LGBM_SEARCH_SPACE["num_leaves"],
                    int(base_row["num_leaves"]),
                    int(rng.choice([-1, 0, 1])),
                )
            ),
            "max_depth": int(rng.choice(LGBM_SEARCH_SPACE["max_depth"])),
            "learning_rate": float(
                _step_choice(
                    LGBM_SEARCH_SPACE["learning_rate"],
                    float(base_row["learning_rate"]),
                    int(rng.choice([-1, 0, 1])),
                )
            ),
            "min_child_samples": int(
                _step_choice(
                    LGBM_SEARCH_SPACE["min_child_samples"],
                    int(base_row["min_child_samples"]),
                    int(rng.choice([-1, 0, 1])),
                )
            ),
            "colsample_bytree": float(rng.choice(LGBM_SEARCH_SPACE["colsample_bytree"])),
            "reg_alpha": float(rng.choice(LGBM_SEARCH_SPACE["reg_alpha"])),
            "reg_lambda": float(rng.choice(LGBM_SEARCH_SPACE["reg_lambda"])),
        }
        pair_idx = int(rng.integers(0, len(LGBM_SEARCH_SPACE["subsample_pair"])))
        cand["subsample"], cand["subsample_freq"] = LGBM_SEARCH_SPACE["subsample_pair"][pair_idx]
        if not _is_valid_lgbm_candidate(cand):
            continue
        sig = _params_signature(cand, sig_keys)
        if sig in seen:
            continue
        seen.add(sig)
        selected.append(cand)

    if len(selected) < n_trials:
        print(f"[警告] LightGBM 第 2 阶段仅生成 {len(selected)}/{n_trials} 组不重复候选。")
    return selected


def run_lgbm_tuning(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    baseline_row: dict[str, Any],
    *,
    output_dir: Path,
    seed: int,
    n_jobs: int,
    quick: bool,
    resume: bool,
) -> tuple[pd.DataFrame, dict[str, Any], float, dict[str, Any], Any, float, float, dict[str, float | int]]:
    """执行 LightGBM 两阶段调参（含验证集早停），并对最优配置执行无早停固定树数干净重训与一致性校验。"""
    sig_keys = [
        "num_leaves",
        "max_depth",
        "learning_rate",
        "min_child_samples",
        "subsample",
        "subsample_freq",
        "colsample_bytree",
        "reg_alpha",
        "reg_lambda",
    ]
    log_path = output_dir / "lgbm_tuning_log.csv"
    resume_cache = _load_resume_cache(log_path, sig_keys) if resume else {}

    seen: set[tuple[Any, ...]] = {_params_signature(baseline_row, sig_keys)}
    rows: list[dict[str, Any]] = [baseline_row]
    write_csv_atomic(pd.DataFrame(rows), log_path)

    rng = np.random.default_rng(seed + 100)
    n_stage1 = 2 if quick else 16
    n_stage2 = 1 if quick else 8
    max_estimators = 80 if quick else 3000

    stage1_configs = _sample_lgbm_stage1(rng, n_stage1, seen, sig_keys)

    trial_id = 0
    stage1_rows: list[dict[str, Any]] = []

    def _run_or_restore(stage_name: str, cfg: dict[str, Any]) -> dict[str, Any]:
        nonlocal trial_id
        trial_id += 1
        patience = 10 if quick else (100 if cfg["learning_rate"] <= 0.03 else 50)
        sig = _params_signature(cfg, sig_keys)

        if sig in resume_cache:
            cached = dict(resume_cache[sig])
            actual_iter = int(cached.get("actual_iterations", cached["best_iteration"]))
            best_iter = int(cached["best_iteration"])
            row = {
                "trial_id": trial_id,
                "stage": stage_name,
                **cfg,
                "n_estimators_max": int(max_estimators),
                "actual_iterations": actual_iter,
                "best_iteration": best_iter,
                "hit_max_iter": bool(actual_iter >= max_estimators),
                "early_stopping_rounds": int(patience),
                "rmse": float(cached["rmse"]),
                "mae": float(cached["mae"]),
                "r2": float(cached["r2"]),
                "train_time_sec": float(cached["train_time_sec"]),
                "predict_time_sec": float(cached["predict_time_sec"]),
            }
            print(
                f"[LGBM {stage_name} #{trial_id:02d} 恢复] RMSE={row['rmse']:.4f}s "
                f"best_iter={best_iter} actual={actual_iter}/{max_estimators}"
            )
        else:
            full_params = {
                **cfg,
                "objective": "regression",
                "n_estimators": int(max_estimators),
                "random_state": int(seed),
                "n_jobs": int(n_jobs),
                "deterministic": True,
                "force_col_wise": True,
                "verbose": -1,
            }
            estimator = make_model("lightgbm", **full_params)
            t0 = time.perf_counter()
            estimator.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                eval_metric="rmse",
                callbacks=[lgb.early_stopping(stopping_rounds=patience, verbose=False)],
            )
            train_sec = float(time.perf_counter() - t0)
            evals_res = getattr(estimator, "evals_result_", None) or {}
            if evals_res:
                first_eval = next(iter(evals_res.values()))
                actual_iter = int(len(next(iter(first_eval.values()))))
            else:
                actual_iter = int(estimator.booster_.current_iteration())
            best_iter = int(estimator.best_iteration_ or actual_iter)
            hit_max = bool(actual_iter >= max_estimators)

            t1 = time.perf_counter()
            val_pred = estimator.predict(X_val)
            pred_sec = float(time.perf_counter() - t1)
            metrics = evaluate(y_val, val_pred)

            del estimator
            gc.collect()

            row = {
                "trial_id": trial_id,
                "stage": stage_name,
                **cfg,
                "n_estimators_max": int(max_estimators),
                "actual_iterations": actual_iter,
                "best_iteration": best_iter,
                "hit_max_iter": hit_max,
                "early_stopping_rounds": int(patience),
                "rmse": float(metrics["rmse"]),
                "mae": float(metrics["mae"]),
                "r2": float(metrics["r2"]),
                "train_time_sec": train_sec,
                "predict_time_sec": pred_sec,
            }
            print(
                f"[LGBM {stage_name} #{trial_id:02d}] RMSE={row['rmse']:.4f}s "
                f"MAE={row['mae']:.4f}s R2={row['r2']:.5f} "
                f"best_iter={best_iter} actual={actual_iter}/{max_estimators} "
                f"time={train_sec:.1f}s (leaves={cfg['num_leaves']}, depth={cfg['max_depth']}, "
                f"lr={cfg['learning_rate']}, mcs={cfg['min_child_samples']})"
            )

        rows.append(row)
        write_csv_atomic(pd.DataFrame(rows), log_path)
        return row

    for cfg in stage1_configs:
        stage1_rows.append(_run_or_restore("stage1_broad", cfg))

    stage2_configs = _build_lgbm_stage2(stage1_rows, rng, n_stage2, seen, sig_keys)
    for cfg in stage2_configs:
        _run_or_restore("stage2_refine", cfg)

    log_df = pd.DataFrame(rows)
    search_rows = log_df[log_df["trial_id"] > 0]
    search_total_sec = float(
        (search_rows["train_time_sec"] + search_rows["predict_time_sec"]).sum()
    )
    best_row = log_df.loc[log_df["rmse"].idxmin()].to_dict()

    # 用固定最优树数在纯训练集上无早停重训一次，并严格校验数值一致性
    best_clean_params: dict[str, Any] = {
        "objective": "regression",
        "n_estimators": int(best_row["best_iteration"]),
        "learning_rate": float(best_row["learning_rate"]),
        "num_leaves": int(best_row["num_leaves"]),
        "max_depth": int(best_row["max_depth"]),
        "min_child_samples": int(best_row["min_child_samples"]),
        "subsample": float(best_row["subsample"]),
        "subsample_freq": int(best_row["subsample_freq"]),
        "colsample_bytree": float(best_row["colsample_bytree"]),
        "reg_alpha": float(best_row["reg_alpha"]),
        "reg_lambda": float(best_row["reg_lambda"]),
        "random_state": int(seed),
        "n_jobs": int(n_jobs),
        "deterministic": True,
        "force_col_wise": True,
        "verbose": -1,
    }
    print(
        f"[LGBM 干净重训] 按最优配置固定 n_estimators={best_clean_params['n_estimators']} "
        "在纯训练集重训..."
    )
    refit_metrics, refit_train_sec, refit_pred_sec, refit_estimator = _evaluate_fit(
        "lightgbm", best_clean_params, X_train, y_train, X_val, y_val
    )
    refit_diff = abs(float(refit_metrics["rmse"]) - float(best_row["rmse"]))
    print(
        f"[LGBM 干净重训完成] RMSE={refit_metrics['rmse']:.4f}s "
        f"(与早停差值={refit_diff:.6f}s) train_time={refit_train_sec:.2f}s"
    )
    if refit_diff > REFIT_RMSE_TOL:
        del refit_estimator
        raise RuntimeError(
            f"LightGBM 固定树数重训验证集 RMSE ({refit_metrics['rmse']:.6f}s) 与早停搜索结果 "
            f"({float(best_row['rmse']):.6f}s) 偏差 {refit_diff:.6f}s 超过容差 {REFIT_RMSE_TOL}s，"
            "已停止发布 best_params.json，请检查搜索日志与确定性设置。"
        )

    return (
        log_df,
        best_row,
        search_total_sec,
        best_clean_params,
        refit_estimator,
        refit_train_sec,
        refit_pred_sec,
        refit_metrics,
    )


def _setup_matplotlib():
    """配置 Nature/IEEE 学术出版级英文 matplotlib 样式。

    采用 Times New Roman + STIX 数学字体，统一内向刻度、细边框与高分辨率输出。
    """
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt

    installed = {f.name for f in font_manager.fontManager.ttflist}
    serif_chain: list[str] = [
        candidate
        for candidate in ("Times New Roman", "STIXGeneral", "DejaVu Serif")
        if candidate in installed
    ]
    if not serif_chain:
        serif_chain = ["DejaVu Serif"]

    matplotlib.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": serif_chain,
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "font.size": 12,
            "axes.labelsize": 12,
            "axes.titlesize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11.5,
            "legend.fontsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
            "axes.edgecolor": "#222222",
            "axes.titleweight": "bold",
            "axes.titlepad": 8,
            "text.color": "#111111",
            "axes.labelcolor": "#111111",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.minor.width": 0.45,
            "ytick.minor.width": 0.45,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "grid.color": "#CCCCCC",
            "grid.linestyle": "--",
            "grid.linewidth": 0.5,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return plt


def _add_panel_tag(ax: Any, tag: str, x_offset: float = -0.14, y_offset: float = 1.07) -> None:
    """在子图左上角绘制统一对齐的粗体面板标签，如 (a)、(b)。"""
    ax.text(
        x_offset,
        y_offset,
        tag,
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        color="#111111",
        va="bottom",
        ha="left",
    )


def plot_model_comparison(comparison_df: pd.DataFrame, figure_dir: Path) -> Path:
    """绘制科研风格双面板算法对比图：(a) 验证集误差对比 + (b) 精度—耗时 Pareto 权衡。"""
    plt = _setup_matplotlib()
    df = comparison_df.copy().reset_index(drop=True)
    label_map = {
        ("ridge", "baseline"): "Ridge",
        ("random_forest", "baseline"): "RandomForest (Base)",
        ("random_forest", "tuned"): "RandomForest (Tuned)",
        ("lightgbm", "baseline"): "LightGBM (Base)",
        ("lightgbm", "tuned"): "LightGBM (Tuned)",
    }
    labels = [
        label_map.get((str(m), str(s)), str(lbl))
        for m, s, lbl in zip(df["model"], df["stage"], df["model_label"])
    ]
    y_pos = np.arange(len(labels))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.2, 4.1), layout="constrained", width_ratios=[1.28, 1.0]
    )

    # ---------- (a) 验证集 RMSE / MAE 误差对比 ----------
    bar_h = 0.34
    best_idx = int(df["rmse"].idxmin())
    ax1.axhspan(best_idx - 0.46, best_idx + 0.46, color="#EDF4F8", zorder=0)

    b_rmse = ax1.barh(
        y_pos - bar_h / 2,
        df["rmse"],
        height=bar_h,
        color="#2B5C8F",
        edgecolor="#1A1A1A",
        linewidth=0.45,
        label="RMSE (s)",
        zorder=3,
    )
    b_mae = ax1.barh(
        y_pos + bar_h / 2,
        df["mae"],
        height=bar_h,
        color="#8AB4D0",
        edgecolor="#1A1A1A",
        linewidth=0.45,
        label="MAE (s)",
        zorder=3,
    )
    ax1.set_yticks(y_pos, labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("Validation error (s)")
    ax1.set_title("Validation Error Comparison", pad=28)
    ax1.grid(axis="x", alpha=0.45, zorder=0)
    ax1.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=2,
        handlelength=1.4,
        columnspacing=1.2,
    )
    max_rmse = float(df["rmse"].max())
    ax1.set_xlim(0, max_rmse * 1.25)

    for idx, bar in enumerate(b_rmse):
        w = bar.get_width()
        weight = "bold" if idx == best_idx else "normal"
        ax1.text(
            w + max_rmse * 0.016,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.2f}",
            va="center",
            fontsize=11.5,
            fontweight=weight,
            color="#111111",
        )
    for bar in b_mae:
        w = bar.get_width()
        ax1.text(
            w + max_rmse * 0.016,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.2f}",
            va="center",
            fontsize=11.5,
            color="#444444",
        )
    _add_panel_tag(ax1, "(a)", x_offset=-0.26, y_offset=1.08)

    # ---------- (b) 精度—训练耗时权衡（对数横轴 Pareto 图） ----------
    style_map = {
        ("ridge", "baseline"): ("s", "#5B6570", "#5B6570", "Ridge"),
        ("random_forest", "baseline"): ("^", "#FFFFFF", "#D9822B", "RF (Base)"),
        ("random_forest", "tuned"): ("^", "#D9822B", "#8C4A08", "RF (Tuned)"),
        ("lightgbm", "baseline"): ("o", "#FFFFFF", "#2E8B7D", "LightGBM (Base)"),
        ("lightgbm", "tuned"): ("o", "#2E8B7D", "#124E44", "LightGBM (Tuned)"),
    }

    # 绘制调参前后演化箭头
    for m_key, arrow_color in (("random_forest", "#B86B1A"), ("lightgbm", "#1F6F63")):
        sub_b = df[(df["model"] == m_key) & (df["stage"] == "baseline")]
        sub_t = df[(df["model"] == m_key) & (df["stage"] == "tuned")]
        if not sub_b.empty and not sub_t.empty:
            xb, yb = float(sub_b["train_time_sec"].iloc[0]), float(sub_b["rmse"].iloc[0])
            xt, yt = float(sub_t["train_time_sec"].iloc[0]), float(sub_t["rmse"].iloc[0])
            if abs(xt - xb) > 1e-6 or abs(yt - yb) > 1e-6:
                ax2.annotate(
                    "",
                    xy=(xt, yt),
                    xytext=(xb, yb),
                    arrowprops=dict(
                        arrowstyle="-|>,head_length=0.5,head_width=0.28",
                        color=arrow_color,
                        lw=1.1,
                        ls="--",
                        shrinkA=7,
                        shrinkB=8,
                        alpha=0.85,
                    ),
                    zorder=2,
                )

    # 计算并绘制经验 Pareto 前沿（按训练耗时升序，RMSE 严格递减的点）
    pareto_sorted = df.sort_values("train_time_sec")
    pareto_pts: list[tuple[float, float]] = []
    min_rmse_seen = float("inf")
    for _, row in pareto_sorted.iterrows():
        r_val = float(row["rmse"])
        if r_val < min_rmse_seen:
            min_rmse_seen = r_val
            pareto_pts.append((float(row["train_time_sec"]), r_val))
    if len(pareto_pts) >= 2:
        px, py = zip(*pareto_pts)
        ax2.plot(
            px,
            py,
            color="#C44E52",
            ls=":",
            lw=1.15,
            alpha=0.85,
            label="Empirical Pareto frontier",
            zorder=1,
        )

    # 绘制各模型散点与精确定位标注（避免与演化箭头或边缘遮挡）
    label_offsets = {
        ("ridge", "baseline"): (8, 2, "left", "center"),
        ("random_forest", "baseline"): (-20, 12, "center", "bottom"),
        ("random_forest", "tuned"): (2, 18, "center", "bottom"),
        ("lightgbm", "baseline"): (6, 8, "left", "bottom"),
        ("lightgbm", "tuned"): (4, -10, "right", "top"),
    }
    for _, row in df.iterrows():
        key = (str(row["model"]), str(row["stage"]))
        marker, fc, ec, short_name = style_map.get(key, ("o", "#2B5C8F", "#111111", str(row["model_label"])))
        x_val = max(float(row["train_time_sec"]), 1e-3)
        y_val = float(row["rmse"])
        size = 78 if key == ("lightgbm", "tuned") else 62
        ax2.scatter(
            [x_val],
            [y_val],
            marker=marker,
            s=size,
            facecolors=fc,
            edgecolors=ec,
            linewidths=1.35,
            zorder=4,
        )
        dx, dy, ha, va = label_offsets.get(key, (6, 4, "left", "bottom"))
        ax2.annotate(
            short_name,
            xy=(x_val, y_val),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=11,
            fontweight="bold" if key == ("lightgbm", "tuned") else "normal",
            color="#111111",
            ha=ha,
            va=va,
            zorder=5,
        )

    ax2.set_xscale("log")
    x_min = max(float(df["train_time_sec"].min()) * 0.45, 0.02)
    x_max = float(df["train_time_sec"].max()) * 3.0
    ax2.set_xlim(x_min, x_max)
    y_lo, y_hi = float(df["rmse"].min()), float(df["rmse"].max())
    y_span = max(y_hi - y_lo, 10.0)
    ax2.set_ylim(y_lo - 0.24 * y_span, y_hi + 0.18 * y_span)
    ax2.set_xlabel("Training time (s, log scale)")
    ax2.set_ylabel("Validation RMSE (s)")
    ax2.set_title("Error vs. Training Time", pad=28)
    ax2.grid(True, which="major", alpha=0.45, zorder=0)
    ax2.grid(True, which="minor", alpha=0.18, zorder=0)
    ax2.legend(frameon=False, loc="upper right", fontsize=11)
    _add_panel_tag(ax2, "(b)", x_offset=-0.16, y_offset=1.08)

    out_path = figure_dir / "model_comparison.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_tuning_curve(rf_log: pd.DataFrame, lgbm_log: pd.DataFrame, figure_dir: Path) -> Path:
    """绘制科研风格双面板超参数搜索轨迹（按阶段冗余编码 + 阶段阴影 + 全局共享图例）。"""
    plt = _setup_matplotlib()
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.05), layout="constrained")

    panels = [
        (axes[0], rf_log, "(a)", "RandomForest", "#C87018", "#7A4107"),
        (axes[1], lgbm_log, "(b)", "LightGBM", "#2E8B7D", "#124E44"),
    ]
    for ax, log_df, tag, title, pt_color, line_color in panels:
        df = log_df.sort_values("trial_id").reset_index(drop=True)
        x = df["trial_id"].to_numpy()
        y = df["rmse"].to_numpy(dtype=np.float64)
        best_so_far = np.minimum.accumulate(y)
        base_rmse = float(df.loc[df["trial_id"] == 0, "rmse"].iloc[0])

        y_min, y_max = float(np.min(y)), float(np.max(y))
        span = max(y_max - y_min, 1.0)
        ax.set_ylim(y_min - 0.26 * span, y_max + 0.26 * span)
        ax.set_xlim(-0.6, float(np.max(x)) + 0.8)

        # 阶段 2 浅灰阴影背景
        stage2_mask = df["stage"] == "stage2_refine"
        if stage2_mask.any():
            first_s2 = int(df.loc[stage2_mask, "trial_id"].min())
            ax.axvspan(first_s2 - 0.5, float(np.max(x)) + 0.8, color="#F2F4F7", zorder=0)
            ax.axvline(first_s2 - 0.5, color="#8D99AE", ls=":", lw=1.0, zorder=1)
            ax.text(
                (first_s2 - 0.5 + float(np.max(x)) + 0.6) / 2.0,
                y_max + 0.22 * span,
                "Local refine",
                fontsize=11,
                color="#4A5568",
                ha="center",
                va="top",
            )
            ax.text(
                (0.0 + first_s2 - 0.5) / 2.0,
                y_max + 0.22 * span,
                "Random search",
                fontsize=11,
                color="#4A5568",
                ha="center",
                va="top",
            )

        ax.axhline(base_rmse, color="#6C7A89", ls="--", lw=1.0, zorder=1)
        ax.step(x, best_so_far, where="post", color=line_color, lw=1.7, zorder=3)

        # 按阶段冗余编码：基线方块、阶段 1 空心圆、阶段 2 实心菱形
        m_base = df["stage"] == "baseline"
        m_s1 = df["stage"] == "stage1_broad"
        m_s2 = df["stage"] == "stage2_refine"

        ax.scatter(
            df.loc[m_base, "trial_id"],
            df.loc[m_base, "rmse"],
            marker="s",
            s=42,
            facecolors="#FFFFFF",
            edgecolors="#444444",
            linewidths=1.2,
            zorder=4,
        )
        ax.scatter(
            df.loc[m_s1, "trial_id"],
            df.loc[m_s1, "rmse"],
            marker="o",
            s=36,
            facecolors="#FFFFFF",
            edgecolors=pt_color,
            linewidths=1.25,
            zorder=4,
        )
        ax.scatter(
            df.loc[m_s2, "trial_id"],
            df.loc[m_s2, "rmse"],
            marker="D",
            s=34,
            facecolors=pt_color,
            edgecolors=line_color,
            linewidths=0.7,
            zorder=4,
        )

        best_idx = int(np.argmin(y))
        best_x, best_y = float(x[best_idx]), float(y[best_idx])
        imp_pct = 100.0 * (base_rmse - best_y) / base_rmse if base_rmse > 0 else 0.0
        ax.scatter(
            [best_x],
            [best_y],
            marker="*",
            s=115,
            facecolors="#C44E52",
            edgecolors="#5C1619",
            linewidths=0.6,
            zorder=6,
        )

        # 最优值标注（向左偏移放在曲线下方空白处，配半透明白底避免与参考线干扰）
        ax.annotate(
            f"#{int(best_x)}: {best_y:.2f} s (-{imp_pct:.2f}%)",
            xy=(best_x, best_y),
            xytext=(-12, -18),
            textcoords="offset points",
            fontsize=11,
            fontweight="bold",
            color="#8B1E22",
            ha="right",
            va="top",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.2),
            arrowprops=dict(arrowstyle="->", color="#8B1E22", lw=0.85, shrinkA=2, shrinkB=5),
            zorder=7,
        )

        # 基线数值标签放在左侧基线附近
        ax.text(
            0.35,
            base_rmse + 0.025 * span,
            f"Baseline {base_rmse:.2f} s",
            fontsize=11,
            color="#555555",
            va="bottom",
            ha="left",
        )

        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("Trial ID")
        ax.set_ylabel("Validation RMSE (s)")
        ax.set_title(title, pad=8)
        ax.grid(alpha=0.4, zorder=0)
        _add_panel_tag(ax, tag, x_offset=-0.12, y_offset=1.03)

    # 全局共享图例置于画布顶部，完全避免与任何面板数据冲突
    legend_handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#FFFFFF", markeredgecolor="#444444", markersize=5.5, label="Baseline (#0)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#FFFFFF", markeredgecolor="#333333", markersize=5.5, label="Stage 1 search"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#555555", markeredgecolor="#222222", markersize=5.0, label="Stage 2 refine"),
        Line2D([0], [0], color="#333333", lw=1.6, label="Best so far"),
        Line2D([0], [0], color="#6C7A89", lw=1.0, ls="--", label="Baseline ref."),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#C44E52", markeredgecolor="#5C1619", markersize=8.5, label="Best config"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="outside upper center",
        ncol=6,
        frameon=False,
        columnspacing=1.1,
        handletextpad=0.45,
        fontsize=11,
    )

    out_path = figure_dir / "tuning_curve.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_feature_importance(imp_df: pd.DataFrame, figure_dir: Path, top_k: int = 18) -> Path:
    """绘制科研风格双面板特征重要性图：(a) 单特征 Top-K + (b) 特征组累计贡献汇总。"""
    plt = _setup_matplotlib()
    df_all = imp_df.copy()
    df_top = df_all.head(min(top_k, len(df_all))).copy()

    model_id = str(df_all["model"].iloc[0]) if "model" in df_all.columns and len(df_all) else "lightgbm"
    imp_type = str(df_all["importance_type"].iloc[0]) if "importance_type" in df_all.columns and len(df_all) else "gain"
    model_display = "LightGBM" if model_id == "lightgbm" else "RandomForest"
    xlabel_short = "Gain importance share (%)" if imp_type == "gain" else "MDI importance share (%)"

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.2, 5.1), layout="constrained", width_ratios=[1.55, 1.0]
    )

    # ---------- (a) 单特征 Top-K ----------
    y1 = np.arange(len(df_top))
    colors1 = [GROUP_PALETTE.get(g, GROUP_PALETTE["unknown"]) for g in df_top["group"]]
    bars1 = ax1.barh(
        y1,
        df_top["importance_share_pct"],
        color=colors1,
        edgecolor="#1A1A1A",
        linewidth=0.4,
        height=0.68,
        alpha=0.93,
        zorder=3,
    )
    ax1.set_yticks(y1, df_top["feature"].tolist())
    ax1.invert_yaxis()
    ax1.set_xlabel(xlabel_short)
    ax1.set_title(f"{model_display} Top-{len(df_top)} Features", pad=8)
    ax1.grid(axis="x", alpha=0.45, zorder=0)
    max_v1 = float(df_top["importance_share_pct"].max()) if len(df_top) else 1.0
    ax1.set_xlim(0, max_v1 * 1.25)

    for bar in bars1:
        w = bar.get_width()
        ax1.text(
            w + max_v1 * 0.014,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.2f}%",
            va="center",
            fontsize=11.5,
            color="#111111",
        )
    _add_panel_tag(ax1, "(a)", x_offset=-0.27, y_offset=1.02)

    # ---------- (b) 按 6 个特征组累计贡献汇总 ----------
    grp_df = (
        df_all.groupby("group", as_index=False)
        .agg(
            group_share_pct=("importance_share_pct", "sum"),
            n_features=("feature", "count"),
        )
        .sort_values("group_share_pct", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )
    y2 = np.arange(len(grp_df))
    colors2 = [GROUP_PALETTE.get(g, GROUP_PALETTE["unknown"]) for g in grp_df["group"]]
    grp_labels = [
        f"{GROUP_LABELS_EN.get(g, g)}\n({n} cols)"
        for g, n in zip(grp_df["group"], grp_df["n_features"])
    ]
    bars2 = ax2.barh(
        y2,
        grp_df["group_share_pct"],
        color=colors2,
        edgecolor="#1A1A1A",
        linewidth=0.45,
        height=0.56,
        alpha=0.93,
        zorder=3,
    )
    ax2.set_yticks(y2, grp_labels)
    ax2.invert_yaxis()
    ax2.set_xlabel("Group cumulative gain share (%)" if imp_type == "gain" else "Group cumulative MDI share (%)")
    ax2.set_title("Feature Group Cumulative Share", pad=8)
    ax2.grid(axis="x", alpha=0.45, zorder=0)
    max_v2 = float(grp_df["group_share_pct"].max()) if len(grp_df) else 1.0
    ax2.set_xlim(0, max_v2 * 1.35)

    for bar in bars2:
        w = bar.get_width()
        ax2.text(
            w + max_v2 * 0.016,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.2f}%",
            va="center",
            fontsize=11.5,
            fontweight="bold" if w >= 10.0 else "normal",
            color="#111111",
        )
    _add_panel_tag(ax2, "(b)", x_offset=-0.34, y_offset=1.02)

    out_path = figure_dir / "feature_importance.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def load_ridge_row(
    ridge_csv: Path,
    *,
    expected_version: str,
    expected_n_train: int,
    expected_n_val: int,
    expected_n_features: int,
) -> dict[str, Any] | None:
    """读取成员 C 的 Ridge 验证结果行，并严格核对数据版本与样本口径一致。"""
    if not ridge_csv.exists():
        print(
            f"[警告] 未找到 Ridge 结果文件 {ridge_csv}，算法对比表暂不包含 Ridge 线性回归行。"
        )
        return None
    df = pd.read_csv(ridge_csv)
    if df.empty:
        print(f"[警告] Ridge 结果文件 {ridge_csv} 为空，已跳过。")
        return None
    r = df.iloc[0]
    row_ver = str(r.get("feature_version", "v1"))
    row_n_train = int(r["n_train"])
    row_n_val = int(r["n_val"])
    row_n_feat = int(r["n_features"])
    if (
        row_ver != expected_version
        or row_n_train != expected_n_train
        or row_n_val != expected_n_val
        or row_n_feat != expected_n_features
    ):
        raise ValueError(
            "Ridge 验证结果与当前实验数据口径不一致，拒绝混入对比表："
            f"Ridge=(ver={row_ver}, n_train={row_n_train}, n_val={row_n_val}, n_feat={row_n_feat}) vs "
            f"当前=(ver={expected_version}, n_train={expected_n_train}, n_val={expected_n_val}, n_feat={expected_n_features})。"
        )
    return {
        "model_label": "Ridge 线性回归",
        "model": "ridge",
        "stage": "baseline",
        "feature_version": row_ver,
        "n_train": row_n_train,
        "n_val": row_n_val,
        "n_features": row_n_feat,
        "rmse": float(r["rmse"]),
        "mae": float(r["mae"]),
        "r2": float(r["r2"]),
        "train_time_sec": float(r["train_time_sec"]),
        "predict_time_sec": float(r["predict_time_sec"]),
        "search_total_time_sec": 0.0,
        "random_state": int(r.get("random_state", DEFAULT_SEED)),
        "source": "results/linear/ridge_validation.csv",
    }


def _validate_resume_context(
    output_dir: Path,
    *,
    feature_version: str,
    run_mode: str,
    seed: int,
    n_jobs: int,
    n_train: int,
    n_val: int,
    n_features: int,
) -> None:
    """启用 --resume 时核验输出目录内的既有批次与当前参数完全一致。"""
    env_path = output_dir / "env_info.json"
    if not env_path.exists():
        raise ValueError("无法使用 --resume 恢复：缺少 env_info.json，无法核对实验批次。")
    prev = json.loads(env_path.read_text(encoding="utf-8"))
    checks = {
        "feature_version": (prev.get("feature_version"), feature_version),
        "run_mode": (prev.get("run_mode"), run_mode),
        "random_state": (prev.get("random_state"), int(seed)),
        "n_jobs": (prev.get("n_jobs"), int(n_jobs)),
        "n_train": (prev.get("n_train"), int(n_train)),
        "n_val": (prev.get("n_val"), int(n_val)),
        "n_features": (prev.get("n_features"), int(n_features)),
    }
    mismatches = [f"{k}: 已有={old!r} vs 当前={cur!r}" for k, (old, cur) in checks.items() if old != cur]
    if mismatches:
        raise ValueError(
            "无法使用 --resume 恢复：已有实验批次与当前配置不一致：" + "；".join(mismatches)
        )


def _clear_previous_search(output_dir: Path) -> None:
    """在写入新批次的环境记录前移除旧搜索日志，避免中断后跨批次恢复。"""
    for filename in (
        "rf_tuning_log.csv",
        "lgbm_tuning_log.csv",
        "best_params.json",
        "model_comparison.csv",
        "tuning_before_after.csv",
        "feature_importance.csv",
    ):
        stale = output_dir / filename
        if stale.exists():
            stale.unlink()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="角色 B：基线评估、基线冻结与超参数调优。")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument("--groups", type=Path, default=DEFAULT_GROUPS)
    parser.add_argument("--ridge-csv", type=Path, default=DEFAULT_RIDGE_CSV)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="结果输出目录（full 默认 results/tuning；quick 默认系统临时目录）。",
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=None,
        help="图表输出目录（full 默认 reports/figures/modeling；quick 默认系统临时目录）。",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-jobs", type=int, default=DEFAULT_N_JOBS)
    parser.add_argument(
        "--mode",
        choices=("full", "quick"),
        default="full",
        help="full：正式全量实验；quick：小样本快速链路自测（禁止写入正式目录）。",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--resume",
        action="store_true",
        help="从中断的同配置批次恢复已完成的 RF/LightGBM 搜索轮次。",
    )
    modes.add_argument(
        "--only-baseline",
        action="store_true",
        help="仅评估两种基线，环境记录与 LightGBM 快照写入输出目录下的 baseline_only/。",
    )
    modes.add_argument(
        "--plot-only",
        action="store_true",
        help="直接读取 output-dir 下已有的正式 CSV 结果重绘 3 张图表，不重新训练模型。",
    )
    parser.add_argument("--skip-plots", action="store_true", help="跳过绘图。")
    return parser.parse_args(argv)


def _resolve_output_dirs(args: argparse.Namespace) -> tuple[Path, Path]:
    quick = args.mode == "quick"
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else (DEFAULT_QUICK_ROOT / "tuning" if quick else DEFAULT_OUTPUT_DIR)
    )
    figure_dir = (
        args.figure_dir
        if args.figure_dir is not None
        else (DEFAULT_QUICK_ROOT / "figures" if quick else DEFAULT_FIGURE_DIR)
    )
    if quick:
        if is_path_within(output_dir, DEFAULT_OUTPUT_DIR):
            raise ValueError(
                f"安全拦截：quick 模式禁止写入正式结果目录（{output_dir.resolve()}）。"
                "请使用默认临时目录或显式指定独立测试目录。"
            )
        if not args.skip_plots and is_path_within(figure_dir, DEFAULT_FIGURE_DIR):
            raise ValueError(
                f"安全拦截：quick 模式禁止写入正式图表目录（{figure_dir.resolve()}）。"
                "请使用默认临时目录或显式指定独立测试目录。"
            )
    return output_dir, figure_dir


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    quick = args.mode == "quick"
    output_dir, figure_dir = _resolve_output_dirs(args)
    if args.only_baseline:
        output_dir = output_dir / "baseline_only"
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_plots and not args.only_baseline:
        figure_dir.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        comparison_df = pd.read_csv(output_dir / "model_comparison.csv")
        rf_log = pd.read_csv(output_dir / "rf_tuning_log.csv")
        lgbm_log = pd.read_csv(output_dir / "lgbm_tuning_log.csv")
        imp_df = pd.read_csv(output_dir / "feature_importance.csv")
        f1 = plot_model_comparison(comparison_df, figure_dir)
        f2 = plot_tuning_curve(rf_log, lgbm_log, figure_dir)
        f3 = plot_feature_importance(imp_df, figure_dir)
        print(f"已按科研风格重绘图表：{f1}、{f2}、{f3}")
        return 0

    feature_cols, feature_version = load_schema_columns(args.schema)
    feature_groups = load_groups(args.groups)

    print(f"加载特征表：{args.features}（特征版本={feature_version}，列数={len(feature_cols)}）")
    train_df = load_features(path=args.features, split="train")
    val_df = load_features(path=args.features, split="validation")

    if quick:
        train_df = train_df.sample(n=min(20000, len(train_df)), random_state=args.seed)
        val_df = val_df.sample(n=min(5000, len(val_df)), random_state=args.seed)
        print(
            f"[quick 模式] 子采样规模：train={len(train_df):,}，validation={len(val_df):,}；"
            f"输出目录={output_dir}"
        )
    else:
        print(f"[full 模式] 完整规模：train={len(train_df):,}，validation={len(val_df):,}")

    X_train = train_df[feature_cols]
    y_train = train_df["trip_duration"].to_numpy(dtype=np.float64)
    X_val = val_df[feature_cols]
    y_val = val_df["trip_duration"].to_numpy(dtype=np.float64)
    del train_df, val_df
    gc.collect()

    if args.resume:
        _validate_resume_context(
            output_dir,
            feature_version=feature_version,
            run_mode=args.mode,
            seed=args.seed,
            n_jobs=args.n_jobs,
            n_train=len(X_train),
            n_val=len(X_val),
            n_features=len(feature_cols),
        )
    elif not args.only_baseline:
        _clear_previous_search(output_dir)

    env_info = collect_env_info(
        args.seed,
        args.n_jobs,
        args.mode,
        feature_version,
        len(X_train),
        len(X_val),
        len(feature_cols),
    )
    write_json(output_dir / "env_info.json", env_info)

    # 1. LightGBM 基线评估并立即冻结 baseline_config.json 供 C 跑消融
    lgbm_base_params = get_baseline_params("lightgbm")
    lgbm_base_params["random_state"] = int(args.seed)
    lgbm_base_params["n_jobs"] = int(args.n_jobs)
    if quick:
        lgbm_base_params["n_estimators"] = 30

    print("\n=== [1/4] 评估并冻结 LightGBM 基线 ===")
    lgbm_base_metrics, lgbm_base_train_sec, lgbm_base_pred_sec, lgbm_base_est = _evaluate_fit(
        "lightgbm", lgbm_base_params, X_train, y_train, X_val, y_val
    )
    del lgbm_base_est
    gc.collect()
    print(
        f"[LightGBM 基线] RMSE={lgbm_base_metrics['rmse']:.4f}s "
        f"MAE={lgbm_base_metrics['mae']:.4f}s R2={lgbm_base_metrics['r2']:.5f} "
        f"train={lgbm_base_train_sec:.2f}s pred={lgbm_base_pred_sec:.3f}s"
    )

    baseline_snapshot = {
        "model": "lightgbm",
        "params": deepcopy(lgbm_base_params),
        "feature_version": feature_version,
        "run_mode": args.mode,
        "random_state": int(args.seed),
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_features": int(len(feature_cols)),
        "feature_columns": list(feature_cols),
        "validation_metrics": {k: float(v) if k != "n" else int(v) for k, v in lgbm_base_metrics.items()},
        "train_time_sec": lgbm_base_train_sec,
        "predict_time_sec": lgbm_base_pred_sec,
    }
    write_json(output_dir / "baseline_config.json", baseline_snapshot)
    print(f"已冻结基线快照：{output_dir / 'baseline_config.json'}")

    # 2. RandomForest 基线评估
    rf_base_params = get_baseline_params("random_forest")
    rf_base_params["random_state"] = int(args.seed)
    rf_base_params["n_jobs"] = int(args.n_jobs)
    if quick:
        rf_base_params["n_estimators"] = 10

    print("\n=== [2/4] 评估 RandomForest 预设资源约束基线 ===")
    rf_base_metrics, rf_base_train_sec, rf_base_pred_sec, rf_base_est = _evaluate_fit(
        "random_forest", rf_base_params, X_train, y_train, X_val, y_val
    )
    del rf_base_est
    gc.collect()
    print(
        f"[RandomForest 基线] RMSE={rf_base_metrics['rmse']:.4f}s "
        f"MAE={rf_base_metrics['mae']:.4f}s R2={rf_base_metrics['r2']:.5f} "
        f"train={rf_base_train_sec:.2f}s pred={rf_base_pred_sec:.3f}s"
    )

    if args.only_baseline:
        print("\n已指定 --only-baseline，基线评估与冻结完成。")
        return 0

    # 3. RandomForest 两阶段调参
    print("\n=== [3/4] 开始 RandomForest 两阶段超参数搜索 ===")
    rf_base_row = {
        "trial_id": 0,
        "stage": "baseline",
        "n_estimators": int(rf_base_params["n_estimators"]),
        "max_depth": int(rf_base_params["max_depth"]),
        "min_samples_leaf": int(rf_base_params["min_samples_leaf"]),
        "max_features": float(rf_base_params["max_features"]),
        "max_samples": float(rf_base_params["max_samples"]),
        "rmse": float(rf_base_metrics["rmse"]),
        "mae": float(rf_base_metrics["mae"]),
        "r2": float(rf_base_metrics["r2"]),
        "train_time_sec": rf_base_train_sec,
        "predict_time_sec": rf_base_pred_sec,
    }
    rf_log, rf_best_row, rf_search_sec = run_rf_tuning(
        X_train,
        y_train,
        X_val,
        y_val,
        rf_base_row,
        output_dir=output_dir,
        seed=args.seed,
        n_jobs=args.n_jobs,
        quick=quick,
        resume=args.resume,
    )
    rf_best_params = {
        "n_estimators": int(rf_best_row["n_estimators"]),
        "max_depth": int(rf_best_row["max_depth"]),
        "min_samples_leaf": int(rf_best_row["min_samples_leaf"]),
        "max_features": float(rf_best_row["max_features"]),
        "max_samples": float(rf_best_row["max_samples"]),
        "random_state": int(args.seed),
        "n_jobs": int(args.n_jobs),
    }

    # 4. LightGBM 两阶段调参 + 无早停干净重训与一致性校验
    print("\n=== [4/4] 开始 LightGBM 两阶段超参数搜索 ===")
    lgbm_base_row = {
        "trial_id": 0,
        "stage": "baseline",
        "num_leaves": int(lgbm_base_params["num_leaves"]),
        "max_depth": int(lgbm_base_params["max_depth"]),
        "learning_rate": float(lgbm_base_params["learning_rate"]),
        "min_child_samples": int(lgbm_base_params["min_child_samples"]),
        "subsample": float(lgbm_base_params["subsample"]),
        "subsample_freq": int(lgbm_base_params["subsample_freq"]),
        "colsample_bytree": float(lgbm_base_params["colsample_bytree"]),
        "reg_alpha": float(lgbm_base_params["reg_alpha"]),
        "reg_lambda": float(lgbm_base_params["reg_lambda"]),
        "n_estimators_max": int(lgbm_base_params["n_estimators"]),
        "actual_iterations": int(lgbm_base_params["n_estimators"]),
        "best_iteration": int(lgbm_base_params["n_estimators"]),
        "hit_max_iter": False,
        "early_stopping_rounds": 0,
        "rmse": float(lgbm_base_metrics["rmse"]),
        "mae": float(lgbm_base_metrics["mae"]),
        "r2": float(lgbm_base_metrics["r2"]),
        "train_time_sec": lgbm_base_train_sec,
        "predict_time_sec": lgbm_base_pred_sec,
    }
    (
        lgbm_log,
        lgbm_best_row,
        lgbm_search_sec,
        lgbm_best_params,
        lgbm_best_est,
        lgbm_refit_train_sec,
        lgbm_refit_pred_sec,
        lgbm_refit_metrics,
    ) = run_lgbm_tuning(
        X_train,
        y_train,
        X_val,
        y_val,
        lgbm_base_row,
        output_dir=output_dir,
        seed=args.seed,
        n_jobs=args.n_jobs,
        quick=quick,
        resume=args.resume,
    )

    # 先按验证集 RMSE 最小客观选择最终模型，再提取该胜出模型的特征重要性
    rf_best_metrics = {
        "rmse": float(rf_best_row["rmse"]),
        "mae": float(rf_best_row["mae"]),
        "r2": float(rf_best_row["r2"]),
        "n": int(len(X_val)),
    }
    lgbm_final_metrics = {
        "rmse": float(lgbm_refit_metrics["rmse"]),
        "mae": float(lgbm_refit_metrics["mae"]),
        "r2": float(lgbm_refit_metrics["r2"]),
        "n": int(lgbm_refit_metrics["n"]),
    }

    if lgbm_final_metrics["rmse"] <= rf_best_metrics["rmse"]:
        selected_model = "lightgbm"
        selected_params = deepcopy(lgbm_best_params)
        selected_metrics = deepcopy(lgbm_final_metrics)
        imp_df = extract_feature_importance(
            lgbm_best_est, feature_cols, feature_groups, model_name="lightgbm"
        )
        del lgbm_best_est
        gc.collect()
    else:
        selected_model = "random_forest"
        selected_params = deepcopy(rf_best_params)
        selected_metrics = deepcopy(rf_best_metrics)
        del lgbm_best_est
        gc.collect()
        print("[特征重要性] 最终胜出模型为 RandomForest，按最优参数重训以提取特征重要性...")
        _, _, _, rf_win_est = _evaluate_fit(
            "random_forest", rf_best_params, X_train, y_train, X_val, y_val
        )
        imp_df = extract_feature_importance(
            rf_win_est, feature_cols, feature_groups, model_name="random_forest"
        )
        del rf_win_est
        gc.collect()

    write_csv_atomic(imp_df, output_dir / "feature_importance.csv")

    # 汇总 best_params.json
    rf_delta = float(rf_best_metrics["rmse"] - rf_base_metrics["rmse"])
    rf_imp_pct = float(
        100.0 * (rf_base_metrics["rmse"] - rf_best_metrics["rmse"]) / rf_base_metrics["rmse"]
    )
    lgbm_delta = float(lgbm_final_metrics["rmse"] - lgbm_base_metrics["rmse"])
    lgbm_imp_pct = float(
        100.0 * (lgbm_base_metrics["rmse"] - lgbm_final_metrics["rmse"]) / lgbm_base_metrics["rmse"]
    )

    best_summary = {
        "feature_version": feature_version,
        "run_mode": args.mode,
        "random_state": int(args.seed),
        "n_jobs": int(args.n_jobs),
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_features": int(len(feature_cols)),
        "selected_final_model": selected_model,
        "selected_model_params": selected_params,
        "selected_validation_metrics": selected_metrics,
        "models": {
            "random_forest": {
                "baseline_params": rf_base_params,
                "baseline_metrics": {k: float(v) if k != "n" else int(v) for k, v in rf_base_metrics.items()},
                "baseline_train_time_sec": rf_base_train_sec,
                "baseline_predict_time_sec": rf_base_pred_sec,
                "best_trial_id": int(rf_best_row["trial_id"]),
                "best_params": rf_best_params,
                "best_metrics": rf_best_metrics,
                "best_train_time_sec": float(rf_best_row["train_time_sec"]),
                "best_predict_time_sec": float(rf_best_row["predict_time_sec"]),
                "n_trials": int(len(rf_log) - 1),
                "search_total_time_sec": rf_search_sec,
                "rmse_delta_sec": rf_delta,
                "rmse_improvement_pct": rf_imp_pct,
            },
            "lightgbm": {
                "baseline_params": lgbm_base_params,
                "baseline_metrics": {k: float(v) if k != "n" else int(v) for k, v in lgbm_base_metrics.items()},
                "baseline_train_time_sec": lgbm_base_train_sec,
                "baseline_predict_time_sec": lgbm_base_pred_sec,
                "best_trial_id": int(lgbm_best_row["trial_id"]),
                "best_params": lgbm_best_params,
                "actual_iterations": int(lgbm_best_row["actual_iterations"]),
                "best_iteration": int(lgbm_best_row["best_iteration"]),
                "hit_max_iter": bool(lgbm_best_row["hit_max_iter"]),
                "best_metrics": lgbm_final_metrics,
                "search_best_rmse": float(lgbm_best_row["rmse"]),
                "refit_rmse_diff": abs(float(lgbm_final_metrics["rmse"]) - float(lgbm_best_row["rmse"])),
                "best_train_time_sec": lgbm_refit_train_sec,
                "best_predict_time_sec": lgbm_refit_pred_sec,
                "n_trials": int(len(lgbm_log) - 1),
                "search_total_time_sec": lgbm_search_sec,
                "rmse_delta_sec": lgbm_delta,
                "rmse_improvement_pct": lgbm_imp_pct,
            },
        },
    }
    write_json(output_dir / "best_params.json", best_summary)

    # 汇总 model_comparison.csv（仅在 full 模式且数据口径匹配时纳入 C 的 Ridge 行）
    comp_rows: list[dict[str, Any]] = []
    if not quick:
        ridge_row = load_ridge_row(
            args.ridge_csv,
            expected_version=feature_version,
            expected_n_train=len(X_train),
            expected_n_val=len(X_val),
            expected_n_features=len(feature_cols),
        )
        if ridge_row is not None:
            comp_rows.append(ridge_row)

    comp_rows.extend(
        [
            {
                "model_label": "RandomForest（基线）",
                "model": "random_forest",
                "stage": "baseline",
                "feature_version": feature_version,
                "n_train": int(len(X_train)),
                "n_val": int(len(X_val)),
                "n_features": int(len(feature_cols)),
                "rmse": float(rf_base_metrics["rmse"]),
                "mae": float(rf_base_metrics["mae"]),
                "r2": float(rf_base_metrics["r2"]),
                "train_time_sec": rf_base_train_sec,
                "predict_time_sec": rf_base_pred_sec,
                "search_total_time_sec": 0.0,
                "random_state": int(args.seed),
                "source": "results/tuning/rf_tuning_log.csv",
            },
            {
                "model_label": "RandomForest（调参后）",
                "model": "random_forest",
                "stage": "tuned",
                "feature_version": feature_version,
                "n_train": int(len(X_train)),
                "n_val": int(len(X_val)),
                "n_features": int(len(feature_cols)),
                "rmse": float(rf_best_metrics["rmse"]),
                "mae": float(rf_best_metrics["mae"]),
                "r2": float(rf_best_metrics["r2"]),
                "train_time_sec": float(rf_best_row["train_time_sec"]),
                "predict_time_sec": float(rf_best_row["predict_time_sec"]),
                "search_total_time_sec": rf_search_sec,
                "random_state": int(args.seed),
                "source": "results/tuning/rf_tuning_log.csv",
            },
            {
                "model_label": "LightGBM（基线）",
                "model": "lightgbm",
                "stage": "baseline",
                "feature_version": feature_version,
                "n_train": int(len(X_train)),
                "n_val": int(len(X_val)),
                "n_features": int(len(feature_cols)),
                "rmse": float(lgbm_base_metrics["rmse"]),
                "mae": float(lgbm_base_metrics["mae"]),
                "r2": float(lgbm_base_metrics["r2"]),
                "train_time_sec": lgbm_base_train_sec,
                "predict_time_sec": lgbm_base_pred_sec,
                "search_total_time_sec": 0.0,
                "random_state": int(args.seed),
                "source": "results/tuning/baseline_config.json",
            },
            {
                "model_label": "LightGBM（调参后）",
                "model": "lightgbm",
                "stage": "tuned",
                "feature_version": feature_version,
                "n_train": int(len(X_train)),
                "n_val": int(len(X_val)),
                "n_features": int(len(feature_cols)),
                "rmse": float(lgbm_final_metrics["rmse"]),
                "mae": float(lgbm_final_metrics["mae"]),
                "r2": float(lgbm_final_metrics["r2"]),
                "train_time_sec": lgbm_refit_train_sec,
                "predict_time_sec": lgbm_refit_pred_sec,
                "search_total_time_sec": lgbm_search_sec,
                "random_state": int(args.seed),
                "source": "results/tuning/best_params.json",
            },
        ]
    )
    comparison_df = pd.DataFrame(comp_rows)
    write_csv_atomic(comparison_df, output_dir / "model_comparison.csv")

    # 汇总 tuning_before_after.csv（stage 统一为 baseline / tuned，附带中文展示列 stage_label）
    ba_df = pd.DataFrame(
        [
            {
                "model": "random_forest",
                "stage": "baseline",
                "stage_label": "调参前",
                "n_trials": 0,
                "rmse": float(rf_base_metrics["rmse"]),
                "mae": float(rf_base_metrics["mae"]),
                "r2": float(rf_base_metrics["r2"]),
                "rmse_delta_sec": 0.0,
                "rmse_improvement_pct": 0.0,
                "train_time_sec": rf_base_train_sec,
                "predict_time_sec": rf_base_pred_sec,
                "search_total_time_sec": 0.0,
            },
            {
                "model": "random_forest",
                "stage": "tuned",
                "stage_label": "调参后",
                "n_trials": int(len(rf_log) - 1),
                "rmse": float(rf_best_metrics["rmse"]),
                "mae": float(rf_best_metrics["mae"]),
                "r2": float(rf_best_metrics["r2"]),
                "rmse_delta_sec": rf_delta,
                "rmse_improvement_pct": rf_imp_pct,
                "train_time_sec": float(rf_best_row["train_time_sec"]),
                "predict_time_sec": float(rf_best_row["predict_time_sec"]),
                "search_total_time_sec": rf_search_sec,
            },
            {
                "model": "lightgbm",
                "stage": "baseline",
                "stage_label": "调参前",
                "n_trials": 0,
                "rmse": float(lgbm_base_metrics["rmse"]),
                "mae": float(lgbm_base_metrics["mae"]),
                "r2": float(lgbm_base_metrics["r2"]),
                "rmse_delta_sec": 0.0,
                "rmse_improvement_pct": 0.0,
                "train_time_sec": lgbm_base_train_sec,
                "predict_time_sec": lgbm_base_pred_sec,
                "search_total_time_sec": 0.0,
            },
            {
                "model": "lightgbm",
                "stage": "tuned",
                "stage_label": "调参后",
                "n_trials": int(len(lgbm_log) - 1),
                "rmse": float(lgbm_final_metrics["rmse"]),
                "mae": float(lgbm_final_metrics["mae"]),
                "r2": float(lgbm_final_metrics["r2"]),
                "rmse_delta_sec": lgbm_delta,
                "rmse_improvement_pct": lgbm_imp_pct,
                "train_time_sec": lgbm_refit_train_sec,
                "predict_time_sec": lgbm_refit_pred_sec,
                "search_total_time_sec": lgbm_search_sec,
            },
        ]
    )
    write_csv_atomic(ba_df, output_dir / "tuning_before_after.csv")

    if not args.skip_plots:
        f1 = plot_model_comparison(comparison_df, figure_dir)
        f2 = plot_tuning_curve(rf_log, lgbm_log, figure_dir)
        f3 = plot_feature_importance(imp_df, figure_dir)
        print(f"\n已生成图表：{f1}、{f2}、{f3}")

    print("\n=== 汇总结果（验证集） ===")
    print(
        comparison_df[
            ["model_label", "rmse", "mae", "r2", "train_time_sec", "predict_time_sec"]
        ].to_string(index=False)
    )
    print(
        f"\n最终胜出模型：{selected_model}（验证集 RMSE={selected_metrics['rmse']:.4f}s，"
        f"MAE={selected_metrics['mae']:.4f}s，R²={selected_metrics['r2']:.5f}）"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
