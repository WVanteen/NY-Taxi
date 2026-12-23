"""角色 B：树模型注册表、基线配置与统一工厂接口。

对外契约
--------
1. 提供 ``make_model(name, **params)`` 与 ``MODEL_REGISTRY``，兼容 C 模块
   ``src/ablation.py`` 中的 ``load_model_factory_from_config``；
2. 每次调用 ``make_model`` 返回全新、未拟合的 sklearn 风格估计器（``fit`` / ``predict``）；
3. 默认参数仅依赖数值输入，不硬编码具体特征列名（如 ``categorical_feature``），
   确保特征组消融（移除任意特征组）时模型仍可稳定训练与预测。
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor

__all__ = [
    "DEFAULT_SEED",
    "DEFAULT_N_JOBS",
    "DEFAULT_BASELINE_PARAMS",
    "MODEL_REGISTRY",
    "canonical_model_name",
    "get_baseline_params",
    "make_model",
    "extract_feature_importance",
]

DEFAULT_SEED = 42
DEFAULT_N_JOBS = 12

# 冻结的预设基线参数（每次读取均返回深拷贝，避免调用方原地修改）。
DEFAULT_BASELINE_PARAMS: dict[str, dict[str, Any]] = {
    "random_forest": {
        "n_estimators": 100,
        "max_depth": 14,
        "min_samples_leaf": 20,
        "max_features": 0.5,
        "max_samples": 0.25,
        "random_state": DEFAULT_SEED,
        "n_jobs": DEFAULT_N_JOBS,
    },
    "lightgbm": {
        "objective": "regression",
        "n_estimators": 300,
        "learning_rate": 0.1,
        "num_leaves": 31,
        "max_depth": -1,
        "min_child_samples": 20,
        "subsample": 1.0,
        "subsample_freq": 0,
        "colsample_bytree": 1.0,
        "reg_alpha": 0.0,
        "reg_lambda": 0.0,
        "random_state": DEFAULT_SEED,
        "n_jobs": DEFAULT_N_JOBS,
        "deterministic": True,
        "force_col_wise": True,
        "verbose": -1,
    },
}

_MODEL_ALIASES: dict[str, str] = {
    "random_forest": "random_forest",
    "rf": "random_forest",
    "randomforest": "random_forest",
    "random_forest_regressor": "random_forest",
    "lightgbm": "lightgbm",
    "lgbm": "lightgbm",
    "lgb": "lightgbm",
    "lgbm_regressor": "lightgbm",
}


def canonical_model_name(name: str) -> str:
    """将模型名或常见别名规范为标准名称（``random_forest`` / ``lightgbm``）。"""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("模型名称必须是非空字符串。")
    normalized = name.strip().lower().replace("-", "_")
    if normalized not in _MODEL_ALIASES:
        supported = sorted(DEFAULT_BASELINE_PARAMS.keys())
        raise KeyError(f"不支持的模型 {name!r}；可用模型：{supported}")
    return _MODEL_ALIASES[normalized]


def get_baseline_params(name: str) -> dict[str, Any]:
    """返回指定模型冻结基线参数的深拷贝。"""
    canonical = canonical_model_name(name)
    return deepcopy(DEFAULT_BASELINE_PARAMS[canonical])


def _build_random_forest(**params: Any) -> RandomForestRegressor:
    merged = get_baseline_params("random_forest")
    merged.update(params)
    return RandomForestRegressor(**merged)


def _build_lightgbm(**params: Any) -> LGBMRegressor:
    merged = get_baseline_params("lightgbm")
    merged.update(params)
    return LGBMRegressor(**merged)


MODEL_REGISTRY: dict[str, Callable[..., Any]] = {
    "random_forest": _build_random_forest,
    "rf": _build_random_forest,
    "lightgbm": _build_lightgbm,
    "lgbm": _build_lightgbm,
    "lgb": _build_lightgbm,
}


def make_model(name: str, **params: Any) -> Any:
    """按模型名与超参数构造全新、未拟合的回归估计器。

    Parameters
    ----------
    name : str
        模型名称或其别名（``random_forest``/``rf``、``lightgbm``/``lgbm``/``lgb``）。
    **params
        覆盖默认基线参数的超参数字典。
    """
    canonical = canonical_model_name(name)
    return MODEL_REGISTRY[canonical](**params)


def extract_feature_importance(
    estimator: Any,
    feature_names: list[str],
    feature_groups: dict[str, list[str]] | None = None,
    *,
    model_name: str | None = None,
) -> pd.DataFrame:
    """提取已拟合树模型的特征重要性（自动区分 LightGBM Gain 与 RF 不纯度下降）。"""
    if not feature_names:
        raise ValueError("feature_names 不能为空。")

    group_lookup: dict[str, str] = {}
    if feature_groups:
        for group_name, cols in feature_groups.items():
            for col in cols:
                group_lookup[str(col)] = str(group_name)

    if hasattr(estimator, "booster_"):
        booster = estimator.booster_
        imp = np.asarray(booster.feature_importance(importance_type="gain"), dtype=np.float64)
        split = np.asarray(booster.feature_importance(importance_type="split"), dtype=np.float64)
        resolved_model = canonical_model_name(model_name) if model_name else "lightgbm"
        importance_type = "gain"
    elif hasattr(estimator, "feature_importances_"):
        imp = np.asarray(estimator.feature_importances_, dtype=np.float64)
        split = np.full_like(imp, np.nan, dtype=np.float64)
        resolved_model = canonical_model_name(model_name) if model_name else "random_forest"
        importance_type = "impurity_decrease"
    else:
        raise TypeError(
            f"模型 {type(estimator).__name__} 不支持特征重要性提取（缺少 booster_ 或 feature_importances_）。"
        )

    if len(imp) != len(feature_names):
        raise ValueError(
            f"特征重要性长度与特征名数量不一致：{len(imp)} != {len(feature_names)}。"
        )

    imp_total = float(np.sum(imp))
    imp_share = (100.0 * imp / imp_total) if imp_total > 0 else np.zeros_like(imp)

    if np.all(np.isfinite(split)):
        split_total = float(np.sum(split))
        split_share = (100.0 * split / split_total) if split_total > 0 else np.zeros_like(split)
    else:
        split_share = np.full_like(imp, np.nan, dtype=np.float64)

    table = pd.DataFrame(
        {
            "model": resolved_model,
            "importance_type": importance_type,
            "feature": list(feature_names),
            "group": [group_lookup.get(col, "unknown") for col in feature_names],
            "importance": imp,
            "importance_share_pct": imp_share,
            "importance_split": split,
            "split_share_pct": split_share,
        }
    )
    table = table.sort_values("importance", ascending=False, kind="mergesort").reset_index(drop=True)
    table.insert(0, "rank", np.arange(1, len(table) + 1, dtype=int))
    return table
