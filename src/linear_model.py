"""Ridge 线性回归基线（C 模块）。

职责
----
1. 读取 A 生成的固定划分和特征表；
2. 构造 Ridge 回归 Pipeline（缺失值填写、标准化、类别编码只在训练集拟合）；
3. 在训练集拟合、在验证集评价，统一调用 ``src.metrics.evaluate``；
4. 输出一行验证集结果，供 B 汇入算法对比表。

运行示例
--------
::

    python src/linear_model.py \
        --features artifacts/features_v1.parquet \
        --schema artifacts/feature_schema.json \
        --output results/linear/ridge_validation.csv
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:  # 兼容 ``python src/linear_model.py`` 与 ``python -m src.linear_model``
    from src.metrics import evaluate
except ImportError:  # pragma: no cover - 脚本直接运行时走这里
    from metrics import evaluate


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES = PROJECT_ROOT / "artifacts" / "features_v1.parquet"
DEFAULT_SCHEMA = PROJECT_ROOT / "artifacts" / "feature_schema.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "linear" / "ridge_validation.csv"

META_COLUMNS = {"id", "split", "trip_duration"}
TRAIN_SPLIT = "train"
VALIDATION_SPLIT = "validation"
TEST_SPLIT = "test"


def read_table(path: str | Path) -> pd.DataFrame:
    """读取 parquet 或 csv 表格。

    正式产物使用 parquet；本地没有 parquet 引擎时，可用 csv 小样本测试。
    """
    table_path = Path(path)
    if not table_path.exists():
        raise FileNotFoundError(f"文件不存在：{table_path}")

    suffix = table_path.suffix.lower()
    if suffix == ".parquet":
        try:
            return pd.read_parquet(table_path)
        except ImportError as exc:
            raise RuntimeError(
                "读取 parquet 需要安装 pyarrow 或 fastparquet；"
                "本地调试也可先用 csv 文件测试。"
            ) from exc
    if suffix == ".csv":
        return pd.read_csv(table_path)
    raise ValueError(f"不支持的表格格式：{table_path.suffix}（仅支持 .parquet / .csv）")


def _extract_feature_names(schema: Any) -> list[str]:
    """从不同结构的 feature_schema.json 中提取特征名列表。"""
    if isinstance(schema, list):
        names: list[str] = []
        for item in schema:
            if isinstance(item, str):
                names.append(item)
            elif isinstance(item, dict):
                for key in ("name", "column", "feature"):
                    if key in item and isinstance(item[key], str):
                        names.append(item[key])
                        break
        return names

    if isinstance(schema, dict):
        for key in ("features", "columns", "feature_columns"):
            if key in schema:
                return _extract_feature_names(schema[key])

        # 兼容 {"pickup_hour": {"dtype": "...", ...}, ...} 这种映射形式
        names = []
        for key, value in schema.items():
            if key in META_COLUMNS or key in {"target", "version", "metadata"}:
                continue
            if isinstance(value, (dict, str, list)):
                names.append(key)
        return names

    return []


def load_feature_columns(
    df: pd.DataFrame,
    schema_path: str | Path | None = None,
) -> list[str]:
    """确定模型输入特征列。

    优先读取 ``feature_schema.json``；若文件不存在或无有效内容，则使用
    ``features`` 表中除 ``id / split / trip_duration`` 外的全部列。
    """
    if schema_path is not None:
        path = Path(schema_path)
        if path.exists():
            schema = json.loads(path.read_text(encoding="utf-8"))
            names = _extract_feature_names(schema)
            if names:
                names = list(dict.fromkeys(str(name) for name in names))
                forbidden = sorted(set(names) & META_COLUMNS)
                if forbidden:
                    raise ValueError(
                        f"feature_schema 不应包含非特征列：{forbidden}"
                    )
                missing = [name for name in names if name not in df.columns]
                if missing:
                    raise ValueError(
                        f"feature_schema 中的列在特征表中不存在：{missing}"
                    )
                if not names:
                    raise ValueError("feature_schema 中没有可用特征列。")
                return names
            warnings.warn(
                f"未能从 {path} 解析出特征列，将使用特征表除元信息外的全部列。",
                stacklevel=2,
            )
        else:
            warnings.warn(
                f"未找到特征 schema：{path}，将使用特征表除元信息外的全部列。",
                stacklevel=2,
            )

    columns = [column for column in df.columns if column not in META_COLUMNS]
    if not columns:
        raise ValueError("特征表中没有可用的模型输入特征列。")
    return columns


def validate_features(features_df: pd.DataFrame) -> None:
    """检查 C 模块依赖的特征表基础结构。"""
    if not isinstance(features_df, pd.DataFrame):
        raise TypeError("features_df 必须是 pandas.DataFrame。")
    required = {"id", "split", "trip_duration"}
    missing = sorted(required - set(features_df.columns))
    if missing:
        raise ValueError(f"特征表缺少必要列：{missing}")
    if features_df.empty:
        raise ValueError("特征表为空。")


def build_ridge_pipeline(
    X: pd.DataFrame,
    *,
    alpha: float = 1.0,
    standardize: bool = True,
) -> Pipeline:
    """根据训练集列类型构造 Ridge Pipeline。

    - 数值列：中位数填补（可选）标准化；
    - 类别/文本列：众数填补 + OneHotEncoder(handle_unknown="ignore")；
    - 所有预处理只在 ``fit`` 时用传入的训练数据拟合。
    """
    if alpha < 0:
        raise ValueError(f"alpha 必须 >= 0，当前为 {alpha}。")
    if X.empty or X.shape[1] == 0:
        raise ValueError("训练特征为空，无法构造 Ridge Pipeline。")

    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [
        column for column in X.columns if column not in numeric_cols
    ]

    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if numeric_cols:
        numeric_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="median"))
        ]
        if standardize:
            numeric_steps.append(("scaler", StandardScaler()))
        transformers.append(
            ("num", Pipeline(steps=numeric_steps), numeric_cols)
        )

    if categorical_cols:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("cat", categorical_pipeline, categorical_cols))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", Ridge(alpha=alpha)),
        ]
    )


def run_ridge(
    features_df: pd.DataFrame,
    *,
    schema_path: str | Path | None = None,
    feature_columns: list[str] | None = None,
    alpha: float = 1.0,
    standardize: bool = True,
    seed: int = 42,
    feature_version: str = "v1",
) -> dict[str, Any]:
    """在训练集拟合 Ridge，在验证集评价并返回一行结果。"""
    validate_features(features_df)

    columns = (
        list(feature_columns)
        if feature_columns is not None
        else load_feature_columns(features_df, schema_path)
    )
    if not columns:
        raise ValueError("特征列不能为空。")
    missing_columns = [column for column in columns if column not in features_df.columns]
    if missing_columns:
        raise ValueError(f"特征表中不存在这些特征列：{missing_columns}")

    train_df = features_df[features_df["split"] == TRAIN_SPLIT]
    val_df = features_df[features_df["split"] == VALIDATION_SPLIT]
    if train_df.empty:
        raise ValueError("特征表中没有 split == 'train' 的样本。")
    if val_df.empty:
        raise ValueError("特征表中没有 split == 'validation' 的样本。")

    if train_df["trip_duration"].isna().any() or val_df["trip_duration"].isna().any():
        raise ValueError("train / validation 的 trip_duration 中存在缺失值。")

    X_train = train_df[columns]
    y_train = train_df["trip_duration"].to_numpy(dtype=np.float64)
    X_val = val_df[columns]
    y_val = val_df["trip_duration"].to_numpy(dtype=np.float64)

    model = build_ridge_pipeline(
        X_train,
        alpha=alpha,
        standardize=standardize,
    )

    fit_start = time.perf_counter()
    model.fit(X_train, y_train)
    train_time_sec = time.perf_counter() - fit_start

    predict_start = time.perf_counter()
    val_pred = model.predict(X_val)
    predict_time_sec = time.perf_counter() - predict_start

    metrics = evaluate(y_val, val_pred)

    return {
        "model": "ridge",
        "alpha": float(alpha),
        "standardize": bool(standardize),
        "feature_version": feature_version,
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_features": int(len(columns)),
        "rmse": float(metrics["rmse"]),
        "mae": float(metrics["mae"]),
        "r2": float(metrics["r2"]),
        "n": int(metrics["n"]),
        "train_time_sec": float(train_time_sec),
        "predict_time_sec": float(predict_time_sec),
        "random_state": int(seed),
    }


def save_ridge_result(result: dict[str, Any], output_path: str | Path) -> Path:
    """保存 Ridge 验证集结果为单行 CSV。"""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([result]).to_csv(path, index=False, encoding="utf-8")
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行 Ridge 线性回归基线。")
    parser.add_argument(
        "--features",
        type=Path,
        default=DEFAULT_FEATURES,
        help=f"特征表路径（默认：{DEFAULT_FEATURES}）",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=DEFAULT_SCHEMA,
        help=f"特征 schema 路径（默认：{DEFAULT_SCHEMA}）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"结果输出 CSV（默认：{DEFAULT_OUTPUT}）",
    )
    parser.add_argument("--alpha", type=float, default=1.0, help="Ridge 正则化系数。")
    parser.add_argument(
        "--feature-version",
        type=str,
        default="v1",
        help="特征版本标识，写入结果表。",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子。")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    features_df = read_table(args.features)
    result = run_ridge(
        features_df,
        schema_path=args.schema,
        alpha=args.alpha,
        standardize=True,
        seed=args.seed,
        feature_version=args.feature_version,
    )
    output_path = save_ridge_result(result, args.output)
    print(f"Ridge 验证集结果已保存：{output_path}")
    print(
        "RMSE={rmse:.4f}s  MAE={mae:.4f}s  R2={r2:.6f}  "
        "n_val={n_val}  train_time={train_time_sec:.3f}s".format(**result)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
