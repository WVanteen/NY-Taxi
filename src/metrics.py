"""统一评价指标模块。

所有模型在验证集和本地测试集上的评价统一调用 ``evaluate``，
保证 RMSE、MAE、R² 的计算口径一致。

目标变量 ``trip_duration`` 的单位为秒，因此 RMSE 与 MAE 的单位也是秒。
"""

from __future__ import annotations

import numpy as np

__all__ = ["evaluate"]


def evaluate(y_true, y_pred) -> dict[str, float | int]:
    """计算回归评价指标。

    Parameters
    ----------
    y_true : array-like
        真实目标值，一维数组或 pandas Series。
    y_pred : array-like
        模型预测值，长度必须与 ``y_true`` 一致。

    Returns
    -------
    dict
        包含以下字段：

        - ``rmse``: 均方根误差，单位秒；
        - ``mae``: 平均绝对误差，单位秒；
        - ``r2``: 决定系数 R²；
        - ``n``: 参与评价的样本数。
    """
    true = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)

    if true.ndim != 1 or pred.ndim != 1:
        raise ValueError(
            "y_true 和 y_pred 必须是一维数组，"
            f"当前维度分别为 {true.ndim} 和 {pred.ndim}。"
        )
    if true.shape[0] != pred.shape[0]:
        raise ValueError(
            "y_true 与 y_pred 长度不一致："
            f"{true.shape[0]} != {pred.shape[0]}。"
        )
    if true.shape[0] == 0:
        raise ValueError("y_true 与 y_pred 不能为空。")
    if not np.all(np.isfinite(true)):
        raise ValueError("y_true 包含 NaN 或无穷值。")
    if not np.all(np.isfinite(pred)):
        raise ValueError("y_pred 包含 NaN 或无穷值。")

    residuals = true - pred
    sse = float(np.sum(residuals ** 2))
    sae = float(np.sum(np.abs(residuals)))
    n = int(true.shape[0])

    rmse = float(np.sqrt(sse / n))
    mae = float(sae / n)

    sst = float(np.sum((true - np.mean(true)) ** 2))
    if sst == 0.0:
        # 真实值全部相同时，完美预测记 1.0，否则记 0.0。
        r2 = 1.0 if sse == 0.0 else 0.0
    else:
        r2 = float(1.0 - sse / sst)

    return {"rmse": rmse, "mae": mae, "r2": r2, "n": n}
