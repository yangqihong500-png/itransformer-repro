"""多变量时间序列预测评价指标模块（MSE、MAE、RMSE）。"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _validate_arrays(
    preds: NDArray[np.floating],
    targets: NDArray[np.floating],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """计算指标前校验预测数组与真实标签数组的形状与数值合法性。

    Args:
        preds: 模型预测数组，任意形状 ``(...)``。
        targets: 真实标签数组，必须与 ``preds`` 形状完全一致。

    Returns:
        转为 float64 精度的 ``(preds, targets)`` 元组。

    Raises:
        ValueError: 形状不一致、数组为空或包含 NaN/Inf 时抛出。
    """
    pred_arr = np.asarray(preds, dtype=np.float64)
    target_arr = np.asarray(targets, dtype=np.float64)
    if pred_arr.shape != target_arr.shape:
        raise ValueError(
            f"Predictions and targets must have the same shape, "
            f"got {pred_arr.shape} vs {target_arr.shape}."
        )
    if pred_arr.size == 0:
        raise ValueError("Predictions and targets must not be empty.")
    if not (np.isfinite(pred_arr).all() and np.isfinite(target_arr).all()):
        raise ValueError("Predictions and targets must contain only finite values.")
    return pred_arr, target_arr


def mse(preds: NDArray[np.floating], targets: NDArray[np.floating]) -> float:
    """计算均方误差 MSE（越小越好，与原论文标准化尺度口径一致）。

    Args:
        preds: 预测值数组，形状通常为 ``(n_samples, pred_len, n_variates)``。
        targets: 真实值数组，与 ``preds`` 同形状。

    Returns:
        标量 MSE 值。
    """
    pred_arr, target_arr = _validate_arrays(preds, targets)
    return float(np.mean((pred_arr - target_arr) ** 2))


def mae(preds: NDArray[np.floating], targets: NDArray[np.floating]) -> float:
    """计算平均绝对误差 MAE（越小越好）。

    Args:
        preds: 预测值数组，形状通常为 ``(n_samples, pred_len, n_variates)``。
        targets: 真实值数组，与 ``preds`` 同形状。

    Returns:
        标量 MAE 值。
    """
    pred_arr, target_arr = _validate_arrays(preds, targets)
    return float(np.mean(np.abs(pred_arr - target_arr)))


def rmse(preds: NDArray[np.floating], targets: NDArray[np.floating]) -> float:
    """计算均方根误差 RMSE（越小越好）。"""
    return float(np.sqrt(mse(preds, targets)))


def compute_metrics(
    preds: NDArray[np.floating],
    targets: NDArray[np.floating],
) -> dict[str, float]:
    """统一计算标准时序预测指标集合。

    Args:
        preds: 预测值数组，形状为 ``(n_samples, pred_len, n_variates)``。
        targets: 真实值数组，与 ``preds`` 同形状。

    Returns:
        包含 ``mse``、``mae`` 与 ``rmse`` 的字典。
    """
    mse_val = mse(preds, targets)
    mae_val = mae(preds, targets)
    return {
        "mse": mse_val,
        "mae": mae_val,
        "rmse": float(np.sqrt(mse_val)),
    }
