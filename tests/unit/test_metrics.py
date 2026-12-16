"""预测评价指标模块单元测试。"""

from __future__ import annotations

import numpy as np
import pytest

from itransformer_repro.metrics import compute_metrics, mae, mse, rmse


def test_metrics_return_zero_for_identical_arrays() -> None:
    """预测值与真实值完全一致时，MSE/MAE/RMSE 应全部为 0。"""
    arr = np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32)
    result = compute_metrics(arr, arr)
    assert result["mse"] == pytest.approx(0.0)
    assert result["mae"] == pytest.approx(0.0)
    assert result["rmse"] == pytest.approx(0.0)


def test_metrics_match_exact_hand_calculation() -> None:
    """核对指标公式与手工计算小样例完全一致。"""
    preds = np.array([1.0, 3.0, 5.0, 7.0], dtype=np.float32)
    targets = np.array([2.0, 1.0, 5.0, 10.0], dtype=np.float32)
    # 误差为 -1, +2, 0, -3 -> 平方均值 = (1+4+0+9)/4 = 3.5，绝对值均值 = 1.5
    assert mse(preds, targets) == pytest.approx(3.5)
    assert mae(preds, targets) == pytest.approx(1.5)
    assert rmse(preds, targets) == pytest.approx(np.sqrt(3.5))


def test_metrics_reject_mismatched_shapes() -> None:
    """形状不匹配时必须抛出 ValueError。"""
    with pytest.raises(ValueError, match="same shape"):
        mse(np.zeros((2, 3)), np.zeros((2, 4)))


def test_metrics_reject_empty_and_nan_inputs() -> None:
    """空数组或含 NaN 的非法输入必须被拒绝。"""
    with pytest.raises(ValueError, match="empty"):
        mae(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="finite"):
        mse(np.array([1.0, np.nan]), np.array([1.0, 2.0]))
