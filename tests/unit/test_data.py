"""时间划分协议、防数据泄漏标准化与滑动窗口数据集单元测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from itransformer_repro.data import (
    compute_split_boundaries,
    generate_synthetic_csv,
    load_and_prepare_data,
)


def test_etth_split_boundaries_match_official_protocol() -> None:
    """核验 ETTh1 划分边界与原论文官方 12/4/4 个月协议逐行一致。"""
    bounds = compute_split_boundaries(num_rows=17420, seq_len=96, protocol="etth")
    assert bounds.train == (0, 8640)
    assert bounds.val == (8640 - 96, 11520)
    assert bounds.test == (11520 - 96, 14400)


def test_custom_split_boundaries_follow_70_10_20_ratio() -> None:
    """核验 Weather 等 custom 协议严格遵循 7:1:2 时间顺序划分。"""
    bounds = compute_split_boundaries(num_rows=1000, seq_len=24, protocol="custom")
    assert bounds.train == (0, 700)
    assert bounds.val == (700 - 24, 800)
    assert bounds.test == (800 - 24, 1000)


def test_scaler_fits_strictly_on_train_split_without_leakage(tmp_path: Path) -> None:
    """防泄漏回归测试：测试集出现 +1000 极端偏移时，scaler 均值不得被拉偏。"""
    csv_path = tmp_path / "leakage_check.csv"
    num_rows = 200
    dates = pd.date_range("2020-01-01", periods=num_rows, freq="h")
    # 训练集（前 140 行）均值为 0；验证与测试集（后 60 行）人为设为 +1000
    values = np.zeros(num_rows, dtype=np.float32)
    values[:140] = np.linspace(-1.0, 1.0, 140)
    values[140:] = 1000.0
    pd.DataFrame({"date": dates, "f1": values, "OT": values}).to_csv(
        csv_path, index=False
    )

    bundle = load_and_prepare_data(
        csv_path=csv_path,
        split_protocol="custom",
        target="OT",
        seq_len=12,
        pred_len=6,
        batch_size=8,
        scale=True,
    )
    assert bundle.scaler is not None
    # 若存在全表先 fit 再切分的数据泄漏，scaler 均值会被拉到 ~300；必须严格接近 0
    assert abs(float(bundle.scaler.mean_[0])) < 1e-4


def test_dataloader_window_shapes_and_noise_injection(tmp_path: Path) -> None:
    """核验窗口张量形状，以及加噪声时只扰动输入 seq_x、不污染真实标签 seq_y。"""
    csv_path = generate_synthetic_csv(tmp_path / "synth.csv", num_rows=240)
    clean_bundle = load_and_prepare_data(
        csv_path=csv_path,
        split_protocol="custom",
        target="OT",
        seq_len=24,
        pred_len=12,
        batch_size=8,
        test_noise_std=0.0,
        seed=7,
    )
    noisy_bundle = load_and_prepare_data(
        csv_path=csv_path,
        split_protocol="custom",
        target="OT",
        seq_len=24,
        pred_len=12,
        batch_size=8,
        test_noise_std=0.5,
        seed=7,
    )
    clean_x, clean_y, clean_mark = next(iter(clean_bundle.test_loader))
    noisy_x, noisy_y, _ = next(iter(noisy_bundle.test_loader))

    assert clean_x.shape == (8, 24, 5)
    assert clean_y.shape == (8, 12, 5)
    assert clean_mark.shape == (8, 24, 4)
    # 真实目标值必须保持干净不变，仅输入窗口带噪声
    assert np.allclose(clean_y.numpy(), noisy_y.numpy())
    assert not np.allclose(clean_x.numpy(), noisy_x.numpy())


def test_missing_csv_raises_file_not_found(tmp_path: Path) -> None:
    """缺少数据文件时应抛出带提示信息的 FileNotFoundError。"""
    with pytest.raises(FileNotFoundError, match="Dataset CSV not found"):
        load_and_prepare_data(
            csv_path=tmp_path / "does_not_exist.csv",
            split_protocol="custom",
            target="OT",
            seq_len=24,
            pred_len=12,
            batch_size=8,
        )
