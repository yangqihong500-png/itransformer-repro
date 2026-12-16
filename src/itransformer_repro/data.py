"""按时间顺序划分、防泄漏标准化与滑动窗口数据集模块。

Adapted from https://github.com/thuml/iTransformer (commit c2426e6, MIT License);
重构为强类型、可单测的独立模块，并新增测试集输入加噪声鲁棒性评估支持。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


@dataclass(slots=True)
class SplitBoundaries:
    """训练、验证、测试集的左闭右开行索引区间 ``(start, end)``。"""

    train: tuple[int, int]
    val: tuple[int, int]
    test: tuple[int, int]


@dataclass(slots=True)
class DataBundle:
    """封装完成预处理后的 DataLoader、标准化器与数据集元信息。"""

    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    test_loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    scaler: StandardScaler | None
    num_variates: int
    num_time_features: int
    split_sizes: dict[str, int]
    feature_names: list[str]


def compute_split_boundaries(
    num_rows: int,
    seq_len: int,
    protocol: str,
) -> SplitBoundaries:
    """按原论文官方协议计算严格时间顺序划分边界。

    验证集与测试集的起始索引向前多取 ``seq_len`` 行作为第一个预测目标的
    历史回看上下文，确保目标区间严格不重叠且无未来信息泄漏。

    Args:
        num_rows: CSV 原始数据总行数。
        seq_len: 历史回看窗口长度 ``T``。
        protocol: 划分协议，取值为 ``'etth'``、``'ettm'`` 或 ``'custom'``。

    Returns:
        训练、验证、测试三段的索引边界 ``SplitBoundaries``。

    Raises:
        ValueError: 协议不支持或数据行数不足时抛出。
    """
    if protocol == "etth":
        # ETTh1/ETTh2 官方固定协议：12 个月训练、4 个月验证、4 个月测试（小时级）
        train_end = 12 * 30 * 24
        val_end = train_end + 4 * 30 * 24
        test_end = train_end + 8 * 30 * 24
        if num_rows < test_end:
            raise ValueError(
                f"ETTh protocol requires at least {test_end} rows, got {num_rows}."
            )
    elif protocol == "ettm":
        # ETTm1/ETTm2 为 15 分钟级采样，每小时 4 个点
        train_end = 12 * 30 * 24 * 4
        val_end = train_end + 4 * 30 * 24 * 4
        test_end = train_end + 8 * 30 * 24 * 4
        if num_rows < test_end:
            raise ValueError(
                f"ETTm protocol requires at least {test_end} rows, got {num_rows}."
            )
    elif protocol == "custom":
        # Weather 等通用数据集遵循官方 70% 训练 / 10% 验证 / 20% 测试划分
        train_end = int(num_rows * 0.7)
        num_test = int(num_rows * 0.2)
        val_end = num_rows - num_test
        test_end = num_rows
    else:
        raise ValueError(f"Unsupported split protocol: {protocol}")

    if train_end <= seq_len:
        raise ValueError(
            f"Training split ({train_end}) must be larger than seq_len ({seq_len})."
        )

    return SplitBoundaries(
        train=(0, train_end),
        val=(train_end - seq_len, val_end),
        test=(val_end - seq_len, test_end),
    )


def extract_time_features(dates: pd.Series) -> NDArray[np.float32]:
    """将日期时间戳编码为 4 维归一化到 ``[-0.5, 0.5]`` 的时间协变量。

    对应官方 ``timeF`` 编码：小时、星期几、月中第几天、年中第几天。

    Args:
        dates: 长度为 ``M`` 的时间戳列。

    Returns:
        形状为 ``(M, 4)`` 的 float32 数组。
    """
    dt = pd.to_datetime(dates)
    hour = dt.dt.hour.to_numpy(dtype=np.float32) / 23.0 - 0.5
    dow = dt.dt.day_of_week.to_numpy(dtype=np.float32) / 6.0 - 0.5
    dom = (dt.dt.day.to_numpy(dtype=np.float32) - 1.0) / 30.0 - 0.5
    doy = (dt.dt.day_of_year.to_numpy(dtype=np.float32) - 1.0) / 365.0 - 0.5
    return np.stack([hour, dow, dom, doy], axis=1).astype(np.float32)


class TimeSeriesWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """滑动窗口多变量时间序列数据集。

    每条样本返回三元组 ``(seq_x, seq_y, seq_x_mark)``，张量形状分别为：
    - ``seq_x``: ``(seq_len, num_variates)`` float32（历史输入窗口）
    - ``seq_y``: ``(pred_len, num_variates)`` float32（未来预测目标）
    - ``seq_x_mark``: ``(seq_len, num_time_features)`` float32（历史时间特征）
    """

    def __init__(
        self,
        values: NDArray[np.float32],
        time_marks: NDArray[np.float32],
        seq_len: int,
        pred_len: int,
        input_noise_std: float = 0.0,
        noise_seed: int = 0,
    ) -> None:
        if len(values) < seq_len + pred_len:
            raise ValueError(
                f"Split length ({len(values)}) must be >= seq_len + pred_len "
                f"({seq_len + pred_len})."
            )
        self.values = values.astype(np.float32, copy=False)
        self.time_marks = time_marks.astype(np.float32, copy=False)
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.input_noise_std = input_noise_std
        self.noise_seed = noise_seed

    def __len__(self) -> int:
        return len(self.values) - self.seq_len - self.pred_len + 1

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_begin = index
        s_end = s_begin + self.seq_len
        y_end = s_end + self.pred_len

        seq_x = self.values[s_begin:s_end].copy()
        if self.input_noise_std > 0.0:
            # 按窗口索引固定噪声种子，保证不同模型在完全一致的扰动输入下公平对比
            rng = np.random.default_rng(self.noise_seed + index)
            noise = rng.normal(0.0, self.input_noise_std, size=seq_x.shape)
            seq_x = (seq_x + noise).astype(np.float32)

        seq_y = self.values[s_end:y_end]
        seq_x_mark = self.time_marks[s_begin:s_end]
        return (
            torch.from_numpy(seq_x),
            torch.from_numpy(seq_y),
            torch.from_numpy(seq_x_mark),
        )


def load_and_prepare_data(
    csv_path: Path,
    split_protocol: str,
    target: str,
    seq_len: int,
    pred_len: int,
    batch_size: int,
    scale: bool = True,
    num_workers: int = 0,
    test_noise_std: float = 0.0,
    seed: int = 2021,
) -> DataBundle:
    """读取 CSV、严格仅在训练集拟合标准化器并构建三套 DataLoader。

    Args:
        csv_path: 包含 ``'date'`` 列与若干数值变量列的 CSV 文件路径。
        split_protocol: 时间划分协议（``'etth'``、``'ettm'`` 或 ``'custom'``）。
        target: ``custom`` 协议下置于最后一列的目标变量名（通常为 ``'OT'``）。
        seq_len: 历史回看长度 ``T``。
        pred_len: 未来预测长度 ``S``。
        batch_size: 训练与评估的批大小。
        scale: 是否启用基于训练集统计量的 z-score 标准化。
        num_workers: PyTorch DataLoader 子进程数（Windows 建议设为 0）。
        test_noise_std: 仅注入测试集输入的高斯噪声标准差（用于 E5 鲁棒性实验）。
        seed: 控制训练集打乱顺序与噪声生成的随机种子。

    Returns:
        包含 train/val/test DataLoader 与元数据的 ``DataBundle``。

    Raises:
        FileNotFoundError: 数据集 CSV 不存在。
        ValueError: 缺少 ``'date'`` 列或数值列存在 NaN/Inf。
    """
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset CSV not found: {csv_path}. "
            "Run scripts/download_data.py to fetch benchmark datasets."
        )
    df_raw = pd.read_csv(csv_path)
    if "date" not in df_raw.columns:
        raise ValueError(f"Expected 'date' column in {csv_path}.")

    if split_protocol == "custom" and target in df_raw.columns:
        # 复刻官方 Dataset_Custom 列重排约定，将目标列固定到最后一列
        other_cols = [c for c in df_raw.columns if c not in {"date", target}]
        feature_cols = [*other_cols, target]
    else:
        feature_cols = [c for c in df_raw.columns if c != "date"]

    values = df_raw[feature_cols].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite values detected in {csv_path}.")

    bounds = compute_split_boundaries(len(df_raw), seq_len, split_protocol)
    scaler: StandardScaler | None = None
    if scale:
        # 红线防泄漏：StandardScaler 只能用训练集区间拟合，再用同一参数变换全序列
        scaler = StandardScaler()
        train_start, train_end = bounds.train
        scaler.fit(values[train_start:train_end])
        values = scaler.transform(values).astype(np.float32)

    time_marks = extract_time_features(df_raw["date"])

    train_ds = TimeSeriesWindowDataset(
        values[bounds.train[0] : bounds.train[1]],
        time_marks[bounds.train[0] : bounds.train[1]],
        seq_len=seq_len,
        pred_len=pred_len,
    )
    val_ds = TimeSeriesWindowDataset(
        values[bounds.val[0] : bounds.val[1]],
        time_marks[bounds.val[0] : bounds.val[1]],
        seq_len=seq_len,
        pred_len=pred_len,
    )
    test_ds = TimeSeriesWindowDataset(
        values[bounds.test[0] : bounds.test[1]],
        time_marks[bounds.test[0] : bounds.test[1]],
        seq_len=seq_len,
        pred_len=pred_len,
        input_noise_std=test_noise_std,
        noise_seed=seed,
    )

    # 固定 DataLoader 采样生成器种子，确保多种子实验严格可复现
    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
    )

    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        scaler=scaler,
        num_variates=len(feature_cols),
        num_time_features=time_marks.shape[1],
        split_sizes={
            "train_windows": len(train_ds),
            "val_windows": len(val_ds),
            "test_windows": len(test_ds),
        },
        feature_names=feature_cols,
    )


def generate_synthetic_csv(
    csv_path: Path,
    num_rows: int = 300,
    num_variates: int = 5,
    seed: int = 42,
) -> Path:
    """生成小型可复现的合成多变量周期 CSV，用于冒烟测试与单元测试。

    Args:
        csv_path: 目标 CSV 输出路径。
        num_rows: 小时级时间步数量。
        num_variates: 数值变量数（最后一列命名为 ``'OT'``）。
        seed: 随机种子。

    Returns:
        写入完成的 CSV 路径。
    """
    rng = np.random.default_rng(seed)
    t = np.arange(num_rows, dtype=np.float32)
    dates = pd.date_range("2020-01-01", periods=num_rows, freq="h")
    data: dict[str, object] = {"date": dates.strftime("%Y-%m-%d %H:%M:%S")}

    base_signal = np.sin(2.0 * np.pi * t / 24.0)
    for idx in range(num_variates):
        col_name = "OT" if idx == num_variates - 1 else f"var_{idx}"
        phase = 0.4 * idx
        # 各变量共享同一基础周期并附带相位差，模拟存在相关性的真实传感器序列
        series = (
            (1.0 + 0.2 * idx) * np.sin(2.0 * np.pi * t / 24.0 + phase)
            + 0.5 * base_signal
            + rng.normal(0.0, 0.05, size=num_rows)
        )
        data[col_name] = series.astype(np.float32)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data).to_csv(csv_path, index=False)
    return csv_path
