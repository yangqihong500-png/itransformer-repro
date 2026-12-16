"""DLinear 轻量级线性预测基线模型。

Adapted from Zeng et al., "Are Transformers Effective for Time Series
Forecasting?", AAAI 2023 (Apache-2.0)。
通过滑动平均把序列拆成“趋势项 + 季节项”，各自用单层线性映射预测后相加。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MovingAverage(nn.Module):
    """带首尾边界复制填充的居中滑动平均层，用于提取平滑趋势项。"""

    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(
                f"moving_avg kernel_size must be a positive odd int, got {kernel_size}"
            )
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """沿时间维 ``dim=1`` 计算滑动平均趋势。

        Args:
            x: 输入序列张量，形状为 ``(batch, seq_len, num_variates)``。

        Returns:
            与输入同形状的平滑趋势张量 ``(batch, seq_len, num_variates)``。
        """
        pad_len = (self.kernel_size - 1) // 2
        # 复制首尾时间点做边界填充，避免零填充在窗口两端引入人为阶跃误差
        front = x[:, :1, :].repeat(1, pad_len, 1)
        end = x[:, -1:, :].repeat(1, pad_len, 1)
        padded = torch.cat([front, x, end], dim=1)
        return self.avg(padded.permute(0, 2, 1)).permute(0, 2, 1)


class DLinearForecaster(nn.Module):
    """分解线性（DLinear）轻量级多变量预测基线。"""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        moving_avg: int = 25,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.moving_avg = MovingAverage(moving_avg)
        self.linear_seasonal = nn.Linear(seq_len, pred_len)
        self.linear_trend = nn.Linear(seq_len, pred_len)

        # 按原论文将线性权重初始化为 1/seq_len（相当于从等权平均出发学习）
        init_val = 1.0 / seq_len
        nn.init.constant_(self.linear_seasonal.weight, init_val)
        nn.init.constant_(self.linear_trend.weight, init_val)

    def forward(
        self,
        x_enc: torch.Tensor,
        x_mark_enc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """将输入拆解为趋势项与季节项，分别做时间维线性映射并相加输出。

        Args:
            x_enc: 历史多变量序列，形状为 ``(batch, seq_len, num_variates)``。
            x_mark_enc: 占位参数，为与 Transformer 接口统一而保留。

        Returns:
            未来预测序列，形状为 ``(batch, pred_len, num_variates)``。
        """
        del x_mark_enc
        if x_enc.ndim != 3:
            raise ValueError(f"Expected 3D input (B, T, N), got {tuple(x_enc.shape)}")

        trend = self.moving_avg(x_enc)
        seasonal = x_enc - trend

        # 各变量独立共享同一线性层（通道独立），直接将 seq_len 映射到 pred_len
        seasonal_out = self.linear_seasonal(seasonal.permute(0, 2, 1))
        trend_out = self.linear_trend(trend.permute(0, 2, 1))
        return (seasonal_out + trend_out).permute(0, 2, 1)
