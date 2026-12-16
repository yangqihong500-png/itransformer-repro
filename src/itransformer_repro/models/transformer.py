"""原生时间词元 Transformer 基线模型。

作为 iTransformer 的直接“未倒置”对照基线：将同一时刻的所有变量融合为一个
时间词元并叠加正弦位置编码，在时间轴上执行自注意力，验证维度倒置的真实收益。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """标准正弦/余弦固定位置编码（Vaswani et al., NeurIPS 2017）。"""

    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, seq_len: int) -> torch.Tensor:
        """返回长度为 ``seq_len`` 的位置编码切片，形状 ``(1, seq_len, d_model)``。"""
        pe_buf: torch.Tensor = self.pe  # type: ignore[assignment]
        return pe_buf[:, :seq_len, :]


class VanillaTransformerForecaster(nn.Module):
    """未倒置的时间词元 Transformer 预测基线。"""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        num_variates: int,
        num_time_features: int = 4,
        d_model: int = 256,
        d_ff: int = 256,
        n_heads: int = 8,
        e_layers: int = 2,
        dropout: float = 0.1,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        # 将同一时刻的 N 个变量混合投影为一个时间词元（未保持变量独立性）
        self.value_proj = nn.Linear(num_variates, d_model)
        self.time_proj = (
            nn.Linear(num_time_features, d_model) if num_time_features > 0 else None
        )
        self.pos_encoding = SinusoidalPositionalEncoding(d_model)
        self.embed_dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation=activation,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=e_layers,
            norm=nn.LayerNorm(d_model),
        )
        self.temporal_proj = nn.Linear(seq_len, pred_len)
        self.output_proj = nn.Linear(d_model, num_variates)

    def forward(
        self,
        x_enc: torch.Tensor,
        x_mark_enc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """基于时间词元执行预测：``(B, T, N) -> (B, T, D) -> (B, S, N)``。

        Args:
            x_enc: 历史多变量序列，形状为 ``(batch, seq_len, num_variates)``。
            x_mark_enc: 可选时间特征，形状为 ``(batch, seq_len, num_time_features)``。

        Returns:
            未来预测序列，形状为 ``(batch, pred_len, num_variates)``。
        """
        if x_enc.ndim != 3:
            raise ValueError(f"Expected 3D input (B, T, N), got {tuple(x_enc.shape)}")

        tokens = self.value_proj(x_enc) + self.pos_encoding(x_enc.shape[1])
        if self.time_proj is not None and x_mark_enc is not None:
            tokens = tokens + self.time_proj(x_mark_enc)

        # 在时间维度 T 上做自注意力
        hidden = self.encoder(self.embed_dropout(tokens))
        # 先把时间维从 seq_len 映射到 pred_len，再把通道维映射回 num_variates
        projected = self.temporal_proj(hidden.permute(0, 2, 1)).permute(0, 2, 1)
        return self.output_proj(projected)
