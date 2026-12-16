"""iTransformer 核心模型实现。

Adapted from https://github.com/thuml/iTransformer (commit c2426e6, MIT License);
论文：Yong Liu et al., "iTransformer: Inverted Transformers Are Effective for
Time Series Forecasting", ICLR 2024。
新增可控消融开关（no_attention / no_ffn / no_norm）以支持 E4 深入分析。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class InvertedEncoderLayer(nn.Module):
    """作用于倒置后“变量词元”的单层 Post-LN Transformer 编码块。"""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_heads: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        use_attention: bool = True,
        use_ffn: bool = True,
    ) -> None:
        super().__init__()
        self.use_attention = use_attention
        self.use_ffn = use_ffn

        # 变量维多头自注意力：计算 N 个变量两两之间的相关性权重
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        # LayerNorm 默认作用于最后一维 d_model，即对单个变量的整条序列表征归一化
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        act_layer: nn.Module = nn.GELU() if activation == "gelu" else nn.ReLU()
        # 共享前馈网络：对每个变量词元独立进行非线性时序表征提取
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            act_layer,
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行变量维自注意力交互与共享 FFN 时序表征变换。

        Args:
            x: 变量词元张量，形状为 ``(batch, num_tokens, d_model)``。

        Returns:
            更新后的变量词元张量，形状为 ``(batch, num_tokens, d_model)``。
        """
        if self.use_attention:
            attn_out, _ = self.self_attn(x, x, x, need_weights=False)
            x = self.norm1(x + self.dropout(attn_out))
        if self.use_ffn:
            x = self.norm2(x + self.ffn(x))
        return x


class ITransformerForecaster(nn.Module):
    """仅编码器结构的 iTransformer 多变量时间序列预测模型。

    核心思想：将每个变量的整条历史序列 ``T`` 独立嵌入为一个 ``d_model`` 维的
    变量词元（无需位置编码），由自注意力捕捉变量间相关性，由共享 FFN 学习
    时间演变表征，最后通过线性投影直接输出未来 ``S`` 步预测。
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        d_model: int = 256,
        d_ff: int = 256,
        n_heads: int = 8,
        e_layers: int = 2,
        dropout: float = 0.1,
        activation: str = "gelu",
        use_norm: bool = True,
        use_time_features: bool = True,
        ablation_mode: str = "none",
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.use_norm = use_norm and ablation_mode != "no_norm"
        self.use_time_features = use_time_features

        # 线性嵌入层：把长度为 seq_len 的时间序列直接映射到 d_model 维
        # 时间先后顺序已隐式编码在权重位置中，因此不再需要位置编码
        self.value_embedding = nn.Linear(seq_len, d_model)
        self.embed_dropout = nn.Dropout(dropout)

        use_attn = ablation_mode != "no_attention"
        use_ffn = ablation_mode != "no_ffn"
        self.layers = nn.ModuleList(
            [
                InvertedEncoderLayer(
                    d_model=d_model,
                    d_ff=d_ff,
                    n_heads=n_heads,
                    dropout=dropout,
                    activation=activation,
                    use_attention=use_attn,
                    use_ffn=use_ffn,
                )
                for _ in range(e_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        # 线性投影层：将每个变量的深层表征直接映射为未来 pred_len 步预测
        self.projector = nn.Linear(d_model, pred_len, bias=True)

    def forward(
        self,
        x_enc: torch.Tensor,
        x_mark_enc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """根据历史观测窗口 ``x_enc`` 预测未来 ``pred_len`` 个时间步。

        Args:
            x_enc: 历史多变量序列，形状为 ``(batch, seq_len, num_variates)``。
            x_mark_enc: 可选时间戳协变量，形状为
                ``(batch, seq_len, num_time_features)``。

        Returns:
            未来预测序列，形状为 ``(batch, pred_len, num_variates)``。

        Raises:
            ValueError: 输入张量不是三维时抛出。
        """
        if x_enc.ndim != 3:
            raise ValueError(f"Expected 3D input (B, T, N), got {tuple(x_enc.shape)}")

        num_variates = x_enc.shape[2]
        x = x_enc

        if self.use_norm:
            # 非平稳实例归一化：对每个样本的每个变量沿时间维去均值除标准差，
            # 缓解训练集与测试集之间的分布漂移问题
            means = x.mean(dim=1, keepdim=True).detach()
            x = x - means
            stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x = x / stdev
        else:
            means = None
            stdev = None

        # 第一步（维度倒置）：(B, T, N) -> (B, N, T)，变量变为 Token 维度
        tokens = x.permute(0, 2, 1)
        if self.use_time_features and x_mark_enc is not None:
            # 将时间戳特征作为额外协变量词元拼接，辅助变量间注意力交互
            tokens = torch.cat([tokens, x_mark_enc.permute(0, 2, 1)], dim=1)

        # 第二步（词元嵌入与编码）：(B, N', T) -> (B, N', D)
        hidden = self.embed_dropout(self.value_embedding(tokens))
        for layer in self.layers:
            hidden = layer(hidden)
        hidden = self.final_norm(hidden)

        # 第三步（投影并转置还原）：只保留前 num_variates 个真实变量的预测
        out = self.projector(hidden).permute(0, 2, 1)[:, :, :num_variates]

        if means is not None and stdev is not None:
            # 反归一化：还原回输入窗口原有的均值与尺度
            out = out * stdev + means
        return out
