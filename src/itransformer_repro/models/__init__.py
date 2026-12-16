"""时序预测模型注册表与统一工厂函数。"""

from __future__ import annotations

import torch.nn as nn

from itransformer_repro.config import ExperimentConfig
from itransformer_repro.models.dlinear import DLinearForecaster
from itransformer_repro.models.itransformer import ITransformerForecaster
from itransformer_repro.models.transformer import VanillaTransformerForecaster


def build_model(
    config: ExperimentConfig,
    num_variates: int,
    num_time_features: int,
) -> nn.Module:
    """根据强类型实验配置构建对应的时序预测模型。

    Args:
        config: 完整实验配置对象。
        num_variates: 多变量时间序列的变量数 ``N``。
        num_time_features: 日历时间协变量通道数（通常为 4）。

    Returns:
        初始化完成的 ``nn.Module`` 模型实例。

    Raises:
        ValueError: 模型名称未在注册表中时抛出。
    """
    name = config.model.name
    if name == "itransformer":
        return ITransformerForecaster(
            seq_len=config.dataset.seq_len,
            pred_len=config.dataset.pred_len,
            d_model=config.model.d_model,
            d_ff=config.model.d_ff,
            n_heads=config.model.n_heads,
            e_layers=config.model.e_layers,
            dropout=config.model.dropout,
            activation=config.model.activation,
            use_norm=config.model.use_norm,
            use_time_features=config.dataset.use_time_features,
            ablation_mode=config.model.ablation_mode,
        )
    if name == "transformer":
        return VanillaTransformerForecaster(
            seq_len=config.dataset.seq_len,
            pred_len=config.dataset.pred_len,
            num_variates=num_variates,
            num_time_features=(
                num_time_features if config.dataset.use_time_features else 0
            ),
            d_model=config.model.d_model,
            d_ff=config.model.d_ff,
            n_heads=config.model.n_heads,
            e_layers=config.model.e_layers,
            dropout=config.model.dropout,
            activation=config.model.activation,
        )
    if name == "dlinear":
        return DLinearForecaster(
            seq_len=config.dataset.seq_len,
            pred_len=config.dataset.pred_len,
            moving_avg=config.model.moving_avg,
        )
    raise ValueError(f"Unknown model name: {name}")
