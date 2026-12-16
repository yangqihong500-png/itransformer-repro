"""iTransformer、原生 Transformer 与 DLinear 模型单元测试。"""

from __future__ import annotations

import pytest
import torch

from itransformer_repro.models.dlinear import DLinearForecaster
from itransformer_repro.models.itransformer import ITransformerForecaster
from itransformer_repro.models.transformer import VanillaTransformerForecaster


@pytest.mark.parametrize("ablation_mode", ["none", "no_attention", "no_ffn", "no_norm"])
def test_itransformer_output_shape_and_gradients(ablation_mode: str) -> None:
    """核验完整模型及三种消融变体的前向输出形状与反向梯度回传正常。"""
    model = ITransformerForecaster(
        seq_len=24,
        pred_len=12,
        d_model=32,
        d_ff=64,
        n_heads=4,
        e_layers=2,
        ablation_mode=ablation_mode,
    )
    x = torch.randn(4, 24, 7)
    x_mark = torch.randn(4, 24, 4)
    out = model(x, x_mark)
    assert out.shape == (4, 12, 7)
    out.sum().backward()
    assert model.projector.weight.grad is not None


def test_itransformer_supports_variable_variate_count() -> None:
    """核验论文特性：倒置注意力天然支持在推理时输入任意数量的变量。"""
    model = ITransformerForecaster(
        seq_len=24, pred_len=12, d_model=32, d_ff=64, n_heads=4, e_layers=1
    )
    out_small = model(torch.randn(2, 24, 5), None)
    out_large = model(torch.randn(2, 24, 13), None)
    assert out_small.shape == (2, 12, 5)
    assert out_large.shape == (2, 12, 13)


def test_vanilla_transformer_and_dlinear_shapes() -> None:
    """核验两个对照基线的输入输出张量形状与主方法完全一致。"""
    x = torch.randn(4, 24, 7)
    x_mark = torch.randn(4, 24, 4)

    tf_model = VanillaTransformerForecaster(
        seq_len=24, pred_len=12, num_variates=7, d_model=32, d_ff=64, n_heads=4
    )
    dlinear = DLinearForecaster(seq_len=24, pred_len=12, moving_avg=5)

    assert tf_model(x, x_mark).shape == (4, 12, 7)
    assert dlinear(x, x_mark).shape == (4, 12, 7)


def test_models_reject_invalid_input_rank() -> None:
    """输入非三维张量时必须显式报错。"""
    model = ITransformerForecaster(seq_len=24, pred_len=12, d_model=16, n_heads=4)
    with pytest.raises(ValueError, match="Expected 3D input"):
        model(torch.randn(24, 7))
