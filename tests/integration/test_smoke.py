"""端到端集成冒烟测试（不依赖外部大数据，可在 CI CPU 环境数秒内跑完）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from itransformer_repro.config import (
    DatasetConfig,
    ExperimentConfig,
    ModelConfig,
    OutputConfig,
    TrainingConfig,
)
from itransformer_repro.data import generate_synthetic_csv
from itransformer_repro.evaluate import evaluate_checkpoint
from itransformer_repro.train import run_experiment


@pytest.mark.parametrize("model_name", ["itransformer", "transformer", "dlinear"])
def test_end_to_end_train_and_evaluate_smoke(
    tmp_path: Path,
    model_name: str,
) -> None:
    """验证三个模型在 1 轮训练、JSON 落盘、权重保存与独立复测全流程一致。"""
    csv_path = generate_synthetic_csv(
        tmp_path / "synthetic.csv", num_rows=220, num_variates=5, seed=42
    )
    cfg = ExperimentConfig(
        experiment_name=f"smoke_{model_name}",
        dataset=DatasetConfig(
            name="synthetic",
            csv_path=str(csv_path),
            split_protocol="custom",
            seq_len=24,
            pred_len=12,
        ),
        model=ModelConfig(
            name=model_name,
            d_model=16,
            d_ff=32,
            n_heads=4,
            e_layers=1,
            moving_avg=5,
        ),
        training=TrainingConfig(
            seed=2021,
            epochs=1,
            batch_size=16,
            learning_rate=1e-3,
            patience=2,
        ),
        output=OutputConfig(
            results_dir=str(tmp_path / "results"),
            checkpoint_dir=str(tmp_path / "checkpoints"),
        ),
    )

    summary = run_experiment(cfg, prefer_cuda=False)
    assert summary.result_path.exists()
    assert summary.checkpoint_path.exists()

    saved = json.loads(summary.result_path.read_text(encoding="utf-8"))
    assert saved["test_metrics"]["mse"] == pytest.approx(summary.test_metrics["mse"])

    # 验证独立加载最佳权重评测的结果与训练结束时记录完全一致
    re_eval = evaluate_checkpoint(
        summary.checkpoint_path, split="test", prefer_cuda=False
    )
    assert re_eval["mse"] == pytest.approx(summary.test_metrics["mse"], rel=1e-5)
