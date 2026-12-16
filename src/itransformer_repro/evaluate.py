"""独立权重评测模块，用于答辩现场复跑抽查与加噪声复测。"""

from __future__ import annotations

import logging
from pathlib import Path

import torch

from itransformer_repro.config import (
    DatasetConfig,
    ExperimentConfig,
    ModelConfig,
    OutputConfig,
    TrainingConfig,
)
from itransformer_repro.data import load_and_prepare_data
from itransformer_repro.models import build_model
from itransformer_repro.train import evaluate_loader
from itransformer_repro.utils import get_device

logger = logging.getLogger(__name__)


def evaluate_checkpoint(
    checkpoint_path: Path,
    split: str = "test",
    noise_std: float | None = None,
    prefer_cuda: bool = True,
) -> dict[str, float]:
    """加载已保存的最佳权重文件，并在指定划分上独立复测指标。

    Args:
        checkpoint_path: 由 ``run_experiment`` 保存的 ``.pt`` 权重文件路径。
        split: 待评测的数据集划分，取值为 ``'val'`` 或 ``'test'``。
        noise_std: 可选覆盖参数，向测试输入注入高斯噪声的标准差。
        prefer_cuda: 当 GPU 可用时是否使用 CUDA 加速推理。

    Returns:
        包含 ``mse``、``mae``、``rmse`` 与 ``inference_seconds`` 的字典。

    Raises:
        FileNotFoundError: 权重文件不存在。
        ValueError: ``split`` 不是 ``'val'`` 或 ``'test'``。
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if split not in {"val", "test"}:
        raise ValueError(f"Expected split in {{'val', 'test'}}, got '{split}'.")

    device = get_device(prefer_cuda=prefer_cuda)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    raw_cfg = ckpt["config"]
    config = ExperimentConfig(
        experiment_name=raw_cfg["experiment_name"],
        dataset=DatasetConfig(**raw_cfg["dataset"]),
        model=ModelConfig(**raw_cfg["model"]),
        training=TrainingConfig(**raw_cfg["training"]),
        output=OutputConfig(**raw_cfg["output"]),
    )
    eval_noise = noise_std if noise_std is not None else config.dataset.input_noise_std

    bundle = load_and_prepare_data(
        csv_path=Path(config.dataset.csv_path),
        split_protocol=config.dataset.split_protocol,
        target=config.dataset.target,
        seq_len=config.dataset.seq_len,
        pred_len=config.dataset.pred_len,
        batch_size=config.training.batch_size,
        scale=config.dataset.scale,
        num_workers=config.training.num_workers,
        test_noise_std=eval_noise,
        seed=config.training.seed,
    )
    model = build_model(
        config=config,
        num_variates=int(ckpt["num_variates"]),
        num_time_features=int(ckpt["num_time_features"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    loader = bundle.test_loader if split == "test" else bundle.val_loader
    metrics, elapsed = evaluate_loader(model, loader, device)
    metrics["inference_seconds"] = elapsed
    logger.info(
        "Evaluated %s on %s | MSE=%.4f | MAE=%.4f | %.3fs",
        checkpoint_path.name,
        split,
        metrics["mse"],
        metrics["mae"],
        elapsed,
    )
    return metrics
