"""训练主循环、早停机制、耗时/显存统计与原始 JSON 结果落盘模块。"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from itransformer_repro.config import ExperimentConfig
from itransformer_repro.data import load_and_prepare_data
from itransformer_repro.metrics import compute_metrics
from itransformer_repro.models import build_model
from itransformer_repro.utils import collect_env_info, get_device, seed_everything

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RunSummary:
    """单次训练与测试运行完成后返回的结构化摘要。"""

    run_id: str
    result_path: Path
    checkpoint_path: Path
    test_metrics: dict[str, float]
    best_val_loss: float
    train_seconds: float
    inference_seconds: float
    peak_memory_mb: float
    num_parameters: int


def adjust_learning_rate(
    optimizer: torch.optim.Optimizer,
    epoch: int,
    base_lr: float,
    lradj: str,
) -> float:
    """按官方 iTransformer 协议调整学习率。

    Args:
        optimizer: 当前使用的 PyTorch 优化器。
        epoch: 从 1 开始的轮次编号。
        base_lr: 初始学习率。
        lradj: 调度策略（``'type1'`` 每轮衰减为上一轮的 0.5 倍；其余保持恒定）。

    Returns:
        调整后的学习率数值。
    """
    if lradj == "type1":
        new_lr = base_lr * (0.5 ** ((epoch - 1) // 1))
    else:
        new_lr = base_lr
    for group in optimizer.param_groups:
        group["lr"] = new_lr
    return new_lr


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> tuple[dict[str, float], float]:
    """在验证集或测试集 DataLoader 上执行完整推理并计算指标与耗时。

    Args:
        model: 待评估的时序预测模型。
        loader: 验证集或测试集 DataLoader。
        device: 推理计算设备。

    Returns:
        二元组 ``(指标字典, 推理耗时秒数)``。
    """
    model.eval()
    preds_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []

    if device.type == "cuda":
        # CUDA 执行为异步模式，计时前同步以确保推理耗时统计准确
        torch.cuda.synchronize(device)
    start = time.perf_counter()

    for seq_x, seq_y, seq_x_mark in loader:
        seq_x = seq_x.to(device)
        seq_x_mark = seq_x_mark.to(device)
        outputs = model(seq_x, seq_x_mark)
        preds_list.append(outputs.detach().cpu().numpy())
        targets_list.append(seq_y.numpy())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start

    preds = np.concatenate(preds_list, axis=0)
    targets = np.concatenate(targets_list, axis=0)
    return compute_metrics(preds, targets), elapsed


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """执行单个训练轮次，返回 ``(平均训练 MSE, 单步平均耗时 ms/iter)``。"""
    model.train()
    losses: list[float] = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()

    for seq_x, seq_y, seq_x_mark in loader:
        optimizer.zero_grad(set_to_none=True)
        seq_x = seq_x.to(device)
        seq_y = seq_y.to(device)
        seq_x_mark = seq_x_mark.to(device)

        preds = model(seq_x, seq_x_mark)
        loss = criterion(preds, seq_y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    ms_per_iter = (elapsed / max(len(losses), 1)) * 1000.0
    return float(np.mean(losses)), ms_per_iter


def make_run_id(config: ExperimentConfig) -> str:
    """根据数据集、模型、窗口长度、消融、噪声与种子生成唯一实验编号。"""
    noise_tag = (
        f"_noise{config.dataset.input_noise_std:.2f}"
        if config.dataset.input_noise_std > 0
        else ""
    )
    ablation_tag = (
        f"_abl-{config.model.ablation_mode}"
        if config.model.ablation_mode != "none"
        else ""
    )
    return (
        f"{config.dataset.name.lower()}_{config.model.name}"
        f"_L{config.dataset.seq_len}_H{config.dataset.pred_len}"
        f"{ablation_tag}{noise_tag}_seed{config.training.seed}"
    )


def run_experiment(
    config: ExperimentConfig,
    prefer_cuda: bool = True,
) -> RunSummary:
    """执行完整的训练、验证早停、最佳权重无偏测试评估与原始 JSON 落盘。

    Args:
        config: 通过校验的 ``ExperimentConfig`` 实验配置。
        prefer_cuda: 当 GPU 可用时是否使用 CUDA 加速。

    Returns:
        包含结果文件路径、权重路径与核心指标的 ``RunSummary``。
    """
    config.validate()
    seed_everything(config.training.seed)
    device = get_device(prefer_cuda=prefer_cuda)
    env_info = collect_env_info(device)

    run_id = make_run_id(config)
    logger.info("Starting run=%s on device=%s", run_id, env_info["gpu_name"])

    bundle = load_and_prepare_data(
        csv_path=Path(config.dataset.csv_path),
        split_protocol=config.dataset.split_protocol,
        target=config.dataset.target,
        seq_len=config.dataset.seq_len,
        pred_len=config.dataset.pred_len,
        batch_size=config.training.batch_size,
        scale=config.dataset.scale,
        num_workers=config.training.num_workers,
        test_noise_std=config.dataset.input_noise_std,
        seed=config.training.seed,
    )

    model = build_model(
        config=config,
        num_variates=bundle.num_variates,
        num_time_features=bundle.num_time_features,
    ).to(device)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.learning_rate)
    criterion = nn.MSELoss()

    checkpoint_dir = Path(config.output.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{run_id}.pt"

    if device.type == "cuda":
        # 重置峰值显存统计，确保不同模型的显存占用按同一口径公平比较
        torch.cuda.reset_peak_memory_stats(device)

    best_val_loss = float("inf")
    patience_counter = 0
    history: list[dict[str, Any]] = []
    train_start = time.perf_counter()

    for epoch in range(1, config.training.epochs + 1):
        train_loss, ms_per_iter = _train_one_epoch(
            model, bundle.train_loader, optimizer, criterion, device
        )
        val_metrics, _ = evaluate_loader(model, bundle.val_loader, device)
        val_loss = val_metrics["mse"]

        epoch_record = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_mse": train_loss,
            "val_mse": val_loss,
            "val_mae": val_metrics["mae"],
            "ms_per_iter": ms_per_iter,
        }
        history.append(epoch_record)
        logger.info(
            "Epoch %d/%d | train_mse=%.4f | val_mse=%.4f | val_mae=%.4f | %.1f ms/it",
            epoch,
            config.training.epochs,
            train_loss,
            val_loss,
            val_metrics["mae"],
            ms_per_iter,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # 仅依据验证集 MSE 保存最佳权重，测试集绝不参与早停和模型选择
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config.to_dict(),
                    "num_variates": bundle.num_variates,
                    "num_time_features": bundle.num_time_features,
                    "best_val_mse": best_val_loss,
                    "env_info": env_info,
                },
                checkpoint_path,
            )
        else:
            patience_counter += 1
            # 验证集连续 patience 轮无提升时提前停止，避免过拟合
            if patience_counter >= config.training.patience:
                logger.info("Early stopping triggered at epoch %d.", epoch)
                break

        adjust_learning_rate(
            optimizer,
            epoch=epoch + 1,
            base_lr=config.training.learning_rate,
            lradj=config.training.lradj,
        )

    train_seconds = time.perf_counter() - train_start
    peak_memory_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else 0.0
    )

    # 加载验证集最佳权重，在测试集上完成唯一一次无偏最终评测
    best_ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_metrics, inference_seconds = evaluate_loader(model, bundle.test_loader, device)
    logger.info(
        "Test result (%s) | MSE=%.4f | MAE=%.4f | RMSE=%.4f",
        run_id,
        test_metrics["mse"],
        test_metrics["mae"],
        test_metrics["rmse"],
    )

    results_dir = Path(config.output.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    result_path = results_dir / f"{run_id}.json"
    payload = {
        "run_id": run_id,
        "config": config.to_dict(),
        "env_info": env_info,
        "split_sizes": bundle.split_sizes,
        "num_variates": bundle.num_variates,
        "num_parameters": num_params,
        "best_val_mse": best_val_loss,
        "test_metrics": test_metrics,
        "efficiency": {
            "train_seconds": train_seconds,
            "inference_seconds": inference_seconds,
            "mean_ms_per_iter": float(np.mean([h["ms_per_iter"] for h in history])),
            "peak_memory_mb": peak_memory_mb,
        },
        "history": history,
    }
    result_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return RunSummary(
        run_id=run_id,
        result_path=result_path,
        checkpoint_path=checkpoint_path,
        test_metrics=test_metrics,
        best_val_loss=best_val_loss,
        train_seconds=train_seconds,
        inference_seconds=inference_seconds,
        peak_memory_mb=peak_memory_mb,
        num_parameters=num_params,
    )
