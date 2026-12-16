"""可复现性控制、日志配置与运行环境采集工具。"""

from __future__ import annotations

import logging
import os
import platform
import random
import subprocess
from typing import Any

import numpy as np
import torch


def configure_logging(level: int = logging.INFO) -> None:
    """配置统一时间戳格式的全局日志输出。

    Args:
        level: 标准日志级别，默认 ``logging.INFO``。
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )


def seed_everything(seed: int) -> None:
    """固定 Python、NumPy 与 PyTorch 的随机数种子以保证实验可复现。

    Args:
        seed: 非负整数随机种子。

    Raises:
        ValueError: 当 ``seed`` 为负数时抛出。
    """
    if seed < 0:
        raise ValueError(f"Seed must be non-negative, got {seed}")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # 某些 GPU 注意力算子在反向传播时无确定性实现，仅告警而不中断运行
    torch.use_deterministic_algorithms(True, warn_only=True)


def get_device(prefer_cuda: bool = True) -> torch.device:
    """选择模型训练与评估所用的计算设备。

    Args:
        prefer_cuda: 当存在可用 CUDA GPU 时是否优先使用 GPU。

    Returns:
        选中的 ``torch.device`` 对象。
    """
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def get_git_commit() -> str:
    """读取当前仓库的短 Git commit 哈希，无法获取时返回 ``'unknown'``。"""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def collect_env_info(device: torch.device) -> dict[str, Any]:
    """采集操作系统、Python、PyTorch、CUDA 与硬件信息，供实验审计追溯。

    Args:
        device: 当前使用的 PyTorch 计算设备。

    Returns:
        包含软硬件版本与 Git commit 的字典。
    """
    gpu_name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda" and torch.cuda.is_available()
        else "cpu"
    )
    return {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "none",
        "device": str(device),
        "gpu_name": gpu_name,
        "git_commit": get_git_commit(),
    }
