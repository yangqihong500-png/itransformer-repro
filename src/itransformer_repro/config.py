"""强类型实验配置定义与 YAML 加载校验器。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

VALID_MODELS = {"itransformer", "transformer", "dlinear"}
VALID_PROTOCOLS = {"etth", "ettm", "custom"}
VALID_ABLATIONS = {"none", "no_attention", "no_ffn", "no_norm"}


@dataclass(slots=True)
class DatasetConfig:
    """数据集路径、时间划分协议与滑动窗口参数。"""

    name: str
    csv_path: str
    split_protocol: str = "custom"
    target: str = "OT"
    freq: str = "h"
    scale: bool = True
    use_time_features: bool = True
    seq_len: int = 96
    pred_len: int = 96
    input_noise_std: float = 0.0


@dataclass(slots=True)
class ModelConfig:
    """时序预测模型的网络结构超参数。"""

    name: str = "itransformer"
    d_model: int = 256
    d_ff: int = 256
    n_heads: int = 8
    e_layers: int = 2
    dropout: float = 0.1
    activation: str = "gelu"
    use_norm: bool = True
    ablation_mode: str = "none"
    moving_avg: int = 25


@dataclass(slots=True)
class TrainingConfig:
    """优化器、随机种子与早停训练参数。"""

    seed: int = 2021
    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 1e-4
    patience: int = 3
    lradj: str = "type1"
    num_workers: int = 0


@dataclass(slots=True)
class OutputConfig:
    """原始结果日志与模型权重的相对输出目录。"""

    results_dir: str = "results/raw"
    checkpoint_dir: str = "artifacts/checkpoints"


@dataclass(slots=True)
class ExperimentConfig:
    """顶层完整实验配置（单一事实来源，避免超参数散落为魔法数字）。"""

    experiment_name: str
    dataset: DatasetConfig
    model: ModelConfig
    training: TrainingConfig
    output: OutputConfig

    def validate(self) -> None:
        """校验配置合法性，避免非法参数带病训练。

        Raises:
            ValueError: 当模型名、划分协议、消融模式或数值范围不合法时抛出。
        """
        if self.model.name not in VALID_MODELS:
            raise ValueError(
                f"Unsupported model '{self.model.name}'. Choose from {VALID_MODELS}."
            )
        if self.dataset.split_protocol not in VALID_PROTOCOLS:
            raise ValueError(
                f"Unsupported split_protocol '{self.dataset.split_protocol}'. "
                f"Choose from {VALID_PROTOCOLS}."
            )
        if self.model.ablation_mode not in VALID_ABLATIONS:
            raise ValueError(
                f"Unsupported ablation_mode '{self.model.ablation_mode}'. "
                f"Choose from {VALID_ABLATIONS}."
            )
        if self.dataset.seq_len <= 0 or self.dataset.pred_len <= 0:
            raise ValueError("seq_len and pred_len must be positive integers.")
        if self.dataset.input_noise_std < 0:
            raise ValueError("input_noise_std must be non-negative.")
        if self.model.d_model % self.model.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        if self.training.epochs <= 0 or self.training.batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive integers.")
        if self.training.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")

    def to_dict(self) -> dict[str, Any]:
        """将配置对象序列化为普通字典，用于落盘到原始 JSON 日志。"""
        return asdict(self)

    @classmethod
    def from_yaml(cls, path: Path) -> ExperimentConfig:
        """从 YAML 文件加载并校验实验配置。

        Args:
            path: YAML 配置文件的相对路径。

        Returns:
            通过校验的 ``ExperimentConfig`` 实例。

        Raises:
            FileNotFoundError: 配置文件不存在。
            ValueError: YAML 结构不是字典或配置项校验失败。
        """
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected mapping in config file: {path}")
        config = cls(
            experiment_name=str(raw.get("experiment_name", path.stem)),
            dataset=DatasetConfig(**raw["dataset"]),
            model=ModelConfig(**raw["model"]),
            training=TrainingConfig(**raw["training"]),
            output=OutputConfig(**raw.get("output", {})),
        )
        config.validate()
        return config
