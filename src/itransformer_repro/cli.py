"""项目命令行入口，提供 train / evaluate / smoke 三个子命令。"""

from __future__ import annotations

import argparse
from pathlib import Path

from itransformer_repro.config import ExperimentConfig
from itransformer_repro.data import generate_synthetic_csv
from itransformer_repro.evaluate import evaluate_checkpoint
from itransformer_repro.train import run_experiment
from itransformer_repro.utils import configure_logging


def build_parser() -> argparse.ArgumentParser:
    """构建支持 ``--help`` 说明的命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="python -m itransformer_repro.cli",
        description="iTransformer 多变量时序预测复现命令行工具。",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_p = subparsers.add_parser("train", help="按配置文件训练并评测模型。")
    train_p.add_argument(
        "--config", type=Path, required=True, help="YAML 配置文件路径。"
    )
    train_p.add_argument("--seed", type=int, default=None, help="覆盖随机种子。")
    train_p.add_argument(
        "--model",
        type=str,
        default=None,
        choices=["itransformer", "transformer", "dlinear"],
        help="覆盖模型名称。",
    )
    train_p.add_argument(
        "--seq-len", type=int, default=None, help="覆盖历史回看窗口长度 T。"
    )
    train_p.add_argument(
        "--pred-len", type=int, default=None, help="覆盖未来预测长度 S。"
    )
    train_p.add_argument("--epochs", type=int, default=None, help="覆盖最大训练轮次。")
    train_p.add_argument(
        "--ablation",
        type=str,
        default=None,
        choices=["none", "no_attention", "no_ffn", "no_norm"],
        help="覆盖 iTransformer 消融实验模式。",
    )
    train_p.add_argument(
        "--noise-std",
        type=float,
        default=None,
        help="向测试输入注入高斯噪声的标准差（E5 鲁棒性扩展用）。",
    )
    train_p.add_argument(
        "--cpu", action="store_true", help="即使存在 GPU 也强制使用 CPU 运行。"
    )

    eval_p = subparsers.add_parser("evaluate", help="独立评测已保存的最佳权重。")
    eval_p.add_argument(
        "--checkpoint", type=Path, required=True, help="已保存的 .pt 权重路径。"
    )
    eval_p.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["val", "test"],
        help="评测的数据划分（val 或 test）。",
    )
    eval_p.add_argument(
        "--noise-std",
        type=float,
        default=None,
        help="覆盖测试集输入的高斯噪声标准差。",
    )
    eval_p.add_argument("--cpu", action="store_true", help="强制使用 CPU 推理。")

    smoke_p = subparsers.add_parser(
        "smoke", help="生成小规模合成数据并执行端到端冒烟测试。"
    )
    smoke_p.add_argument(
        "--config",
        type=Path,
        default=Path("configs/smoke.yaml"),
        help="冒烟测试配置文件路径。",
    )
    smoke_p.add_argument("--cpu", action="store_true", help="强制使用 CPU 运行。")
    return parser


def main(argv: list[str] | None = None) -> None:
    """解析命令行参数并分发执行对应子命令。"""
    configure_logging()
    args = build_parser().parse_args(argv)

    if args.command == "train":
        cfg = ExperimentConfig.from_yaml(args.config)
        if args.seed is not None:
            cfg.training.seed = args.seed
        if args.model is not None:
            cfg.model.name = args.model
        if args.seq_len is not None:
            cfg.dataset.seq_len = args.seq_len
        if args.pred_len is not None:
            cfg.dataset.pred_len = args.pred_len
        if args.epochs is not None:
            cfg.training.epochs = args.epochs
        if args.ablation is not None:
            cfg.model.ablation_mode = args.ablation
        if args.noise_std is not None:
            cfg.dataset.input_noise_std = args.noise_std
        summary = run_experiment(cfg, prefer_cuda=not args.cpu)
        print(
            f"[{summary.run_id}] test_mse={summary.test_metrics['mse']:.4f} "
            f"test_mae={summary.test_metrics['mae']:.4f} "
            f"saved={summary.result_path}"
        )
        return

    if args.command == "evaluate":
        metrics = evaluate_checkpoint(
            checkpoint_path=args.checkpoint,
            split=args.split,
            noise_std=args.noise_std,
            prefer_cuda=not args.cpu,
        )
        print(
            f"[{args.checkpoint.name}] split={args.split} "
            f"mse={metrics['mse']:.4f} mae={metrics['mae']:.4f}"
        )
        return

    if args.command == "smoke":
        cfg = ExperimentConfig.from_yaml(args.config)
        csv_path = Path(cfg.dataset.csv_path)
        generate_synthetic_csv(csv_path, num_rows=320, num_variates=7, seed=42)
        summary = run_experiment(cfg, prefer_cuda=not args.cpu)
        print(
            f"[SMOKE OK] {summary.run_id} | mse={summary.test_metrics['mse']:.4f} "
            f"mae={summary.test_metrics['mae']:.4f} "
            f"peak_mem={summary.peak_memory_mb:.1f}MB"
        )


if __name__ == "__main__":
    main()
