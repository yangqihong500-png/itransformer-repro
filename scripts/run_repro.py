"""一键调度下载、冒烟、主实验、深入分析（E4）、扩展（E5）与自动出图的脚本。"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence

SEEDS: tuple[int, ...] = (2021, 2022, 2023)


def _run(cmd: Sequence[str], dry_run: bool = False) -> None:
    """执行或打印单条复现命令。"""
    print("[RUN]", " ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def build_commands(stage: str) -> list[list[str]]:
    """按实验阶段构建完整复跑命令序列，避免手工复制粘贴参数。"""
    py = sys.executable
    cmds: list[list[str]] = []

    if stage in {"smoke", "all"}:
        cmds.append(
            [
                py,
                "-m",
                "itransformer_repro.cli",
                "smoke",
                "--config",
                "configs/smoke.yaml",
            ]
        )

    if stage in {"download", "all"}:
        cmds.append([py, "scripts/download_data.py", "--datasets", "ETTh1", "Weather"])

    if stage in {"etth1", "main", "all"}:
        for cfg in ("configs/etth1_h96.yaml", "configs/etth1_h192.yaml"):
            for model in ("itransformer", "dlinear", "transformer"):
                for seed in SEEDS:
                    cmds.append(
                        [
                            py,
                            "-m",
                            "itransformer_repro.cli",
                            "train",
                            "--config",
                            cfg,
                            "--model",
                            model,
                            "--seed",
                            str(seed),
                        ]
                    )

    if stage in {"weather", "main", "all"}:
        for cfg in ("configs/weather_h96.yaml", "configs/weather_h192.yaml"):
            for model in ("itransformer", "dlinear", "transformer"):
                for seed in SEEDS:
                    cmds.append(
                        [
                            py,
                            "-m",
                            "itransformer_repro.cli",
                            "train",
                            "--config",
                            cfg,
                            "--model",
                            model,
                            "--seed",
                            str(seed),
                        ]
                    )

    if stage in {"e4", "all"}:
        for model in ("itransformer", "transformer"):
            for seq_len in (48, 192):
                for seed in SEEDS:
                    cmds.append(
                        [
                            py,
                            "-m",
                            "itransformer_repro.cli",
                            "train",
                            "--config",
                            "configs/etth1_h96.yaml",
                            "--model",
                            model,
                            "--seq-len",
                            str(seq_len),
                            "--seed",
                            str(seed),
                        ]
                    )
        for ablation in ("no_attention", "no_ffn", "no_norm"):
            for seed in SEEDS:
                cmds.append(
                    [
                        py,
                        "-m",
                        "itransformer_repro.cli",
                        "train",
                        "--config",
                        "configs/etth1_h96.yaml",
                        "--model",
                        "itransformer",
                        "--ablation",
                        ablation,
                        "--seed",
                        str(seed),
                    ]
                )

    if stage in {"e5", "all"}:
        for model in ("itransformer", "dlinear"):
            for noise_std in ("0.1", "0.2", "0.4"):
                for seed in SEEDS:
                    cmds.append(
                        [
                            py,
                            "-m",
                            "itransformer_repro.cli",
                            "train",
                            "--config",
                            "configs/etth1_h96.yaml",
                            "--model",
                            model,
                            "--noise-std",
                            noise_std,
                            "--seed",
                            str(seed),
                        ]
                    )

    if stage in {"figures", "all"}:
        cmds.append(
            [
                py,
                "scripts/make_figures.py",
                "--raw-dir",
                "results/raw",
                "--fig-dir",
                "results/figures",
            ]
        )

    return cmds


def main() -> None:
    """命令行入口：支持分阶段执行或预览复现命令。"""
    parser = argparse.ArgumentParser(
        description="一键运行或预览 iTransformer 复现实验流程。"
    )
    parser.add_argument(
        "--stage",
        choices=[
            "smoke",
            "download",
            "etth1",
            "weather",
            "main",
            "e4",
            "e5",
            "figures",
            "all",
        ],
        default="smoke",
        help="要运行的实验阶段（默认 smoke 冒烟测试）。",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅打印将执行的命令，不实际运行。",
    )
    args = parser.parse_args()
    for cmd in build_commands(args.stage):
        _run(cmd, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
