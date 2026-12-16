"""从 results/raw/*.json 原始日志自动汇总统计表并绘制全套科研图表的脚本。"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 使用无界面后端，确保在远程 SSH / CI 环境下也能稳定导出 PNG 图表
plt.switch_backend("agg")

MODEL_STYLES: dict[str, tuple[str, str]] = {
    "itransformer": ("o", "-"),
    "dlinear": ("s", "--"),
    "transformer": ("^", ":"),
}


def load_raw_results(raw_dir: Path) -> list[dict[str, Any]]:
    """读取 results/raw 目录下所有原始实验 JSON，禁止人工篡改数字。"""
    records: list[dict[str, Any]] = []
    for path in sorted(raw_dir.glob("*.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    return records


def summarize_records(records: list[dict[str, Any]]) -> pd.DataFrame:
    """按实验配置分组聚合多种子运行结果，计算均值与标准差。"""
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        ds = rec["config"]["dataset"]
        md = rec["config"]["model"]
        key = (
            ds["name"],
            md["name"],
            ds["seq_len"],
            ds["pred_len"],
            md["ablation_mode"],
            ds["input_noise_std"],
        )
        grouped[key].append(rec)

    rows: list[dict[str, Any]] = []
    for key, items in sorted(grouped.items()):
        ds_name, model_name, seq_len, pred_len, ablation, noise_std = key
        mses = [item["test_metrics"]["mse"] for item in items]
        maes = [item["test_metrics"]["mae"] for item in items]
        times = [item["efficiency"]["train_seconds"] for item in items]
        ms_iters = [item["efficiency"]["mean_ms_per_iter"] for item in items]
        mems = [item["efficiency"]["peak_memory_mb"] for item in items]
        rows.append(
            {
                "dataset": ds_name,
                "model": model_name,
                "seq_len": seq_len,
                "pred_len": pred_len,
                "ablation": ablation,
                "noise_std": noise_std,
                "n_seeds": len(items),
                "mse_mean": float(np.mean(mses)),
                "mse_std": float(np.std(mses, ddof=0)),
                "mae_mean": float(np.mean(maes)),
                "mae_std": float(np.std(maes, ddof=0)),
                "train_sec_mean": float(np.mean(times)),
                "ms_per_iter_mean": float(np.mean(ms_iters)),
                "peak_mem_mb": float(np.mean(mems)),
            }
        )
    return pd.DataFrame(rows)


def plot_main_comparison(df: pd.DataFrame, out_dir: Path) -> None:
    """绘制图 1：主实验双数据集对照图（L=96, H={96,192}，带多种子误差条）。"""
    sub = df[
        (df["seq_len"] == 96)
        & (df["ablation"] == "none")
        & (df["noise_std"] == 0)
        & (df["dataset"] != "synthetic")
    ]
    if sub.empty:
        return
    datasets = sorted(sub["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.5 * len(datasets), 4.2))
    if len(datasets) == 1:
        axes = [axes]

    for ax, ds_name in zip(axes, datasets, strict=True):
        ds_sub = sub[sub["dataset"] == ds_name]
        for model_name in sorted(ds_sub["model"].unique()):
            m_sub = ds_sub[ds_sub["model"] == model_name].sort_values("pred_len")
            marker, ls = MODEL_STYLES.get(model_name, ("o", "-"))
            ax.errorbar(
                m_sub["pred_len"],
                m_sub["mse_mean"],
                yerr=m_sub["mse_std"],
                marker=marker,
                linestyle=ls,
                capsize=4,
                linewidth=2,
                label=model_name,
            )
        ax.set_title(f"{ds_name} (Lookback L=96)")
        ax.set_xlabel("Prediction Length H")
        ax.set_ylabel("Test MSE (lower is better)")
        ax.set_xticks(sorted(ds_sub["pred_len"].unique()))
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_main_comparison.png", dpi=200)
    plt.close(fig)


def plot_lookback_sensitivity(df: pd.DataFrame, out_dir: Path) -> None:
    """绘制图 2（E4-1）：历史回看窗口长度 L 敏感性曲线（固定 H=96）。"""
    sub = df[
        (df["pred_len"] == 96)
        & (df["ablation"] == "none")
        & (df["noise_std"] == 0)
        & (df["dataset"] != "synthetic")
    ]
    # 仅保留至少包含 2 个不同 seq_len 的数据集用于绘制回看长度曲线
    valid_ds = [
        ds for ds, grp in sub.groupby("dataset") if grp["seq_len"].nunique() >= 2
    ]
    if not valid_ds:
        return
    fig, axes = plt.subplots(1, len(valid_ds), figsize=(5.5 * len(valid_ds), 4.2))
    if len(valid_ds) == 1:
        axes = [axes]

    for ax, ds_name in zip(axes, sorted(valid_ds), strict=True):
        ds_sub = sub[sub["dataset"] == ds_name]
        for model_name in sorted(ds_sub["model"].unique()):
            m_sub = ds_sub[ds_sub["model"] == model_name].sort_values("seq_len")
            if len(m_sub) < 2:
                continue
            marker, ls = MODEL_STYLES.get(model_name, ("o", "-"))
            ax.errorbar(
                m_sub["seq_len"],
                m_sub["mse_mean"],
                yerr=m_sub["mse_std"],
                marker=marker,
                linestyle=ls,
                capsize=4,
                linewidth=2,
                label=model_name,
            )
        ax.set_title(f"{ds_name} Lookback Sensitivity (H=96)")
        ax.set_xlabel("Lookback Length L")
        ax.set_ylabel("Test MSE (lower is better)")
        ax.set_xticks(sorted(ds_sub["seq_len"].unique()))
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_lookback_sensitivity.png", dpi=200)
    plt.close(fig)


def plot_ablation_and_efficiency(df: pd.DataFrame, out_dir: Path) -> None:
    """绘制图 3（E4-2）：iTransformer 组件消融对比与同硬件显存/耗时效率图。"""
    abl_sub = df[
        (df["model"] == "itransformer")
        & (df["seq_len"] == 96)
        & (df["pred_len"] == 96)
        & (df["noise_std"] == 0)
        & (df["dataset"] != "synthetic")
    ]
    abl_ds = [
        ds for ds, grp in abl_sub.groupby("dataset") if grp["ablation"].nunique() >= 2
    ]
    if abl_ds:
        fig, axes = plt.subplots(1, len(abl_ds), figsize=(5.5 * len(abl_ds), 4.2))
        if len(abl_ds) == 1:
            axes = [axes]
        order = ["none", "no_attention", "no_ffn", "no_norm"]
        for ax, ds_name in zip(axes, sorted(abl_ds), strict=True):
            ds_sub = abl_sub[abl_sub["dataset"] == ds_name].copy()
            ds_sub["ord"] = ds_sub["ablation"].map({k: i for i, k in enumerate(order)})
            ds_sub = ds_sub.sort_values("ord")
            ax.bar(
                ds_sub["ablation"],
                ds_sub["mse_mean"],
                yerr=ds_sub["mse_std"],
                capsize=4,
                alpha=0.85,
            )
            ax.set_title(f"{ds_name} Ablation Study (L=96, H=96)")
            ax.set_xlabel("Variant")
            ax.set_ylabel("Test MSE (lower is better)")
            ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(out_dir / "fig3_ablation.png", dpi=200)
        plt.close(fig)

    # 效率对比图（Weather 与 ETTh1 在 L=96, H=96 的单步耗时与峰值显存）
    eff_sub = df[
        (df["seq_len"] == 96)
        & (df["pred_len"] == 96)
        & (df["ablation"] == "none")
        & (df["noise_std"] == 0)
        & (df["dataset"] != "synthetic")
    ]
    if not eff_sub.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
        labels = [f"{r.dataset}\n{r.model}" for r in eff_sub.itertuples()]
        ax1.bar(labels, eff_sub["ms_per_iter_mean"], alpha=0.85)
        ax1.set_title("Training Speed (L=96, H=96)")
        ax1.set_ylabel("ms / iter (lower is faster)")
        ax1.tick_params(axis="x", rotation=25)
        ax1.grid(True, axis="y", linestyle="--", alpha=0.4)

        ax2.bar(labels, eff_sub["peak_mem_mb"], color="tab:orange", alpha=0.85)
        ax2.set_title("Peak GPU Memory (L=96, H=96)")
        ax2.set_ylabel("Peak Memory (MB, lower is better)")
        ax2.tick_params(axis="x", rotation=25)
        ax2.grid(True, axis="y", linestyle="--", alpha=0.4)

        fig.tight_layout()
        fig.savefig(out_dir / "fig3_efficiency.png", dpi=200)
        plt.close(fig)


def plot_noise_robustness(df: pd.DataFrame, out_dir: Path) -> None:
    """绘制图 4（E5 可选扩展）：测试输入高斯噪声鲁棒性曲线。"""
    sub = df[
        (df["seq_len"] == 96)
        & (df["pred_len"] == 96)
        & (df["ablation"] == "none")
        & (df["dataset"] != "synthetic")
    ]
    valid_ds = [
        ds for ds, grp in sub.groupby("dataset") if grp["noise_std"].nunique() >= 2
    ]
    if not valid_ds:
        return
    fig, axes = plt.subplots(1, len(valid_ds), figsize=(5.5 * len(valid_ds), 4.2))
    if len(valid_ds) == 1:
        axes = [axes]

    for ax, ds_name in zip(axes, sorted(valid_ds), strict=True):
        ds_sub = sub[sub["dataset"] == ds_name]
        for model_name in sorted(ds_sub["model"].unique()):
            m_sub = ds_sub[ds_sub["model"] == model_name].sort_values("noise_std")
            if len(m_sub) < 2:
                continue
            marker, ls = MODEL_STYLES.get(model_name, ("o", "-"))
            ax.errorbar(
                m_sub["noise_std"],
                m_sub["mse_mean"],
                yerr=m_sub["mse_std"],
                marker=marker,
                linestyle=ls,
                capsize=4,
                linewidth=2,
                label=model_name,
            )
        ax.set_title(f"{ds_name} Noise Robustness (L=96, H=96)")
        ax.set_xlabel("Input Gaussian Noise Std (sigma)")
        ax.set_ylabel("Test MSE (lower is better)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_noise_robustness.png", dpi=200)
    plt.close(fig)


def main() -> None:
    """从原始 JSON 汇总生成 CSV 统计表与全套报告图表。"""
    parser = argparse.ArgumentParser(
        description="从 results/raw/*.json 自动生成统计汇总 CSV 与图表。"
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--fig-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    records = load_raw_results(args.raw_dir)
    if not records:
        print(f"No JSON result files found in {args.raw_dir}.")
        return

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    summary_df = summarize_records(records)
    summary_csv = args.fig_dir / "summary_metrics.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"Saved summary table ({len(summary_df)} rows) to {summary_csv}")

    plot_main_comparison(summary_df, args.fig_dir)
    plot_lookback_sensitivity(summary_df, args.fig_dir)
    plot_ablation_and_efficiency(summary_df, args.fig_dir)
    plot_noise_robustness(summary_df, args.fig_dir)
    print(f"Saved figures to {args.fig_dir}")


if __name__ == "__main__":
    main()
