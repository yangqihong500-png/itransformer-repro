"""从 results/raw/*.json 原始日志自动汇总统计表并绘制科研图表的脚本。"""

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
                "peak_mem_mb": float(np.mean(mems)),
            }
        )
    return pd.DataFrame(rows)


def plot_main_comparison(df: pd.DataFrame, out_dir: Path) -> None:
    """绘制主对比折线图（带多种子误差条、不同标记形状区分各模型）。"""
    sub = df[
        (df["seq_len"] == 96) & (df["ablation"] == "none") & (df["noise_std"] == 0)
    ]
    if sub.empty:
        return
    datasets = sorted(sub["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.5 * len(datasets), 4.2))
    if len(datasets) == 1:
        axes = [axes]

    markers = {"itransformer": "o", "dlinear": "s", "transformer": "^"}
    for ax, ds_name in zip(axes, datasets, strict=True):
        ds_sub = sub[sub["dataset"] == ds_name]
        for model_name in sorted(ds_sub["model"].unique()):
            m_sub = ds_sub[ds_sub["model"] == model_name].sort_values("pred_len")
            ax.errorbar(
                m_sub["pred_len"],
                m_sub["mse_mean"],
                yerr=m_sub["mse_std"],
                marker=markers.get(model_name, "o"),
                capsize=4,
                linewidth=2,
                label=model_name,
            )
        ax.set_title(f"{ds_name} (Lookback L=96)")
        ax.set_xlabel("Prediction Length H")
        ax.set_ylabel("Test MSE (lower is better)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_main_comparison.png", dpi=200)
    plt.close(fig)


def main() -> None:
    """从原始 JSON 汇总生成 CSV 统计表与报告主图。"""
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
    print(f"Saved figures to {args.fig_dir}")


if __name__ == "__main__":
    main()
