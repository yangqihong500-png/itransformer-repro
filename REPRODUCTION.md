# 复现卡（REPRODUCTION.md）

## 1. 目标论文与官方代码版本

- **目标论文**：Yong Liu, Tengge Hu, Haoran Zhang, Haixu Wu, Shiyu Wang, Lintao Ma, Mingsheng Long. *iTransformer: Inverted Transformers Are Effective for Time Series Forecasting*. ICLR 2024 (Spotlight).
  - OpenReview：`https://openreview.net/forum?id=JePfAI8fah`
  - arXiv DOI：`10.48550/arXiv.2310.06625`
- **官方代码基线**：`https://github.com/thuml/iTransformer`（MIT License，commit `c2426e68ca13f74aaec08045c5c724d8ad328124`，2025-07-17）
- **本项目仓库与版本**：`https://github.com/yangqihong500-png/itransformer-repro`（冻结标签 `v1.0.0`）

## 2. 公开数据与防泄漏协议

- **ETTh1**：17,420 × 8（7 变量，小时级），源自 `https://github.com/zhouhaoyi/ETDataset`（Apache-2.0），官方 12/4/4 月时间顺序划分。
- **Weather**：52,696 × 22（21 变量，10 分钟级），源自德国马普生物地球化学研究所（`https://www.bgc-jena.mpg.de/wetter/`，学术研究使用），官方 7:1:2 时间顺序划分（SHA-256 前缀 `34ee981d`）。
- **标准化与评价口径**：`StandardScaler` 严格仅在训练集区间拟合，并在标准化尺度上计算 MSE / MAE / RMSE。

## 3. 核心复现目标

在 `ETTh1` 与 `Weather` 的官方时间顺序划分上，固定历史输入窗口 $L=96$、预测长度 $H \in \{96, 192\}$ 与 3 个固定随机种子（`2021, 2022, 2023`），公平对比主方法 `iTransformer` 与原生时间词元 `Transformer`、轻量分解模型 `DLinear`（累计 76 次 GPU 实验），检验维度倒置对预测精度与资源效率的改善效果，并进一步开展历史窗口敏感性（$L \in \{48, 96, 192\}$）、核心组件消融（`no_attention` / `no_ffn` / `no_norm`）、同硬件效率及输入高斯噪声鲁棒性（$\sigma \in \{0.0, 0.1, 0.2, 0.4\}$）扩展实验。

## 4. 与原论文 / 官方仓库的主要差异

| 差异项 | 原论文 / 官方设置 | 本项目设置 | 原因与影响 |
| :--- | :--- | :--- | :--- |
| 工程结构 | 根目录科研脚本，无测试 | 重构至 `src/itransformer_repro/` 并配 19 项 `pytest` 与 `ruff` | 满足课程工程与可测试性规范；`iTransformer` 误差偏差仅 `+0.002~0.005` |
| 原生 `Transformer` 基线 | Encoder-Decoder（零填充解码器） | 仅编码器时间投影结构（与 `iTransformer` 同规模对齐） | 控制变量更严格；虽基线更强（Weather `0.334 vs 0.395`），倒置仍降误差约 50% |
| `DLinear` 学习率 | 按各自论文独立调优 | 与主方法统一采用 `lr=1e-4` + `type1` 衰减 | 遵守公平调参预算；Weather 精确对齐（`0.1965 vs 0.196`），ETTh1 略高 `+0.015~0.018` |
| 范围与硬件 | 7 数据集 × 4 长度，P100 16GB | `ETTh1` + `Weather` × `{96, 192}`，RTX 4050 6GB，全 3 种子 | 满足 6GB 显存与 30 学时约束，完整覆盖低维/中维适用边界 |

## 5. 关键复跑命令摘要

```bash
# 1. 创建环境并安装（Python 3.11，完整硬件与依赖快照见 requirements.txt）
python -m pip install -e ".[dev]"

# 2. 质量门禁与 19 项单元/集成测试（约 10 秒）
ruff check . && ruff format --check . && pytest -q

# 3. 5 秒端到端冒烟测试（无需下载大数据集）
python -m itransformer_repro.cli smoke --config configs/smoke.yaml

# 4. 下载并校验公开数据集 ETTh1 与 Weather（约 10~30 秒）
python scripts/download_data.py --datasets ETTh1 Weather

# 5. 运行代表性正式训练（ETTh1 约 30 秒，Weather 约 2 分钟）
python -m itransformer_repro.cli train --config configs/etth1_h96.yaml --model itransformer --seed 2021
python -m itransformer_repro.cli train --config configs/weather_h96.yaml --model itransformer --seed 2021

# 6. 一键分阶段复跑或预览全部实验命令（避免手工复制粘贴参数）
python scripts/run_repro.py --stage all --dry-run

# 7. 从 results/raw/ 中 76 份原始 JSON 一键重绘全部图表（约 3 秒）
python scripts/make_figures.py --raw-dir results/raw --fig-dir results/figures
```
