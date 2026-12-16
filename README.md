# itransformer-repro

面向《数据分析与数据挖掘实践》课程的 **iTransformer (ICLR 2024)** 论文可复现工程实现与对照实验仓库。

- **原论文**：Yong Liu, Tengge Hu, Haoran Zhang, Haixu Wu, Shiyu Wang, Lintao Ma, Mingsheng Long. *iTransformer: Inverted Transformers Are Effective for Time Series Forecasting*. ICLR 2024 (Spotlight). OpenReview: `https://openreview.net/forum?id=JePfAI8fah`
- **官方参考仓库**：`https://github.com/thuml/iTransformer`（MIT License，固定参考 commit：`c2426e68ca13f74aaec08045c5c724d8ad328124`，2025-07-17）

## 功能与方法

本项目以严格公平协议复现 iTransformer 的核心主张——将多变量时间序列的**时间维与变量维倒置**，使每个变量的完整历史序列嵌入为单个变量词元，用自注意力捕捉变量间相关性、用共享前馈网络（FFN）学习时序表征。仓库在同一数据管道、防泄漏标准化与评测口径下内置三个模型：

- `itransformer`：主方法（支持 `no_attention` / `no_ffn` / `no_norm` 消融）
- `transformer`：原生时间词元 Transformer 基线（无维度倒置）
- `dlinear`：轻量分解线性基线（Zeng et al., AAAI 2023）

详细架构说明见 [docs/architecture.md](docs/architecture.md)，论文事实卡与主张-证据映射见 [docs/fact_card.md](docs/fact_card.md)。

## 项目结构

```text
itransformer-repro/
├── .github/workflows/ci.yml      # GitHub Actions 质量门禁 (ruff + pytest)
├── configs/                      # YAML 实验配置（禁止魔法数字与绝对路径）
├── data/README.md                # 数据集来源、许可与划分说明（不提交大 CSV）
├── docs/                         # 架构说明、论文事实卡、实验记录
├── scripts/                      # 数据下载校验与自动绘图脚本
├── src/itransformer_repro/       # 正式可安装 Python 包
├── tests/                        # 单元测试与端到端冒烟测试
├── results/raw/                  # 原始 JSON 指标日志（禁止手工改写）
├── REPRODUCTION.md               # 复现卡摘要
├── DECLARATION.md                # 个人贡献与 AI 使用声明
└── pyproject.toml                # 依赖、ruff 与 pytest 统一配置
```

## 环境要求

- **课程默认 Python 版本**：Python `3.11`（`>=3.11,<3.13`）
- **实测 GPU 环境**：Windows 11 + NVIDIA GeForce RTX 4050 Laptop GPU (6GB VRAM) + CUDA 12.6 + PyTorch
- **CPU / CI 环境**：Ubuntu Linux / macOS / Windows 均可运行全部单元测试与冒烟测试

## 安装

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
# 若使用 NVIDIA GPU，先安装对应 CUDA 版 PyTorch（例如 cu126）：
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
# 安装本项目（可编辑模式 + 开发检查依赖）
python -m pip install -e ".[dev]"
```

## 数据准备

原始大数据集不纳入 Git 历史。运行以下命令下载并校验公开基准 `ETTh1` 与 `Weather`（详细数据卡见 [data/README.md](data/README.md)）：

```bash
python scripts/download_data.py --datasets ETTh1 Weather
```

## 快速开始（最小可运行示例 / 冒烟测试）

无需下载外部大数据，约 5 秒内完成合成数据的完整训练、评估与 JSON 落盘：

```bash
python -m itransformer_repro.cli smoke --config configs/smoke.yaml
```

## 训练

固定随机种子运行主方法与基线（支持 `--model`、`--seed`、`--seq-len`、`--pred-len`、`--ablation`、`--noise-std` 覆盖）：

```bash
# ETTh1 (H=96), 主方法 iTransformer, 种子 2021
python -m itransformer_repro.cli train --config configs/etth1_h96.yaml --model itransformer --seed 2021

# 公平对照基线：原生 Transformer 与 DLinear
python -m itransformer_repro.cli train --config configs/etth1_h96.yaml --model transformer --seed 2021
python -m itransformer_repro.cli train --config configs/etth1_h96.yaml --model dlinear --seed 2021

# Weather (H=96)
python -m itransformer_repro.cli train --config configs/weather_h96.yaml --model itransformer --seed 2021
```

## 评估与测试

```bash
# 独立复测已保存的最佳权重
python -m itransformer_repro.cli evaluate --checkpoint artifacts/checkpoints/<run_id>.pt --split test

# 从原始 JSON 一键生成汇总表与图表
python scripts/make_figures.py --raw-dir results/raw --fig-dir results/figures

# 本地质量门禁检查（与 GitHub Actions CI 完全一致）
ruff check .
ruff format --check .
pytest -q
```

## 主要结果

评价指标遵循原论文标准口径（训练集拟合的 `StandardScaler` 标准化尺度上的 **MSE** 与 **MAE**，越小越好），报告 3 个固定随机种子（`2021, 2022, 2023`）的 `均值 ± 标准差`。正式实验完成后由 `scripts/make_figures.py` 自动汇总于 `results/figures/summary_metrics.csv`。

## 团队分工

本项目为个人独立完成，所有开发与实验均通过 GitHub Issue、特性分支与 Pull Request 留痕。

## 已知限制

- 受 6GB 显存与两周学时限制，本项目聚焦中等变量规模数据集 `ETTh1`（7 变量）与 `Weather`（21 变量），未覆盖 `Traffic`（862 变量）与私有数据集 `Market`。
- 固定随机种子可保证相同流程与统计结论一致，不同 GPU/CUDA 版本间可能存在微小数值浮点波动。

## 数据与第三方代码来源

- 模型架构、划分边界与学习率调度参考官方仓库 `thuml/iTransformer`（MIT License，commit `c2426e6`），本项目按课程工程规范在 `src/itransformer_repro/` 中独立重构并新增单元测试、配置校验、耗时/显存统计与鲁棒性噪声评估模块。
- `DLinear` 基线参考 Zeng et al. (AAAI 2023, Apache-2.0)。
- 基准数据集 `ETTh1` 与 `Weather` 均来自公开学术基准仓库，仅用于课程复现学习。

## 许可证

本项目采用 [MIT License](LICENSE)。
