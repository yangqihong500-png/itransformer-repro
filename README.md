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

## 项目结构（严格对照《实践指导书》4.1 推荐仓库结构与 9.1 提交清单）

```text
itransformer-repro/
├── .github/workflows/ci.yml      # GitHub Actions 质量门禁 (ruff + pytest)
├── README.md                     # 安装、数据、命令、预期输出、耗时与常见问题
├── src/itransformer_repro/       # 核心可安装 Python 包（模型、防泄漏数据管道、训练与 CLI）
├── tests/                        # 19 项单元测试与端到端冒烟测试
├── configs/                      # 每次正式实验的独立 YAML 参数配置
├── scripts/
│   ├── download_data.py          # 公开数据集下载与 SHA-256 校验脚本
│   ├── run_repro.py              # 一键分阶段运行/预览实验脚本（不依赖手工复制粘贴）
│   └── make_figures.py           # 从 results/raw/*.json 一键重绘全部图表
├── data/README.md                # 数据来源、许可与划分说明（不提交超大 CSV）
├── results/
│   ├── raw/                      # 76 份原始实验 JSON 日志（不得手工改写）
│   └── figures/                  # 由脚本生成的 6 张报告图表与 summary_metrics.csv
├── requirements.txt              # 与最终运行环境一致的依赖版本与硬件信息
├── REPORT/
│   └── 202425330124_杨奇鸿_202425330227_杨猛_课程报告.docx  # 课程报告终稿
├── docs/                         # 补充材料（架构说明、论文事实卡、实验总账）
├── REPRODUCTION.md               # 复现卡摘要（论文、版本、数据、目标、差异与命令）
├── DECLARATION.md                # 成员分工、变更记录与生成式 AI 使用声明
├── pyproject.toml                # 打包、ruff 与 pytest 统一配置
└── LICENSE                       # MIT 开源许可证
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

### 关键命令预计耗时、输出路径与示例结果（RTX 4050 实测）

| 命令 | 预计耗时 | 预期输出路径 | 示例输出 / 核验标准 |
| :--- | :---: | :--- | :--- |
| `python -m itransformer_repro.cli smoke --config configs/smoke.yaml` | ~5 秒 | `results/raw/synthetic_itransformer_L24_H12_seed2021.json` | 合成数据完成 2 轮训练并落盘 JSON（`test_mse ≈ 0.1363`） |
| `python scripts/download_data.py --datasets ETTh1 Weather` | 10~30 秒 | `data/raw/ETTh1.csv`, `data/raw/weather.csv` | 自动校验行列数（17420×8 / 52696×22）与 SHA-256 |
| `python -m itransformer_repro.cli train --config configs/etth1_h96.yaml --model itransformer --seed 2021` | ~30 秒 | `results/raw/etth1_itransformer_L96_H96_seed2021.json`、`artifacts/checkpoints/...pt` | `MSE ≈ 0.3890`, `MAE ≈ 0.4052`，峰值显存 `~40 MB` |
| `python -m itransformer_repro.cli train --config configs/weather_h96.yaml --model itransformer --seed 2021` | ~2 分钟 | `results/raw/weather_itransformer_L96_H96_seed2021.json`、`artifacts/checkpoints/...pt` | `MSE ≈ 0.1763`, `MAE ≈ 0.2168`，峰值显存 `~135 MB` |
| `python -m itransformer_repro.cli evaluate --checkpoint artifacts/checkpoints/<run_id>.pt --split test` | ~2 秒 | 终端打印测试集指标 | 与对应 `results/raw/<run_id>.json` 中指标一致 |
| `python scripts/run_repro.py --stage smoke` | ~5 秒 | `results/raw/synthetic_itransformer_L24_H12_seed2021.json` | 一键调度入口（支持 `--stage smoke/etth1/weather/e4/e5/figures/all` 与 `--dry-run`） |
| `python scripts/make_figures.py --raw-dir results/raw --fig-dir results/figures` | ~3 秒 | `results/figures/summary_metrics.csv` 及 `fig1~fig4` PNG 图 | 汇总 76 份原始 JSON 并自动重绘报告全部曲线/柱状图 |
| `ruff check . && ruff format --check . && pytest -q` | ~10 秒 | 终端质量门禁报告 | `All checks passed!`，`19 passed`（0 警告） |

## 主要结果

评价指标遵循原论文标准口径（训练集拟合的 `StandardScaler` 标准化尺度上的 **MSE** 与 **MAE**，越小越好 ↓），全部结果由 `results/raw/` 中 76 份原始 JSON 经 `scripts/make_figures.py` 自动汇总（3 固定随机种子 `2021, 2022, 2023`，报告 `均值 ± 标准差`）：

| 数据集 | 预测长度 $H$ | `iTransformer` (MSE / MAE) | `DLinear` (MSE / MAE) | 原生 `Transformer` (MSE / MAE) |
| :--- | :---: | :---: | :---: | :---: |
| **ETTh1** (7 变量) | 96 | **0.3890 ± 0.0015 / 0.4052 ± 0.0014** | 0.4038 ± 0.0001 / 0.4175 ± 0.0001 | 0.8458 ± 0.0358 / 0.7078 ± 0.0225 |
| **ETTh1** (7 变量) | 192 | **0.4456 ± 0.0019 / 0.4383 ± 0.0015** | 0.4521 ± 0.0001 / 0.4465 ± 0.0002 | 0.9931 ± 0.0639 / 0.7935 ± 0.0367 |
| **Weather** (21 变量) | 96 | **0.1763 ± 0.0010 / 0.2168 ± 0.0011** | 0.1965 ± 0.0007 / 0.2578 ± 0.0023 | 0.3336 ± 0.0061 / 0.3991 ± 0.0078 |
| **Weather** (21 变量) | 192 | **0.2249 ± 0.0019 / 0.2580 ± 0.0012** | 0.2373 ± 0.0007 / 0.2968 ± 0.0017 | 0.4581 ± 0.0246 / 0.4894 ± 0.0134 |

- **深入分析与扩展结论**：① 回看长度从 `48 → 192` 时 `iTransformer` 耗时与显存近乎恒定（`~10.3 ms/it, ~40 MB`），而原生 `Transformer` 耗时翻倍、显存增至 2.6 倍；② `ETTh1` 消融揭示源码中 `use_norm` 实例归一化贡献最大（移除后 MSE 恶化 `+4.9%`）；③ 噪声鲁棒性扩展发现在强高斯噪声（$\sigma=0.4$）下 `DLinear`（`+1.69%`）凭借滑动平均滤波反超 `iTransformer`（`+8.57%`）。详细统计表见 [results/figures/summary_metrics.csv](results/figures/summary_metrics.csv)，完整记录见 [docs/experiments.md](docs/experiments.md)。

## 团队分工

本项目由 **杨奇鸿（202425330124）** 与 **杨猛（202425330227）** 协作完成：

- **杨奇鸿（202425330124）**：总体复现方案设计、核心模型与工程框架重构、远程 GPU 76 次实验运行及 GitHub Issue/分支/PR/CI 维护（报告执笔：摘要、第 3–5 章与附录）。
- **杨猛（202425330227）**：原论文精读与文献脉络整理、基线与消融/扩展协议核验、实验结果复核及报告排版审校（报告执笔：第 1–2 章、第 6–7 章与参考文献）。

完整报告各节执笔/审阅矩阵与阶段变更记录见 [DECLARATION.md](DECLARATION.md) 及课程报告末章表 9、表 10。

## 已知限制与常见问题排查

### 已知限制
- 受 6GB 显存与两周学时限制，本项目聚焦中等变量规模数据集 `ETTh1`（7 变量）与 `Weather`（21 变量），未覆盖 `Traffic`（862 变量）与私有数据集 `Market`。
- 固定随机种子可保证相同流程与统计结论一致，不同 GPU/CUDA 版本间可能存在微小数值浮点波动。

### 常见问题（FAQ）
1. **Windows PowerShell 执行 `.venv\Scripts\Activate.ps1` 报脚本执行策略错误**
   - 原因：Windows 默认禁止运行本地 `.ps1` 脚本。
   - 处理：在 PowerShell 执行 `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` 后重试。
2. **安装 CUDA 版 PyTorch 或 PyPI 依赖时网络超时**
   - 原因：同时使用 `--extra-index-url` 混合源容易在解析大型依赖时超时。
   - 处理：先单独用 PyTorch 官方索引安装 GPU 版 `torch`，再使用国内镜像（如 `-i https://pypi.tuna.tsinghua.edu.cn/simple`）执行 `python -m pip install -e ".[dev]"`。
3. **GPU 训练时出现 `Memory Efficient attention defaults to a non-deterministic algorithm` 警告**
   - 原因：PyTorch 对部分高速注意力反向算子发出的确定性提示（代码中已配置 `warn_only=True`，不会中断运行）。
   - 处理：属正常硬件行为；本项目 3 种子标准差在 `0.0010 ~ 0.0019` 之间，不影响定性排序与统计结论。
4. **更小显存 GPU（如 4GB）运行 `Weather` 出现显存不足（OOM）**
   - 处理：在命令行或 YAML 配置中将 `batch_size` 从 `32` 调小为 `16` 或 `8`（`iTransformer` 在 `batch_size=32` 仅占 ~135 MB，原生 `Transformer` 占 ~346 MB，常规 6GB 显存完全富余）。

## 数据与第三方代码来源及重构清单

- 模型架构、划分边界与学习率调度参考官方仓库 `thuml/iTransformer`（MIT License，commit `c2426e6`）；`DLinear` 基线参考 Zeng et al. (AAAI 2023, Apache-2.0)。
- 基准数据集 `ETTh1` 源自 `https://github.com/zhouhaoyi/ETDataset`（Apache-2.0），`Weather` 源自德国马普生物地球化学研究所气象站公开观测数据（`https://www.bgc-jena.mpg.de/wetter/`，学术研究使用）。

与官方仓库 `thuml/iTransformer` 相比，本项目按课程工程规范完成以下独立重构与新增：

| 文件 / 模块 | 与原仓库的关系 | 修改或新增原因 |
| :--- | :--- | :--- |
| `src/itransformer_repro/models/itransformer.py` | 依据原论文与 `model/iTransformer.py` 独立重构 | 封装规范包结构，显式参数化 `use_norm` 并新增 `ablation_mode`（`no_attention` / `no_ffn` / `no_norm`）支持消融 |
| `src/itransformer_repro/models/transformer.py`、`dlinear.py` | 新增公平对照基线模块 | 在同一接口、数据管道与训练预算下实现未倒置原生 `Transformer`（仅编码器）与 `DLinear` 基线 |
| `src/itransformer_repro/data.py` | 参照官方切分协议独立重构 | 严格保证 `StandardScaler` 仅在训练集拟合，新增确定性逐窗口测试集高斯噪声注入支持 E5 扩展 |
| `src/itransformer_repro/train.py`、`cli.py`、`config.py` | 新增工程入口与配置系统 | 统一 YAML 配置、固定种子、单步耗时/峰值显存统计、原始 JSON 落盘以及 `smoke`/`train`/`evaluate` 命令 |
| `tests/`、`scripts/make_figures.py`、`.github/workflows/ci.yml` | 全新添加 | 提供 19 项防泄漏/模型/端到端测试、从原始 JSON 一键绘图脚本及 GitHub Actions 自动化门禁 |

## 许可证

本项目采用 [MIT License](LICENSE)。
