# 实验记录总账（严格对齐《实践指导书》附录 E 与第 5–6 章）

本文件完整记录本项目从 **E0 冒烟测试** 到 **E5 可选扩展** 的每一次正式实验、环境快照、原始输出路径、异常排查与阶段结论。所有定量指标均由 `results/raw/*.json` 原始文件自动记录，禁止手工修改数字。

## 一、环境清单与代码版本冻结（指导书 4.2 节）

| 项目 | 记录值 |
| :--- | :--- |
| **操作系统** | Windows 11 (`10.0.26200.8457`), Mac 端经 Tailscale SSH 远程开发 |
| **GPU / 显存 / 驱动** | NVIDIA GeForce RTX 4050 Laptop GPU (6141 MiB), Driver 596.49, CUDA Runtime 12.6 (Driver CUDA 13.2) |
| **Python / PyTorch** | Python `3.11.9` (`.venv`), PyTorch `2.14.1+cu126` |
| **核心依赖** | `numpy 2.4.6`, `pandas 3.1.2`, `scikit-learn 1.9.1`, `matplotlib 3.11.2`, `ruff 0.17.7`, `pytest 9.2.0` |
| **官方参考仓库** | `https://github.com/thuml/iTransformer`, MIT License, commit `c2426e68ca13f74aaec08045c5c724d8ad328124` (2025-07-17) |
| **完整依赖快照** | 见 `docs/env_freeze_windows_rtx4050.txt` |

---

## 二、阶段闸门与实验矩阵总览（E0–E5）

| 实验阶段 | 目标与回答的问题 | 设计规格 | 当前状态 |
| :--- | :--- | :--- | :---: |
| **E0 冒烟测试** | 代码、GPU、配置、日志、评测链路能否贯通 | 合成数据 (`L=24, H=12, epochs=2`) + `ruff` + `pytest` 19 项 | **已完成 ✅** |
| **E1 数据与指标核验** | 真实基准划分、仅训练集拟合标准化与指标公式是否与原文一致 | `ETTh1` (17420×8) + `Weather` (52696×22) 校验与单元测试 | 进行中 |
| **E2 基线复现** | 参照基线是否公平可信 | `Transformer`、`DLinear` × 2 数据集 × 2 长度 `{96, 192}` × 3 种子 `{2021, 2022, 2023}` | 待运行 |
| **E3 主方法复现** | 核心主张 C1（倒置架构性能与低/中维适用边界）是否成立 | `iTransformer` × 2 数据集 × 2 长度 `{96, 192}` × 3 种子 `{2021, 2022, 2023}` | 待运行 |
| **E4 深入分析** | 回答“为什么有效、效率如何、长窗口是否受益”（主张 C2、C3） | ① `Weather (H=96)` 历史长度敏感性 `L∈{48, 96, 192}`；② 消融 `no_attention`/`no_ffn`/`no_norm`；③ 同硬件耗时与显存表 | 待运行 |
| **E5 可选扩展** | 回答新条件下是否稳健（主张 C4：输入加高斯噪声鲁棒性） | `Weather (H=96)` 注入噪声 $\sigma \in \{0.0, 0.1, 0.2, 0.4\}$ 对比 `iTransformer` vs `DLinear`（3 种子） | 待运行 |

---

## 三、逐次实验详细记录表（附录 E 格式）

### 实验编号：`E0-SMOKE-RTX4050`
- **日期与执行人**：2026-12-15，个人独立完成
- **研究目的**：验证 Windows RTX 4050 CUDA 训练链路、配置文件加载、早停保存、独立评测与 JSON 日志输出完全畅通
- **运行命令**：`python -m itransformer_repro.cli smoke --config configs/smoke.yaml`
- **配置文件与唯一变化因素**：`configs/smoke.yaml`（合成 7 变量周期序列，`L=24, H=12, epochs=2, seed=2021`）
- **运行环境**：Windows 11 / Python 3.11.9 / PyTorch 2.14.1+cu126 / RTX 4050 Laptop GPU
- **输出路径**：`results/raw/synthetic_itransformer_L24_H12_seed2021.json`
- **主要结果**：
  - Epoch 1: `train_mse=0.7836`, `val_mse=0.2978`, `24.5 ms/it`
  - Epoch 2: `train_mse=0.2666`, `val_mse=0.1371`, `6.8 ms/it`
  - Test: `MSE=0.1363`, `MAE=0.3087`, `RMSE=0.3692`, 峰值显存 `17.7 MB`
  - 单元测试与集成测试：`pytest` 19 passed（总覆盖率 77%，`itransformer.py` 与 `metrics.py` 均为 100%）
- **异常与处理**：
  1. 首次运行 `ruff` 报 3 处超 88 字符行宽与 5 处格式化差异 → 已统一修复至 `ruff check .` 与 `ruff format --check .` 全绿；
  2. Pandas 3.1 提示 `Series.dt.dayofweek`/`dayofyear` 弃用警告 → 已改为 `day_of_week`/`day_of_year`，清零全部测试警告；
  3. CUDA `Memory Efficient attention` 触发确定性提示警告 → 已记录于差异与限制说明（不同硬件存在微小浮点波动）。
- **初步结论**：G2 链路闸门完全通过，可安全进入真实基准数据（E1）与正式对照实验（E2–E5）。
