# 实验记录总账（严格对齐《实践指导书》附录 E 与第 5–6 章）

本文件完整记录本项目从 **E0 冒烟测试** 到 **E5 可选扩展** 的每一次正式实验、环境快照、原始输出路径、异常排查与阶段结论。所有定量指标均由 `results/raw/*.json` 原始文件经 `scripts/make_figures.py` 自动汇总，禁止手工修改数字。

## 一、环境清单与代码版本冻结（指导书 4.2 节）

| 项目 | 记录值 |
| :--- | :--- |
| **操作系统** | Windows 11 (`10.0.26200.8457`), Mac 端经 Tailscale SSH 远程开发 |
| **GPU / 显存 / 驱动** | NVIDIA GeForce RTX 4050 Laptop GPU (6141 MiB), Driver 596.49, CUDA Runtime 12.6 (Driver CUDA 13.2) |
| **Python / PyTorch** | Python `3.11.9` (`.venv`), PyTorch `2.14.1+cu126` |
| **核心依赖** | `numpy 2.4.6`, `pandas 3.1.2`, `scikit-learn 1.9.1`, `matplotlib 3.11.2`, `ruff 0.17.7`, `pytest 9.2.0` |
| **官方参考仓库** | `https://github.com/thuml/iTransformer`, MIT License, commit `c2426e68ca13f74aaec08045c5c724d8ad328124` (2025-07-17) |
| **本项目主干基线** | `https://github.com/yangqihong500-png/itransformer-repro`, 初始 `main` commit `8c674d2`（GitHub Actions CI #1 全绿通过，57s） |
| **完整依赖快照** | 见 `docs/env_freeze_windows_rtx4050.txt` |

---

## 二、阶段闸门与实验矩阵总览（E0–E5）

| 实验阶段 | 目标与回答的问题 | 设计规格 | 当前状态 |
| :--- | :--- | :--- | :---: |
| **E0 冒烟测试** | 代码、GPU、配置、日志、评测链路能否贯通 | 合成数据 (`L=24, H=12, epochs=2`) + `ruff` + `pytest` 19 项 + GitHub CI | **已完成 ✅** |
| **E1 数据与指标核验** | 真实基准划分、仅训练集拟合标准化与指标公式是否与原文一致 | `ETTh1` (17420×8) 核验完成；`Weather` 待放入核验 | **ETTh1 完成 ✅** |
| **E2 基线复现** | 参照基线是否公平可信 | `Transformer`、`DLinear` × 2 数据集 × 2 长度 `{96, 192}` × 3 种子 `{2021, 2022, 2023}` | **ETTh1 (12/12) 完成 ✅** |
| **E3 主方法复现** | 核心主张 C1（倒置架构性能与适用边界）是否成立 | `iTransformer` × 2 数据集 × 2 长度 `{96, 192}` × 3 种子 `{2021, 2022, 2023}` | **ETTh1 (6/6) 完成 ✅** |
| **E4 深入分析** | 回答“为什么有效、效率如何、长窗口是否受益”（主张 C2、C3） | ① 历史长度敏感性 `L∈{48, 96, 192}`；② 消融 `no_attention`/`no_ffn`/`no_norm`；③ 同硬件耗时与显存表 | 待运行 |
| **E5 可选扩展** | 回答新条件下是否稳健（主张 C4：输入加高斯噪声鲁棒性） | 注入噪声 $\sigma \in \{0.0, 0.1, 0.2, 0.4\}$ 对比 `iTransformer` vs `DLinear`（3 种子） | 待运行 |

---

## 三、ETTh1 主结果汇总与原文对照表（指导书 6.2 节）

> 统一协议：历史窗口 $L=96$，预测长度 $H \in \{96, 192\}$，官方 12/4/4 月时间划分，仅训练集拟合 `StandardScaler`，`Adam(lr=1e-4)`，`batch_size=32`，`epochs=10`，`patience=3`，`lradj=type1`，3 个固定随机种子 `{2021, 2022, 2023}`。误差指标均为**越小越好（↓）**。

| 预测长度 $H$ | 模型 | 复现 MSE (均值±标准差) ↓ | 复现 MAE (均值±标准差) ↓ | 原文 Table 10 (MSE / MAE) | MSE 绝对差 | 均值训练耗时 (s) | 峰值显存 (MB) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **96** | **iTransformer（主方法）** | **0.3890 ± 0.0015** | **0.4052 ± 0.0014** | 0.386 / 0.405 | +0.0030 | 31.03 | 39.88 |
| **96** | DLinear（轻量基线） | 0.4038 ± 0.0001 | 0.4175 ± 0.0001 | 0.386 / 0.400 | +0.0178 | **9.07** | **17.41** |
| **96** | Transformer（未倒置基线） | 0.8458 ± 0.0358 | 0.7078 ± 0.0225 | *(ETT 均值 2.750 / 1.375)* | — | 30.86 | 121.37 |
| **192** | **iTransformer（主方法）** | **0.4456 ± 0.0019** | **0.4383 ± 0.0015** | 0.441 / 0.436 | +0.0046 | 26.67 | 40.51 |
| **192** | DLinear（轻量基线） | 0.4521 ± 0.0001 | 0.4465 ± 0.0002 | 0.437 / 0.432 | +0.0151 | **9.48** | **18.12** |
| **192** | Transformer（未倒置基线） | 0.9931 ± 0.0639 | 0.7935 ± 0.0367 | *(ETT 均值 2.750 / 1.375)* | — | 24.00 | 127.80 |

---

## 四、逐次实验详细记录表（附录 E 格式）

### 实验编号：`E0-SMOKE-RTX4050`
- **日期与执行人**：2026-12-15 ~ 2026-12-16，个人独立完成
- **研究目的**：验证 Windows RTX 4050 CUDA 训练链路、配置文件加载、早停保存、独立评测、`ruff`/`pytest` 及 GitHub Actions CI 全流程贯通
- **代码版本**：GitHub `main` commit `8c674d2`
- **运行命令**：`python -m itransformer_repro.cli smoke --config configs/smoke.yaml`
- **配置文件与唯一变化因素**：`configs/smoke.yaml`（合成 7 变量周期序列，`L=24, H=12, epochs=2, seed=2021`）
- **输出路径**：`results/raw/synthetic_itransformer_L24_H12_seed2021.json`
- **主要结果**：Test `MSE=0.1363`, `MAE=0.3087`, `RMSE=0.3692`, 峰值显存 `17.7 MB`；`pytest` 19 passed（覆盖率 77%，0 警告）；GitHub Actions CI #1 57s 全绿通过
- **异常与处理**：PowerShell 执行策略禁止 `.ps1` 脚本 → 已通过 `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser` 解决；SSH 环境下 HTTPS 推送受阻于 `wincredman` → 已配置 Ed25519 SSH 密钥推送至 GitHub。
- **初步结论**：G2 链路闸门完全通过。

---

### 实验编号：`E2E3-ETTH1-H96-H192`（共 18 次正式运行）
- **日期与执行人**：2026-12-16，个人独立完成（分支：`experiment/etth1-main-benchmarks`，关联 Issue `#1`）
- **研究目的**：在公开基准 `ETTh1` 上验证核心主张 C1——倒置维度建模（`iTransformer`）在统一协议与 3 个固定随机种子下是否稳定优于原生时间词元 `Transformer` 与轻量基线 `DLinear`，并与原论文 Table 10 对照
- **代码版本**：基于 `main` (`8c674d2`) 切出的 `experiment/etth1-main-benchmarks` 分支
- **运行命令**：
  ```powershell
  foreach ($m in @("dlinear", "transformer", "itransformer")) {
      foreach ($s in @(2021, 2022, 2023)) {
          python -m itransformer_repro.cli train --config configs/etth1_h96.yaml --model $m --seed $s
          python -m itransformer_repro.cli train --config configs/etth1_h192.yaml --model $m --seed $s
      }
  }
  python scripts/make_figures.py --raw-dir results/raw --fig-dir results/figures
  ```
- **配置文件与唯一变化因素**：`configs/etth1_h96.yaml`、`configs/etth1_h192.yaml`；控制变量为模型类型（`itransformer` / `transformer` / `dlinear`）与预测长度（`96` / `192`），其余超参数完全一致
- **随机种子**：`2021, 2022, 2023`（全部保留，未删减任何一次运行）
- **运行环境**：Windows 11 / Python 3.11.9 / PyTorch 2.14.1+cu126 / NVIDIA GeForce RTX 4050 Laptop GPU
- **输出路径**：
  - 18 份原始日志：`results/raw/etth1_{dlinear,transformer,itransformer}_L96_H{96,192}_seed{2021,2022,2023}.json`
  - 自动汇总表与折线图：`results/figures/summary_metrics.csv`、`results/figures/fig1_main_comparison.png`
- **主要结果与核心发现**：
  1. **高度吻合原文**：`iTransformer` 在 `H=96` 取得 `MSE=0.3890±0.0015 / MAE=0.4052±0.0014`（原文 `0.386 / 0.405`，MAE 仅差 `0.0002`），在 `H=192` 取得 `MSE=0.4456±0.0019 / MAE=0.4383±0.0015`（原文 `0.441 / 0.436`）。
  2. **倒置结构收益巨大（精度+显存+稳定性三赢）**：相较原生 `Transformer`，`iTransformer` 将 MSE 降低 **54.0%**（`H=96`）与 **55.1%**（`H=192`），峰值显存从 `121~128 MB` 降至 `40 MB`（减少 **68%**，源于变量词元数 11 远小于时间词元数 96），且多种子标准差缩小约 20~30 倍（`0.0015` vs `0.0358`）。
  3. **差异诊断（DLinear 略高于原文）**：在统一 `lr=1e-4` 预算下，`DLinear` 结果（`0.4038 / 0.4521`）比原论文各自调优后的结果（`0.386 / 0.437`）高约 `0.015~0.018`，原因是两层线性网络在较小学习率 `1e-4` 与 `type1` 衰减下 10 轮尚未完全收敛，这凸显了公平统一预算与分模型调参预算的权衡差异。
- **异常与处理**：
  - 运行期间 PyTorch 发出 `Memory Efficient attention` 非确定性反向传播 `UserWarning`（属于 `warn_only=True` 正常提示，非 OOM 报错）；实测 `iTransformer` 3 种子标准差仅 `0.0015~0.0019`，证明统计结论高度稳定。
- **初步结论**：**支持主张 C1（在 ETTh1 上）**；下一步将 `ETTh1` 结果通过 PR 合并回 `main`（关闭 Issue `#1`），随后进入 `Weather`（21 变量）与 E4/E5 深入分析及鲁棒性扩展。
