# 复现卡（REPRODUCTION.md）

- **目标论文**：Yong Liu et al., *iTransformer: Inverted Transformers Are Effective for Time Series Forecasting*, ICLR 2024 Spotlight (`https://openreview.net/forum?id=JePfAI8fah`)
- **官方代码基线**：`https://github.com/thuml/iTransformer`（MIT License，commit `c2426e68ca13f74aaec08045c5c724d8ad328124`）
- **核心复现目标**：在公开多变量时序数据集 `ETTh1` 和 `Weather` 的官方时间顺序划分上，按照统一输入窗口 $L=96$、预测长度 $H\in\{96, 192\}$ 与仅训练集拟合的标准化协议，比较 `iTransformer` 与原生 `Transformer`、`DLinear`（3 固定随机种子：`2021, 2022, 2023`），检验倒置维度建模对 MSE/MAE 的改善效果及适用边界，并完成历史窗口敏感性、消融/效率分析及加噪声鲁棒性扩展。
- **关键复跑命令**：
  1. 安装环境：`python -m pip install -e ".[dev]"`
  2. 质量检查：`ruff check . && ruff format --check . && pytest -q`
  3. 5 秒冒烟测试：`python -m itransformer_repro.cli smoke --config configs/smoke.yaml`
  4. 下载校验数据：`python scripts/download_data.py --datasets ETTh1 Weather`
  5. 正式训练示例：`python -m itransformer_repro.cli train --config configs/etth1_h96.yaml --model itransformer --seed 2021`
  6. 自动出图：`python scripts/make_figures.py --raw-dir results/raw --fig-dir results/figures`
