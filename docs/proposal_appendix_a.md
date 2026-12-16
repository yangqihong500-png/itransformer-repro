# 附录 A：论文选题审批表（可直接提交版）

| 填写项目 | 填写内容 |
| :--- | :--- |
| **项目成员** | `【请补填：你的姓名、学号、联系方式】`（个人独立完成） |
| **论文信息** | *iTransformer: Inverted Transformers Are Effective for Time Series Forecasting*；Yong Liu, Tengge Hu, Haoran Zhang, Haixu Wu, Shiyu Wang, Lintao Ma, Mingsheng Long；**ICLR 2024 (Spotlight)**；OpenReview: `https://openreview.net/forum?id=JePfAI8fah`；arXiv DOI: `10.48550/arXiv.2310.06625` |
| **高水平依据** | ICLR 为指导书第 2.2 节认可的机器学习顶会，且为第 2.6 节与附录 G.1 明确推荐的示例论文 |
| **官方代码** | `https://github.com/thuml/iTransformer`；commit: `c2426e68ca13f74aaec08045c5c724d8ad328124`；许可证：**MIT License**；最近更新日期：`2025-07-17` |
| **公开数据** | `ETTh1`（17,420×8，电力变压器 7 变量）与 `Weather`（52,696×22，德国马普气象站 21 变量）；公开学术基准，无个人隐私；由 `scripts/download_data.py` 自动下载并校验 SHA-256 |
| **课程相关性** | 对应指导书第 2.1 节“时间序列（Time Series）”多变量预测任务，涵盖防泄漏时间切分、训练集唯一拟合标准化、回归指标（MSE/MAE）与多模型统计对比 |
| **核心主张** | 在公开多变量时序数据集 ETTh1 和 Weather 的官方时间顺序划分上，固定历史窗口 $T=96$ 与预测长度 $S\in\{96, 192\}$，将 Transformer 的时间维与变量维倒置（以单个变量的整条序列作为 Token），能在相近训练预算下大幅超越原生时间词元 Transformer，并在多变量关联更强的 Weather 上稳定优于轻量线性基线 DLinear，且随历史窗口加长持续降低误差 |
| **证据位置** | 正文 Table 1（均值）、Table 2（倒置提升）、Table 3（消融）、Figure 6（历史窗口长度）；附录 Table 4（划分）、Table 5（5 种子稳定性）、Table 8 & Table 10（ETTh1/Weather 明细）、Figure 10（效率对比） |
| **复现范围** | 主方法：`iTransformer`；基线：`Transformer`（原生不倒置）、`DLinear`；数据集：`ETTh1`、`Weather`；预测长度：`96, 192`；指标：`MSE, MAE, RMSE`、训练/推理耗时、峰值显存；重复次数：**3 个固定随机种子**（`2021, 2022, 2023`）；深入分析：**历史窗口敏感性（$T\in\{48, 96, 192\}$）+ 组件消融（无 Attention / 无 FFN / 无实例归一化）+ 同硬件效率对比** |
| **可选扩展问题** | **输入噪声鲁棒性扩展（E5）**：在 Weather ($H=96$) 测试集输入端注入 4 个等级的高斯噪声（$\sigma\in\{0.0, 0.1, 0.2, 0.4\}$，3 种子），比较 `iTransformer` 与 `DLinear` 的抗噪退化曲线并结合低/中维数据集讨论适用边界 |
| **资源估计** | 硬件：NVIDIA GeForce RTX 4050 Laptop GPU (6GB VRAM) + Python 3.11.9 + PyTorch 2.14.1+cu126；已通过 E0 GPU 冒烟测试（单步 6.8 ms，峰值显存 17.7 MB）；主实验 3 模型 × 2 数据集 × 2 长度 × 3 种子 = 36 次，加深入分析与扩展共约 60–70 次运行，预计总 GPU 耗时约 1.5–2.5 小时 |
| **主要风险与备用方案** | 风险 1：官方仓库代码结构不满足课程 `src/` + `ruff` + `pytest` + CI 规范 → 已在 `src/itransformer_repro/` 中按规范独立重构（同时作为优秀档独立核验项）。<br>风险 2：Weather 512 维运行耗时偏高 → 已实测 RTX 4050 显存富余 5.3GB，若耗时偏长可优先完成 `H=96` 再补 `H=192`。<br>备选论文：`TabM`（ICLR 2025，表格数据） |
| **两周可行性自评** | 总分 **14 / 14 分**（核心主张 2 + 代码 2 + 数据 2 + 计算 2 + 基线 2 + 分析空间 2 + 成员准备 2，已跑通 GPU 冒烟测试与 19 项单元测试） |
| **教师意见** | `通过 / 修改后通过 / 更换论文；修改要求：` |
