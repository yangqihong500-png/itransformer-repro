# 系统架构与模块边界

## 数据流与张量形状（以 Weather, `B=32, T=96, N=21, D=512, S=96` 为例）

```text
CSV (date + N variates)
  │  data.py: 严格按时间顺序切分 -> 仅训练集 fit StandardScaler -> 滑动窗口
  ▼
Batch: x_enc [B, T, N], x_mark [B, T, 4], y_true [B, S, N]
  │
  ├──► models/itransformer.py (主方法)
  │      1. Instance Norm (沿时间维 dim=1 减均值除标准差)
  │      2. 倒置 permute(0, 2, 1): [B, T, N] -> [B, N, T] (可选拼接 x_mark -> [B, N+4, T])
  │      3. Linear(T -> D) + Dropout: [B, N', D] (无位置编码)
  │      4. L 层 InvertedEncoderLayer: 变量维 MultiheadAttention + 共享 FFN + LayerNorm
  │      5. Linear(D -> S) + permute + 切片 [:N] + 反归一化 -> [B, S, N]
  │
  ├──► models/transformer.py (基线 1: 原生时间词元 Transformer)
  │      1. Linear(N -> D) + 正弦位置编码 + 时间特征投影: [B, T, D]
  │      2. L 层标准时间维 TransformerEncoder
  │      3. Linear(T -> S) + Linear(D -> N) -> [B, S, N]
  │
  └──► models/dlinear.py (基线 2: 分解线性模型)
         1. MovingAverage(25) 分解为 trend + seasonal
         2. 各自经 Linear(T -> S) 映射并相加 -> [B, S, N]
  │
  ▼
train.py / evaluate.py: MSELoss + Adam + type1 学习率衰减 + 早停(patience=3)
  │
  ▼
results/raw/<run_id>.json  ──► scripts/make_figures.py ──► results/figures/
```

## 与官方仓库的主要工程改造

1. **模块化包结构**：将原仓库根目录散装脚本按 `src/` 布局拆分为配置、数据、模型、指标、训练与 CLI 六个独立模块。
2. **可测试性与防泄漏核验**：新增 `tests/unit/` 与 `tests/integration/`，自动验证官方切分边界、训练期唯一拟合标准化、张量形状与 1-epoch 端到端闭环。
3. **可审计结果输出**：自动记录 Git commit、环境版本、参数量、训练/推理耗时、峰值显存与每轮曲线到原始 JSON。
