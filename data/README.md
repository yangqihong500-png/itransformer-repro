# 数据卡（Data Card）

本目录默认不提交原始大数据 CSV（已通过 `.gitignore` 排除 `data/raw/`）。请运行 `python scripts/download_data.py` 获取并核验以下公开基准数据集。

| 字段 | ETTh1 | Weather |
| :--- | :--- | :--- |
| **来源** | ETT-small（Zhou et al., Informer, AAAI 2021）<br>官方仓库：`zhouhaoyi/ETDataset` | 德国马普生物地球化学研究所 2020 年气象站公开数据<br>整理自 Autoformer / Time-Series-Library |
| **许可与隐私** | 公开学术基准，不含任何个人敏感信息 | 公开学术气象监测数据，不含任何个人敏感信息 |
| **规模** | 17,420 行 × 8 列（1 列 `date` + 7 个数值变量） | 52,696 行 × 22 列（1 列 `date` + 21 个数值变量） |
| **采样频率** | 1 小时（Hourly） | 10 分钟（10min） |
| **官方划分规则** | 严格按时间顺序：`Train [0, 8640)`，`Val [8640-T, 11520)`，`Test [11520-T, 14400)` | 严格按时间顺序 7:1:2：`Train [0, 0.7N)`，`Val [0.7N-T, 0.8N)`，`Test [0.8N-T, N)` |
| **预处理与防泄漏** | `StandardScaler` **严格仅在训练集拟合**，随后变换全序列；时间特征归一化到 `[-0.5, 0.5]` | 同左；目标列 `OT` 按官方 `Dataset_Custom` 约定置于末尾 |
| **质量检查** | 加载时自动检查 `date` 列存在性与全表无 NaN/Inf（见 `src/itransformer_repro/data.py` 与 `tests/unit/test_data.py`） | 同左 |
