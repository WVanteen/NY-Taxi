# dataset

原始数据集目录，**只读**，不得在此目录中直接修改 CSV 文件。所有清洗、划分和特征构造均通过 `src/` 中的脚本生成到 `artifacts/`。

## 文件说明

| 文件 | 行数（不含表头） | 大小 | 说明 |
|---|---:|---:|---|
| `train/train.csv` | 1,458,644 | 约 201 MB | 有标签训练数据 |
| `test/test.csv` | 625,134 | 约 71 MB | 无标签测试数据，缺 `dropoff_datetime` 和 `trip_duration` |
| `sample_submission/sample_submission.csv` | 625,134 | 约 8.8 MB | 提交格式示例 |

## 字段说明

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | 整数 | 行程唯一标识 |
| `vendor_id` | 整数 | 供应商编号，取值 1 或 2 |
| `pickup_datetime` | 时间字符串 | 上车时间 |
| `dropoff_datetime` | 时间字符串 | 下车时间，仅训练集有；与目标强相关，**禁止作为特征** |
| `passenger_count` | 整数 | 乘客人数 |
| `pickup_longitude` / `pickup_latitude` | 浮点数 | 上车点经纬度 |
| `dropoff_longitude` / `dropoff_latitude` | 浮点数 | 下车点经纬度 |
| `store_and_fwd_flag` | 字符串 | 是否缓存后发送，取值 Y/N |
| `trip_duration` | 整数 | 目标变量，行程时间（秒），仅训练集有 |

## 注意事项

- `dataset/` 下的 CSV 仅保存在本地，不提交到 Git 仓库；仓库中只保留本 README 作为目录结构占位。原始数据只读，不得直接修改或覆盖；清洗、划分和特征构造统一由脚本输出到 `artifacts/`。
- 数据质量问题（缺失、重复、异常值等）由 A 在数据审计中确认，结论写入 `results/eda/` 和报告。
