# artifacts

固定中间产物目录，由 **A（数据与特征负责人）** 生成，**B、C 只读**。

## 约定

| 文件 | 生成者 | 内容 |
|---|---|---|
| `split.parquet` | A | `id, split`；`split` 取值为 `train` / `validation` / `test` |
| `features_v1.parquet` | A | `id, split`、全部特征列、`trip_duration` |
| `feature_schema.json` | A | 特征列名、数据类型、含义、是否缺失 |
| `feature_groups.json` | A | 特征分组：`time`、`distance`、`coord`、`category`、`spatial`、`interaction` 等 |

## 版本规则

- 划分方案固定后不再更改；如需调整，必须全组确认并同步所有实验。
- 特征 schema 冻结后只追加列、不修改已有列定义；结构性调整发布 `features_v2.parquet` 并通知全组。
- 正式结果必须注明使用的特征版本。
- 该目录下的 `.parquet` 等生成文件不提交 Git（见根目录 `.gitignore`）。
