# src

各模块源代码目录。每人只修改自己负责的文件。

## 文件归属与接口

| 文件 | 负责人 | 说明 |
|---|---|---|
| `data_prep.py` | A | 读取原始数据、清洗、固定划分，输出 `split.parquet` |
| `features.py` | A | 特征构造、特征加载；提供 `get_feature_columns()` 与 `FEATURE_GROUPS` |
| `models.py` | B | 模型工厂/注册表，统一风格 `fit(X, y)` / `predict(X)` |
| `tune.py` | B | RandomForest 与 LightGBM 的超参数搜索 |
| `train_final.py` | B | 按最优参数训练最终模型并生成测试集预测 |
| `metrics.py` | C | `evaluate(y_true, y_pred)`，返回 RMSE、MAE、R²、样本数 |
| `linear_model.py` | C | Ridge 线性回归基线（标准化放在 Pipeline 中） |
| `ablation.py` | C | 固定验证集与基线模型，按特征组做消融实验 |
| `final_test.py` | C | 最终模型在本地留出测试集上的正式评价与误差分析 |

## 开发约定

- 相对路径以项目根目录为基准。
- 不写死本机绝对路径，不提交 `.pyc` 与临时文件。
- 所有随机过程显式设置随机种子。
- 预处理、标准化、编码、聚类等只在训练集上拟合。
