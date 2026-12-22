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
| `ablation.py` | C | 固定验证集与基线模型，按特征组做消融实验；输出消融表、配置与结果图 |
| `final_test.py` | C | 最终模型在本地留出测试集上的正式评价与误差分析 |
| `smoke_test_c.py` | C | 合成数据快速自测，串联验证 C 模块各脚本 |

## C 模块输入输出约定

### 输入文件

| 文件 | 提供方 | 必需内容 |
|---|---|---|
| `artifacts/features_v1.parquet` | A | `id`、`split`（`train` / `validation` / `test`）、`trip_duration`，以及全部特征列；本地 `test` 划分带标签 |
| `artifacts/feature_schema.json` | A | 可解析出模型特征列名；不得包含 `id`、`split`、`trip_duration` |
| `artifacts/feature_groups.json` | A | `{组名: [列名, ...]}`，供特征组消融使用 |
| `results/tuning/baseline_config.json` | B | 至少包含 `model` 与 `params` 字段；也兼容 `model_name` / `best_params` 等别名 |
| `results/tuning/final_test_predictions.csv` | B | 至少包含 `id`、`prediction` 两列，覆盖本地 `split == "test"` 的全部样本 |

### 输出文件与字段

| 文件 | 主要字段 |
|---|---|
| `results/linear/ridge_validation.csv` | `model, alpha, standardize, feature_version, n_train, n_val, n_features, rmse, mae, r2, n, train_time_sec, predict_time_sec, random_state` |
| `results/ablation/ablation.csv` | `experiment_id, baseline_setting, change, model, feature_version, random_state, n_train, n_val, n_features, baseline_rmse, baseline_mae, baseline_r2, baseline_train_time_sec, rmse, mae, r2, delta_rmse, delta_mae, delta_r2, train_time_sec, predict_time_sec, explanation` |
| `results/ablation/ablation_config.json` | 模型名、特征版本、随机种子、基线配置、特征列、移除组、学习曲线比例 |
| `results/ablation/ablation_standardization.csv` | 字段同 `ablation.csv`；`experiment_id` 为 `baseline`（启用标准化）与 `no_standardization` |
| `results/ablation/ablation_standardization_config.json` | Ridge 的 `alpha`、特征版本、随机种子、特征列 |
| `results/final_test/final_metrics.csv` | `model, feature_version, eval_split, n, rmse, mae, r2` |
| `results/final_test/final_predictions.csv` | `id, trip_duration, prediction, residual, abs_error`，其中 `residual = trip_duration - prediction` |
| `results/final_test/error_by_group.csv` | `group_name, group_column, group_value, n, rmse, mae, r2, mean_residual, error_share`；`error_share` 为该组绝对误差之和占全部测试样本绝对误差之和的百分比 |
| `results/final_test/largest_errors.csv` | `id, trip_duration, prediction, residual, abs_error`，并附带自动检测到的分组列（如 `pickup_hour`、`haversine_distance_bin`、`passenger_count`） |

### 输出图表

| 文件 | 生成脚本 | 内容 |
|---|---|---|
| `reports/figures/evaluation/ablation_feature_groups.png` | `ablation.py` | 特征组剔除后的验证集 \(\Delta\)RMSE 对比 |
| `reports/figures/evaluation/ablation_learning_curve.png` | `ablation.py` | 验证集 RMSE 随训练样本比例变化 |
| `reports/figures/evaluation/ablation_standardization.png` | `ablation.py` | Ridge 标准化开关的 RMSE / MAE 对比 |
| `reports/figures/evaluation/pred_vs_true.png` | `final_test.py` | 本地测试集预测值—真实值散点图 |
| `reports/figures/evaluation/residual_hist.png` | `final_test.py` | 本地测试集残差分布（真实值减预测值） |
| `reports/figures/evaluation/rmse_by_<分组名>.png` | `final_test.py` | 各分组 RMSE 柱状图，如 `rmse_by_hour.png`、`rmse_by_distance.png` |

## C 模块复现步骤

以下命令均在项目根目录执行，使用根目录 `environment.yml` 创建的 Conda 环境。

### 0. 合成数据快速自测（不依赖 A/B）

```powershell
python src/smoke_test_c.py
```

成功时输出 `C_SMOKE_TEST_OK`。若需要保留自测输出：

```powershell
python src/smoke_test_c.py --output-dir temp/smoke_c
```

### 1. Ridge 线性基线

依赖：`artifacts/features_v1.parquet`、`artifacts/feature_schema.json`。

```powershell
python src/linear_model.py `
  --features artifacts/features_v1.parquet `
  --schema artifacts/feature_schema.json `
  --output results/linear/ridge_validation.csv
```

### 2. Ridge 标准化消融（可先于 B 执行）

```powershell
python src/ablation.py `
  --include-standardization `
  --output-dir results/ablation `
  --figure-dir reports/figures/evaluation
```

### 3. 主消融：特征组剔除 + 学习曲线

依赖：A 的 `artifacts/feature_groups.json`、B 的 `results/tuning/baseline_config.json`。

```powershell
python src/ablation.py `
  --baseline-config results/tuning/baseline_config.json `
  --drop-groups all `
  --learning-curve 0.25,0.5 `
  --output-dir results/ablation `
  --figure-dir reports/figures/evaluation
```

只移除部分特征组时，把 `all` 换成实际组名，例如：

```powershell
python src/ablation.py `
  --baseline-config results/tuning/baseline_config.json `
  --drop-groups time,distance `
  --learning-curve 0.25,0.5
```

### 4. 最终测试集评价与误差分析

依赖：B 的 `results/tuning/final_test_predictions.csv`（至少含 `id,prediction`，覆盖全部 `split == "test"` 样本）。

```powershell
python src/final_test.py `
  --features artifacts/features_v1.parquet `
  --predictions results/tuning/final_test_predictions.csv `
  --model-name <最终模型名> `
  --output-dir results/final_test `
  --figure-dir reports/figures/evaluation
```

本地测试集只应运行一次；运行后核对 `results/final_test/final_metrics.csv` 和 `reports/figures/evaluation/` 下的图表。

### 5. 输出文件

C 模块的输出字段和图表清单见上节“输入输出约定”，报告中的数字应能追溯到 `results/linear/`、`results/ablation/` 和 `results/final_test/`。

## 开发约定

- 相对路径以项目根目录为基准。
- 不写死本机绝对路径，不提交 `.pyc` 与临时文件。
- 所有随机过程显式设置随机种子。
- 预处理、标准化、编码、聚类等只在训练集上拟合。
