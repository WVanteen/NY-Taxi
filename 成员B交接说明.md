# NYC Taxi 建模与调参交接 · 成员 B（马振杰 / 20241401219）

本交接说明对应成员 B 负责的树模型构建、基线冻结、超参数调优、最终本地测试集预测以及报告第 3.2、3.4、3.6 节、第 4 章与第 8 章复现说明。所有正式实验均基于成员 A 交付的 `v1` 特征（24 列，固定划分 `train=1,157,039 / validation=144,629 / test=144,629`，主随机种子 `42`），全程严格隔离本地测试集真实标签。

---

## 一、直接交给成员 C 的核心产物

以下文件已随仓库提交至 `src/` 与 `results/tuning/`，且已通过 `src/ablation.py` 与 `src/final_test.py` 接口实测核验，成员 C 可直接运行主消融与一次性最终测试评价：

| 交付文件 | 用途 | 关键校验结果 |
|---|---|---|
| `src/models.py` | 模型注册表与工厂 `make_model(name, **params)` | 兼容 `ablation.py` 的 `load_model_factory_from_config`；无硬编码列名，移除任意特征组均可稳定运行 |
| `results/tuning/baseline_config.json` | 冻结的 LightGBM 基线配置（300 棵树，供 C 主消融） | 经 `ablation.py` 工厂独立重建，验证集 RMSE = `284.412825 s`，与 B 基线差值 `0.000000 s` |
| `results/tuning/final_test_predictions.csv` | 最优模型（#22 LightGBM，2,651 棵树）本地测试集预测（供 C 最终测试评价） | 列名 `id,prediction`，恰好 `144,629` 行，字符串 `id` 唯一且与 `artifacts/split.parquet` 集合及顺序完全一致，无 NaN/Inf |

> **注意区分两份交付模型**：主消融使用 `baseline_config.json`（300 棵树冻结基线）；最终测试评价使用 `final_test_predictions.csv`（2,651 棵树调参后最优 LightGBM，评价标签填 `lightgbm_tuned`）。

### 成员 C 的复现命令（项目根目录，PowerShell 单行）

正式测试评价已完成。以下命令用于从头复现，单独核对 B 的输出无需再次运行最终评价。

```powershell
# 1. 主消融实验（特征组剔除 + 训练样本量学习曲线，依赖 src/models.py 与 baseline_config.json）
python src/ablation.py --baseline-config results/tuning/baseline_config.json --drop-groups all --learning-curve 0.25,0.5 --output-dir results/ablation --figure-dir reports/figures/evaluation

# 2. 本地测试集一次性正式评价与误差分析（依赖 final_test_predictions.csv）
python src/final_test.py --features artifacts/features_v1.parquet --predictions results/tuning/final_test_predictions.csv --model-name lightgbm_tuned --output-dir results/final_test --figure-dir reports/figures/evaluation
```

> **提示**：
> - `final_test_predictions.csv` 保持了模型原始无约束 L2 预测输出，其中有 15 条预测低于 30 s（占比 0.0104%），含 11 条负值（占比 0.0076%，最小值 `-259.06 s`）。`final_model_summary.json` 的 `validation_clipping` 记录验证集上 0 秒、30 秒两种下界的检查结果。验证集敏感性检验表明裁剪对 RMSE 影响仅 `0.0007~0.0013 s`，为保持实验口径一致未对测试集做后处理，第 4.3.3 节已作说明，第 6 章已讨论负值预测及改进方向。
> - `results/tuning/baseline_config.json` 存在后，若需单独重跑 Ridge 标准化消融（`--include-standardization`）而不触发主消融，请显式将 `--baseline-config` 指向不存在的占位路径。

---

## 二、正式验证集实验摘要（摘要与结论核对依据）

| 模型 | 验证集 RMSE（秒） | MAE（秒） | R² | 单次训练（秒） | 验证预测（秒） | 累计搜索（秒） |
|---|---:|---:|---:|---:|---:|---:|
| Ridge 线性回归（C 基线） | 354.9338 | 237.1807 | 0.702645 | 7.448 | 0.107 | — |
| RandomForest（预设约束基线） | 299.2527 | 191.8474 | 0.788623 | 73.754 | 0.291 | — |
| RandomForest（调参后，#14） | 285.9567 | 180.2197 | 0.806989 | 368.443 | 0.906 | 2,159.116（14 组） |
| LightGBM（冻结基线） | 284.4128 | 180.4986 | 0.809068 | 7.630 | 0.226 | — |
| **LightGBM（调参后，#22 最终胜出）** | **269.4305** | **165.9863** | **0.828654** | **235.463** | **7.388** | **3,181.242（24 组）** |

- **核心收益**：最终 LightGBM 相比 Ridge 验证集 RMSE 降低 **85.5032 s（-24.09%）**，相比 LightGBM 基线降低 **14.9823 s（-5.27%）**，相比调参后 RandomForest 降低 **16.5261 s** 且训练更快。
- **最优模型参数**：`n_estimators=2651`（早停自然收敛，实际执行 2,751/3,000 轮）、`learning_rate=0.03`、`num_leaves=255`、`max_depth=-1`、`min_child_samples=100`、`subsample=1.0`、`colsample_bytree=1.0`、`reg_alpha=0.0`、`reg_lambda=5.0`、`random_state=42`、`n_jobs=12`、`deterministic=True`、`force_col_wise=True`。
- **特征 Gain 重要性（按组汇总）**：`distance` 76.40%（其中 `haversine_distance` 72.35%）、`time` 13.10%、`coord` 6.21%、`spatial` 3.06%、`interaction` 1.09%、`category` 0.13%；`log_distance` 因属单调变换在本次树分裂中 Gain/Split 为 0。

---

## 三、成员 B 全部产物与复现命令

### 1. 代码、结果与图表清单
- **源代码**：`src/models.py`、`src/tune.py`、`src/train_final.py`
- **结果文件（`results/tuning/`）**：`baseline_config.json`、`best_params.json`、`model_comparison.csv`、`tuning_before_after.csv`、`rf_tuning_log.csv`、`lgbm_tuning_log.csv`、`feature_importance.csv`、`env_info.json`、`final_test_predictions.csv`、`final_model_summary.json`
- **建模图表（`reports/figures/modeling/`，300 DPI）**：`model_comparison.png`、`tuning_curve.png`、`feature_importance.png`
- **已更新 LaTeX 报告文件**：
  - `reports/latex/preamble.tex`（填入成员 B 封面姓名/学号）
  - `reports/latex/sections/03_methods_design.tex`（第 3.2 节模型原理、第 3.4 节超参数搜索、第 3.6 节运行环境与计时方法）
  - `reports/latex/sections/04_model_results.tex`（第 4 章全章）
  - `reports/latex/sections/08_team_reproduction.tex`（填入 B 分工信息、修正复现先后顺序并补充 B 命令）
  - `reports/latex/main.pdf`（编译后的报告，模型配置见表 12 和 `results/tuning/best_params.json`）

### 2. 复现命令（基于 `environment.yml` 对应 Python 3.11 环境）

```powershell
# 完整复现基线冻结、两阶段调参、干净重训与 3 张图表（预计 1.5 小时左右）
python src/tune.py

# 同一批次中断后恢复，沿用原输出目录、数据、种子及线程数
python src/tune.py --resume

# 单独核对基线，输出至 results/tuning/baseline_only/，不覆盖正式快照或搜索记录
python src/tune.py --only-baseline

# 仅基于 results/tuning/*.csv 重绘 3 张图表（约 5 秒）
python src/tune.py --plot-only

# 仅在训练集上重训最终模型并导出 144,629 条本地测试集预测（约 3~4 分钟）
python src/train_final.py

# 快速小样本链路自测（自动隔离至系统临时目录，禁止覆盖正式目录）
python src/tune.py --mode quick
```

---

## 四、定稿核对

- 最终模型是 LightGBM 第 22 组，固定 2,651 棵树。第 5 章使用同一次训练的验证集指标与测试集预测。配置中的模型键为 `lightgbm`，最终评价表中的标签为 `lightgbm_tuned`。
- 调参用基线 RMSE 为 284.4128 秒，C 的消融实验同批基线为 284.3018 秒。两个批次相差约 0.111 秒，目前无法确认原因。调参收益和消融差值分别使用各自批次的基线。
- B 的实验机经系统查询为 Windows 11 家庭中文版（Build 26300）。原环境快照由 Python 自动识别为 Windows 10，保留原记录供核对。第 5 章的消融环境由 C 按实际运行设备确认。
- 在 `reports/latex/` 执行 `latexmk -xelatex main.tex` 生成报告。表 7 列出搜索空间，表 9 至表 12 列出验证指标、调参收益、随机森林参数对照及最终参数。
