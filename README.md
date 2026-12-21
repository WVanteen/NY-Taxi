# NYC Taxi Trip Duration Prediction

《机器学习》课程开放性项目 · 课题一：纽约出租车行程时间预测（回归）

## 1. 项目概况

| 项目 | 内容 |
|---|---|
| 任务类型 | 回归 |
| 目标变量 | `trip_duration`（行程时间，单位：秒） |
| 训练数据 | `dataset/train/train.csv`，1,458,644 条有标签行程 |
| 测试数据 | `dataset/test/test.csv`，625,134 条无标签行程 |
| 提交格式 | `dataset/sample_submission/sample_submission.csv` |
| 主要评价指标 | RMSE、MAE、R²，其中验证集 RMSE 用于选参与调参 |
| 本地数据划分 | 80% 训练 / 10% 验证 / 10% 本地测试，随机种子 `42` |
| 运行环境 | Conda（Python 3.11） |
| 主要技术栈 | NumPy、pandas、scikit-learn、LightGBM、matplotlib |

## 2. 目录结构

```text
NY-Taxi/
├─ README.md                          # 项目总说明
├─ .gitignore                         # Git 忽略规则
├─ dataset/                           # 原始数据，只读，不修改
│  ├─ README.md                       # 数据字段与文件说明
│  ├─ train/train.csv                 # 有标签训练数据
│  ├─ test/test.csv                   # 无标签测试数据
│  └─ sample_submission/sample_submission.csv
├─ artifacts/                         # 固定中间产物，A 负责生成，B/C 只读
│  ├─ README.md
│  ├─ split.parquet                   # id -> train/validation/test
│  ├─ features_v1.parquet             # id、split、特征列、trip_duration
│  ├─ feature_schema.json             # 特征列名、类型、含义
│  └─ feature_groups.json             # 特征分组（时间/距离/空间/类别等）
├─ src/                               # 各模块源代码
│  ├─ README.md                       # 文件归属与接口约定
│  ├─ data_prep.py                    # A：数据清洗与固定划分
│  ├─ features.py                     # A：特征构造、特征加载
│  ├─ models.py                       # B：模型接口与模型注册表
│  ├─ tune.py                         # B：超参数搜索
│  ├─ train_final.py                  # B：最终模型训练与预测
│  ├─ metrics.py                      # C：统一评价函数
│  ├─ linear_model.py                 # C：Ridge 线性基线
│  ├─ ablation.py                     # C：消融实验
│  └─ final_test.py                   # C：最终测试集评价与误差分析
├─ results/                           # 实验结果
│  ├─ README.md
│  ├─ eda/                            # A：数据审计与 EDA 输出
│  ├─ tuning/                         # B：调参日志、对比表、基线快照
│  ├─ ablation/                       # C：消融实验输出
│  └─ final_test/                     # C：最终测试集评价与误差分析
├─ reports/                           # 实验报告草稿
│  ├─ README.md
│  ├─ sections/                       # 各章节 Markdown 草稿
│  └─ figures/
│     ├─ eda/                         # A：数据与特征图表
│     ├─ modeling/                    # B：模型对比与调参图表
│     └─ evaluation/                  # C：消融、评价与误差分析图表
└─ environment.yml                    # Conda 环境依赖清单（由 A 维护）
```

## 3. 模块与分工

| 成员 | 负责模块 | 源代码 | 结果与图表 | 报告章节 |
|---|---|---|---|---|
| A | 数据与特征 | `data_prep.py`、`features.py` | `results/eda/`、`reports/figures/eda/` | 问题与数据、预处理与特征工程、数据部分结果、摘要/结论初稿 |
| B | 建模与调参 | `models.py`、`tune.py`、`train_final.py` | `results/tuning/`、`reports/figures/modeling/` | 算法原理与实现、调参方案、模型对比与调参结果、模型分析 |
| C | 评估与消融 | `metrics.py`、`linear_model.py`、`ablation.py`、`final_test.py` | `results/ablation/`、`results/final_test/`、`reports/figures/evaluation/` | 评价与消融设计、消融结果、最终测试结果与误差分析 |

每个成员对自己模块的**代码、实验、图表、结果表和报告文字**全程负责，只修改自己负责的文件。

## 4. 实验与复现约定

1. **固定划分**：所有人统一使用 `artifacts/split.parquet`，不得各自重新划分。
2. **防止泄漏**：`dropoff_datetime` 与 `trip_duration` 直接相关且测试集不含该字段，禁止作为特征；`id` 不进入模型。标准化、缺失值填补、类别编码、特征选择等只在训练集上拟合。
3. **统一评价**：所有模型统一调用 `src/metrics.py` 计算 RMSE、MAE、R²；调参统一以验证集 RMSE 为主。
4. **测试集锁定**：本地测试集只在最终评价阶段由 C 使用一次，调参、消融和模型选择不得使用测试集。
5. **版本记录**：所有正式结果需记录数据版本、特征版本、随机种子、主要参数和训练耗时。
6. **路径规范**：代码和命令统一使用项目相对路径，不写死本机绝对路径。
7. **环境规范**：使用 Conda 管理 Python 环境，依赖清单统一写入根目录 `environment.yml`（由 A 维护），不在项目目录内创建 Python 虚拟环境。

## 5. 复现方式

```powershell
# 1. 创建并激活 Conda 环境
conda create -n ny-taxi python=3.11 -y
conda activate ny-taxi

# 2. 安装项目依赖（二选一）
conda env update -n ny-taxi -f environment.yml
# 或按 environment.yml 中的 pip 依赖安装

# 3. 各模块运行命令由负责人补充到对应目录 README 及报告附录
```

所有成员使用同一份 `environment.yml`，并在报告中记录 Python 版本与主要库版本。

## 6. 参考数据来源

New York City Taxi Trip Duration（Kaggle）。原始数据位于 `dataset/`，仅用于本地实验，不提交到 Git 仓库。
