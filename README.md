<h1 align="center"><em>⏰ DDL：2027.01.03 24:00</em></h1>

> **⏳ 项目推进节点**
>
> - **2026.12.29（下周二）前**：完成全部项目内容（数据、特征、模型、调参、消融与最终评价等）。
> - **2027.01.01 前**：完成各模块在报告中对应的部分。
> - **2027.01.02**：预留 1 天作为应急缓冲，处理突发情况。
> - **2027.01.03 24:00**：最终截止（即 2027.01.04 00:00 前提交）。

<p align="center"><em>LaTeX 报告工程：<code>reports/latex/</code>（入口 <code>main.tex</code>，编译说明见第 5.1 节）</em></p>

---

# NYC Taxi Trip Duration Prediction

《机器学习》课程开放性项目 · 课题一：纽约出租车行程时间预测（回归）

## 1. 项目基础情况

### 1.1 项目背景

本项目为《机器学习》课程开放性项目，选择**课题一：纽约出租车行程时间预测（回归）**。建模单位是单条出租车行程，任务是根据上车时间、上下车地点、乘客人数等出发时可知的信息，预测行程持续时间 `trip_duration`（单位：秒）。数据来自 Kaggle 的 New York City Taxi Trip Duration 数据集。

### 1.2 数据、目标与评价

| 项目 | 内容 |
|---|---|
| 任务类型 | 回归 |
| 目标变量 | `trip_duration`（行程时间，单位：秒） |
| 原始数据位置 | `dataset/`（只读，不修改；本地保存，不提交到 Git） |
| 训练数据 | `dataset/train/train.csv`，1,458,644 条有标签行程 |
| 测试数据 | `dataset/test/test.csv`，625,134 条无标签行程 |
| 提交格式 | `dataset/sample_submission/sample_submission.csv` |
| 主要评价指标 | RMSE、MAE、R²；验证集 RMSE 用于选参与调参，本地测试集用于最终评价 |
| 本地数据划分 | 80% 训练 / 10% 验证 / 10% 本地测试，固定随机种子 `42` |
| 运行环境 | Conda（Python 3.11） |
| 主要技术栈 | NumPy、pandas、scikit-learn、LightGBM、matplotlib |
| 泄漏字段 | `dropoff_datetime` 与目标直接相关且测试集不存在，禁止作为特征；`id` 不进入模型 |

### 1.3 课程任务要求与本组对应安排

| 课程要求 | 本组安排 |
|---|---|
| 数据探索与预处理 | A 负责数据审计、清洗、固定划分和特征工程，至少构造 10 个有实际意义的特征 |
| 至少 3 种算法比较 | Ridge 线性回归（C）、RandomForest（B）、LightGBM（B），在统一训练/验证集上比较 |
| 至少 2 种算法超参数优化 | B 对 RandomForest 和 LightGBM 开展超参数搜索，报告调参前后验证集指标与耗时 |
| 至少 1 组消融实验 | C 设计消融实验，固定验证集与模型配置，每次只改变一个因素 |
| 统一评价口径 | C 维护 `src/metrics.py`（RMSE/MAE/R²），所有人统一调用 |
| 本地测试集最终评价 | 本地测试集只在最终阶段由 C 使用一次，调参和消融不得使用 |
| 提交实验报告与可运行代码 | 各成员负责自己模块的代码、实验、图表和报告章节，报告按章节分工撰写 |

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
│  ├─ final_test.py                   # C：最终测试集评价与误差分析
│  └─ smoke_test_c.py                 # C：合成数据快速自测
├─ results/                           # 实验结果
│  ├─ README.md
│  ├─ eda/                            # A：数据审计与 EDA 输出
│  ├─ tuning/                         # B：调参日志、对比表、基线快照
│  ├─ ablation/                       # C：消融实验输出
│  └─ final_test/                     # C：最终测试集评价与误差分析
├─ reports/                           # 实验报告草稿
│  ├─ README.md
│  ├─ latex/                          # LaTeX 报告工程（main.tex、preamble.tex、sections/、main.pdf）
│  ├─ sections/                       # 各章节 Markdown 草稿
│  └─ figures/
│     ├─ eda/                         # A：数据与特征图表
│     ├─ modeling/                    # B：模型对比与调参图表
│     └─ evaluation/                  # C：消融、评价与误差分析图表
└─ environment.yml                    # Conda 环境依赖清单（由 A 维护）
```

## 3. 成员分工

### 3.1 分工总表

| 成员 | 负责模块 | 源代码 | 结果与图表 | 报告章节 |
|---|---|---|---|---|
| A | 数据与特征 | `data_prep.py`、`features.py` | `results/eda/`、`reports/figures/eda/` | 问题与数据、预处理与特征工程、数据部分结果、摘要/结论初稿 |
| B | 建模与调参 | `models.py`、`tune.py`、`train_final.py` | `results/tuning/`、`reports/figures/modeling/` | 算法原理与实现、调参方案、模型对比与调参结果、模型分析 |
| C | 评估与消融 | `metrics.py`、`linear_model.py`、`ablation.py`、`final_test.py` | `results/ablation/`、`results/final_test/`、`reports/figures/evaluation/` | 评价与消融设计、消融结果、最终测试结果与误差分析 |

**负责原则：每个成员对自己模块的代码、实验、图表、结果表、报告文字和复现说明全程负责，只修改自己负责的文件；模块之间通过固定产物交接。**

### 3.2 成员 A：数据与特征负责人

- **代码**：`src/data_prep.py`、`src/features.py`。
- **实验**：数据规模、字段类型、缺失、重复、异常检查；`trip_duration` 分布与极端值分析；坐标范围、时间范围、乘客数检查；确定清洗规则并记录清洗前后样本数；生成固定划分与特征矩阵；完成泄漏检查。
- **产出与图表**：`split.parquet`、`features_v1.parquet`、`feature_schema.json`、`feature_groups.json`；数据规模表、缺失/重复/异常统计表、清洗前后对比表、特征清单与含义表；目标分布、时间分布、坐标分布等 EDA 图。
- **报告内容**：主导“问题与数据”“预处理与特征工程”，提供“方法与实验设计”中的数据划分与预处理设计，以及数据与特征部分的“结果”表和图表；汇总全员结果后执笔摘要与结论初稿。
- **交接**：把固定划分、特征矩阵、特征 schema 和特征分组交给 B、C 使用。

### 3.3 成员 B：建模与调参负责人

- **代码**：`src/models.py`、`src/tune.py`、`src/train_final.py`。
- **实验**：RandomForest 基线、LightGBM/HistGradientBoosting 基线；冻结一份 LightGBM 基线配置快照供 C 做消融；对 RandomForest 和 LightGBM 分别进行超参数搜索；按最优参数训练最终模型并生成预测。
- **产出与图表**：树模型验证集 RMSE/MAE/R² 与训练耗时；算法对比表及对比图（纳入 C 提供的 Ridge 结果行）；调参搜索日志、搜索范围表、调参前后对比表与对比图；最终模型配置和预测文件；如做特征重要性/模型解释图，由 B 产出并解释。
- **报告内容**：主导“方法与实验设计”中的算法原理、关键实现、适用条件和超参数搜索方案；主导“结果”中的算法对比与调参结果；撰写模型差异、精度与耗时取舍分析。
- **交接**：把冻结的 LightGBM 基线配置交给 C 做消融；把最终模型或测试集预测文件交给 C 做最终测试评价。

### 3.4 成员 C：评估、线性基线与消融负责人

- **代码**：`src/metrics.py`、`src/linear_model.py`、`src/ablation.py`、`src/final_test.py`。
- **实验**：实现统一评价函数；训练 Ridge/线性回归基线（标准化放在 Pipeline 中，只在训练集拟合）；设计并运行消融实验（固定验证集与基线配置，每次只改变一个因素）；最终模型在留出本地测试集上的正式评价；误差分析。
- **产出与图表**：Ridge 验证集指标与耗时（提供给 B 汇入算法对比表）；消融对照表（基线设置、唯一改动、基线与对照结果、差值、耗时、解释）；消融结果图与学习曲线；最终测试集 RMSE/MAE/R²、预测值-真实值散点图、残差分布图、分组误差图与典型失败样本表。
- **报告内容**：主导“方法与实验设计”中的评价指标、验证方式与消融设计；主导“结果”中的消融实验、最终测试结果与误差分析；撰写消融结果解释、最终误差来源、适用范围与局限。
- **交接**：接收 A 的固定划分和特征文件，接收 B 的冻结基线与最终模型；将自己的 Ridge 结果行提供给 B 汇入算法对比表。

### 3.5 共同遵守

- 原始数据只读，所有处理通过脚本完成并保留随机种子。
- 只修改自己负责的文件；需要变更共享接口时提前通知全组。
- 所有正式结果均需记录数据版本、特征版本、模型参数和训练耗时，保证可复现。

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

C 模块（Ridge 基线、消融实验、最终测试评价）的完整复现命令、输入依赖和输出文件清单见 `src/README.md` 的“C 模块复现步骤”；在等待 A/B 产物期间，可运行 `python src/smoke_test_c.py` 使用合成数据快速自测 C 模块。

### 5.1 报告 LaTeX 工程位置与编译

实验报告的 LaTeX 工程位于 `reports/latex/`，入口文件为 `reports/latex/main.tex`，各章节位于 `reports/latex/sections/`，使用说明与分工见 `reports/latex/README.md`。在项目根目录执行：

```powershell
cd reports/latex
latexmk -xelatex main.tex
```

编译生成的报告为 `reports/latex/main.pdf`。各成员只修改自己负责的 `sections/*.tex` 章节文件，具体分工见 `reports/latex/README.md`。

## 6. 参考数据来源

New York City Taxi Trip Duration（Kaggle）。原始数据位于 `dataset/`，仅用于本地实验，不提交到 Git 仓库；仓库中仅保留 `dataset/README.md` 作为项目结构占位（原始数据来自本地原项目文件夹里的 `1-nyc-taxi-trip-duration`）。

