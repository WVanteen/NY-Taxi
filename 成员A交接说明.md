# NYC Taxi 数据与特征交接 · v1

课题一使用课程包 `Problem.zip` 中的 `Problem/1-nyc-taxi-trip-duration/`。本版本只用其中的 `train.csv` 生成有标签样本，竞赛 `test.csv` 与提交样例只作结构核对。

## 直接交给 B、C

将数据包解压至仓库根目录，确认下面四个文件位于 `artifacts/`。不需要重新划分或清洗。原始 CSV 和中间产物遵守仓库的忽略规则，在组内单独交接。

| 文件 | 内容 |
|---|---|
| split.parquet | 字符串 id 与 train、validation、test 一一对应，保留 id 前缀 |
| features_v1.parquet | 按 id 排序，含 id、split、24 列数值输入和秒数标签 trip_duration |
| feature_schema.json | features 数组中的 name、group、dtype、description、missing 给出有序列名及含义 |
| feature_groups.json | time 9、coord 4、distance 5、category 2、spatial 2、interaction 2 |

### 训练和验证示例

在仓库根目录的 Python 环境中运行。正式训练与调参使用验证集 RMSE 比较，测试集留至最后一次评价。

```python
from src.features import FEATURE_GROUPS, get_feature_columns, load_features

cols = get_feature_columns()
train = load_features(split="train")
valid = load_features(split="validation")
X_train, y_train = train[cols], train["trip_duration"]
X_valid, y_valid = valid[cols], valid["trip_duration"]
assert X_train.shape == (1157039, 24)
assert X_valid.shape == (144629, 24)
```

只用上述白名单建模。不要把 id、split、trip_duration、下车时间、实际行程速度或缓存转发状态加入特征。类别组为供应商编号和乘客数。若模型需要标准化或额外编码，只在训练集拟合。剔除距离组后，坐标、空间与交互组仍携带部分距离信息，解释消融时应注明这一点。

最终模型确定后，B 交付的预测表按本地测试集的 144,629 个字符串 id 对齐，列名使用 `id,prediction`，预测以秒计。不要用 625,134 条竞赛无标签记录替代本地测试集。

## 从原始数据复现

从三个内层 zip 各取同名 CSV，放在以下路径。正式数据的原始 SHA-256 和行列数见 `results/eda/data_files.csv`。

```text
dataset/train/train.csv
dataset/test/test.csv
dataset/sample_submission/sample_submission.csv
```

在仓库根目录执行，环境定义使用 Python 3.11。生成本版文件时实际使用的软件版本记录于 `results/eda/run.json`。

```powershell
conda env create -f environment.yml
conda activate ny-taxi
python src/data_prep.py
python src/features.py
python -m unittest discover -s tests -v
```

第一步数据脚本生成本地缓存 `artifacts/cleaned.parquet` 和固定划分，若与已存在的划分不一致会停止写入。第二步生成特征表、字典、分组和分布检查表。测试需使用包含 C 模块的项目仓库，生成 v1 后再运行可覆盖全部 4 项。

## 样本范围与结果核查

1,458,644 条原始记录中，没有缺失、重复 id 或完全重复的行。保留时长 30 至 7,200 秒、乘客 1 至 6 人、两端经度均在 [-74.30, -73.65]、纬度均在 [40.45, 40.95] 内且起终点不同的行程。筛选后保留 1,446,297 条。按编号排序、种子 42 随机排列，最前两个十分位依次作本地测试和验证，余下作训练。按实际时长筛选限定了研究对象，评价结果不可直接外推至所有线上行程。用实际下车位置近似出发时申报的目的地。

| 核查项 | results/eda 下的文件 |
|---|---|
| 文件规模、缺失、重复、时间和坐标范围 | data_files.csv、field_audit.csv、run.json |
| 各规则命中和净删除、乘客人数分布、划分规模 | cleaning.csv、passengers.csv、split_counts.csv |
| 原始全表和清洗后训练集时长、训练集时段与距离统计 | target_stats.csv、trips_weekday_hour.csv、duration_by_distance.csv |
| 输入含义、类型与各集合输入分布 | feature_list.csv、feature_by_split.csv |

图表位于 `reports/figures/eda/`，在 `reports/latex/` 下编译 `main.tex`。第 1、2 章、第 3.1 节和第 8 章的数据复现步骤已填写。摘要与结论需等 B、C 正式结果后统一定稿。仓库中原有的 main.pdf 是旧模板。代码包基于主分支 52482f2，合并共享章节时请保留其他成员的最新文字。

## 结论初稿的验证集复核

第 7 章可编辑文本见 `reports/sections/07_结论初稿.md`。以下代码在仓库根目录执行，使用成员 C 的 Ridge 实现复核初稿中的数值，输出至成员 A 的统计目录。均值只由训练样本计算，两个方法使用完全相同的验证样本。

```python
import numpy as np
import pandas as pd
from src.features import ART, EDA, load_features
from src.linear_model import run_ridge
from src.metrics import evaluate

train, valid = [load_features(split=s) for s in ("train", "validation")]
avg = train.trip_duration.mean()
base = evaluate(valid.trip_duration, np.full(len(valid), avg))
ridge = run_ridge(pd.concat([train, valid]), schema_path=ART / "feature_schema.json")
rows = []
for name, m in [("train_mean", base), ("ridge_alpha1_standardized", ridge)]:
    rows.append(dict(model=name, split="validation", version="v1", seed=42,
                     n_train=len(train), n_val=len(valid), train_mean_s=avg,
                     rmse=m["rmse"], mae=m["mae"], r2=m["r2"],
                     rmse_reduction_pct=100*(1-m["rmse"]/base["rmse"])))
pd.DataFrame(rows).to_csv(EDA / "conclusion_validation.csv", index=False)
```
