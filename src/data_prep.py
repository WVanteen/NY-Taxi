"""课程数据审计、固定样本范围和划分。运行 python src/data_prep.py。"""
from pathlib import Path
import hashlib
import json
import platform
from importlib.metadata import version

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
EDA = ROOT / "results/eda"
FIG = ROOT / "reports/figures/eda"
SEED = 42
COORDS = [f"{end}_{axis}" for end in ("pickup", "dropoff")
          for axis in ("longitude", "latitude")]
INPUTS = ["vendor_id", "pickup_datetime", "passenger_count", *COORDS]
TARGET = "trip_duration"
TRAIN = ROOT / "dataset/train/train.csv"


def save_table(df, name):
    df.to_csv(EDA / f"{name}.csv", index=False, encoding="utf-8-sig")


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
                    + "\n", encoding="utf-8")


def file_info(path, df):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(file=path.name, rows=len(df), columns=len(df.columns),
                duplicate_ids=int(df.id.duplicated().sum()),
                missing=int(df.isna().sum().sum()), sha256=digest)


def clean(df):
    """各规则同时统计全部命中数和依次扣除后的净删除数。"""
    if df.id.isna().any() or df.id.duplicated().any():
        raise ValueError("id 缺失或重复，请先核查原始文件，不能自动决定行程归属")
    same = ((df.pickup_latitude == df.dropoff_latitude)
            & (df.pickup_longitude == df.dropoff_longitude))
    in_area = np.logical_and.reduce([
        df[c].between(-74.30, -73.65) if c.endswith("longitude")
        else df[c].between(40.45, 40.95) for c in COORDS])
    rules = {
        "missing_required": df[INPUTS + [TARGET]].isna().any(axis=1),
        "invalid_vendor": ~df.vendor_id.isin([1, 2]),
        "duration_lt_30": df[TARGET] < 30,
        "duration_gt_7200": df[TARGET] > 7200,
        "passengers_outside_1_6": ~df.passenger_count.isin(range(1, 7)),
        "outside_study_area": ~in_area,
        "identical_endpoints": same,
    }
    keep = pd.Series(True, index=df.index)
    audit = []
    for rule, mask in rules.items():
        removed = int((keep & mask).sum())
        keep &= ~mask
        audit.append(dict(rule=rule, flagged=int(mask.sum()), removed=removed,
                          remaining=int(keep.sum())))
    return df.loc[keep, ["id", *INPUTS, TARGET]].copy(), pd.DataFrame(audit)


def make_split(ids):
    """先按字符串 id 排序，使 CSV 行顺序不影响划分。"""
    if len(ids) < 10 or ids.isna().any() or not ids.astype(str).is_unique:
        raise ValueError("划分至少需要 10 条行程且 id 必须唯一")
    ids = np.sort(ids.to_numpy(dtype=str))
    order = np.random.default_rng(SEED).permutation(len(ids))
    n = len(ids) // 10
    split = np.full(len(ids), "train", dtype="U10")
    split[order[:n]] = "test"
    split[order[n:2*n]] = "validation"
    return pd.DataFrame({"id": ids, "split": split})


def target_stats(s, scope):
    return dict(scope=scope, n=len(s), mean=s.mean(), std=s.std(), minimum=s.min(),
                median=s.median(), p95=s.quantile(.95), p99=s.quantile(.99),
                maximum=s.max())


def plot_setup():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#c0ccd5", "axes.titleweight": "bold",
                         "axes.titlelocation": "left", "axes.titlepad": 12,
                         "text.color": "#17344b", "axes.labelcolor": "#39576b",
                         "xtick.color": "#39576b", "ytick.color": "#39576b"})
    return plt


def plots(train):
    plt = plot_setup()
    teal, blue = "#098579", "#245d92"
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.1), layout="constrained")
    for ax, x, xlabel, color in [
        (axes[0], train[TARGET], "Duration (seconds)", blue),
        (axes[1], np.log1p(train[TARGET]), "ln(1 + duration in seconds)", teal)
    ]:
        ax.hist(x, bins=65, color=color)
        ax.set(xlabel=xlabel, ylabel="Trips", title=f"Median  {x.median():,.2f}")
        ax.axvline(x.median(), color="#df7538", lw=1.7, ls="--")
        ax.grid(axis="y", alpha=.15)
    fig.savefig(FIG / "eda_target_distribution.png", dpi=210)
    plt.close(fig)

    counts = pd.crosstab(train.pickup_datetime.dt.dayofweek,
                         train.pickup_datetime.dt.hour).reindex(
                             index=range(7), columns=range(24), fill_value=0)
    counts.index.name = "weekday"
    save_table(counts.reset_index(), "trips_weekday_hour")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6),
                                      layout="constrained", width_ratios=[1.25, 1])
    im = left.imshow(counts, aspect="auto", cmap="YlGnBu")
    left.set_yticks(range(7), "Mon Tue Wed Thu Fri Sat Sun".split())
    left.set_xticks(range(0, 24, 3))
    left.set(title="Trips by weekday and hour", xlabel="Pickup hour")
    fig.colorbar(im, ax=left, orientation="horizontal", shrink=.8, pad=.18)
    im = right.hexbin(train.pickup_longitude, train.pickup_latitude, gridsize=110,
                      extent=(-74.05, -73.75, 40.62, 40.88), mincnt=1,
                      bins="log", cmap="viridis")
    right.set(xlim=(-74.05, -73.75), ylim=(40.62, 40.88), xlabel="Longitude",
              ylabel="Latitude", title="Pickup density  /  core area")
    right.set_xticks([-74, -73.9, -73.8])
    fig.colorbar(im, ax=right, shrink=.88)
    fig.savefig(FIG / "eda_time_coordinate.png", dpi=210)
    plt.close(fig)


def main():
    for folder in (ART, EDA, FIG):
        folder.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(TRAIN, dtype={"id": str})
    files = [file_info(TRAIN, df)]
    for name in ("test", "sample_submission"):
        path = ROOT / "dataset" / name / f"{name}.csv"
        if path.exists():
            other = pd.read_csv(path, dtype={"id": str})
            if name == "test" and not set(INPUTS).issubset(other):
                raise ValueError("Kaggle test 缺少预测输入")
            files.append(file_info(path, other))
            del other
    for col in ("pickup_datetime", "dropoff_datetime"):
        df[col] = pd.to_datetime(df[col], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    clean_df, audit = clean(df)
    split = make_split(clean_df.id)
    split_path = ART / "split.parquet"
    if split_path.exists() and not pd.read_parquet(split_path).equals(split):
        raise ValueError("已有固定划分不同，停止写入。请核对数据版本与清洗规则。")
    save_table(pd.DataFrame(files), "data_files")
    save_table(audit, "cleaning")
    save_table(pd.DataFrame([
        dict(field=c, dtype=str(s.dtype), missing=s.isna().sum(),
             missing_rate=s.isna().mean(), unique=s.nunique(), minimum=s.min(),
             maximum=s.max()) for c, s in df.items()]), "field_audit")
    save_table(df.passenger_count.value_counts().sort_index().rename_axis(
        "passenger_count").reset_index(name="n"), "passengers")
    joined = clean_df.merge(split, on="id", validate="one_to_one")
    train = joined.loc[joined.split == "train"]
    save_table(pd.DataFrame([target_stats(df[TARGET], "raw_before_split"),
                             target_stats(clean_df[TARGET], "clean_all"),
                             target_stats(train[TARGET], "clean_train")]), "target_stats")
    save_table(split.split.value_counts().rename_axis("split").reset_index(name="n"),
               "split_counts")
    write_json(EDA / "run.json", dict(
        python=platform.python_version(), versions={p: version(p) for p in
        ("numpy", "pandas", "matplotlib", "pyarrow", "scikit-learn", "scipy")},
        data_sha256=files[0]["sha256"], seed=SEED, feature_version="v1",
        duplicates=int(df.duplicated().sum()),
        duration_mismatch=int(((df.dropoff_datetime - df.pickup_datetime)
                               .dt.total_seconds() != df[TARGET]).sum()),
        retained=len(clean_df), removed=len(df)-len(clean_df)))
    plots(train)
    clean_df.to_parquet(ART / "cleaned.parquet", index=False)
    split.to_parquet(split_path, index=False)
    print(audit.to_string(index=False))
    print(split.split.value_counts())


if __name__ == "__main__":
    main()
