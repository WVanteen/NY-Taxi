"""统一特征接口。仅用出发时的输入，所有变换均为逐行确定性运算。"""
import numpy as np
import pandas as pd

if __package__:
    from .data_prep import ART, EDA, FIG, COORDS, INPUTS, TARGET, plot_setup, save_table, write_json
else:
    from data_prep import ART, EDA, FIG, COORDS, INPUTS, TARGET, plot_setup, save_table, write_json


SPECS = {
    "time": {
        "pickup_month": "上车月份",
        "pickup_weekday": "上车星期，周一为 0",
        "pickup_hour": "上车小时，0 至 23",
        "is_weekend": "周六或周日",
        "is_peak": "周一至周五 07:00 至 10:00 前或 16:00 至 19:00 前",
        "hour_sin": "一天内时刻的正弦，精确到秒",
        "hour_cos": "一天内时刻的余弦，精确到秒",
        "weekday_sin": "一周内星期的正弦",
        "weekday_cos": "一周内星期的余弦",
    },
    "coord": dict(zip(COORDS, ["上车经度", "上车纬度", "目的地经度", "目的地纬度"])),
    "distance": {
        "haversine_distance": "起终点球面距离，km",
        "log_distance": "球面距离（km）加一取自然对数",
        "manhattan_distance": "沿经纬线折行的距离近似，km",
        "east_km": "有符号东西位移，向东为正，km",
        "north_km": "有符号南北位移，向北为正，km",
    },
    "category": {"vendor_id": "供应商编号 1 或 2", "passenger_count": "乘客人数"},
    "spatial": {
        "pickup_center_km": "起点到固定参考点 (-73.985, 40.755) 的球面距离，km",
        "dropoff_center_km": "终点到固定参考点 (-73.985, 40.755) 的球面距离，km",
    },
    "interaction": {
        "peak_distance": "高峰指示量乘以球面距离，km",
        "weekend_distance": "周末指示量乘以球面距离，km",
    },
}
FEATURE_GROUPS = {k: list(v) for k, v in SPECS.items()}
RADIUS = 6371.0088


def get_feature_columns():
    return [col for group in FEATURE_GROUPS.values() for col in group]


def haversine(lon1, lat1, lon2, lat2):
    """输入以度计，返回公里。"""
    a = (np.sin(np.radians(lat2 - lat1) / 2)**2
         + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2))
         * np.sin(np.radians(lon2 - lon1) / 2)**2)
    return 2 * RADIUS * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def build_features(frame):
    x = frame[INPUTS]
    t = pd.to_datetime(x.pickup_datetime).dt
    hour, weekday = t.hour, t.dayofweek
    day_angle = (hour * 3600 + t.minute * 60 + t.second) * (2 * np.pi / 86400)
    week_angle = weekday * (2 * np.pi / 7)
    weekend = weekday >= 5
    peak = (~weekend) & (hour.between(7, 9) | hour.between(16, 18))
    lon1, lat1, lon2, lat2 = (x[c] for c in COORDS)
    distance = haversine(lon1, lat1, lon2, lat2)
    east = RADIUS * np.radians(lon2 - lon1) * np.cos(np.radians((lat1 + lat2) / 2))
    north = RADIUS * np.radians(lat2 - lat1)
    out = pd.DataFrame({
        "pickup_month": t.month, "pickup_weekday": weekday, "pickup_hour": hour,
        "is_weekend": weekend, "is_peak": peak,
        "hour_sin": np.sin(day_angle), "hour_cos": np.cos(day_angle),
        "weekday_sin": np.sin(week_angle), "weekday_cos": np.cos(week_angle),
        **{c: x[c] for c in COORDS},
        "haversine_distance": distance, "log_distance": np.log1p(distance),
        "manhattan_distance": east.abs() + north.abs(), "east_km": east,
        "north_km": north, "vendor_id": x.vendor_id, "passenger_count": x.passenger_count,
        "pickup_center_km": haversine(lon1, lat1, -73.985, 40.755),
        "dropoff_center_km": haversine(lon2, lat2, -73.985, 40.755),
        "peak_distance": peak * distance, "weekend_distance": weekend * distance,
    })
    if list(out) != get_feature_columns() or not all(np.isfinite(s).all() for _, s in out.items()):
        raise ValueError("特征定义不一致或包含缺失/无穷值")
    # 统一数值精度，确保 Ridge 在混合离散量和坐标时仍用双精度求解。
    return out.astype({c: "int8" if out[c].dtype.kind in "biu" else "float64" for c in out})


def load_features(path=ART / "features_v1.parquet", split=None):
    if split is not None and split not in ("train", "validation", "test"):
        raise ValueError("split 应为 train、validation 或 test")
    filters = None if split is None else [("split", "=", split)]
    return pd.read_parquet(path, filters=filters)


def duration_by_hour(train):
    trips = train.loc[train.haversine_distance.between(3, 5, inclusive="left")]
    hourly = trips.groupby(["pickup_hour", "is_weekend"])[TARGET].agg(n="size", median="median")
    periods = trips.groupby(["is_weekend", "is_peak"])[TARGET].agg(n="size", median="median")
    save_table(hourly.reset_index(), "duration_by_hour_3_5km")
    save_table(periods.reset_index(), "duration_by_period_3_5km")

    plt = plot_setup()
    fig, ax = plt.subplots(figsize=(9, 3.7), layout="constrained")
    medians = hourly["median"].unstack()
    for start, end in [(7, 10), (16, 19)]:
        ax.axvspan(start - .5, end - .5, color="#f8ead4", zorder=0)
    ax.plot(medians[0], "o-", color="#245d92", lw=2.3, ms=5, label="Mon–Fri")
    ax.plot(medians[1], "s--", color="#098579", lw=2, ms=4, label="Sat–Sun")
    ax.set(xlim=(-.5, 23.5), xticks=range(24), xlabel="Pickup hour",
           ylabel="Median duration (seconds)", ylim=(450, 1450))
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    fig.savefig(FIG / "eda_duration_by_hour.png", dpi=300)
    plt.close(fig)


def distance_plot(train):
    edges = [0, 1, 2, 3, 5, 8, 12, 20, np.inf]
    bins = pd.cut(train.haversine_distance, edges, right=False)
    by_bin = train.groupby(bins, observed=True)[TARGET]
    summary = by_bin.agg(n="size", median="median")
    summary["q25"] = by_bin.quantile(.25)
    summary["q75"] = by_bin.quantile(.75)
    save_table(summary.reset_index(), "duration_by_distance")
    plt = plot_setup()
    fig, ax = plt.subplots(figsize=(9, 3.2), layout="constrained")
    pos = np.arange(len(summary))
    ax.vlines(pos, summary.q25 / 60, summary.q75 / 60, color="#8ecfc5", lw=8,
              label="Middle 50%", zorder=2)
    ax.scatter(pos, summary["median"] / 60, color="#153b58", s=48, label="Median", zorder=3)
    ax.set_xticks(pos, [f"{b.left:g}–{b.right:g}" if np.isfinite(b.right)
                        else f"{b.left:g}+" for b in summary.index])
    ax.set(xlabel="Great-circle distance (km)", ylabel="Duration (minutes)",
           title="Trip duration by straight-line distance")
    ax.grid(axis="y", alpha=.18)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(FIG / "eda_feature_distribution.png", dpi=210)
    plt.close(fig)


def main():
    EDA.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    clean = pd.read_parquet(ART / "cleaned.parquet")
    split = pd.read_parquet(ART / "split.parquet")
    df = split.merge(clean, how="outer", on="id", validate="one_to_one", sort=True)
    if df.isna().any().any() or set(df.split) != {"train", "validation", "test"}:
        raise ValueError("划分与清洗数据不匹配")
    features = build_features(df[INPUTS])
    table = pd.concat([df[["id", "split"]], features, df[[TARGET]]], axis=1)
    schema = [dict(name=c, group=g, dtype=str(features[c].dtype),
                   description=desc, missing=int(features[c].isna().sum()))
              for g, group in SPECS.items() for c, desc in group.items()]
    save_table(pd.DataFrame(schema), "feature_list")
    stats = features.groupby(df.split).agg(["mean", "std", "min", "max", "count"])
    save_table(stats.T.unstack().rename_axis(index="feature").stack(
        level=0, future_stack=True).reset_index(), "feature_by_split")
    train = table.loc[table.split == "train", ["haversine_distance", "pickup_hour",
                                               "is_weekend", "is_peak", TARGET]]
    distance_plot(train)
    duration_by_hour(train)
    write_json(ART / "feature_groups.json", FEATURE_GROUPS)
    write_json(ART / "feature_schema.json", {"version": "v1", "features": schema})
    table.to_parquet(ART / "features_v1.parquet", index=False, compression="zstd")
    print(f"v1: {len(df):,} rows, {len(schema)} features, {len(SPECS)} groups")


if __name__ == "__main__":
    main()
