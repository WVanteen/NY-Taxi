"""运行 python -m unittest discover -s tests。集成测试在生成 v1 后自动启用。"""
import unittest

import numpy as np
import pandas as pd

from src.data_prep import ART, INPUTS, clean, make_split
from src.features import (FEATURE_GROUPS, build_features, get_feature_columns,
                          haversine, load_features)


def sample():
    return pd.DataFrame({
        "id": [f"id{i:03}" for i in range(20)],
        "pickup_datetime": pd.date_range("2016-01-01 07:00", periods=20, freq="2h"),
        "vendor_id": 2, "passenger_count": 1, "trip_duration": 300,
        "pickup_longitude": -74., "pickup_latitude": 40.75,
        "dropoff_longitude": -73.98, "dropoff_latitude": 40.76,
    })


class PipelineTest(unittest.TestCase):
    def test_split(self):
        ids = sample().id
        s = make_split(ids)
        pd.testing.assert_frame_equal(s, make_split(ids[::-1]))
        self.assertEqual(s.split.value_counts().to_dict(),
                         {"train": 16, "validation": 2, "test": 2})
        self.assertTrue(s.id.is_unique)

    def test_filter_boundaries_and_counts(self):
        df = sample()
        df.loc[:3, "trip_duration"] = [29, 30, 7200, 7201]
        df.loc[[0, 4], "passenger_count"] = 0
        df.loc[5, "pickup_latitude"] = np.nan
        df.loc[6, "dropoff_longitude"] = -120.
        df.loc[7, ["dropoff_longitude", "dropoff_latitude"]] = [-74., 40.75]
        kept, audit = clean(df)
        self.assertEqual(set(df.index) - set(kept.index), {0, 3, 4, 5, 6, 7})
        self.assertEqual(audit.removed.sum(), 6)
        self.assertGreater(audit.flagged.sum(), 6)
        df.loc[1, "id"] = df.loc[0, "id"]
        with self.assertRaises(ValueError):
            clean(df)

    def test_no_label_dependency(self):
        df = sample()
        x = build_features(df[INPUTS])
        changed = df.assign(id="other", trip_duration=1, dropoff_datetime="invalid",
                            split="test", store_and_fwd_flag="Y")
        pd.testing.assert_frame_equal(x, build_features(changed))
        pd.testing.assert_frame_equal(x.iloc[[4]], build_features(changed.iloc[[4]]))
        self.assertEqual(x.columns.tolist(), get_feature_columns())
        self.assertTrue(x.columns.is_unique)
        self.assertTrue(np.isfinite(x.to_numpy()).all())
        self.assertEqual(x.is_peak.iloc[0], 1)
        self.assertEqual(x.is_peak.iloc[12], 0)
        self.assertEqual(x.is_weekend.iloc[12], 1)
        self.assertAlmostEqual(haversine(0, 0, 0, 1), 111.195, places=3)
        self.assertAlmostEqual(haversine(0, 0, 0, 0), 0)

    @unittest.skipUnless((ART / "features_v1.parquet").exists(), "请先生成 v1")
    def test_delivery(self):
        import json
        from src.ablation import load_feature_groups
        from src.linear_model import load_feature_columns, run_ridge
        from src.final_test import detect_group_columns
        df = load_features()
        split = pd.read_parquet(ART / "split.parquet")
        self.assertTrue(split.id.is_unique)
        pd.testing.assert_frame_equal(df[["id", "split"]], split)
        pd.testing.assert_frame_equal(split, make_split(df.id))
        names = load_feature_columns(df, ART / "feature_schema.json")
        self.assertEqual(names, get_feature_columns())
        self.assertEqual(list(df), ["id", "split", *names, "trip_duration"])
        self.assertEqual(load_feature_groups(ART / "feature_groups.json"), FEATURE_GROUPS)
        self.assertTrue({"hour", "distance"} <= detect_group_columns(df).keys())
        schema = json.loads((ART / "feature_schema.json").read_text(encoding="utf-8"))
        for col in schema["features"]:
            s = df[col["name"]]
            self.assertEqual(str(s.dtype), col["dtype"])
            self.assertTrue(np.isfinite(s).all())
        subset = pd.concat([df.loc[df.split == key].head(n)
                            for key, n in [("train", 4000), ("validation", 1000)]])
        metrics = run_ridge(subset, schema_path=ART / "feature_schema.json")
        self.assertEqual(metrics["n"], 1000)
        self.assertTrue(np.isfinite(metrics["rmse"]))


if __name__ == "__main__":
    unittest.main()
