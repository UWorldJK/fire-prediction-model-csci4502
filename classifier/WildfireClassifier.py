""" No longer used for classification, but kept for reference"""

import os
import random

import geopandas as gpd
import pandas as pd
import xarray as xr
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from feature_engineering import extract_window_features, load_gridmet


class WildfireClassifier:
    def __init__(self, gridmet_path, mtbs_path, n_negatives_per_positive=3):
        self.gridmet_path = gridmet_path
        self.mtbs_path = mtbs_path
        self.n_neg = n_negatives_per_positive
        self.model = None
        self.feature_cols = None

    def _extract_features(self, ds, lat, lon, date, window_days=7):
        return extract_window_features(ds, lat, lon, date)

    def build_features(self):
        print("Loading data...")
        ds = load_gridmet(source="local", gridmet_path=self.gridmet_path)
        fires = gpd.read_file(self.mtbs_path)
        if "Ig_Date" in fires.columns:
            fires = fires.rename(columns={"Ig_Date": "ig_date"})
        fires["ig_date"] = pd.to_datetime(fires["ig_date"])
        fires = fires.dropna(subset=["ig_date"])

        lat_min, lat_max = float(ds.lat.min()), float(ds.lat.max())
        lon_min, lon_max = float(ds.lon.min()), float(ds.lon.max())

        rows = []

        all_dates = pd.to_datetime(ds.day.values)
        date_min = all_dates.min()
        date_max = all_dates.max()

        print(f"Date range in dataset: {date_min} to {date_max}")

        print(f"Extracting features for {len(fires)} fires...")
        skipped = 0
        for _, fire in fires.iterrows():
            if fire["ig_date"] < date_min + pd.Timedelta(days=30):
                skipped += 1
                continue
            centroid = fire.geometry.centroid
            feats = self._extract_features(ds, centroid.y, centroid.x, fire["ig_date"])
            if feats:
                feats["label"] = 1
                rows.append(feats)
        print(f"Skipped {skipped} fires (insufficient history), extracted {len(rows)} positive samples")

        print(f"Sampling negative examples...")
        neg_count = 0
        attempts = 0
        target = len([r for r in rows if r.get("label") == 1]) * self.n_neg
        while neg_count < target and attempts < target * 10:
            attempts += 1
            lat = random.uniform(lat_min, lat_max)
            lon = random.uniform(lon_min, lon_max)
            date = random.choice(all_dates)
            if pd.Timestamp(date) < date_min + pd.Timedelta(days=30):
                continue
            feats = self._extract_features(ds, lat, lon, date)
            if feats:
                feats["label"] = 0
                rows.append(feats)
                neg_count += 1

        ds.close()
        df = pd.DataFrame(rows).dropna()
        self.feature_cols = [c for c in df.columns if c != "label"]
        print(f"Feature matrix: {df.shape} — fires={df.label.sum()}, non-fires={(df.label==0).sum()}")
        return df

    def train(self, df):
        X = df[self.feature_cols]
        y = df["label"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print("Training Random Forest...")
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(X_train, y_train)

        preds = self.model.predict(X_test)
        print("\n--- Evaluation ---")
        print(classification_report(y_test, preds, target_names=["No Fire", "Fire"]))

        importances = sorted(
            zip(self.feature_cols, self.model.feature_importances_),
            key=lambda x: x[1], reverse=True
        )
        print("\nFeature importances:")
        for name, imp in importances:
            print(f"  {name}: {imp:.3f}")

        return self.model


if __name__ == "__main__":
    BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    clf = WildfireClassifier(
        gridmet_path=os.path.join(BASE, "data/raw/gridmet_2020-01-01_2020-12-31.nc"),
        mtbs_path=os.path.join(BASE, "data/raw/mtbs_2020_2020.gpkg"),
    )
    df = clf.build_features()
    clf.train(df)