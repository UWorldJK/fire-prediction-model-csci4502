import numpy as np
import pandas as pd
import xarray as xr
import pytest
from unittest.mock import patch
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "classifier"))
from feature_engineering import extract_window_features, NC_VAR_RENAME, GRIDMET_VARS


def make_mock_ds():
    """Create a small in-memory GridMET-like dataset for testing."""
    days = pd.date_range("2020-01-01", "2020-12-31", freq="D")
    lats = np.linspace(32.0, 49.0, 10)
    lons = np.linspace(-124.0, -102.0, 10)
    rng  = np.random.default_rng(42)

    data_vars = {
        var: (["day", "lat", "lon"],
              rng.uniform(0, 100, (len(days), len(lats), len(lons))))
        for var in GRIDMET_VARS
    }
    return xr.Dataset(
        data_vars,
        coords={"day": days, "lat": lats, "lon": lons}
    )


def test_extract_window_features_returns_expected_keys():
    ds   = make_mock_ds()
    date = pd.Timestamp("2020-06-15")
    feats = extract_window_features(ds, lat=40.0, lon=-110.0, date=date)

    assert feats is not None
    for var in GRIDMET_VARS:
        for stat in ["mean7", "std7", "min7", "max7", "trend7"]:
            assert f"{var}_{stat}" in feats, f"Missing {var}_{stat}"
    assert "pr_mean30" in feats
    assert "pr_mean90" in feats
    assert "doy_sin"   in feats
    assert "doy_cos"   in feats
    assert "temp_x_wind"    in feats
    assert "dry_fire_index" in feats


def test_extract_window_features_returns_none_for_all_nan():
    ds   = make_mock_ds()
    # Overwrite pr with NaN to simulate a masked ocean pixel
    ds["pr"].values[:] = np.nan
    date  = pd.Timestamp("2020-06-15")
    feats = extract_window_features(ds, lat=40.0, lon=-110.0, date=date)
    assert feats is None


def test_nc_var_rename_applied():
    """load_gridmet should rename long NC variable names to short ones."""
    days = pd.date_range("2020-01-01", "2020-12-31", freq="D")
    lats = np.array([40.0])
    lons = np.array([-110.0])
    rng  = np.random.default_rng(0)

    long_name_ds = xr.Dataset(
        {long: (["day", "lat", "lon"], rng.uniform(0, 1, (len(days), 1, 1)))
         for long in NC_VAR_RENAME},
        coords={"day": days, "lat": lats, "lon": lons}
    )

    from feature_engineering import load_gridmet
    with patch("xarray.open_dataset", return_value=long_name_ds):
        ds = load_gridmet(source="local", gridmet_path="fake.nc")

    for short in NC_VAR_RENAME.values():
        assert short in ds, f"{short} not found after rename"