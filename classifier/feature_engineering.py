import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import random
import os
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

GRIDMET_VARS = ["pr", "tmmx", "rmin", "vs", "erc", "fm100"]
WEST_BBOX = (-125.0, 31.0, -102.0, 49.5) #California and Colorado bounding box

NC_VAR_RENAME = {
    "precipitation_amount":       "pr",
    "air_temperature":            "tmmx",
    "relative_humidity":          "rmin",
    "wind_speed":                 "vs",
    "energy_release_component-g": "erc",
    "dead_fuel_moisture_100hr":   "fm100",
}

def load_gridmet(source="local", gridmet_path=None, years=None, bbox=None): #load gridmet data from local or lakehouse
    if source == "local":
        if gridmet_path is None:
            raise ValueError("gridmet_path required for local source")
        ds = xr.open_dataset(gridmet_path)
        rename = {k: v for k, v in NC_VAR_RENAME.items() if k in ds}
        if rename:
            ds = ds.rename(rename)
        return ds
    elif source == "lakehouse":
        from lakehouse import open_gridmet
        return open_gridmet(GRIDMET_VARS, years=years, bbox=bbox or WEST_BBOX)
    else:
        raise ValueError(f"Unknown source: {source}")

def load_mtbs(source="local", mtbs_path=None): #load mtbs data from local or lakehouse
    if source == "local":
        if mtbs_path is None:
            raise ValueError("mtbs_path required for local source")
        return gpd.read_file(mtbs_path).to_crs("EPSG:4326")
    elif source == "lakehouse":
        from lakehouse import read_mtbs
        fires = read_mtbs()
        return fires.to_crs("EPSG:4326")
    else:
        raise ValueError(f"Unknown source: {source}")

def extract_window_features(ds, lat, lon, date, short_window=7, long_windows=[30, 90]): #extract features from the gridmet data
    end = pd.Timestamp(date)
    features = {}
    try:
        point = ds.sel(lat=lat, lon=lon, method="nearest") #if lat lon sampled is outside the dataset's coverage then throw an error 
    except Exception:
        return None
    short_start = end - pd.Timedelta(days=short_window) #short window is the previous 7 days
    try:
        window = point.sel(day=slice(str(short_start.date()), str(end.date()))) #snap your location to a gridmet gridcell and extract the previous 7
        for var in GRIDMET_VARS:           #data for the short window and calculate the mean, std, min, max, and trend of the data. then do the same for the long window.
            vals = window[var].values.astype(float)
            if len(vals) == 0 or np.all(np.isnan(vals)): #check for empty array(could be empty if time period is out of range or if the region is coastal/ocean)
                return None
            features[f"{var}_mean7"]  = float(np.nanmean(vals))
            features[f"{var}_std7"]   = float(np.nanstd(vals))
            features[f"{var}_min7"]   = float(np.nanmin(vals))
            features[f"{var}_max7"]   = float(np.nanmax(vals))
            if len(vals) > 1:
                features[f"{var}_trend7"] = float(np.polyfit(range(len(vals)), vals, 1)[0])
            else:
                features[f"{var}_trend7"] = 0.0
    except Exception:
        return None
    for w in long_windows: #for variables that require longer time intervals for meaningful analysis, we use 30-90 day windows
        long_start = end - pd.Timedelta(days=w)
        try:                                        #if the long window is out of range, then set the mean to NaN(usually happens when sample is close to beginning of dataset temporally)
            long_window = point.sel(day=slice(str(long_start.date()), str(end.date())))
            features[f"pr_mean{w}"] = float(long_window["pr"].mean()) #calculate the mean of the precipitation data for the long window 
        except Exception:
            features[f"pr_mean{w}"] = np.nan
    day_of_year = end.day_of_year
    features["month"]   = end.month
    features["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365) #days of the year using sin and cos to capture the seasonal pattern of the data 
    features["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365) #& account for the circular nature of the year
    features["temp_x_wind"]    = features["tmmx_mean7"] * features["vs_mean7"]
    features["dry_fire_index"] = features["erc_mean7"] / (features["fm100_mean7"] + 1e-6)
    return features

def build_feature_matrix(source="local", gridmet_path=None, mtbs_path=None,
                          years=None, bbox=None, n_negatives_per_positive=3): #each fire is a positive sample, label = 1
    print(f"Loading datasets from {source}...")
    ds    = load_gridmet(source, gridmet_path, years, bbox)
    fires = load_mtbs(source, mtbs_path)
    if "Ig_Date" in fires.columns:
        fires = fires.rename(columns={"Ig_Date": "ig_date"}) #standardize the column name for the date of the fire
    fires = fires.dropna(subset=["ig_date"])
    fires["ig_date"] = pd.to_datetime(fires["ig_date"]) #convert the ig_date column to a datetime object
    if source == "lakehouse" and "incid_type" in fires.columns:
        fires = fires[fires["incid_type"] == "Wildfire"] #filter for only wildfire incidents
    all_dates = pd.to_datetime(ds.day.values)
    lat_min, lat_max = float(ds.lat.min()), float(ds.lat.max()) #get the minimum and maximum latitude and longitude of the dataset for the matrix
    lon_min, lon_max = float(ds.lon.min()), float(ds.lon.max())
    date_min, date_max = all_dates.min(), all_dates.max() #get the minimum and maximum date of the dataset for the matrix
    records = []
    print(f"Extracting features for {len(fires)} fire events...") #gridmet only has locations of where fires occured
    for _, fire in fires.iterrows():
        lat  = fire.geometry.centroid.y #get the latitude and longitude of the fire
        lon  = fire.geometry.centroid.x
        date = fire["ig_date"]
        if date < date_min + pd.Timedelta(days=90):
            continue #if the fire is too close to the beginning of the dataset, then skip it
        feats = extract_window_features(ds, lat, lon, date)
        if feats:
            feats["label"] = 1 #if the fire is within the dataset, then add it to the matrix with a label of 1
            records.append(feats)
    n_negatives = len(records) * n_negatives_per_positive
    print(f"Sampling {n_negatives} negative examples...") #randomly sample 3 locations that are not fires for every 1 fire location
    attempts  = 0
    neg_count = 0
    while neg_count < n_negatives and attempts < n_negatives * 10: #randomly sample 3 locations in the bounding box that are not fires for every 1 fire location
        attempts += 1
        lat  = random.uniform(lat_min, lat_max)
        lon  = random.uniform(lon_min, lon_max)
        date = date_min + pd.Timedelta(
            days=random.randint(90, (date_max - date_min).days) #sample a date between 90 days after the minimum date and the maximum date
        )
        feats = extract_window_features(ds, lat, lon, date)
        if feats:
            feats["label"] = 0
            records.append(feats)
            neg_count += 1
    df = pd.DataFrame(records).dropna()
    print(f"Feature matrix shape: {df.shape}")
    print(f"Label balance:\n{df['label'].value_counts()}")
    return df

def save_to_silver(df, name="fire_features"): #write feature matrix to silver
    from lakehouse import write_silver
    if "ig_date" in df.columns:
        df["year"] = pd.to_datetime(df["ig_date"]).dt.year
    table = write_silver(df, name, partition_cols=["year"] if "year" in df.columns else None)
    print(f"Saved to silver as {table}")
    return table

if __name__ == "__main__": #pull from lakehouse, build feature matrix, save to silver
    BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    df = build_feature_matrix(
        source="lakehouse",
        years=list(range(2020, 2025)),
        bbox=(-125.0, 31.0, -102.0, 49.5),
    )
    out_path = os.path.join(BASE, "data/processed/features_2015_2024.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved to {out_path}")