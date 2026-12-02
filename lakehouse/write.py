# writers for the cleaning stage: save silver parquet tables (registered in glue) and zarr datasets
from __future__ import annotations

import re

import awswrangler as wr
import boto3
import geopandas as gpd
import pandas as pd
import xarray as xr

from lakehouse import config
from lakehouse.read import _auth_errors

_NAME = re.compile(r"^[a-z][a-z0-9_]*$")


def _check_name(name: str) -> None:
    if not _NAME.match(name or ""):
        raise ValueError(
            f"Silver name {name!r} must match {_NAME.pattern} (lowercase, digits, underscores)."
        )


@_auth_errors
def write_silver(
    df: pd.DataFrame,
    name: str,
    partition_cols: list[str] | None = None,
    mode: str = "overwrite",
) -> str:
    _check_name(name)
    if isinstance(df, gpd.GeoDataFrame):
        geom = df.geometry.name
        wkb = df.geometry.to_wkb()
        df = pd.DataFrame(df.drop(columns=geom))
        df[geom] = wkb.values
    table = f"silver_{name}"
    wr.s3.to_parquet(
        df,
        path=f"s3://{config.bucket()}/silver/{name}/",
        dataset=True,
        database=config.DATABASE,
        table=table,
        partition_cols=partition_cols,
        mode=mode,
        boto3_session=boto3.Session(region_name=config.REGION),
    )
    return table


@_auth_errors
def write_zarr(ds: xr.Dataset, name: str, mode: str = "w") -> str:
    _check_name(name)
    url = f"s3://{config.bucket()}/silver/{name}.zarr"
    ds.to_zarr(
        url,
        mode=mode,
        storage_options=config.s3fs_options(),
        zarr_format=2,
        consolidated=True,
    )
    return url
