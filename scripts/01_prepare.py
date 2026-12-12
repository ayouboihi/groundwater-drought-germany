"""Step 1: pack the GEMS-GER wells into one array and attach GRACE water storage to every well.

Outputs (data/processed/):
  wells.npz      gwl (wells x weeks), flag (observed = True), dyn (wells x weeks x 15), dates, ids
  static.csv     static features + lon/lat + federal state
  grace_de.nc    GRACE TWS anomaly (cm) over Germany, monthly
  grace_wells.npz  GRACE TWS at each well, interpolated to the weekly dates, + gap flag
Run with geoenv: ./run.sh scripts/01_prepare.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer

from src import config as C


def load_wells():
    static = pd.read_csv(C.GEMS / "static" / "static_features_MW_1toMW_3207.csv", index_col=0)
    ids = static.MW_ID.tolist()
    first = pd.read_csv(C.GEMS / "dynamic" / f"{ids[0]}.csv", index_col=0, parse_dates=True)
    dates = first.index.values
    n, t = len(ids), len(dates)
    gwl = np.empty((n, t), "float32")
    flag = np.empty((n, t), bool)
    dyn = np.empty((n, t, len(C.DYN_VARS)), "float32")
    for i, mw in enumerate(ids):
        d = pd.read_csv(C.GEMS / "dynamic" / f"{mw}.csv", index_col=0, parse_dates=True)
        assert (d.index.values == dates).all(), mw
        gwl[i] = d.GWL.values
        flag[i] = d.GWL_flag.values.astype(bool)
        dyn[i] = d[C.DYN_VARS].values
        if i % 500 == 0:
            print(f"  read {i}/{n}", flush=True)
    tr = Transformer.from_crs(3035, 4326, always_xy=True)
    static["lon"], static["lat"] = tr.transform(static["Easting (EPSG:3035)"].values, static["Northing (EPSG:3035)"].values)
    static["state"] = static.Proj_ID.str.split("_").str[0]
    return static, ids, dates, gwl, flag, dyn


def grace(static, dates):
    ds = xr.open_dataset(C.GRACE_FILE)
    lon0, lat0, lon1, lat1 = C.GERMANY_BBOX
    de = ds[["tws", "std_tws"]].sel(lat=slice(lat1, lat0), lon=slice(lon0, lon1)).load()
    de.to_netcdf(C.PROC / "grace_de.nc")
    # nearest 1-degree cell for each well, monthly -> weekly (linear in time)
    cell = de.tws.sel(lat=xr.DataArray(static.lat.values, dims="well"),
                      lon=xr.DataArray(static.lon.values, dims="well"), method="nearest")
    s = cell.transpose("time", "well").to_pandas()            # time x well
    weekly_index = pd.DatetimeIndex(dates)
    full = s.reindex(s.index.union(weekly_index)).interpolate(method="time", limit_area="inside")
    tws = full.reindex(weekly_index).T.values.astype("float32")   # well x week (cm)
    # weeks more than 45 days away from any GRACE month are flagged (mission gap 2017-2018, single gaps)
    gdates = pd.DatetimeIndex(s.index)
    dist = np.array([np.abs((gdates - d).days).min() for d in weekly_index])
    gap = dist > 45
    return tws, gap, de


def main():
    C.PROC.mkdir(parents=True, exist_ok=True)
    if (C.PROC / "wells.npz").exists() and (C.PROC / "static.csv").exists():
        w = np.load(C.PROC / "wells.npz")
        static, ids, dates, flag = pd.read_csv(C.PROC / "static.csv"), list(w["ids"]), w["dates"], w["flag"]
    else:
        static, ids, dates, gwl, flag, dyn = load_wells()
        np.savez_compressed(C.PROC / "wells.npz", gwl=gwl, flag=flag, dyn=dyn, dates=dates.astype("datetime64[D]"),
                            ids=np.array(ids), dyn_vars=np.array(C.DYN_VARS))
        static.to_csv(C.PROC / "static.csv", index=False)
    tws, gap, de = grace(static, dates)
    np.savez_compressed(C.PROC / "grace_wells.npz", tws=tws, gap=gap)
    print(f"wells: {len(ids)}, weeks: {len(dates)} ({str(dates[0])[:10]} .. {str(dates[-1])[:10]}), "
          f"observed share {flag.mean() * 100:.1f}%")
    print("states:", static.state.value_counts().to_dict())
    print(f"GRACE months: {de.time.size} ({str(de.time.values[0])[:7]} .. {str(de.time.values[-1])[:7]}), "
          f"weeks flagged as gap: {gap.sum()}")


if __name__ == "__main__":
    main()
