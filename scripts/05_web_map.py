"""Step 5: interactive web map (docs/index.html, GitHub Pages).

Results are shown on a 25 km grid (EPSG:3035), not per well: each cell carries the mean SGI of the
wells inside it (1991-2022 measured, 2023+ GRACE nowcast), their median 2002-2022 trend and the share
of significantly falling wells. Only cells with at least MIN_WELLS wells are published, so the map shows
aggregated results and no individual well series or locations.
Run with geoenv: ./run.sh scripts/05_web_map.py
"""
import base64
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from pyproj import Transformer

from src import config as C

DOCS = C.ROOT / "docs"
CELL = 25_000          # metres
MIN_WELLS = 3


def main():
    (DOCS / "data").mkdir(parents=True, exist_ok=True)
    st = pd.read_csv(C.PROC / "static_trends.csv")
    z = np.load(C.PROC / "sgi.npz")
    S, months = z["sgi"].astype(float), pd.DatetimeIndex(z["months"])
    nc = pd.read_csv(C.OUT / "nowcast" / "sgi_nowcast_2023_2026.csv.gz", parse_dates=["month"])
    ncw = nc.pivot(index="MW_ID", columns="month", values="sgi_nowcast").reindex(st.MW_ID)
    allS = np.hstack([S, ncw.values])
    all_months = months.append(pd.DatetimeIndex(ncw.columns))

    # assign wells to 25 km cells
    cx = (st["Easting (EPSG:3035)"] // CELL).astype(int)
    cy = (st["Northing (EPSG:3035)"] // CELL).astype(int)
    key = cx.astype(str) + "_" + cy.astype(str)
    groups = {k: np.flatnonzero(key.values == k) for k in key.unique()}
    groups = {k: v for k, v in groups.items() if len(v) >= MIN_WELLS}
    tr = Transformer.from_crs(3035, 4326, always_xy=True)

    cells = {"corners": [], "n": [], "trend": [], "sig_fall": [], "state": []}
    Q = []
    trend = st.trend_2002_2022_cm_per_decade.values
    sig = st.trend_2002_2022_sig.values.astype(bool)
    for k, idx in sorted(groups.items()):
        x, y = (int(v) * CELL for v in k.split("_"))
        xs, ys = [x, x + CELL, x + CELL, x], [y, y, y + CELL, y + CELL]
        lon, lat = tr.transform(xs, ys)
        cells["corners"].append([[round(a, 4), round(b, 4)] for a, b in zip(lat, lon)])
        cells["n"].append(int(len(idx)))
        cells["trend"].append(round(float(np.nanmedian(trend[idx])), 1))
        cells["sig_fall"].append(round(100 * float(((trend[idx] < 0) & sig[idx]).mean())))
        cells["state"].append(C.STATES.get(st.state.iloc[idx].mode().iloc[0], ""))
        Q.append(np.nanmean(allS[idx], 0))
    Q = np.clip(np.round(np.nan_to_num(np.array(Q), nan=-6.4) * 20), -127, 127).astype(np.int8)

    share_obs = pd.read_csv(C.OUT / "drought_share_monthly.csv", index_col=0)["pct_below_-1"]
    share_nc = pd.read_csv(C.OUT / "nowcast" / "nowcast_national_share.csv", index_col=0)["pct_below_m1"]
    meta = {
        "months": [m.strftime("%Y-%m") for m in all_months],
        "first_nowcast": len(months),
        "n_cells": len(Q), "n_months": len(all_months), "cell_km": CELL // 1000, "min_wells": MIN_WELLS,
        "wells_in_cells": int(sum(cells["n"])), "wells_total": len(st),
        "share": [round(float(v), 1) for v in np.r_[share_obs.values, share_nc.values]],
    }
    data = {"meta": meta, "cells": cells, "sgi_b64": base64.b64encode(Q.tobytes()).decode()}
    old = DOCS / "data" / "wells.json"
    if old.exists():
        old.unlink()
    (DOCS / "data" / "cells.json").write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    states = json.loads((C.PROC / "de_states.geojson").read_text(encoding="utf-8"))
    for ft in states["features"]:
        ft["properties"] = {"name": ft["properties"]["name"]}
    (DOCS / "data" / "states.geojson").write_text(json.dumps(states, separators=(",", ":")), encoding="utf-8")
    print(f"{len(Q)} cells of {CELL // 1000} km with >= {MIN_WELLS} wells, covering {meta['wells_in_cells']} "
          f"of {len(st)} wells; {(DOCS / 'data' / 'cells.json').stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
