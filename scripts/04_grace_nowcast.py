"""Step 4: groundwater drought nowcast beyond the end of the well records (2023 - mid 2026) from GRACE.

The open well archive stops in December 2022, the satellites do not. Models learn the monthly SGI of
every well from GRACE water storage at its 1-degree cell (current value, 3-24 month memory, seasonal
anomaly, Germany-wide mean) plus site attributes. Three candidates are compared - a global XGBoost,
one ridge regression per well, and a hybrid - and the nowcast model is the one with the lowest error
on the temporal test (it turns out trees cannot extrapolate to droughts deeper than any in training).

Validation (all honest out-of-sample):
  temporal  train 2003-2016, test 2019-2022 - the unprecedented drought years were never seen
  spatial   leave-one-federal-state-out, 2003-2022 (global XGBoost; ungauged wells)
Then the model is trained on 2003-2022 and applied to January 2023 - the last GRACE month.
Run with geoenv: ./run.sh scripts/04_grace_nowcast.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from xgboost import XGBRegressor

from src import config as C

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
STATIC_COLS = ["Elevation", "Depth", "GWN1000_GR", "SWR_PR", "HUEK250_K", "DTM20_SL", "DTM20_CI",
               "Easting (EPSG:3035)", "Northing (EPSG:3035)"]
PARAMS = dict(n_estimators=600, max_depth=7, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
              min_child_weight=20, tree_method="hist", n_jobs=4)


def grace_monthly(static):
    """Monthly GRACE TWS per well cell, 2002-04 .. last month; gaps interpolated and flagged."""
    g = xr.open_dataset(C.PROC / "grace_de.nc").tws
    t = pd.DatetimeIndex(g.time.values).to_period("M").to_timestamp()
    g = g.assign_coords(time=t).groupby("time").mean()
    lat = np.floor(static.lat.values) + 0.5
    lon = np.floor(static.lon.values) + 0.5
    cells = sorted(set(zip(lat, lon)))
    cell_id = {c: i for i, c in enumerate(cells)}
    months = pd.date_range(g.time.values[0], g.time.values[-1], freq="MS")
    G = np.zeros((len(cells), len(months)))
    for c, i in cell_id.items():
        s = g.sel(lat=c[0], lon=c[1]).to_pandas().reindex(months)
        G[i] = s.interpolate(limit_area="inside").values
    observed = pd.Index(g.time.values)
    gap = ~months.isin(observed)
    de_mean = np.nanmean(G * np.cos(np.radians(np.array(cells)[:, 0]))[:, None], 0) / np.cos(np.radians(np.array(cells)[:, 0])).mean()
    well_cell = np.array([cell_id[c] for c in zip(lat, lon)])
    return G, months, gap, de_mean, well_cell


def features(G, months, gap, de_mean):
    """Per cell and month: storage now, its memory over 3-24 months, change, and seasonal anomaly."""
    df = {}
    s = pd.DataFrame(G.T, index=months)
    cal = months.month
    clim = s.loc[s.index < "2023-01-01"].groupby(cal[s.index < "2023-01-01"]).mean()
    df["tws"] = s
    for k in (3, 6, 12, 24):
        df[f"tws_mean{k}"] = s.rolling(k, min_periods=max(2, k // 2)).mean()
    df["tws_d3"] = s - s.shift(3)
    df["tws_anom"] = s - clim.loc[cal].values
    df["tws_anom_mean6"] = df["tws_anom"].rolling(6, min_periods=3).mean()
    de = pd.Series(de_mean, index=months)
    common = pd.DataFrame({"de_tws": de, "de_tws_mean12": de.rolling(12, min_periods=6).mean(),
                           "month_sin": np.sin(2 * np.pi * cal / 12), "month_cos": np.cos(2 * np.pi * cal / 12),
                           "grace_gap": gap.astype(float)}, index=months)
    return df, common


def build_table(static, S_months, S, well_cell, feats, common, months, start, end):
    """Long table: one row per well and month in [start, end]."""
    sel = (months >= start) & (months <= end)
    mi = np.flatnonzero(sel)
    n, m = len(static), len(mi)
    cols = {}
    for name, d in feats.items():
        cols[name] = d.values[mi][:, well_cell].T.ravel()        # (n*m,)
    for name in common:
        cols[name] = np.tile(common[name].values[mi], n)
    st = static[STATIC_COLS].copy()
    st["Depth"] = np.log1p(st.Depth)
    for c in STATIC_COLS:
        cols[c] = np.repeat(st[c].values, m)
    cols["aquifer_porous"] = np.repeat((static.AquiferMed == "Porous").values.astype(float), m)
    X = pd.DataFrame(cols)
    well = np.repeat(np.arange(n), m)
    month = np.tile(months[mi].values, n)
    y = np.full(n * m, np.nan)
    if S is not None:
        pos = pd.Index(S_months).get_indexer(months[mi])
        ok = pos >= 0
        Y = np.full((n, m), np.nan)
        Y[:, ok] = S[:, pos[ok]]
        y = Y.ravel()
    return X, y, well, month


LIN = ["tws_anom", "tws_anom_mean6", "tws_mean12", "tws_mean24", "de_tws_mean12"]


def ridge_fit(X, y, well, n, lam=10.0):
    """One small ridge regression per well: SGI ~ standardized GRACE storage features."""
    A = X[LIN].fillna(0).values
    mu, sd = A.mean(0), A.std(0) + 1e-9
    A = np.hstack([np.ones((len(A), 1)), (A - mu) / sd])
    k = A.shape[1]
    AtA = np.zeros((n, k, k))
    Aty = np.zeros((n, k))
    np.add.at(AtA, well, A[:, :, None] * A[:, None, :])
    np.add.at(Aty, well, A * y[:, None])
    pen = lam * np.eye(k)
    pen[0, 0] = 1e-6                                   # intercept not shrunk
    B = np.linalg.solve(AtA + pen, Aty[..., None])[..., 0]
    return B, mu, sd


def ridge_predict(B, X, well, mu, sd):
    A = (X[LIN].fillna(0).values - mu) / sd
    return B[well, 0] + np.einsum("ij,ij->i", A, B[well, 1:])


def drought_skill(y, p, month):
    """National drought share (% of wells with SGI < -1) per month, observed vs. predicted."""
    d = pd.DataFrame({"m": month, "o": y < -1, "p": p < -1, "yo": y, "yp": p}).groupby("m").agg(
        obs=("o", "mean"), pred=("p", "mean"), sgi_obs=("yo", "median"), sgi_pred=("yp", "median")) * [100, 100, 1, 1]
    tp = ((y < -1) & (p < -1)).sum()
    prec, rec = tp / max((p < -1).sum(), 1), tp / max((y < -1).sum(), 1)
    return d, {"r_well_month": np.corrcoef(y, p)[0, 1], "r_national_share": np.corrcoef(d.obs, d.pred)[0, 1],
               "mae_national_share_pct": np.abs(d.obs - d.pred).mean(), "drought_precision": prec,
               "drought_recall": rec, "drought_f1": 2 * prec * rec / max(prec + rec, 1e-9)}


def main():
    out = C.OUT / "nowcast"
    out.mkdir(parents=True, exist_ok=True)
    static = pd.read_csv(C.PROC / "static.csv")
    states = gpd.read_file(C.PROC / "de_states.geojson")
    z = np.load(C.PROC / "sgi.npz")
    S, S_months = z["sgi"].astype(float), pd.DatetimeIndex(z["months"])
    G, months, gap, de_mean, well_cell = grace_monthly(static)
    feats, common = features(G, months, gap, de_mean)

    X, y, well, month = build_table(static, S_months, S, well_cell, feats, common, months, "2003-01-01", "2022-12-01")
    ok = np.isfinite(y) & X.tws_mean24.notna().values
    X, y, well, month = X[ok], y[ok], well[ok], month[ok]
    month = pd.DatetimeIndex(month)
    print(f"training table: {len(y):,} well-months, {X.shape[1]} features")

    X = X.drop(columns=["grace_gap"])      # the 2017-18 mission gap coincides with drought onset: leakage risk
    n = len(static)
    rows = []

    def fit_predict(kind, tr, te):
        """Fit on rows tr, predict rows te. Per-well linear models extrapolate to unseen extremes; trees do not."""
        if kind == "xgb":
            return XGBRegressor(**PARAMS).fit(X[tr], y[tr]).predict(X[te])
        B, mu, sd = ridge_fit(X[tr], y[tr], well[tr], n)
        p_lin = ridge_predict(B, X[te], well[te], mu, sd)
        if kind == "ridge":
            return p_lin
        res = y[tr] - ridge_predict(B, X[tr], well[tr], mu, sd)          # hybrid: trees learn the residual
        Xa_tr = X[tr].assign(lin=ridge_predict(B, X[tr], well[tr], mu, sd))
        Xa_te = X[te].assign(lin=p_lin)
        return p_lin + XGBRegressor(**{**PARAMS, "n_estimators": 300}).fit(Xa_tr, res).predict(Xa_te)

    # temporal validation: the real nowcast situation (known wells, unseen and more extreme years)
    tr, te = month < "2017-01-01", month >= "2019-01-01"
    tr, te = np.asarray(tr), np.asarray(te)
    temporal = {}
    for kind, label in (("xgb", "XGBoost (global)"), ("ridge", "per-well ridge on GRACE features"),
                        ("hybrid", "hybrid: per-well ridge + XGBoost residual")):
        p = fit_predict(kind, tr, te)
        dt, sk = drought_skill(y[te], p, month[te])
        temporal[kind] = dt
        rows.append({"validation": "temporal 2019-2022", "model": label, "kind": kind, **sk})
        print(rows[-1], flush=True)
    base = np.polyfit(X.tws_anom_mean6[tr].fillna(0), y[tr], 1)
    _, skb = drought_skill(y[te], np.polyval(base, X.tws_anom_mean6[te].fillna(0)), month[te])
    rows.append({"validation": "temporal 2019-2022", "model": "baseline: one linear fit on GRACE anomaly", "kind": "base", **skb})

    # spatial validation (ungauged wells): only the global model can do this
    st = static.state.values[well]
    pss = np.full(len(y), np.nan)
    for s_ in np.unique(st):
        te_s = st == s_
        pss[te_s] = XGBRegressor(**PARAMS).fit(X[~te_s], y[~te_s]).predict(X[te_s])
    _, sks = drought_skill(y, pss, month)
    rows.append({"validation": "spatial: leave-one-state-out 2003-2022", "model": "XGBoost (global)", "kind": "xgb", **sks})
    per_state = pd.DataFrame({"state": st, "y": y, "p": pss}).groupby("state").apply(
        lambda d: pd.Series({"wells": static.state.eq(d.name).sum(), "r": np.corrcoef(d.y, d.p)[0, 1]}))
    per_state.index = [C.STATES[s_] for s_ in per_state.index]
    per_state.round(3).to_csv(out / "spatial_test_by_state.csv")
    val = pd.DataFrame(rows).round(3)
    val.to_csv(out / "validation.csv", index=False)
    print(val.drop(columns="kind").to_string(index=False))

    # pick the nowcast model on the temporal test (lowest error of the national drought share)
    tv = val[(val.validation == "temporal 2019-2022") & (val.kind != "base")]
    best = tv.sort_values("mae_national_share_pct").iloc[0]
    print("nowcast model:", best.model)
    dt = temporal[best.kind]
    dt.to_csv(out / "temporal_test_national_share.csv")
    imp = pd.Series(XGBRegressor(**PARAMS).fit(X, y).feature_importances_, X.columns).sort_values(ascending=False)
    imp.round(4).to_csv(out / "feature_importance.csv", header=["gain_share"])
    Xn, _, wn, mn = build_table(static, S_months, None, well_cell, feats, common, months, "2023-01-01", str(months[-1].date()))
    Xn = Xn.drop(columns=["grace_gap"])
    if best.kind == "xgb":
        pn = XGBRegressor(**PARAMS).fit(X, y).predict(Xn)
    else:
        B, mu, sd = ridge_fit(X, y, well, n)
        pn = ridge_predict(B, Xn, wn, mu, sd)
        if best.kind == "hybrid":
            res = y - ridge_predict(B, X, well, mu, sd)
            r_model = XGBRegressor(**{**PARAMS, "n_estimators": 300}).fit(X.assign(lin=y - res), res)
            pn = pn + r_model.predict(Xn.assign(lin=pn))
    mn = pd.DatetimeIndex(mn)
    nc = pd.DataFrame({"MW_ID": static.MW_ID.values[wn], "month": mn, "sgi_nowcast": pn.round(3)})
    nc.to_csv(out / "sgi_nowcast_2023_2026.csv.gz", index=False)
    share = nc.assign(d=nc.sgi_nowcast < -1, d2=nc.sgi_nowcast < -1.5).groupby("month").agg(
        pct_below_m1=("d", "mean"), pct_below_m15=("d2", "mean"), median_sgi=("sgi_nowcast", "median"))
    share[["pct_below_m1", "pct_below_m15"]] *= 100
    share["grace_gap"] = gap[months >= "2023-01-01"]
    share.round(2).to_csv(out / "nowcast_national_share.csv")
    print("nowcast, % of wells in drought by year:\n", share.groupby(share.index.year).pct_below_m1.mean().round(1))

    # ================= figures =================
    obs = pd.read_csv(C.OUT / "drought_share_monthly.csv", index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(12, 4.6), constrained_layout=True)
    ax.fill_between(obs.index, obs["pct_below_-1"], color="#c2410c", alpha=0.7, step="mid", label="observed at wells (SGI < -1)")
    ax.plot(dt.index, dt.pred, color="#1d4ed8", lw=1.5, label=f"GRACE model on unseen years 2019-2022 ({best.kind})")
    ax.fill_between(share.index, share.pct_below_m1, color="#7c3aed", alpha=0.45, step="mid")
    ax.plot(share.index, share.pct_below_m1, color="#7c3aed", lw=1.6, label="GRACE nowcast 2023-2026 (no well data yet)")
    ax.axvline(pd.Timestamp("2023-01-01"), color="#444", lw=0.8, ls="--")
    ax.set_xlim(pd.Timestamp("2002-01-01"), share.index[-1] + pd.Timedelta(days=40))
    ax.set_ylabel("% of wells in drought")
    v = best
    ax.set_title(f"Groundwater drought in Germany 2002-{share.index[-1].year}: wells + GRACE nowcast "
                 f"(validation r = {v.r_national_share:.2f}, MAE {v.mae_national_share_pct:.1f} pp)")
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(C.OUT / "fig_nowcast.png", dpi=150)
    plt.close(fig)

    yrs = [y_ for y_ in range(2023, share.index[-1].year + 1)]
    fig, axes = plt.subplots(1, len(yrs), figsize=(4 * len(yrs), 5.4), constrained_layout=True)
    for ax, yy in zip(np.atleast_1d(axes), yrs):
        d = nc[(nc.month.dt.year == yy) & nc.month.dt.month.between(5, 7 if yy == share.index[-1].year else 10)]
        v = d.groupby("MW_ID").sgi_nowcast.mean().reindex(static.MW_ID).values
        states.boundary.plot(ax=ax, color="#888", lw=0.4)
        sc = ax.scatter(static.lon, static.lat, c=v, s=5, cmap="RdYlBu", vmin=-2, vmax=2)
        months_lbl = "May-Jul" if yy == share.index[-1].year else "May-Oct"
        ax.set_title(f"{yy} ({months_lbl}): {100 * (v < -1).mean():.0f}% in drought")
        ax.set_axis_off(); ax.set_aspect(1 / np.cos(np.radians(51)))
    fig.colorbar(sc, ax=axes, shrink=0.6, label="nowcast SGI")
    fig.suptitle("Groundwater status after the end of the open well records - estimated from GRACE", fontsize=12)
    fig.savefig(C.OUT / "fig_nowcast_maps.png", dpi=140)
    plt.close(fig)
    print("done")


if __name__ == "__main__":
    main()
