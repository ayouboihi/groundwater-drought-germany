"""Step 2: how has Germany's groundwater changed, and does GRACE see it?

1. Standardized Groundwater Index (SGI) for every well and month, 1991-2022.
2. Trends of annual mean levels (Theil-Sen + Mann-Kendall, FDR-corrected) for 2002-2022 and 1991-2022.
3. Drought: share of wells below SGI -1 (and -1.5) each month; the 2018-2020 drought vs. 2003.
4. GRACE: Germany-wide terrestrial water storage vs. the median SGI of the wells (correlation and lag),
   and the GRACE trend 2002-2026, which reaches four years beyond the well data.
Run with geoenv: ./run.sh scripts/02_trends_drought.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import TwoSlopeNorm

from src import config as C
from src.hydro import fdr_bh, monthly_means, sen_mk, sgi

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def main():
    C.OUT.mkdir(exist_ok=True)
    w = np.load(C.PROC / "wells.npz")
    static = pd.read_csv(C.PROC / "static.csv")
    states = gpd.read_file(C.PROC / "de_states.geojson")
    gwl, dates = w["gwl"].astype("float64"), w["dates"]

    # ---------- SGI ----------
    mon, months, _ = monthly_means(gwl, dates)
    S = sgi(mon, months)
    mdates = pd.DatetimeIndex(months.astype("datetime64[D]"))
    np.savez_compressed(C.PROC / "sgi.npz", sgi=S.astype("float32"), months=months.astype("datetime64[D]"))

    # ---------- trends on annual means ----------
    years = mdates.year.values
    uy = np.unique(years)
    annual = np.stack([mon[:, years == y].mean(1) for y in uy], 1)
    rows = []
    for period, y0 in (("2002_2022", 2002), ("1991_2022", 1991)):
        sel = uy >= y0
        res = np.array([sen_mk(annual[i, sel], uy[sel].astype(float)) for i in range(len(static))])
        slope_cm_dec = res[:, 0] * 100 * 10
        sig = fdr_bh(res[:, 1])
        static[f"trend_{period}_cm_per_decade"] = slope_cm_dec
        static[f"trend_{period}_sig"] = sig
        down, up = (slope_cm_dec < 0) & sig, (slope_cm_dec > 0) & sig
        rows.append({"period": period, "wells": len(static), "median_cm_per_decade": np.nanmedian(slope_cm_dec),
                     "sig_falling_pct": 100 * down.mean(), "sig_rising_pct": 100 * up.mean(),
                     "falling_any_pct": 100 * (slope_cm_dec < 0).mean()})
    trend = pd.DataFrame(rows).round(1)
    trend.to_csv(C.OUT / "trend_summary.csv", index=False)
    print(trend.to_string(index=False))

    by_state = static.groupby("state").agg(
        wells=("MW_ID", "size"),
        median_cm_per_decade=("trend_2002_2022_cm_per_decade", "median"),
        sig_falling_pct=("trend_2002_2022_sig", lambda s: 0))
    for st in by_state.index:
        m = static.state == st
        by_state.loc[st, "sig_falling_pct"] = 100 * ((static.loc[m, "trend_2002_2022_cm_per_decade"] < 0)
                                                     & static.loc[m, "trend_2002_2022_sig"]).mean()
    by_state.index = [C.STATES[s] for s in by_state.index]
    by_state = by_state.sort_values("median_cm_per_decade").round(1)
    by_state.to_csv(C.OUT / "trend_by_state.csv")
    print(by_state.to_string())

    # ---------- drought share ----------
    drought = pd.DataFrame({"median_sgi": np.nanmedian(S, 0), "pct_below_-1": 100 * (S < -1).mean(0),
                            "pct_below_-1.5": 100 * (S < -1.5).mean(0)}, index=mdates)
    drought.round(2).to_csv(C.OUT / "drought_share_monthly.csv")
    yr = drought.groupby(drought.index.year).mean()
    print("years with most wells in drought (SGI<-1):\n", yr["pct_below_-1"].sort_values(ascending=False).head(6).round(1))

    # ---------- GRACE ----------
    g = xr.open_dataset(C.PROC / "grace_de.nc").tws
    cells = static[["lat", "lon"]].assign(lat=np.floor(static.lat) + 0.5, lon=np.floor(static.lon) + 0.5).drop_duplicates()
    gcell = g.sel(lat=xr.DataArray(cells.lat.values, dims="c"), lon=xr.DataArray(cells.lon.values, dims="c"))
    weights = xr.DataArray(np.cos(np.radians(cells.lat.values)), dims="c")
    gde = (gcell * weights).sum("c") / weights.sum()
    gde = gde.to_pandas()
    gde.index = gde.index.to_period("M").to_timestamp()
    gde = gde.groupby(level=0).mean()
    gde.to_csv(C.OUT / "grace_tws_germany_monthly.csv", header=["tws_cm"])
    # GRACE trend (whole record)
    t_years = (gde.index - gde.index[0]).days / 365.25
    g_slope, g_p = sen_mk(gde.values, t_years.values)
    # correlation with median SGI, lag 0-12 months (wells lag behind storage)
    both = pd.concat([gde.rename("tws"), drought.median_sgi], axis=1).dropna()
    lags = {lag: both.tws.corr(both.median_sgi.shift(-lag)) for lag in range(0, 13)}
    best = max(lags, key=lags.get)
    print(f"GRACE TWS trend 2002-{gde.index[-1].year}: {g_slope:.2f} cm/yr (p={g_p:.3f}); "
          f"corr with median SGI: lag0 {lags[0]:.2f}, best lag {best} months r={lags[best]:.2f}")
    pd.Series(lags, name="r").to_csv(C.OUT / "grace_sgi_lag_correlation.csv", index_label="lag_months")
    # GRACE trend per cell
    tt = (pd.DatetimeIndex(g.time.values) - pd.Timestamp(g.time.values[0])).days.values / 365.25
    slope_map = np.full(g.shape[1:], np.nan)
    for i in range(g.shape[1]):
        for j in range(g.shape[2]):
            slope_map[i, j] = sen_mk(g.values[:, i, j], tt)[0]

    static.to_csv(C.PROC / "static_trends.csv", index=False)
    summary = {"grace_trend_cm_per_year": round(g_slope, 3), "grace_trend_p": round(g_p, 4),
               "grace_sgi_r_lag0": round(lags[0], 3), "grace_sgi_best_lag_months": best,
               "grace_sgi_r_best": round(lags[best], 3)}
    pd.Series(summary).to_csv(C.OUT / "grace_summary.csv", header=["value"])

    # ================= figures =================
    # 1) trend map
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.2), constrained_layout=True)
    for ax, period, title in ((axes[0], "2002_2022", "2002-2022 (GRACE era)"), (axes[1], "1991_2022", "1991-2022")):
        states.boundary.plot(ax=ax, color="#888", lw=0.5)
        v = static[f"trend_{period}_cm_per_decade"].clip(-60, 60)
        sig = static[f"trend_{period}_sig"]
        sc = ax.scatter(static.lon[~sig], static.lat[~sig], c=v[~sig], s=5, cmap="RdBu", norm=TwoSlopeNorm(0, -60, 60), alpha=0.35)
        sc = ax.scatter(static.lon[sig], static.lat[sig], c=v[sig], s=10, cmap="RdBu", norm=TwoSlopeNorm(0, -60, 60),
                        edgecolor="k", linewidth=0.15)
        r = trend.set_index("period").loc[period]
        ax.set_title(f"{title}\n{r.sig_falling_pct:.0f}% of wells significantly falling, {r.sig_rising_pct:.0f}% rising")
        ax.set_axis_off()
        ax.set_aspect(1 / np.cos(np.radians(51)))
    fig.colorbar(sc, ax=axes, shrink=0.6, label="groundwater level trend (cm per decade)")
    fig.suptitle("Groundwater level trends at 3,207 wells (Theil-Sen; outlined = significant after FDR correction)", fontsize=13)
    fig.savefig(C.OUT / "fig_trend_map.png", dpi=150)
    plt.close(fig)

    # 2) drought share + GRACE
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, constrained_layout=True)
    a1.fill_between(drought.index, drought["pct_below_-1"], color="#c2410c", alpha=0.75, label="SGI < -1 (drought)")
    a1.fill_between(drought.index, drought["pct_below_-1.5"], color="#7f1d1d", alpha=0.9, label="SGI < -1.5 (severe)")
    a1.set_ylabel("% of wells")
    a1.set_title("Share of Germany's monitoring wells in groundwater drought")
    a1.legend(frameon=False, loc="upper left")
    a2.plot(drought.index, drought.median_sgi, color="#1d4ed8", lw=1.2, label="median SGI of 3,207 wells")
    a2.axhline(0, color="#999", lw=0.6)
    a2.set_ylabel("median SGI")
    ax2 = a2.twinx()
    ax2.plot(gde.index, gde.values, color="#059669", lw=1.4, label="GRACE terrestrial water storage (GFZ COST-G)")
    ax2.set_ylabel("TWS anomaly (cm water)")
    ax2.spines["right"].set_visible(True)
    a2.set_title(f"Wells vs. satellite gravimetry: r = {lags[0]:.2f} (best at {best}-month lag, r = {lags[best]:.2f}); "
                 f"GRACE trend {g_slope * 10:.1f} cm per decade")
    h1, l1 = a2.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    a2.legend(h1 + h2, l1 + l2, frameon=False, loc="lower left")
    fig.savefig(C.OUT / "fig_drought_grace.png", dpi=150)
    plt.close(fig)

    # 3) GRACE trend map + state boxplot
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6.5), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.25]})
    lon, lat = g.lon.values, g.lat.values
    im = a1.pcolormesh(lon, lat, slope_map * 10, cmap="RdBu", norm=TwoSlopeNorm(0, -10, 10), shading="nearest")
    states.boundary.plot(ax=a1, color="k", lw=0.5)
    a1.set_xlim(5.5, 15.5); a1.set_ylim(47, 55.5)
    a1.set_aspect(1 / np.cos(np.radians(51)))
    a1.set_axis_off()
    a1.set_title(f"GRACE water storage trend {str(g.time.values[0])[:4]}-{str(g.time.values[-1])[:4]}")
    fig.colorbar(im, ax=a1, shrink=0.7, label="cm water per decade")
    order = by_state.index[::-1]
    data = [static.loc[static.state.map(C.STATES) == s, "trend_2002_2022_cm_per_decade"].dropna().clip(-150, 150) for s in order]
    a2.boxplot(data, vert=False, labels=order, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor="#bfdbfe", edgecolor="#1e3a8a"), medianprops=dict(color="#b91c1c"))
    a2.axvline(0, color="#666", lw=0.8)
    a2.set_xlabel("well trend 2002-2022 (cm per decade)")
    a2.set_title("Groundwater trends by federal state")
    fig.savefig(C.OUT / "fig_grace_trend_states.png", dpi=150)
    plt.close(fig)

    # 4) SGI drought maps for key years
    yrs = [2003, 2011, 2018, 2019, 2020, 2022]
    fig, axes = plt.subplots(2, 3, figsize=(13, 10), constrained_layout=True)
    for ax, y in zip(axes.ravel(), yrs):
        sel = (mdates.year == y) & (mdates.month >= 7) & (mdates.month <= 10)   # late summer / autumn low
        v = np.nanmean(S[:, sel], 1)
        states.boundary.plot(ax=ax, color="#888", lw=0.4)
        sc = ax.scatter(static.lon, static.lat, c=v, s=6, cmap="RdYlBu", vmin=-2, vmax=2)
        ax.set_title(f"{y}: {100 * (v < -1).mean():.0f}% of wells in drought")
        ax.set_axis_off()
        ax.set_aspect(1 / np.cos(np.radians(51)))
    fig.colorbar(sc, ax=axes, shrink=0.5, label="SGI, July-October mean")
    fig.suptitle("Groundwater drought in late summer (Standardized Groundwater Index)", fontsize=13)
    fig.savefig(C.OUT / "fig_sgi_maps.png", dpi=140)
    plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    main()
