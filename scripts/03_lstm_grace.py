"""Step 3: does satellite gravimetry make a deep-learning groundwater model better?

A global LSTM learns weekly groundwater levels of all wells from one year of weather (HYRAS/DWD/ERA5-Land
forcings in GEMS-GER) plus site attributes. Two variants are trained with identical settings and seeds:
  meteo        15 meteorological forcings
  meteo_grace  the same + GRACE terrestrial water storage at the well's 1-degree cell (+ gap flag)
  meteo_long   meteo only, but trained on 1992-2012 (GRACE limits the other two to 2003-2012)

Training 2003-04..2012 (as the benchmark, which trains up to 2012), early stopping on 10 % of the
training wells, test 2013-2022 (the GEMS-GER benchmark test decade).
20 % of the wells are never seen in training (spatial generalization). Scores: per-well NSE with the
1991-2012 mean as reference, exactly like the published benchmark.
Run with torchenv: ENV=torchenv ./run.sh scripts/03_lstm_grace.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from torch import nn

from src import config as C
from src.models import SEQ_LEN, GWLSTM, nse, windows

import os
SEEDS = [int(v) for v in os.environ.get("SEEDS", "0,1,2").split(",")]
SAMPLES_PER_EPOCH = 150_000
MAX_EPOCHS = int(os.environ.get("MAX_EPOCHS", 20))
PATIENCE = 4
BATCH = 256
torch.set_num_threads(4)


def static_matrix(s: pd.DataFrame) -> np.ndarray:
    num = pd.DataFrame({
        "elev": s.Elevation, "depth": np.log1p(s.Depth.fillna(s.Depth.median())), "depth_missing": s.Depth.isna(),
        "recharge": s.GWN1000_GR, "swr": s.SWR_PR, "perm": s.HUEK250_K,
        "x": s["Easting (EPSG:3035)"], "y": s["Northing (EPSG:3035)"],
        "slope": s.DTM20_SL, "twi": s.DTM20_CI,
    }).astype(float)
    num = (num - num.mean()) / num.std()
    pre = s.PreState.str.lower().map(lambda v: "confined" if "confined" in v and "un" not in v
                                     else ("unconfined" if "unconfined" in v else "unknown"))
    cats = pd.get_dummies(pd.DataFrame({"aq": s.AquiferMed, "pre": pre, "rt": s.HUEK250_RT}).astype(str)).astype(float)
    return np.nan_to_num(np.hstack([num.values, cats.values])).astype("float32")


def main():
    out = C.OUT / "lstm"
    out.mkdir(parents=True, exist_ok=True)
    w = np.load(C.PROC / "wells.npz")
    g = np.load(C.PROC / "grace_wells.npz")
    static = pd.read_csv(C.PROC / "static.csv")
    dates = pd.DatetimeIndex(w["dates"])
    gwl, dyn = w["gwl"].astype("float32"), w["dyn"]
    n_wells = len(static)

    # time indices
    hist = dates < pd.Timestamp(C.TEST_START)
    tr_end = np.flatnonzero((dates >= "2003-04-21") & hist)
    tr_end_long = np.flatnonzero((np.arange(len(dates)) >= SEQ_LEN) & hist)
    te_end = np.flatnonzero(dates >= pd.Timestamp(C.TEST_START))

    # per-well target scaling from the historical period (1991-2012, no test data)
    mu, sd = gwl[:, hist].mean(1, keepdims=True), gwl[:, hist].std(1, keepdims=True) + 1e-6
    Y = torch.from_numpy((gwl - mu) / sd)

    # forcing scaling from the training period
    trmask = (dates >= "2002-04-01") & hist
    dmu, dsd = dyn[:, trmask].mean((0, 1)), dyn[:, trmask].std((0, 1)) + 1e-6
    D = (dyn - dmu) / dsd
    tws = np.nan_to_num(g["tws"] / 10.0)                       # dm water, 0 before GRACE
    gap = np.broadcast_to(g["gap"][None, :], tws.shape).astype("float32")
    Xm = torch.from_numpy(D.astype("float32"))
    Xg = torch.from_numpy(np.concatenate([D, tws[..., None], gap[..., None]], 2).astype("float32"))
    # variant -> (inputs, training window ends)
    X = {"meteo": (Xm, tr_end), "meteo_grace": (Xg, tr_end), "meteo_long": (Xm, tr_end_long)}
    S = torch.from_numpy(static_matrix(static))

    rng = np.random.default_rng(0)
    held = np.zeros(n_wells, bool)
    held[rng.choice(n_wells, int(0.2 * n_wells), replace=False)] = True
    train_all = np.flatnonzero(~held)
    val_wells = rng.choice(train_all, int(0.1 * len(train_all)), replace=False)
    train_wells = np.setdiff1d(train_all, val_wells)
    np.save(out / "heldout_wells.npy", held)

    preds = {}
    log = []
    if os.environ.get("SCORE_ONLY"):      # re-score saved test predictions without retraining
        z = np.load(out / "test_predictions.npz")
        preds = {v: z[v] for v in X}
        X = {}
    for variant, (Xv, tr_v) in X.items():
        member_preds = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            r = np.random.default_rng(seed)
            model = GWLSTM(Xv.shape[2], S.shape[1])
            opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
            lossf = nn.MSELoss()
            # fixed validation sample
            # early stopping on wells left out of training, same period (no test years involved)
            vw, vt = r.choice(val_wells, 40000), r.choice(tr_v, 40000)
            best, best_state, bad = np.inf, None, 0
            t0 = time.time()
            for ep in range(MAX_EPOCHS):
                model.train()
                ww, tt = r.choice(train_wells, SAMPLES_PER_EPOCH), r.choice(tr_v, SAMPLES_PER_EPOCH)
                for b in range(0, SAMPLES_PER_EPOCH, BATCH):
                    bw, bt = ww[b:b + BATCH], tt[b:b + BATCH]
                    opt.zero_grad()
                    loss = lossf(model(windows(Xv, bw, bt), S[bw]), Y[bw, bt])
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                model.eval()
                with torch.no_grad():
                    vl = np.mean([lossf(model(windows(Xv, vw[i:i + 4096], vt[i:i + 4096]), S[vw[i:i + 4096]]),
                                        Y[vw[i:i + 4096], vt[i:i + 4096]]).item() for i in range(0, len(vw), 4096)])
                if vl < best - 1e-4:
                    best, best_state, bad = vl, {k: v.clone() for k, v in model.state_dict().items()}, 0
                else:
                    bad += 1
                print(f"  {variant} seed {seed} epoch {ep + 1}: val MSE {vl:.4f} ({time.time() - t0:.0f}s)", flush=True)
                if bad >= PATIENCE:
                    break
            model.load_state_dict(best_state)
            torch.save(best_state, out / f"{variant}_seed{seed}.pt")
            log.append({"variant": variant, "seed": seed, "epochs": ep + 1, "val_mse": best})
            # predict the whole test decade for every well
            model.eval()
            P = np.zeros((n_wells, len(te_end)), "float32")
            with torch.no_grad():
                for i in range(n_wells):
                    P[i] = model(windows(Xv, np.full(len(te_end), i), te_end), S[[i] * len(te_end)]).numpy()
            member_preds.append(P)
        preds[variant] = np.median(np.stack(member_preds), 0) * sd + mu  # metres
    if log:
        pd.DataFrame(log).to_csv(out / "training_log.csv", index=False)
        np.savez_compressed(out / "test_predictions.npz", **preds, test_dates=w["dates"][te_end])
    # gap-aware: GRACE model where GRACE has data, climate-only model in the 2017-18 mission gap.
    # The gap is known in advance, so this uses no information from the target.
    gap_te = g["gap"][te_end]
    preds["meteo_grace_gapaware"] = np.where(gap_te[None, :], preds["meteo"], preds["meteo_grace"])

    # ---------- scores ----------
    obs = gwl[:, te_end]
    ref = gwl[:, hist].mean(1)
    rows = []
    for i in range(n_wells):
        r = {"MW_ID": static.MW_ID[i], "heldout_well": held[i], "state": static.state[i]}
        for v, P in preds.items():
            r[f"nse_{v}"] = nse(obs[i], P[i], ref[i])
            r[f"r2_{v}"] = np.corrcoef(obs[i], P[i])[0, 1] ** 2
        rows.append(r)
    sc = pd.DataFrame(rows)
    bench = pd.read_csv(C.GEMS / "model_performance" / "model_performance_global_dynstat.csv").rename(
        columns={"ID": "MW_ID", "NSE": "nse_benchmark_dynstat", "R2": "r2_benchmark_dynstat"})
    sc = sc.merge(bench[["MW_ID", "nse_benchmark_dynstat", "r2_benchmark_dynstat"]], on="MW_ID", how="left")
    sc.to_csv(out / "scores_per_well.csv", index=False)

    summ = []
    for name, m in (("seen wells", ~sc.heldout_well), ("unseen wells", sc.heldout_well), ("all wells", sc.MW_ID.notna())):
        d = sc[m]
        row = {"set": name, "wells": len(d)}
        for v in ("meteo", "meteo_grace", "meteo_grace_gapaware", "meteo_long", "benchmark_dynstat"):
            row[f"median_nse_{v}"] = d[f"nse_{v}"].median()
            row[f"median_r2_{v}"] = d[f"r2_{v}"].median()
        row["share_wells_grace_better"] = (d.nse_meteo_grace > d.nse_meteo).mean()
        row["share_wells_gapaware_better"] = (d.nse_meteo_grace_gapaware > d.nse_meteo).mean()
        summ.append(row)
    summ = pd.DataFrame(summ).round(3)
    summ.to_csv(out / "score_summary.csv", index=False)
    print(summ.T.to_string())

    # by sub-period: where does GRACE help?
    td = pd.DatetimeIndex(w["dates"][te_end])
    rows = []
    for name, m in (("2013-2016", td < "2017-01-01"), ("GRACE gap 2017-18 (interpolated)", gap_te),
                    ("2019-2022 drought", td >= "2019-01-01"), ("whole test 2013-2022", np.ones(len(td), bool))):
        row = {"period": name, "weeks": int(m.sum())}
        for v, P in preds.items():
            o = obs[:, m]
            row[f"median_nse_{v}"] = np.median(1 - ((P[:, m] - o) ** 2).sum(1) / ((o - ref[:, None]) ** 2).sum(1))
        rows.append(row)
    per = pd.DataFrame(rows).round(3)
    per.to_csv(out / "score_by_period.csv", index=False)
    print(per.to_string(index=False))

    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    labels = {"meteo": "weather only (2003-12)", "meteo_long": "weather only (1992-2012)",
              "meteo_grace": "weather + GRACE", "meteo_grace_gapaware": "weather + GRACE, gap-aware"}
    cols = {"meteo": "#94a3b8", "meteo_long": "#64748b", "meteo_grace": "#86efac", "meteo_grace_gapaware": "#059669"}
    fig, ax = plt.subplots(figsize=(11, 4.4), constrained_layout=True)
    xs = np.arange(len(per))
    for k, v in enumerate(labels):
        ax.bar(xs + (k - 1.5) * 0.2, per[f"median_nse_{v}"], 0.2, color=cols[v], label=labels[v])
    ax.axhline(summ.set_index("set").loc["all wells", "median_nse_benchmark_dynstat"], color="#b45309", ls="--", lw=1,
               label="published GEMS-GER benchmark (whole test)")
    ax.set_xticks(xs, per.period)
    ax.set_ylabel("median NSE over 3,207 wells")
    ax.set_title("Global LSTM, test decade 2013-2022: GRACE helps whenever the satellites measured")
    ax.legend(frameon=False, ncol=3, fontsize=9, loc="upper left")
    ax.set_ylim(0, 0.68)
    fig.savefig(C.OUT / "fig_lstm_grace.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
