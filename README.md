# Groundwater drought in Germany, 1991–2026: 3,207 wells + GRACE satellite gravimetry

[![tests](https://github.com/ayouboihi/groundwater-drought-germany/actions/workflows/tests.yml/badge.svg)](https://github.com/ayouboihi/groundwater-drought-germany/actions/workflows/tests.yml)

**Interactive map:** https://ayouboihi.github.io/groundwater-drought-germany/ (results on a 25 km grid, each cell averaging at least 3 wells; 1991–2022 measured, 2023–2026 nowcast)

A Germany-wide study of how groundwater has changed. It covers how the 2018–2022 drought compares with everything since 1991, and what satellite gravimetry adds. It combines:

- **3,207 monitoring wells** from all federal states, with weekly levels from 1991 to 2022 (GEMS-GER, Ohmer et al. 2026).
- **GRACE / GRACE-FO** terrestrial water storage from April 2002 to July 2026 (COST-G GravIS RL02, GFZ Potsdam).

![Drought share and GRACE](outputs/fig_drought_grace.png)

## Key findings

| | |
|---|---|
| **Wells with falling levels, 2002–2022** | **86 %** of wells have a negative trend. **31 %** fall significantly after false-discovery-rate correction, against **2 %** that rise significantly. |
| Median trend 2002–2022 | **−12.8 cm per decade**. Over 1991–2022 it is −4.0 cm per decade, so the decline accelerated after 2002. |
| Most affected states (median trend) | Schleswig-Holstein −23, Sachsen-Anhalt −21 and Nordrhein-Westfalen −20 cm per decade. In SH and NRW, two thirds of wells are significantly falling. |
| Drought years (share of wells with SGI < −1) | 2020: 46 %, 2022: 45 %, 2019: 43 %. These are the three worst years since 1991. In September 2022, **69 %** of all wells were in drought. |
| GRACE vs. wells | Germany-wide storage correlates with the median well SGI at **r = 0.68**. GRACE storage declined by **3.7 cm water per decade** (2002–2026, p < 0.001), most strongly in the south and east. |
| **Nowcast beyond the well records** | Validated on the unseen drought years 2019–2022 (r = 0.85, MAE 6.7 pp). It estimates 39 % of wells in drought in 2023, recovery to **11 %** in the wet year 2024, then 23 % in 2025 and **52 %** in the first half of 2026. |
| Deep learning + GRACE | GRACE improves a global LSTM whenever the satellites measured. In the 2019–2022 drought, median NSE rises from 0.48 to 0.51. The 2017–18 mission gap must be handled explicitly (see below). |

## 1. Trends and drought, 1991–2022

The **Standardized Groundwater Index** (SGI; Bloomfield & Marchant 2013) is computed per well and calendar month as a non-parametric normal score. For example, −1 means a level reached in only about 16 % of years in that month.

Trends are Theil–Sen slopes of annual means. Significance uses Mann–Kendall with **Benjamini–Hochberg FDR** correction, because 3,207 simultaneous tests would otherwise produce about 160 false positives at p < 0.05.

![Trend map](outputs/fig_trend_map.png)
![Late-summer drought maps](outputs/fig_sgi_maps.png)
![GRACE trend and state comparison](outputs/fig_grace_trend_states.png)

## 2. Does GRACE make a deep-learning groundwater model better?

The model is a **global LSTM**: one network for all wells. It takes 52 weeks of 15 meteorological forcings (HYRAS, DWD, ERA5-Land) plus site attributes such as depth, recharge, permeability, aquifer type and terrain, and predicts the weekly level.

- **Variants:** three variants are trained with identical settings and 3 seeds each.
- **Test decade:** 2013–2022, the GEMS-GER benchmark test period.
- **Unseen wells:** 20 % of wells never enter training.
- **Scoring:** per-well NSE uses the 1991–2012 mean as reference, as in the published benchmark.

| median NSE (3,207 wells) | 2013–16 | GRACE gap 2017–18 | **2019–22 drought** | whole test |
|---|---:|---:|---:|---:|
| weather only (trained 2003–2012) | 0.347 | 0.501 | 0.483 | 0.426 |
| weather only (trained 1992–2012) | 0.332 | 0.504 | 0.411 | 0.392 |
| weather + GRACE | **0.372** | 0.309 | **0.514** | 0.407 |
| **weather + GRACE, gap-aware** | 0.371 | 0.501 | **0.514** | **0.431** |
| *published GEMS-GER benchmark (global, 20 runs)* | | | | *0.493* |

![LSTM with and without GRACE](outputs/fig_lstm_grace.png)

**Reading the table:**

- **Where GRACE measured, it helps.** It adds about 0.03 NSE, most in the 2019–2022 drought, which is exactly when long-memory storage information matters.
- **The 11-month GRACE / GRACE-FO gap (July 2017 – May 2018) hurts.** Linearly interpolated storage misleads the network there.
- **The gap-aware model fixes this.** It uses the GRACE model when GRACE data exist and the weather-only model inside the gap, which is known in advance, so no information leaks. It is the best variant overall.
- **Unseen wells** score nearly as well as wells seen in training (0.423 vs. 0.434).
- **Longer training history does not help.** The 1990s regime looks less informative for 2013–2022 than the GRACE era.
- **Comparison with the benchmark:** these models sit below the published benchmark. The benchmark uses 20-member ensembles, a 22-year training period and more tuning, while this study trains on 10 years with 3 seeds on a CPU. The comparison that matters is between the variants, which share everything except the GRACE input.

## 3. Nowcast: groundwater status after the end of the open records

The open well archive ends in December 2022, but the satellites keep measuring. A model maps GRACE storage features to every well's monthly SGI. The features are the storage at the well's 1° cell, its 3–24-month memory, the seasonal anomaly and the Germany-wide mean. The model is then applied to January 2023 – July 2026.

| validation | r (well-month) | r (national drought share) | MAE share | drought F1 |
|---|---:|---:|---:|---:|
| temporal, 2019–22 unseen: XGBoost (global) | 0.20 | 0.60 | 39.7 pp | 0.03 |
| temporal: hybrid ridge + XGBoost | 0.38 | 0.69 | 21.4 pp | 0.39 |
| **temporal: per-well ridge (used)** | **0.40** | **0.85** | **6.7 pp** | **0.53** |
| temporal: one linear fit (baseline) | 0.15 | 0.47 | 28.9 pp | 0.25 |
| spatial, leave-one-state-out: XGBoost | 0.62 | 0.88 | 9.6 pp | 0.35 |

**Lesson:** tree ensembles cannot extrapolate. Trained on 2003–2016, XGBoost never saw storage as low as 2019–2022 and predicted almost no drought (recall 1 %). Simple per-well linear models extrapolate along the physical storage–level relationship and win clearly on the temporal test. Tree models remain useful across space, for wells without records (r = 0.88 for the national share).

![Nowcast](outputs/fig_nowcast.png)
![Nowcast maps](outputs/fig_nowcast_maps.png)

The 2024 recovery and the renewed decline in 2025–2026 match the record-wet 2023/24 winter and the dry springs that followed. **These are estimates from 1° satellite data, not measurements.** They should be checked against the states' well data once released.

## Reproduce

```bash
conda env create -f environment.yml        # or two envs: geo stack + torch (see run.sh)
./run.sh scripts/01_prepare.py              # wells -> arrays, GRACE per well
./run.sh scripts/02_trends_drought.py       # SGI, trends, drought, GRACE comparison
ENV=torchenv ./run.sh scripts/03_lstm_grace.py   # LSTM experiment (~2.5 h on 4 CPU cores)
./run.sh scripts/04_grace_nowcast.py        # nowcast 2023-2026 + validation
./run.sh scripts/05_web_map.py              # docs/ web map data (25 km cells)
pytest -q
```

Inputs go to `data/raw/`:

- GEMS-GER: `GEMS-GER_data.zip` from [Zenodo](https://doi.org/10.5281/zenodo.16735830), unzipped to `data/raw/gems/`.
- COST-G GravIS RL02 TWS NetCDF from [GFZ ISDC](https://isdc-data.gfz.de/grace/GravIS/COST-G/Level-3/TWS/).
- Natural Earth admin-1 boundaries.

## Data and credits

- **Wells and forcings:** Ohmer, M. et al. (2026), GEMS-GER, *Earth Syst. Sci. Data* 18, 77, https://doi.org/10.5194/essd-18-77-2026. The data come from the German federal state agencies. They are **not redistributed here**: see the dataset licence on Zenodo.
- **GRACE:** Boergens, E., Dobslaw, H., Dill, R. (2025), COST-G GravIS RL02 Terrestrial Water Storage Anomalies, GFZ Data Services, https://doi.org/10.5880/COST-G.GRAVIS_02_L3_TWS
- **SGI:** Bloomfield, J. P. & Marchant, B. P. (2013), *HESS* 17, 4769–4787.
- **Boundaries:** Natural Earth. **Basemap:** Esri.

Code: MIT licence. Author: **Ayoub Oihi**, M.Sc. Geomatics.
