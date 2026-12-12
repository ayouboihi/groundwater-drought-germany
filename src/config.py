"""Paths and settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
GEMS = RAW / "gems"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"

GRACE_FILE = RAW / "GRAVIS-3_COSTG_0200_TWS_GRID_GFZ_0001.nc"
GERMANY_BBOX = (5.5, 47.0, 15.5, 55.5)          # lon_min, lat_min, lon_max, lat_max

DYN_VARS = ["HYRAS_pr", "HYRAS_tas", "HYRAS_tasmax", "HYRAS_tasmin", "HYRAS_hurs",
            "DWD_evapo_p", "DWD_evapo_r", "DWD_evapo_fao", "DWD_soil_moist", "DWD_soil_temp5cm",
            "ERA5_sro", "ERA5_ssro", "ERA5_sdwe", "ERA5_sm", "ERA5_sf"]

# Benchmark split of GEMS-GER (Ohmer et al. 2026): train/validate 1991-2012, test 2013-2022
TEST_START = "2013-01-07"
TREND_START = "2002-04-01"   # GRACE era

STATES = {"BB": "Brandenburg", "BE": "Berlin", "BW": "Baden-Württemberg", "BY": "Bayern", "HB": "Bremen",
          "HE": "Hessen", "HH": "Hamburg", "MV": "Mecklenburg-Vorpommern", "NI": "Niedersachsen",
          "NW": "Nordrhein-Westfalen", "RP": "Rheinland-Pfalz", "SH": "Schleswig-Holstein", "SL": "Saarland",
          "SN": "Sachsen", "ST": "Sachsen-Anhalt", "TH": "Thüringen"}
