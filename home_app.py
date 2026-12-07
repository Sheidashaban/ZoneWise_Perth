# app.py
# Run with: streamlit run app.py

import re, json, numpy as np, pandas as pd, geopandas as gpd, streamlit as st, pydeck as pdk
from shapely.geometry import box
from datetime import datetime
from pathlib import Path

# =========================
# CONFIG: Update these paths
# =========================
APP_DIR   = Path(__file__).parent
CSV_PATH  = str(APP_DIR / "data" / "final_for_stearmilit.csv.gz")
SAL_PATH  = str(APP_DIR / "data" / "perth_suburbs.geojson")
PERTH_BBOX = (115.50, -32.60, 116.20, -31.40)

# =========================
# COLORS & STYLES
# =========================
R_PALETTE = {
    "R10":[205,236,205,190], "R12.5":[192,229,192,190], "R15":[177,221,177,190],
    "R17.5":[162,212,162,190], "R20":[147,204,147,190], "R25":[126,192,126,190],
    "R30":[106,182,106,190], "R40":[84,170,84,190], "R50":[66,158,66,190],
    "R60":[49,146,49,190], "R80":[38,132,38,190], "R100":[24,118,24,190],
    "R-AC0":[90,180,90,190]
}
DEFAULT_GREY = [210,214,218,170]

def _auto_green_for_numeric(rnum: float):
    light = (205,236,205); dark = (24,118,24)
    t = float(np.clip((rnum - 10.0) / 90.0, 0.0, 1.0))
    lerp = lambda a,b: int(round(a + (b - a) * t))
    return [lerp(light[0], dark[0]), lerp(light[1], dark[1]), lerp(light[2], dark[2]), 190]

def bf_color_from_pct(p):
    if pd.isna(p): p = 0.0
    p = float(np.clip(p, 0, 100))
    if p == 0: return [230,230,230,160]
    elif p < 5: return [255,229,204,200]
    elif p < 20: return [255,204,153,210]
    elif p < 40: return [255,153,51,220]
    elif p < 60: return [255,127,14,230]
    else: return [204,85,0,240]

def normalize_suburb(s):
    if s is None or (isinstance(s, float) and np.isnan(s)): return None
    s = str(s).strip()
    s = re.sub(r"\s*\(WA\)$", "", s, flags=re.I)
    s = re.sub(r"^Balcata$", "Balcatta", s, flags=re.I)
    return s

# ---------- Helpers for dynamic ICSEA colouring & legends ----------
def _hex(rgb_or_rgba):
    r,g,b = rgb_or_rgba[:3]
    return f"#{int(r):02X}{int(g):02X}{int(b):02X}"

def _lerp(a, b, t): return a
