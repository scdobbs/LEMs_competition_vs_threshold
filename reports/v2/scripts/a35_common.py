#!/usr/bin/env python3
"""Addendum 35 (Tennessee Valley: the two paper figures, slope against area and a map of channel heads): shared constants and
helpers for the a35_* scripts. Directive `reports/directives/2026-12-10T1030PST_v2_addendum_35_ttv_slope_area_and_heads_map.md`.
Stored surfaces only; no model solve; no earlier addendum's file is changed.

The four surfaces are those of the scorecard report's section 3.4 (a34e_one_surface.py), all at K0 and D/U 71 m:
  LID   the real landscape (the 1 m lidar);
  AD    the AD model (Addendum 25 surface AD_f35_25);
  LS71  the linear split model on its own network, pass 20 (loop not settled);
  NL71  the nonlinear split model on its own network, pass 5, S_c 0.50 (loop not settled).

Rules fixed here before any result of this addendum was looked at (each is listed in the report's appendix):
  - Slope-area cells: the M&D study area inside the domain, slope > 0. Area: D8 area on the surface's own filled 1 m grid
    (a23_common.fill_and_route on the surface with everything outside the domain missing). Slope: the largest drop per unit
    distance to any of the eight neighbours on the surface as stored (not filled); a neighbour outside the domain is not used.
  - Bins: 0.1 decade of area, edges at whole tenths of log10(area in m2); a bin needs at least 50 cells.
  - The lidar check (directive section 1): the lidar's binned medians at 1 m "rise, peak and fall" if the largest binned median is
    not in the lowest-area bin, is at least RISE_MIN times the lowest-area bin's median, and the highest-area bin's median is at
    most FALL_MAX times it. If not, Figure A1 uses the 2 m-smoothed surfaces (Gaussian, sigma 2 m, the scorecard's gradient
    smoothing) for all four.
  - The table number: the median over bins present on both the model and the lidar of |log10(model median) - log10(lidar
    median)|, for bins wholly below 1e4 m2 and for bins at or above it.
  - Heads: the area x slope2 rule at C* (876.3 m2, 12 m blocks) applied to the surface itself (a27_heads.mask_from_surface);
    for the nonlinear split model the network is then cut by its minimum-area rule (983.3 m2) and its heads are the upper
    ends of what is left (paste a34c-12). Heads are counted inside the study area. A head is "within 50 m" if its flow-path
    distance on the lidar's 1 m D8 to at least one mapped head is <= 50 m (a33b_hitrate.rates).
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("A33_RUN", "20261207T181354Z_a33_ttv_ad_heads_all_heads")
import a34_common  # noqa: E402,F401  (sets the earlier run-id defaults)
from a23_common import RESULTS_ROOT  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DIRECTIVE = "reports/directives/2026-12-10T1030PST_v2_addendum_35_ttv_slope_area_and_heads_map.md"
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a35")
VIEWER_JS_DIR = os.path.join(REPO, "reports", "v2", "viewer")
VIEWER_HTML = os.path.join(FIG_DIR, "ttv_heads_map.html")
SIZE_CAP = 25 * 1024 * 1024

ORDER = ("LID", "AD", "LS71", "NL71")
SHORT = {"LID": "Real landscape", "AD": "AD model", "LS71": "Linear split model", "NL71": "Nonlinear split model"}
NAMES = {"LID": "Real landscape (1 m lidar)", "AD": "AD model, K₀ and D/U 71 m (Addendum 25 surface)", "LS71": "Linear split model, own network, pass 20 (loop not settled)",
         "NL71": "Nonlinear split model, own network, pass 5, S_c 0.50 (loop not settled)"}
COL = {"LID": "0.35", "AD": "#08306b", "LS71": "#b2182b", "NL71": "#e6550d"}          # Figure 7 of the scorecard report (a34e_one_surface.COL)
TABLE8 = {"LID": "LID", "AD": "AD", "LS71": "LS71_next", "NL71": "NL71_next"}          # the main rows of Table 8 (paste a34c-12)
EXPECT = {"LID": (98, 0.48, 0.35), "AD": (320, 0.18, 0.08), "LS71": (436, 0.45, 0.14), "NL71": (45, 0.19, 0.29)}   # directive section 0.2

# slope against area
BIN_DEC = 0.1
MIN_CELLS = 50
SPLIT_AREA_M2 = 1e4
SMOOTH_M = 2.0
RISE_MIN = 1.10
FALL_MAX = 0.50
HIST_A = (0.0, 7.0, 0.1)        # log10 area: first edge, last edge, step
HIST_S = (-5.0, 2.5, 0.05)      # log10 slope

# heads map
X_M = 50.0
MARGIN_M = 50.0
SCALE_BAR_M = 250.0


def run_dir() -> str:
    rid = os.environ.get("A35_RUN")
    if not rid:
        raise SystemExit("A35_RUN is not set")
    assert rid.endswith("_a35_ttv_slope_area_heads_map"), rid
    path = os.path.join(RESULTS_ROOT, rid)
    os.makedirs(path, exist_ok=True)
    return path


def out_path(*parts: str) -> str:
    p = os.path.join(run_dir(), *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p
