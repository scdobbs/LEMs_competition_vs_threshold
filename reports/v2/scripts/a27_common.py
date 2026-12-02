#!/usr/bin/env python3
"""Addendum 27 (Tennessee Valley: the independent channel-head test, with four checks left from Addendum 26): shared constants and
helpers for the a27_* scripts. Directive `reports/directives/2026-12-02T0920PST_v2_addendum_27_ttv_head_test_and_nonlinear_cleanup.md`;
its section 2-5 decisions and section 7 readings are constants here, fixed before any result. No package code is changed.

Choices made in applying the directive (every one is listed in the report's appendix):
  Part A
  - A1 (K continuation): K / K0 on the additive 0.05 ladder 1.0 -> 0.70 and 1.0 -> 1.40 at S_c = 0.561321 and 0.723728 (the Addendum 26
    grid values), each step started from the previous Newton-converged surface (the K = K0 start is the Addendum 26 A1 surface). After
    a step whose Newton iteration does not converge the step is halved (the midpoint is tried from the same start), at most twice per
    ladder target; a third failure ends that direction. Outcome classes as Addendum 26 (converged = Newton stopping test and an
    interior clipped share < 1 %). The best K / K0 is the vertex of the parabola through the three lowest-misfit converged points.
  - A2 (the S_c floor): for A1, A2 and A3 one continuation chain from the converged S_c = 0.723728 surface of Addendum 26 downward in
    equal log steps of at most 2 % that land on the Addendum 26 grid values (0.664948, 0.610941, 0.561321, 0.515732, 0.473844) and
    continue below until the first Newton-converged evaluation with an interior clipped share of 2 % or more (or S_c 0.40). The
    directive asks for the reruns of the values that did not converge; the chain is carried below 0.561 because the 1 % and 2 % clip
    rules cannot be stated without evaluations there. The same halving rule as A1. "Steady under rule r" = Newton converged and the
    interior clipped share < r.
  - Newton, flux form, tangent clip, 25 iterations at most: exactly the Addendum 26 evaluation (a26_common.evaluate_nonlinear).
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("A23_RUN", "20261124T173105Z_a23_ttv_domain_roads_heads_channelization")
os.environ.setdefault("A24_RUN", "20261130T224654Z_a24_ttv_head_finder_diagnostics")
os.environ.setdefault("A25_RUN", "20261201T175636Z_a25_ttv_independent_D")
os.environ.setdefault("A26_RUN", "20261201T202633Z_a26_ttv_nonlinear_and_AD_spacing")
from a23_common import RESULTS_ROOT, SCRATCH  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DIRECTIVE = "reports/directives/2026-12-02T0920PST_v2_addendum_27_ttv_head_test_and_nonlinear_cleanup.md"
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a27")
JOB_DIR = os.path.join(SCRATCH, "lemcvt_jobs", "a27")
PICKS_SHA256_HEAD, PICKS_SHA256_TAIL = "ac87de3d", "e702b6"

# ----------------------------------------------------------------------------- Part A (section 2)
SC_GRID = np.geomspace(0.4, 2.0, 20)
SC_A1K = (float(SC_GRID[4]), float(SC_GRID[7]))          # 0.561321, 0.723728
K_STEP = 0.05
K_DOWN_TO, K_UP_TO = 0.70, 1.40
MAX_HALVINGS = 2
SC_STEP = 0.02
SC_CHAIN_START = float(SC_GRID[7])                       # 0.723728, converged in A1, A2 and A3 of Addendum 26
SC_CHAIN_MIN = 0.40
CLIP_RULES = (0.005, 0.01, 0.02)
CK_RANGE = (0.8, 1.25)
CW_FACTOR = 1.5
PART_A_EXPECTED_CORE_H = 30.0
PART_B_EXPECTED_CORE_H = 30.0
S_PER_NEWTON_ITER = 88.0                                 # the Addendum 26 pilot


def a27_run_dir() -> str:
    rid = os.environ.get("A27_RUN")
    if not rid:
        raise SystemExit("A27_RUN is not set")
    path = os.path.join(RESULTS_ROOT, rid)
    os.makedirs(path, exist_ok=True)
    return path


def out_path(*parts: str) -> str:
    p = os.path.join(a27_run_dir(), *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def a26_path(*parts: str) -> str:
    return os.path.join(RESULTS_ROOT, os.environ["A26_RUN"], *parts)


def a26_surface(run: str, S_c: float) -> str:
    return a26_path("surfaces", f"{run}_sc{S_c:.6g}.npy")


def stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


# ----------------------------------------------------------------------------- Part B (sections 3-5)
# Choices made in applying the directive, Part B (listed in the report's appendix):
#   - Step 1 grids: the full-site filled 1 m lidar block-meaned on the full-site lattice (origin 529495 / 4198505, as Addendum 21),
#     filled and D8-routed over the full site (a21_common.coarse_grid). A pick's cell is the block holding it; its head cell is the
#     largest-area cell of the 3 x 3 block around it (the Addendum 21 rule: "the largest area within one cell of the pick's cell").
#   - The M&D-style slope at a cell: up the largest-area donor chain until the centre-to-centre path first reaches SLOPE_REACH_M;
#     S = (z_up - z) / path length on the filled block-mean surface. A chain that ends before the reach (the divide) uses what it
#     has; a cell with no donor has no slope. S <= 0 (a filled flat) gives A S^2 = 0 and is left out of the log-log regression.
#   - Scale score: Table 1's interquartile ratio of area and its median are computed from the 63 rows (the directive's 7,400 m2
#     is their median); b from ordinary least squares of log10 A on log10 S, bootstrap over picks (2,000 draws, seed 20261202).
#   - Model surfaces (4.3 step 2) are block-meaned on the same full-site lattice (the box is cropped to whole full-site blocks),
#     filled and D8-routed with the data edge as outlets, as the Addendum 23 measures did on the box.
BLOCKS = (3, 4, 6, 8, 10, 12, 16, 20, 24)
SLOPE_REACH_M = 10.0
SLOPE_REACH_SENS_M = 20.0
MD_MEDIAN_AREA = 7400.0
MD_EQ10_B = 1.65
MD_MEDIAN_T = 1500.0
MD_RANGE_T = (500.0, 4000.0)
MD_L_MEDIAN, MD_L_MIDDLE = 120.0, (100.0, 170.0)
N_BOOT = 2000
SEED27 = 20261202
AXIS_SIGMA_M = 6.0
AXIS_DOWN_M = 300.0
HOLD_M = 5.0
AD_SHARE, AD_SHARE_SENS = 0.5, (0.25, 0.75)
SC_ITER_MAX = 20
SC_ITER_TOL = 0.005
IDEAL = {"median_abs_m": 21.7, "within25": 0.57, "within50": 0.92}
H1_MEDIAN_MAX_M = 33.0
H1_WITHIN50_MIN = 0.6
H1_MAX_FAIL_AXES = 10
H3_RANGE = (0.67, 1.5)


def upslope_slope(Zf: np.ndarray, A: np.ndarray, FD: np.ndarray, cell_m: float, reach_m: float = SLOPE_REACH_M) -> dict[str, np.ndarray]:
    """The M&D-style valley slope above every cell: up the largest-area donor chain until the path first reaches ``reach_m``;
    S = (z_up - z) / L. NaN where the cell has no donor; ``short`` marks chains that end before the reach."""
    from a21_common import max_area_donor
    ny, nx = Zf.shape
    n = ny * nx
    best = max_area_donor(A, FD)
    z = np.asarray(Zf, dtype=float).ravel()
    cur = np.arange(n)
    L = np.zeros(n)
    steps = np.zeros(n, dtype=np.int16)
    active = np.isfinite(z)
    for _ in range(int(np.ceil(reach_m / cell_m)) + 2):
        idx = np.nonzero(active)[0]
        if idx.size == 0:
            break
        d = best[cur[idx]]
        has = d >= 0
        i2, d2 = idx[has], d[has]
        c2 = cur[i2]
        L[i2] += cell_m * np.hypot(d2 // nx - c2 // nx, d2 % nx - c2 % nx)
        cur[i2] = d2
        steps[i2] += 1
        active[idx[~has]] = False
        active[i2] = L[i2] < reach_m - 1e-9
    used = steps > 0
    S = np.full(n, np.nan)
    S[used] = (z[cur[used]] - z[np.nonzero(used)[0]]) / L[used]
    return {"S": S.reshape(ny, nx), "L": L.reshape(ny, nx), "short": (used & (L < reach_m - 1e-9)).reshape(ny, nx), "up_flat": np.where(used, cur, -1).reshape(ny, nx)}


def coarse_fast(Z1: np.ndarray, b: int) -> dict[str, np.ndarray]:
    """a21_common.coarse_grid with the Addendum 14 numba priority flood in place of the package's pure-Python one (the same
    conventions; a27_scale.py checks the two fills equal on the 24 m full-site grid): block mean, fill, D8 (data edge = outlets), A."""
    from a14_bigroute import priority_flood
    from a21_common import block_mean

    from lemcvt.hydro.d8 import d8_area, d8_flow_direction
    Zb = block_mean(Z1, b)
    valid = np.isfinite(Zb)
    Zf = priority_flood(np.where(valid, Zb, np.nan).astype(np.float64), valid, float(b))
    FD = d8_flow_direction(Zf, border="outlets")
    A = d8_area(FD, Zf, float(b))
    A[~valid] = np.nan
    return {"Zb": Zb, "Zf": Zf, "FD": FD, "A": A, "valid": valid, "b": b, "dx": float(b)}


def md_products(Z1: np.ndarray, b: int, reach_m: float = SLOPE_REACH_M, with_M: bool = True) -> dict[str, np.ndarray]:
    """Block mean to b m, fill, D8, the M&D-style slope, T = A S^2 and (optionally) its upstream maximum M and the donors' Mdon."""
    from a21_common import head_statistic_coarse
    g = coarse_fast(Z1, b)
    sl = upslope_slope(g["Zf"], g["A"], g["FD"], float(b), reach_m)
    out = {"b": b, "Zf": g["Zf"], "FD": g["FD"], "A": g["A"], "valid": g["valid"], "S": sl["S"], "L": sl["L"], "short": sl["short"]}
    if with_M:
        hs = head_statistic_coarse(g["A"], sl["S"], g["FD"], 2.0)
        out.update({"T": hs["T"], "M": hs["M"], "Mdon": hs["Mdon"]})
    else:
        Sp = np.where(np.isfinite(sl["S"]) & (sl["S"] > 0), sl["S"], 0.0)
        out["T"] = np.where(np.isfinite(g["A"]) & np.isfinite(sl["S"]), g["A"] * Sp ** 2, np.nan)
    return out


def head_cell(A: np.ndarray, r: int, c: int) -> tuple[int, int]:
    """The largest-area cell within one cell of (r, c) (the Addendum 21 rule)."""
    from a21_common import pick_area_cell
    rr, cc, _a = pick_area_cell(A, int(r), int(c))
    return rr, cc


def table1() -> dict[str, np.ndarray]:
    from a24_common import a16_table1_rows
    rows = a16_table1_rows()
    tan = np.array([r[0] for r in rows])
    A = np.array([r[1] for r in rows])
    L = np.array([r[2] for r in rows])
    return {"tan": tan, "A": A, "L": L, "T": A * tan ** 2}


def loglog_b(A: np.ndarray, S: np.ndarray) -> tuple[float, float]:
    """(b, log10 a) of log10 A = log10 a - b log10 S by ordinary least squares on log A."""
    ok = np.isfinite(A) & np.isfinite(S) & (A > 0) & (S > 0)
    if ok.sum() < 3:
        return float("nan"), float("nan")
    p = np.polyfit(np.log10(S[ok]), np.log10(A[ok]), 1)
    return float(-p[0]), float(p[1])
