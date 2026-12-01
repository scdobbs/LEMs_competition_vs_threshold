#!/usr/bin/env python3
"""Addendum 24 (Tennessee Valley: why the 12 m head finder misses the mapped heads, and an interactive head viewer):
shared constants and helpers for the a24_* scripts.

Directive `reports/directives/2026-11-30T1430PST_v2_addendum_24_ttv_head_finder_diagnostics.md`. The decisions of its
section 2 and the readings of its section 7 are constants here, fixed before any result. No package code is changed; the
Addendum 23 domain (box lattice, picks, polygon, roads) and its 12 m products are read from the Addendum 23 run.

Choices made in applying the directive (every one is listed in the report's state check):
  - Positions are in the Addendum 23 convention: a pick at its 1 m cell (row, col) of the box lattice; a coarse cell of size b
    at offset (oy, ox) is drawn at the 1 m index (oy + b R + b/2, ox + b C + b/2), which for the base case (b = 12, no offset)
    is the (12 R + 6, 12 C + 6) of Addendum 23, so that its Appendix H row (86 / 18 / 68) is reproduced bit for bit.
  - "The pick's statistic" of the 12 m method is what the Addendum 23 code did: the largest T over the pick's coarse cell and
    its four edge neighbours (`value_near_picks` with a radius of one cell on the coarse lattice, which is the 5-cell cross,
    not the 3 x 3 block the Addendum 23 report says). Section 2.2 reports the 3 x 3 block and the Addendum 21 rule (T at the
    largest-area cell of the 3 x 3 block) beside it; the cross stays the method's statistic everywhere else.
  - Lattice offsets (2.6) are k/4 of a block rounded half up to whole 1 m cells (6 m: 0, 2, 3, 5; 9 m: 0, 2, 5, 7;
    12 m: 0, 3, 6, 9; 18 m: 0, 5, 9, 14), the same shift in x and y.
  - The D-infinity routing variant (2.6) uses the Tarboton (1997) area of the filled block-mean surface (`lemcvt.hydro.dinf`)
    as A; the slope is to the D8 donor with the largest D-infinity area; the upstream maximum, the heads' donors and every
    path are on the D8 of the same surface.
  - Lateral offset (2.3.1): Euclidean distance from the pick's 1 m cell to the nearest coarse cell centre with A >= 2,000 m2
    (1,000 m2 as the sensitivity).
  - Wrong-hollow (2.3.2): the 1 m path is the D8 of the lidar smoothed with a NaN-aware Gaussian of sigma 6 m, pit-filled and
    routed with the domain edge as outlets (Addendum 23 candidate 3); the coarse path starts at the pick's coarse cell. Over the
    first 100 m of the 1 m path, each 1 m path cell's distance to the nearest point of the coarse path (its cell centres joined
    by straight segments) is taken; the pick is wrong-hollow if the median exceeds 24 m, or if the two paths' end cells
    (where each path leaves the domain) are more than 24 m apart.
  - Snapping (2.3.3): among the coarse flow-line cells (A >= 2,000 m2) within 30 m of the pick, those whose along-flow
    coordinate puts the pick beside the cell (|along| <= half the cell's step to its receiver) are candidates; the pick moves
    to the candidate with the smallest perpendicular (lateral) distance if that distance is <= 15 m, else it stays.
  - Hollow profile (2.4): from the pick's coarse cell, up the largest-area donor chain to a cell with no donor (the divide),
    and down the D8 for 300 m of path. T = A S^2 and M (the upstream maximum) are the lattice values. The crossing is the first
    cell from the divide whose M reaches the threshold; the signed distance is (path distance of the pick) - (path distance of
    the crossing), positive when the crossing is upslope of the pick. If no cell of the profile reaches the threshold, "no
    crossing"; such picks are counted and excluded from the medians (also reported with them set to +infinity).
  - The predicted signed distance (2.4) uses the same sign convention as the observed one: L - L sqrt(C / T_pick) with
    T_pick the method's own statistic at the pick (positive when the pick's statistic exceeds the threshold, so that the
    crossing is predicted upslope). The directive writes the formula the other way round (L sqrt(C / T) - L), which is the
    crossing's position relative to the pick measured downslope; the sign is flipped here so both axes mean the same thing.
  - The Table 1 ideal (2.1): T = A tan^2(theta) at the 63 rows; L_pred = L sqrt(median T / T); the signed ideal offset is
    L - L_pred (positive when T is above the median).
  - Georeference (2.5): valley-axis cells are domain cells whose contour curvature of the lidar smoothed at sigma 5 m exceeds
    the Addendum 23 threshold (the lidar's mean + 2 sd at 5 m, recomputed here and compared with 0.156), thinned to one cell
    with the Zhang-Suen algorithm. The traced channels are the gpkg `channels` pieces clipped to the study polygon and
    sampled every 2 m. The distance of a sample to the nearest axis cell is the Euclidean distance transform of the axis mask,
    interpolated linearly at the sample position. The translation (dx east, dy north) minimises the median distance (grid
    search +-40 m at 1 m, then Nelder-Mead); the similarity transform (translation, rotation, scale about the samples'
    centroid) is refined from it by Nelder-Mead. The bootstrap unit is the connected channel tree (`component`, 67 trees);
    the per-piece bootstrap is reported as a sensitivity. The pick-to-M&D-head distance uses the gpkg `channel_heads` layer
    (the 77 reviewed upstream ends; the 61 without the continuation flag as the sensitivity).
  - Two-half test (2.6): exactly Addendum 23 decision 2.4: picks on TTV2 ground (34) and on TTV1 + TTV3 ground (27); the
    threshold is the median of the variant's statistic at the calibration half's picks; heads on the test half's footprints
    intersected with the domain and the polygon; accepted if both halves give share found >= 0.6 and share real >= 0.5 at 25 m.
    The variant's median |signed distance| is at its own median over all 64 picks.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("A21_RUN", "20261123T184712Z_a21_ttv_channel_head_test")
os.environ.setdefault("A22_RUN", "20261124T000138Z_a22_ttv_cleanup_head_metrics")
os.environ.setdefault("A23_RUN", "20261124T173105Z_a23_ttv_domain_roads_heads_channelization")
from a21_common import max_area_donor, pick_area_cell  # noqa: E402
from a21_common import picks as picks_csv  # noqa: E402
from a23_common import (  # noqa: E402
    A15,
    A_F,
    BLOCK_M,
    C_F,
    DCOL,
    DROW,
    EPSG,
    FULL_ORIGIN,
    HA_SHARE_FOUND_MIN,
    HA_SHARE_REAL_MIN,
    HALVES,
    HEADS_CSV,
    MD_GPKG,
    RESULTS_ROOT,
    SCRATCH,
    T_PRIMARY_M,
    TOLERANCES_M,
    a21_path,
    coarse_grid,
    contour_curvature,
    criterion_sets,
    donor_slope,
    dump,
    fill_and_route,
    gaussian_smooth_nan,
    head_statistic_coarse,
    hillshade,
    json_ready,
    load_domain,
    load_json,
    match_heads,
    receiver_flat,
    slurm_record,
    tile_footprint,
    value_near_picks,
)
from a23_common import out_path as a23_out_path  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DIRECTIVE = "reports/directives/2026-11-30T1430PST_v2_addendum_24_ttv_head_finder_diagnostics.md"
A23_REPORT = "reports/v2/20261124T1830PST_ttv_domain_roads_heads_channelization.md"
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a24")
VIEWER_DIR = os.path.join(REPO, "reports", "v2", "viewer")
VIEWER_HTML = os.path.join(VIEWER_DIR, "a24_ttv_heads.html")
JOB_DIR = os.path.join(SCRATCH, "lemcvt_jobs", "a24")
A16_TABLE1_CSV = os.path.join(RESULTS_ROOT, "20261118T185206Z_a16_tile_finish", "md_georef", "md1989_table1.csv")
MD_PDF = os.path.join(REPO, "papers", "Montgomery_and_Dietrich_1989_Water Resources Research - August 1989 - Montgomery - Source areas  drainage density  and channel initiation.pdf")
POPPLER = "/share/software/user/open/poppler/0.47.0"
MD_TABLE1_PDF_PAGE = 4

# ----------------------------------------------------------------------------- decision 2.1 (the planner's transcription of M&D Table 1)
# (tan theta, source area m2, source-basin length m), in the order of the directive
PLANNER_TABLE1 = [
    (0.45, 7400, 120), (0.43, 12000, 180), (0.49, 7900, 140), (0.42, 9100, 180), (0.62, 2700, 50), (0.78, 3800, 100), (0.44, 9300, 130),
    (0.53, 3700, 80), (0.55, 6700, 110), (0.42, 10000, 190), (0.42, 7900, 160), (0.47, 9900, 140), (0.58, 5400, 130), (0.53, 2100, 100),
    (0.51, 6100, 110), (0.53, 4500, 120), (0.60, 4900, 80), (0.44, 8500, 120), (0.47, 9800, 160), (0.44, 5500, 100), (0.62, 4300, 100),
    (0.34, 8200, 160), (0.57, 8000, 110), (0.65, 2600, 50), (0.24, 40100, 400), (0.58, 8900, 140), (0.49, 14500, 150), (0.58, 8400, 90),
    (0.38, 15100, 150), (0.36, 9300, 120), (0.36, 8300, 120), (0.58, 6300, 160), (0.44, 4200, 120), (0.55, 5400, 140), (0.47, 11400, 120),
    (0.67, 5200, 120), (0.42, 7200, 100), (0.40, 11900, 150), (0.81, 4900, 90), (0.51, 3800, 80), (0.34, 11400, 170), (0.25, 14900, 170),
    (0.27, 14000, 190), (0.36, 7500, 170), (0.29, 13300, 170), (0.25, 24000, 190), (0.45, 7400, 120), (0.45, 12700, 260), (0.47, 4700, 110),
    (0.36, 10700, 180), (0.32, 13100, 170), (0.45, 4000, 90), (0.30, 11000, 170), (0.33, 6700, 120), (0.46, 3800, 80), (0.84, 1800, 60),
    (0.76, 1200, 80), (0.70, 6800, 140), (0.91, 1200, 60), (0.62, 6600, 160), (0.67, 5600, 110), (0.45, 10800, 170), (0.78, 2000, 80),
]
PLANNER_IDEAL = {"median_T_m2": 1500.0, "q25_m2": 1052.0, "q75_m2": 2184.0, "share_within_1.5": 0.60, "offset_median_m": 22.0, "offset_share_12m": 0.33, "offset_share_25m": 0.57}
FACTORS = (1.25, 1.5, 2.0)

# ----------------------------------------------------------------------------- decisions 2.3 and 2.4
FLOW_AREA_M2 = 2000.0
FLOW_AREA_SENS_M2 = 1000.0
SNAP_MAX_M = 15.0
SNAP_SEARCH_M = 30.0
WRONG_HOLLOW_LEN_M = 100.0
WRONG_HOLLOW_MEDIAN_M = 24.0
OUTLET_SAME_M = 24.0
PROFILE_DOWN_M = 300.0
SIGNED_BANDS_M = (12.0, 25.0, 50.0)
SMOOTH_SIGMA_M = 6.0
THRESHOLD_FIELD = C_F                      # 876.27 m2, the Addendum 21 field value on the full-site 12 m lattice
THRESHOLD_LABELS = {"field": "876 m² (the field value, Addendum 21, full-site lattice)", "self": "the method's own median at the picks"}

# ----------------------------------------------------------------------------- decision 2.5 (the georeference)
VALLEY_SIGMA_M = 5.0
VALLEY_THRESHOLD_A23 = 0.15604070076516902      # measures.json, per_sigma 5, the lidar's mean + 2 sd (the directive rounds it to 0.156)
SAMPLE_STEP_M = 2.0
N_BOOT = 1000
GRID_SEARCH_M = 40
SEED = 20261130

# ----------------------------------------------------------------------------- decision 2.6 (variants)
BLOCK_SIZES = (6, 9, 12, 18)
OFFSET_FRACTIONS = (0.0, 0.25, 0.5, 0.75)
ROUTINGS = ("d8", "dinf")
ROUTING_PLAIN = {"d8": "D8", "dinf": "D-infinity area (Tarboton 1997)"}


def offset_cells(b: int, frac: float) -> int:
    return int(math.floor(frac * b + 0.5))


def variant_key(b: int, k: int, routing: str) -> str:
    return f"b{b}_o{k}_{routing}"


def variant_list() -> list[dict[str, Any]]:
    out = []
    for b in BLOCK_SIZES:
        for k, frac in enumerate(OFFSET_FRACTIONS):
            for routing in ROUTINGS:
                out.append({"key": variant_key(b, k, routing), "b": b, "k": k, "frac": frac, "offset_cells": offset_cells(b, frac), "routing": routing,
                            "plain": f"{b} m blocks, lattice shifted {offset_cells(b, frac)} m ({frac:g} of a block), {ROUTING_PLAIN[routing]}"})
    return out


BASE_KEY = variant_key(BLOCK_M, 0, "d8")

# ----------------------------------------------------------------------------- readings (section 7)
S1_SHARE_MARGIN = 0.15
S1_MEDIAN_FACTOR = 1.5
R1_WRONG_SHARE = 0.15
R1_SNAP_GAIN = 0.15
G1_SHIFT_M = 10.0


def a24_run_dir() -> str:
    rid = os.environ.get("A24_RUN")
    if rid is None or rid == "A24_RUN_PLACEHOLDER":
        rid = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_a24_ttv_head_finder_diagnostics"
        os.environ["A24_RUN"] = rid
    path = os.path.join(RESULTS_ROOT, rid)
    os.makedirs(path, exist_ok=True)
    return path


def out_path(*parts: str) -> str:
    p = os.path.join(a24_run_dir(), *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


# ----------------------------------------------------------------------------- the domain and the picks

def load_box() -> dict[str, Any]:
    """The Addendum 23 domain record plus the picks' exact coordinates (checksum checked) and the surfaces12 lidar products."""
    dom = load_domain()
    pk = dom["picks"]
    rows = picks_csv()
    assert [q["pick_id"] for q in rows] == pk["id"].tolist()
    xs = np.array([q["x"] for q in rows])
    ys = np.array([q["y"] for q in rows])
    x0, y1 = dom["x0"], dom["y1"]
    r = np.floor(y1 - ys).astype(int)
    c = np.floor(xs - x0).astype(int)
    assert np.array_equal(r, pk["row"]) and np.array_equal(c, pk["col"]), "pick cells differ from the Addendum 23 record"
    dom["picks"] = dict(pk) | {"x": xs, "y": ys}
    assert bool(np.all(pk["in_domain"] & pk["in_poly"])), "every pick is expected inside the domain and the polygon (Addendum 23)"
    S = np.load(a23_out_path("measures", "surfaces12.npz"))
    dom["a23_surfaces12"] = {k: S[k] for k in S.files if k.startswith("obs_") or k in ("inside12_centre_in_domain_and_polygon", "domain12_centre")}
    return dom


def half_masks(dom: dict[str, Any]) -> dict[str, Any]:
    pk = dom["picks"]
    half_of_pick = {h: np.isin(pk["tile"], tiles) for h, tiles in HALVES.items()}
    ground = {h: tile_footprint(dom, tiles) & dom["domain"] & dom["poly"] for h, tiles in HALVES.items()}
    return {"half_of_pick": half_of_pick, "ground": ground}


# ----------------------------------------------------------------------------- the coarse products of a variant

def variant_products(Z: np.ndarray, domain: np.ndarray, poly: np.ndarray, b: int, off: int, routing: str) -> dict[str, Any]:
    """Block mean of the box lidar at size b from the lattice offset (off, off), filled, D8-routed; area by D8 or D-infinity;
    slope to the largest-area donor; T = A S^2, M, Mdon (alpha = 2). Centres of coarse cells are at (off + b R + b/2) in 1 m
    index units. `inside` marks coarse cells whose centre is in the domain and the polygon (the Addendum 23 head filter)."""
    Zc = Z[off:, off:]
    g = coarse_grid(Zc, b, 1.0)
    FD, Zf, A_d8 = g["FD"], g["Zf"], g["A"]
    if routing == "d8":
        A = A_d8
    elif routing == "dinf":
        from lemcvt.hydro.dinf import compute_dinf_area, compute_dinf_flow_direction
        ang, rf, fi = compute_dinf_flow_direction(Zf, float(b), FD_d8=FD)
        A = compute_dinf_area(Zf, float(b), ang, rf, fi)
        A[~g["valid"]] = np.nan
    else:
        raise ValueError(routing)
    sl = donor_slope(Zf, A, FD, float(b), 1)
    S = sl["S"]
    hs = head_statistic_coarse(A, S, FD, 2.0)
    nb_r, nb_c = A.shape
    cr = (off + b * np.arange(nb_r) + b // 2)
    cc = (off + b * np.arange(nb_c) + b // 2)
    rr = np.clip(cr, 0, Z.shape[0] - 1)
    ccl = np.clip(cc, 0, Z.shape[1] - 1)
    inside = (domain & poly)[rr][:, ccl]
    dom12 = domain[rr][:, ccl]
    inside &= g["valid"]
    return {"b": b, "off": off, "routing": routing, "shape": A.shape, "Zf": Zf, "FD": FD, "A": A, "A_d8": A_d8, "S": S, "T": hs["T"], "M": hs["M"], "Mdon": hs["Mdon"],
            "valid": g["valid"], "inside": inside, "domain_centre": dom12, "recv": receiver_flat(FD), "best_donor": max_area_donor(A, FD), "centre_rc": (cr, cc)}


def centre_of(prod: dict[str, Any], R: np.ndarray | int, C: np.ndarray | int) -> tuple[Any, Any]:
    """1 m index position (row, col) of coarse cell centres (the Addendum 23 convention: 12 R + 6 for the base case)."""
    b, off = prod["b"], prod["off"]
    return off + b * np.asarray(R) + b // 2, off + b * np.asarray(C) + b // 2


def pick_cell(prod: dict[str, Any], row: np.ndarray, col: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b, off = prod["b"], prod["off"]
    R = (np.asarray(row) - off) // b
    C = (np.asarray(col) - off) // b
    return np.clip(R, 0, prod["shape"][0] - 1), np.clip(C, 0, prod["shape"][1] - 1)


def pick_statistic(prod: dict[str, Any], row: np.ndarray, col: np.ndarray, window: str = "cross") -> dict[str, np.ndarray]:
    """The statistic at each pick. 'cross': the Addendum 23 code (largest T over the pick's cell and its four edge neighbours);
    'block3': the largest T over the 3 x 3 block; 'a21': T at the largest-area cell of the 3 x 3 block (Addendum 21)."""
    R, C = pick_cell(prod, row, col)
    T, A = prod["T"], prod["A"]
    if window == "cross":
        v = value_near_picks(T, A, R, C, 1.0, dx=1.0)
        return {"T": v["T_max"], "A": v["A_at_T_max"], "cell": v["cell"]}
    if window == "block3":
        v = value_near_picks(T, A, R, C, 1.5, dx=1.0)
        return {"T": v["T_max"], "A": v["A_at_T_max"], "cell": v["cell"]}
    if window == "a21":
        Tp = np.full(R.size, np.nan)
        Ap = np.full(R.size, np.nan)
        cell = np.full((R.size, 2), -1, dtype=np.int64)
        for i, (r, c) in enumerate(zip(R.tolist(), C.tolist(), strict=True)):
            rr, cc, a = pick_area_cell(A, r, c)
            Tp[i], Ap[i], cell[i] = T[rr, cc], a, (rr, cc)
        return {"T": Tp, "A": Ap, "cell": cell}
    if window == "cell":
        return {"T": T[R, C], "A": A[R, C], "cell": np.stack([R, C], axis=1)}
    raise ValueError(window)


def heads_xy(prod: dict[str, Any], C: float, keep_1m: np.ndarray | None = None, inside: bool = True) -> dict[str, Any]:
    """Head cells at threshold C (M >= C, no donor with M >= C) inside the domain and polygon (centre), optionally also on the
    1 m ground mask; returns their coarse (R, C) and 1 m index positions."""
    _ch, hd = criterion_sets(prod["M"], prod["Mdon"], C)
    if inside:
        hd &= prod["inside"]
    hr, hc = np.nonzero(hd)
    r1, c1 = centre_of(prod, hr, hc)
    if keep_1m is not None:
        r1c = np.clip(r1, 0, keep_1m.shape[0] - 1)
        c1c = np.clip(c1, 0, keep_1m.shape[1] - 1)
        ok = keep_1m[r1c, c1c]
        hr, hc, r1, c1 = hr[ok], hc[ok], r1[ok], c1[ok]
    return {"R": hr, "C": hc, "xy": np.stack([r1, c1], axis=1).astype(float)}


# ----------------------------------------------------------------------------- paths and profiles on the coarse lattice

def coarse_path(prod: dict[str, Any], R: int, C: int, max_m: float | None = None, max_steps: int = 100000) -> tuple[list[tuple[int, int]], list[float]]:
    """D8 path downslope from (R, C): cells and cumulative path distance (m)."""
    FD, b = prod["FD"], prod["b"]
    ny, nx = FD.shape
    path = [(int(R), int(C))]
    dist = [0.0]
    r, c = int(R), int(C)
    for _ in range(max_steps):
        code = int(FD[r, c])
        if code == 0:
            break
        nr, nc = r + int(DROW[code]), c + int(DCOL[code])
        if not (0 <= nr < ny and 0 <= nc < nx):
            break
        d = dist[-1] + b * math.hypot(nr - r, nc - c)
        if max_m is not None and d > max_m + 1e-9:
            break
        r, c = nr, nc
        path.append((r, c))
        dist.append(d)
    return path, dist


def hollow_profile(prod: dict[str, Any], R: int, C: int, down_m: float = PROFILE_DOWN_M) -> dict[str, Any]:
    """Up the largest-area donor chain to the divide, then down the D8 for down_m; T, M, A along; distance from the divide."""
    best, b = prod["best_donor"], prod["b"]
    nx = prod["shape"][1]
    up = [(int(R), int(C))]
    k = int(R) * nx + int(C)
    seen = {k}
    while True:
        d = int(best[k])
        if d < 0 or d in seen:
            break
        seen.add(d)
        up.append((d // nx, d % nx))
        k = d
    up = up[::-1]                                     # divide first, pick last
    down, _ = coarse_path(prod, R, C, max_m=down_m)
    cells = up + down[1:]
    dist = [0.0]
    for (r0, c0), (r1, c1) in zip(cells[:-1], cells[1:], strict=True):
        dist.append(dist[-1] + b * math.hypot(r1 - r0, c1 - c0))
    rr = np.array([q[0] for q in cells])
    cc = np.array([q[1] for q in cells])
    return {"cells": cells, "dist": np.array(dist), "i_pick": len(up) - 1, "T": prod["T"][rr, cc], "M": prod["M"][rr, cc], "A": prod["A"][rr, cc], "S": prod["S"][rr, cc], "z": prod["Zf"][rr, cc]}


def crossing(prof: dict[str, Any], C: float) -> dict[str, Any]:
    """First profile cell (from the divide) whose M reaches C; signed distance = dist(pick) - dist(crossing)."""
    M = prof["M"]
    idx = np.nonzero(np.isfinite(M) & (M >= C))[0]
    if idx.size == 0:
        return {"found": False, "i_cross": None, "signed_m": None, "L_pick_m": float(prof["dist"][prof["i_pick"]])}
    i = int(idx[0])
    return {"found": True, "i_cross": i, "signed_m": float(prof["dist"][prof["i_pick"]] - prof["dist"][i]), "L_pick_m": float(prof["dist"][prof["i_pick"]]), "L_cross_m": float(prof["dist"][i])}


def predicted_signed(L_pick: float, C: float, T_pick: float) -> float | None:
    if not (np.isfinite(T_pick) and T_pick > 0 and np.isfinite(L_pick)):
        return None
    return float(L_pick - L_pick * math.sqrt(C / T_pick))


# ----------------------------------------------------------------------------- lateral offset, snapping, wrong-hollow

def flow_cells(prod: dict[str, Any], a_min: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Coarse flow-line cells with A >= a_min: (R, C, row_1m, col_1m)."""
    ok = np.isfinite(prod["A"]) & (prod["A"] >= a_min) & prod["valid"]
    R, C = np.nonzero(ok)
    r1, c1 = centre_of(prod, R, C)
    return R, C, r1.astype(float), c1.astype(float)


def lateral_offsets(prod: dict[str, Any], rows: np.ndarray, cols: np.ndarray, a_min: float) -> dict[str, np.ndarray]:
    R, C, r1, c1 = flow_cells(prod, a_min)
    d = np.hypot(rows[:, None] - r1[None, :], cols[:, None] - c1[None, :])
    j = np.argmin(d, axis=1)
    return {"dist_m": d[np.arange(rows.size), j], "R": R[j], "C": C[j]}


def snap_picks(prod: dict[str, Any], rows: np.ndarray, cols: np.ndarray, a_min: float = FLOW_AREA_M2, max_m: float = SNAP_MAX_M, search_m: float = SNAP_SEARCH_M) -> dict[str, Any]:
    """Move each pick to the nearest flow-line cell beside it, measured perpendicular to that cell's flow, if within max_m."""
    R, C, r1, c1 = flow_cells(prod, a_min)
    FD, b = prod["FD"], prod["b"]
    codes = FD[R, C]
    ur, uc = DROW[codes].astype(float), DCOL[codes].astype(float)          # flow direction (row, col) unit-less step
    step = np.hypot(ur, uc)
    has = step > 0
    ur[has] /= step[has]
    uc[has] /= step[has]
    half_step = np.where(has, 0.5 * b * step, 0.5 * b)
    snapped_r = rows.astype(float).copy()
    snapped_c = cols.astype(float).copy()
    moved = np.zeros(rows.size, dtype=bool)
    lateral = np.full(rows.size, np.nan)
    cell = np.full((rows.size, 2), -1, dtype=np.int64)
    for i in range(rows.size):
        vr, vc = rows[i] - r1, cols[i] - c1
        d = np.hypot(vr, vc)
        near = d <= search_m
        if not near.any():
            continue
        along = vr * ur + vc * uc
        lat = np.abs(vr * uc - vc * ur)
        lat = np.where(has, lat, d)
        along = np.where(has, along, 0.0)
        cand = near & (np.abs(along) <= half_step)
        if not cand.any():
            continue
        j = int(np.argmin(np.where(cand, lat, np.inf)))
        if lat[j] <= max_m:
            snapped_r[i], snapped_c[i] = r1[j], c1[j]
            moved[i], lateral[i], cell[i] = True, lat[j], (R[j], C[j])
    return {"row": snapped_r, "col": snapped_c, "moved": moved, "lateral_m": lateral, "cell": cell, "n_moved": int(moved.sum())}


def smoothed_1m_routing(Z: np.ndarray, sigma_m: float = SMOOTH_SIGMA_M) -> dict[str, np.ndarray]:
    Zs = gaussian_smooth_nan(Z, sigma_m)
    return fill_and_route(Zs, 1.0)


def path_1m(FD1: np.ndarray, r: int, c: int, max_m: float | None = None, max_steps: int = 2_000_000) -> tuple[np.ndarray, np.ndarray]:
    ny, nx = FD1.shape
    rr, cc, dd = [r], [c], [0.0]
    for _ in range(max_steps):
        code = int(FD1[r, c])
        if code == 0:
            break
        nr, nc = r + int(DROW[code]), c + int(DCOL[code])
        if not (0 <= nr < ny and 0 <= nc < nx):
            break
        d = dd[-1] + math.hypot(nr - r, nc - c)
        if max_m is not None and d > max_m + 1e-9:
            break
        r, c = nr, nc
        rr.append(r)
        cc.append(c)
        dd.append(d)
    return np.stack([np.array(rr, dtype=float), np.array(cc, dtype=float)], axis=1), np.array(dd)


def polyline_distance(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Distance of each point to a polyline (vertices poly, shape (k, 2)); k = 1 gives the point distance."""
    if poly.shape[0] == 1:
        return np.hypot(points[:, 0] - poly[0, 0], points[:, 1] - poly[0, 1])
    a, b = poly[:-1], poly[1:]
    ab = b - a
    L2 = np.maximum((ab ** 2).sum(axis=1), 1e-12)
    best = np.full(points.shape[0], np.inf)
    for s in range(0, a.shape[0], 512):
        aa, bb, ll = a[s:s + 512], ab[s:s + 512], L2[s:s + 512]
        t = ((points[:, None, :] - aa[None, :, :]) * bb[None, :, :]).sum(axis=2) / ll[None, :]
        t = np.clip(t, 0.0, 1.0)
        proj = aa[None, :, :] + t[:, :, None] * bb[None, :, :]
        d = np.hypot(points[:, None, 0] - proj[:, :, 0], points[:, None, 1] - proj[:, :, 1]).min(axis=1)
        best = np.minimum(best, d)
    return best


def wrong_hollow(prod: dict[str, Any], FD1: np.ndarray, row: int, col: int, len_m: float = WRONG_HOLLOW_LEN_M, median_m: float = WRONG_HOLLOW_MEDIAN_M,
                 outlet_m: float = OUTLET_SAME_M) -> dict[str, Any]:
    """Decision 2.3.2: the first len_m of the 1 m path (smoothed lidar) against the coarse path from the pick's cell."""
    p1_full, d1_full = path_1m(FD1, int(row), int(col))
    keep = d1_full <= len_m + 1e-9
    p1 = p1_full[keep]
    R, C = pick_cell(prod, np.array([row]), np.array([col]))
    cells, _dist = coarse_path(prod, int(R[0]), int(C[0]))
    r1, c1 = centre_of(prod, np.array([q[0] for q in cells]), np.array([q[1] for q in cells]))
    poly = np.stack([r1.astype(float), c1.astype(float)], axis=1)
    d = polyline_distance(p1, poly)
    med = float(np.median(d))
    end1 = p1_full[-1]
    end12 = poly[-1]
    end_sep = float(math.hypot(end1[0] - end12[0], end1[1] - end12[1]))
    return {"median_sep_m": med, "max_sep_m": float(d.max()), "n_1m_cells": int(p1.shape[0]), "path_1m_len_m": float(d1_full[-1]), "end_sep_m": end_sep,
            "wrong_by_median": med > median_m, "wrong_by_outlet": end_sep > outlet_m, "wrong": bool(med > median_m or end_sep > outlet_m),
            "end_1m_rc": [float(end1[0]), float(end1[1])], "end_coarse_rc": [float(end12[0]), float(end12[1])], "coarse_path_cells": len(cells),
            "path_1m_first100": p1[:: max(1, p1.shape[0] // 50)].tolist()}


# ----------------------------------------------------------------------------- matching helpers

def match_summary(mapped_xy: np.ndarray, model_xy: np.ndarray, t: float) -> dict[str, Any]:
    mt = match_heads(mapped_xy, model_xy, t)
    return {k: mt[k] for k in ("n_mapped", "n_model", "n_matched", "n_missed", "n_extra", "share_found", "share_real")} | {
        "median_dist_m": float(np.median(mt["matched_dist_m"])) if mt["matched_dist_m"] else None, "pairs": mt["pairs"]}


def two_half_test(prod: dict[str, Any], dom: dict[str, Any], halves: dict[str, Any], pick_rows: np.ndarray, pick_cols: np.ndarray, stat_T: np.ndarray,
                  t: float = T_PRIMARY_M) -> dict[str, Any]:
    """Addendum 23 decision 2.4 on one variant: calibrate the threshold on one half's picks, test on the other half's ground."""
    out: dict[str, Any] = {"halves": {}, "accepted": None}
    ok_all = True
    for cal, test in (("TTV2", "TTV13"), ("TTV13", "TTV2")):
        Tc = stat_T[halves["half_of_pick"][cal]]
        C = float(np.nanmedian(Tc))
        test_mask = halves["half_of_pick"][test]
        mapped = np.stack([pick_rows[test_mask], pick_cols[test_mask]], axis=1).astype(float)
        hx = heads_xy(prod, C, keep_1m=halves["ground"][test])
        ms = match_summary(mapped, hx["xy"], t)
        ms.pop("pairs")
        half_ok = bool(ms["share_found"] is not None and ms["share_real"] is not None and ms["share_found"] >= HA_SHARE_FOUND_MIN and ms["share_real"] >= HA_SHARE_REAL_MIN)
        ok_all &= half_ok
        out["halves"][cal] = {"calibrated_on": cal, "tested_on": test, "C": C, "n_cal_finite": int(np.isfinite(Tc).sum())} | ms | {"H_A_half": half_ok}
    out["accepted"] = bool(ok_all)
    return out


# ----------------------------------------------------------------------------- the M&D Table 1

def table1_stats(rows: list[tuple[float, float, float]]) -> dict[str, Any]:
    tan = np.array([r[0] for r in rows], dtype=float)
    A = np.array([r[1] for r in rows], dtype=float)
    L = np.array([r[2] for r in rows], dtype=float)
    T = A * tan ** 2
    med = float(np.median(T))
    pct = {str(q): float(np.percentile(T, q)) for q in (5, 25, 50, 75, 95)}
    within = {f"{f:g}": float(np.mean((T >= med / f) & (T <= med * f))) for f in FACTORS}
    L_pred = L * np.sqrt(med / T)
    off = L - L_pred                                      # positive when T is above the median (crossing upslope)
    aoff = np.abs(off)
    return {"n": int(T.size), "T_pct": pct, "median_T": med, "iqr_factor": float(pct["75"] / pct["25"]), "T_min": float(T.min()), "T_max": float(T.max()), "share_within_factor": within,
            "offset_abs_median_m": float(np.median(aoff)), "offset_abs_mean_m": float(aoff.mean()), "offset_share_le_12m": float(np.mean(aoff <= 12)), "offset_share_le_25m": float(np.mean(aoff <= 25)),
            "offset_share_le_50m": float(np.mean(aoff <= 50)), "offset_signed_m": off.tolist(), "T": T.tolist(), "L": L.tolist(), "A": A.tolist(), "tan": tan.tolist(),
            "offset_abs_pct": {str(q): float(np.percentile(aoff, q)) for q in (25, 50, 75)}}


def a16_table1_rows() -> list[tuple[float, float, float]]:
    with open(A16_TABLE1_CSV) as f:
        rd = list(csv.DictReader(f))
    return [(float(r["local_valley_slope_m_per_m"]), float(r["source_area_m2"]), float(r["source_basin_length_m"])) for r in rd]


def table1_ocr_check(rows: list[tuple[float, float, float]]) -> dict[str, Any]:
    """Every planner row's (area, length) must occur as a line of the PDF page's text layer and its slope must occur in the text."""
    import re
    import subprocess
    env = dict(os.environ, LD_LIBRARY_PATH=POPPLER + "/lib:" + os.environ.get("LD_LIBRARY_PATH", ""))
    if not os.path.exists(MD_PDF):
        return {"pdf_present": False}
    txt = subprocess.run([POPPLER + "/bin/pdftotext", "-layout", "-f", str(MD_TABLE1_PDF_PAGE), "-l", str(MD_TABLE1_PDF_PAGE), MD_PDF, "-"], check=True, capture_output=True, text=True, env=env).stdout
    lines = txt.splitlines()
    missing_pairs, missing_slopes = [], []
    for i, (s, a, ln) in enumerate(rows, 1):
        pat = re.compile(rf"(?<![\d,]){int(a):,}(?![\d,])|(?<!\d){int(a)}(?!\d)")
        hit = any(pat.search(line) and re.search(rf"(?<!\d){int(ln)}(?!\d)", line) for line in lines)
        if not hit:
            missing_pairs.append(i)
        if not re.search(rf"(?<!\d)0?\.{int(round(s * 100)):02d}(?!\d)", txt):
            missing_slopes.append(i)
    return {"pdf_present": True, "n_rows": len(rows), "rows_area_length_not_on_one_text_line": missing_pairs, "rows_slope_not_in_text": missing_slopes, "n_text_lines": len(lines)}


# ----------------------------------------------------------------------------- the M&D map layers (OGR)

def _ogr():
    from osgeo import ogr, osr
    ogr.UseExceptions()
    osr.UseExceptions()
    return ogr


def md_polygon_geometry():
    ogr = _ogr()
    src = ogr.Open(MD_GPKG)
    poly = None
    for f in src.GetLayerByName("study_area"):
        g = f.GetGeometryRef().Clone()
        g.FlattenTo2D()
        poly = g if poly is None else poly.Union(g)
    return poly


def md_polygon_vertices() -> list[list[float]]:
    poly = md_polygon_geometry()
    ring = poly.GetGeometryRef(0)
    return [[ring.GetX(i), ring.GetY(i)] for i in range(ring.GetPointCount())]


def _sample_line(pts: np.ndarray, step: float) -> np.ndarray:
    seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    L = cum[-1]
    if L <= 0:
        return pts[:1]
    s = np.arange(0.0, L, step)
    s = np.concatenate([s, [L]])
    x = np.interp(s, cum, pts[:, 0])
    y = np.interp(s, cum, pts[:, 1])
    return np.stack([x, y], axis=1)


def md_channel_samples(step_m: float = SAMPLE_STEP_M) -> dict[str, Any]:
    """The gpkg `channels` pieces clipped to the study polygon, sampled every step_m: x, y, piece id, component (tree) id."""
    ogr = _ogr()
    poly = md_polygon_geometry()
    src = ogr.Open(MD_GPKG)
    xs, ys, piece, comp = [], [], [], []
    polylines = []
    n_pieces = 0
    total_len = 0.0
    for f in src.GetLayerByName("channels"):
        g = f.GetGeometryRef().Clone()
        g.FlattenTo2D()
        gi = g.Intersection(poly)
        if gi is None or gi.IsEmpty():
            continue
        parts = [gi] if gi.GetGeometryType() == ogr.wkbLineString else [gi.GetGeometryRef(i) for i in range(gi.GetGeometryCount())]
        for p in parts:
            if p.GetGeometryType() != ogr.wkbLineString or p.GetPointCount() < 2:
                continue
            pts = np.array([[p.GetX(i), p.GetY(i)] for i in range(p.GetPointCount())])
            total_len += float(p.Length())
            sm = _sample_line(pts, step_m)
            xs.append(sm[:, 0])
            ys.append(sm[:, 1])
            piece.append(np.full(sm.shape[0], n_pieces))
            comp.append(np.full(sm.shape[0], int(f.GetField("component"))))
            polylines.append({"component": int(f.GetField("component")), "xy": pts.tolist()})
            n_pieces += 1
    return {"x": np.concatenate(xs), "y": np.concatenate(ys), "piece": np.concatenate(piece), "component": np.concatenate(comp), "n_pieces": n_pieces,
            "length_in_polygon_m": total_len, "polylines": polylines}


def md_heads() -> dict[str, Any]:
    ogr = _ogr()
    src = ogr.Open(MD_GPKG)
    out = {"x": [], "y": [], "head_id": [], "label": [], "continuation": [], "component": []}
    for f in src.GetLayerByName("channel_heads"):
        g = f.GetGeometryRef()
        out["x"].append(g.GetX())
        out["y"].append(g.GetY())
        out["head_id"].append(int(f.GetField("head_id")))
        out["label"].append(f.GetField("label") or "")
        out["continuation"].append(int(f.GetField("continuation") or 0))
        out["component"].append(int(f.GetField("component") or -1))
    return {k: np.array(v) for k, v in out.items()}


def md_ground_control() -> dict[str, Any]:
    ogr = _ogr()
    src = ogr.Open(MD_GPKG)
    pts = []
    for f in src.GetLayerByName("ground_control"):
        g = f.GetGeometryRef()
        pts.append({"id": f.GetField("id"), "feature": f.GetField("feature"), "x": g.GetX(), "y": g.GetY(), "residual_m": float(f.GetField("residual_m"))})
    res = np.array([p["residual_m"] for p in pts])
    return {"n": len(pts), "points": pts, "rms_m": float(np.sqrt(np.mean(res ** 2))) if res.size else None, "max_m": float(res.max()) if res.size else None, "transform": "affine (least squares), Addendum 15 section 2.2"}


# ----------------------------------------------------------------------------- thinning (Zhang & Suen 1984) in numpy

def zhang_suen_thin(mask: np.ndarray, max_iter: int = 200) -> np.ndarray:
    img = np.pad(mask.astype(np.uint8), 1)
    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            P2 = img[:-2, 1:-1]
            P3 = img[:-2, 2:]
            P4 = img[1:-1, 2:]
            P5 = img[2:, 2:]
            P6 = img[2:, 1:-1]
            P7 = img[2:, :-2]
            P8 = img[1:-1, :-2]
            P9 = img[:-2, :-2]
            P1 = img[1:-1, 1:-1]
            B = P2.astype(np.int16) + P3 + P4 + P5 + P6 + P7 + P8 + P9
            seq = [P2, P3, P4, P5, P6, P7, P8, P9, P2]
            Atr = np.zeros_like(B)
            for a, b in zip(seq[:-1], seq[1:], strict=True):
                Atr += ((a == 0) & (b == 1)).astype(np.int16)
            cond = (P1 == 1) & (B >= 2) & (B <= 6) & (Atr == 1)
            if step == 0:
                cond &= (P2 * P4 * P6 == 0) & (P4 * P6 * P8 == 0)
            else:
                cond &= (P2 * P4 * P8 == 0) & (P2 * P6 * P8 == 0)
            if cond.any():
                changed = True
                img[1:-1, 1:-1][cond] = 0
        if not changed:
            break
    return img[1:-1, 1:-1].astype(bool)


# ----------------------------------------------------------------------------- misc

def pct_dict(v: np.ndarray, qs=(5, 25, 50, 75, 95)) -> dict[str, float]:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {str(q): float("nan") for q in qs}
    return {str(q): float(np.percentile(v, q)) for q in qs}


def sign_test(v: np.ndarray) -> dict[str, Any]:
    from scipy.stats import binomtest
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v) & (v != 0)]
    n_pos = int((v > 0).sum())
    n = int(v.size)
    p = float(binomtest(n_pos, n, 0.5).pvalue) if n else None
    return {"n_nonzero": n, "n_positive": n_pos, "n_negative": n - n_pos, "p_two_sided": p}


def xy_to_index(x: np.ndarray, y: np.ndarray, x0: float, y1: float) -> tuple[np.ndarray, np.ndarray]:
    """EPSG:6339 to continuous 1 m index coordinates of the box (row down, col right); the cell (r, c) covers [r, r+1) x [c, c+1)."""
    return (y1 - np.asarray(y, dtype=float)), (np.asarray(x, dtype=float) - x0)


_ = (json, A15, A_F, EPSG, FULL_ORIGIN, HEADS_CSV, TOLERANCES_M, a21_path, contour_curvature, dump, hillshade, json_ready, load_json, slurm_record, VALLEY_SIGMA_M, N_BOOT, GRID_SEARCH_M, SEED,
     VALLEY_THRESHOLD_A23, THRESHOLD_FIELD, THRESHOLD_LABELS, PLANNER_IDEAL, S1_SHARE_MARGIN, S1_MEDIAN_FACTOR, R1_WRONG_SHARE, R1_SNAP_GAIN, G1_SHIFT_M, BASE_KEY, FIG_DIR, VIEWER_HTML,
     JOB_DIR, DIRECTIVE, A23_REPORT, FLOW_AREA_SENS_M2, SIGNED_BANDS_M)
