#!/usr/bin/env python3
"""Addendum 25 (Tennessee Valley: both models against the independent field diffusivity): shared constants and helpers for the
a25_* scripts. Directive `reports/directives/2026-12-01T0935PST_v2_addendum_25_ttv_independent_D.md`; its section 2 decisions and
section 6 readings are constants here, fixed before any result. No package code is changed.

Everything is on the Addendum 23 domain (its run directory, read-only): the lidar, the four outlets, the polygon, the crest pixel
set, the 876 m2 network and the five fitted surfaces.

Choices made in applying the directive (every one is listed in the report's state check):
  - K0 = U / k_s with the domain k_s (4.859) for both U values; the relief D and the crest D are the domain record's values
    (0.020043 and 0.004615; the directive rounds them to 0.0200 and 0.0046).
  - The split model's misfit against D (2.3) is closed form: the misfit is a quadratic in (U/K, U/D) through the Addendum 23 Gram
    terms of the 876 m2 network (lemcvt.analyses.sensitivity._q), so "K re-fitted at each D" is the exact minimum over U/K at fixed U/D
    inside the Addendum 18 K box; no new solve and nothing to time. The same terms give the field-value runs (K0, field D) exactly.
  - The AD misfit against D (2.3) cannot be read from the Addendum 23 profile (it stores, for each r = K/D, the misfit at the best D
    only). It is computed from new factorisations: at each r the surface is h(r) + (U/D) g(r), so one factorisation gives the exact
    misfit at every D as a quadratic in y = U/D (three Gram terms per mask). A grid in r (dense where the minima lie, coarse outside)
    is factorised once; for each D the minimum over r on the grid is refined by a parabola in log10 r through the three grid points
    around it and verified by one factorisation at that r; the reported point is the best of the verified point and the grid points.
  - A change of U at fixed U/K: for the split model exactly the same channels (U/K = k_s) and only U/D changes on the hillslopes;
    for the AD model the ratio r = K0/D changes with U at fixed D, so the whole surface changes (stated in the report).
  - Crest curvature (a): -total_curvature (least-squares quadratic, 11 m window) at the Addendum 23 crest pixels inside the polygon
    (1,569), with the segment bootstrap over the Addendum 23 segments (8-connected components of the whole counted set, 285 inside
    the polygon). Sensitivity: pixels whose 11 m window holds no NaN.
  - Crest curvature (b): 5 m block mean of each surface on the domain-box lattice (blocks aligned to the box origin, a block mean
    needs at least half its 25 cells valid), Heimsath et al. (1999) eq. 6 at the 5 m cell holding each crest pixel (duplicates kept, so
    the pixel set is the same as (a)); reported as -laplacian (positive = convex), the convention of (a).
  - Own-crest sensitivity: the Addendum 19/23 hilltop rules on the surface's own filled 1 m D8 (data-edge cells as outlets), network at
    A >= 1e3 m2, slope <= 0.4, L_f/2 from the network, 10 m road buffer, no segment filter, numerical-zero curvatures dropped, inside
    the polygon.
  - Hillslope cells (2.4 item 2): lidar drainage area < 1e3 m2, more than 10 m (Euclidean) from any crest pixel of the whole counted
    set, inside the polygon and the domain. Gradient: central differences of the sigma = 2 m NaN-aware Gaussian smoothing.
  - The U/D check: U/D of each linear run against its measured (a) median; for AD the median of K A^m S on the crest pixels with S the
    drop along the lidar D8 on the AD surface and A the lidar area, and (U - median K A^m S)/D as the expected AD crest curvature.
  - Misfit baselines (2.5): plane by least squares over the polygon cells; Gaussian sigma = 50 m of the lidar read from the full-site
    grid with a 200 m margin (so the smoothing sees the real terrain outside the domain), cut to the box; added as labelled
    sensitivities: the polygon mean (constant surface), sigma = 25 and 100 m, and the NaN-aware smoothing of the domain alone.
  - Added, labelled, not a reading: the field-D rows with K re-fitted (points of the profiles at D = 0.0025 and 0.0032); the AD model
    at K = K0 with D re-fitted (free from the r grid: K = K0 means y = U r / K0); the lidar's curvature-against-gradient relation on the
    hillslope cells (figure 5), which asks whether the real hillslopes have the constant curvature a linear model needs.
  - Figure 4's window: the 300 m x 300 m window fully inside the domain and the polygon that holds the most crest pixels.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("A23_RUN", "20261124T173105Z_a23_ttv_domain_roads_heads_channelization")
from a23_common import (  # noqa: E402
    C_F,
    COLOUR,
    HILLTOP_A_C,
    MARKER,
    N_BOOT_SEG,
    PLAIN,
    RESULTS_ROOT,
    ROAD_BUFFER_HILLTOP_M,
    SCRATCH,
    SEED,
    TTV_FULL,
    W_F,
    M,
    bounds_box,
    domain_ad_model,
    domain_profiler,
    dump,
    fill_and_route,
    gaussian_smooth_nan,
    hillshade,
    json_ready,
    load_domain,
    load_json,
    mse_at,
    read_window,
    reduce_mask,
    slurm_record,
    terms_of,
)
from a23_common import out_path as a23_out_path  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DIRECTIVE = "reports/directives/2026-12-01T0935PST_v2_addendum_25_ttv_independent_D.md"
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a25")
JOB_DIR = os.path.join(SCRATCH, "lemcvt_jobs", "a25")

# ----------------------------------------------------------------------------- decision 2.1 (fixed values)
U_PRIMARY = 6.5e-5                           # m/yr, Heimsath et al. 1999 sub-basin 1 stream sediment
U_SENS = 3.5e-5                              # m/yr, mean of the nine soil-mantled samples (median 2.7e-5)
U_VALUES = {"65": U_PRIMARY, "35": U_SENS}
D_FIELD = 0.0025                             # m2/yr, 50 cm2/yr x 0.5
D_FIELD_SENS = 50e-4 * 1.4 / 2.2             # m2/yr, 50 cm2/yr x 1.4 / 2.2 = 0.003182
D_VALUES = {"25": D_FIELD, "32": D_FIELD_SENS}
D_LABEL = {"25": "0.0025", "32": "0.0032"}
U_LABEL = {"65": "65", "35": "35"}
THRESHOLD_C = C_F                            # 876 m2 on the full-site 12 m lattice (Addendum 21)
D_PROFILE_RANGE = (0.0005, 0.05)
N_PROFILE = 40

# ----------------------------------------------------------------------------- the AD r grid (decision 2.3 as applied)
R_DENSE = (0.003, 1.0, 76)                   # log-spaced, ratio 1.08 between neighbours: where the minima over r lie for every D in range
R_COARSE_LO = (1.0e-4, 0.003, 9)             # guards (ratio ~1.5) so that every minimum is interior to the grid
R_COARSE_HI = (1.0, 30.0, 9)
N_PILOT = 10

# ----------------------------------------------------------------------------- readings (section 6)
D1_FACTOR = 1.5
D2_RANGE = (0.67, 1.5)
D3_RANGE = (0.8, 1.25)
K_BAND = (0.5, 2.0)

# ----------------------------------------------------------------------------- measures (2.4, 2.5)
SIGMA_STEEP_M = 2.0
HILLSLOPE_A_MAX_M2 = 1.0e3
CREST_DIST_MIN_M = 10.0
HEIMSATH_B_M = 5
BLOCK_MIN_VALID_FRAC = 0.5
SIGMA_BASELINE_M = 50.0
SIGMA_BASELINE_SENS_M = (25.0, 100.0)
BASELINE_MARGIN_M = 200
WINDOW_M = 300
GRADIENT_BINS = np.arange(0.0, 1.2001, 0.05)

# ----------------------------------------------------------------------------- surfaces and plain names
A23_SURFACES = ["obs", "AD", "PF_C", "PF_A", "F2_relief", "SJ_C"]
FIELD_RUNS: list[dict[str, Any]] = []
for _mdl, _pref in (("AD", "AD_f"), ("split", "SP_f")):
    for _u in ("65", "35"):
        for _d in ("25", "32"):
            FIELD_RUNS.append({"key": f"{_pref}{_u}_{_d}", "model": _mdl, "U": U_VALUES[_u], "D": D_VALUES[_d], "u": _u, "d": _d,
                               "primary": _u == "65" and _d == "25"})
FIELD_KEYS = [q["key"] for q in FIELD_RUNS]
ALL_SURFACES = A23_SURFACES + FIELD_KEYS
PLAIN25: dict[str, str] = {"obs": "Real landscape (lidar)", "AD": "AD model, fitted", "PF_C": "Split model, M&D area × slope² rule, fitted",
                           "PF_A": "Split model, M&D area rule, fitted", "F2_relief": "Split model, nothing fitted (K₀, relief D)",
                           "SJ_C": "Split model, area × slope² rule fitted"}
for _q in FIELD_RUNS:
    PLAIN25[_q["key"]] = f"{'AD model' if _q['model'] == 'AD' else 'Split model'}, field values (U = {U_LABEL[_q['u']]} m/Myr, D = {D_LABEL[_q['d']]} m²/yr)"
SHORT25: dict[str, str] = {"obs": "lidar", "AD": "AD fitted", "PF_C": "split (M&D A·S² rule) fitted", "PF_A": "split (M&D area rule) fitted",
                           "F2_relief": "split nothing fitted", "SJ_C": "split threshold fitted"}
for _q in FIELD_RUNS:
    SHORT25[_q["key"]] = f"{'AD' if _q['model'] == 'AD' else 'split'} field U{U_LABEL[_q['u']]} D{D_LABEL[_q['d']]}"
FITTED25: dict[str, str] = {"obs": "none", "AD": "K, D", "PF_C": "K, D", "PF_A": "K, D", "F2_relief": "none", "SJ_C": "K, D, threshold"}
for _q in FIELD_RUNS:
    FITTED25[_q["key"]] = "none"
COLOUR25 = dict(COLOUR)
MARKER25 = dict(MARKER)
for _q in FIELD_RUNS:
    COLOUR25[_q["key"]] = COLOUR["AD"] if _q["model"] == "AD" else COLOUR["PF_C"]
    MARKER25[_q["key"]] = {"65_25": "o", "65_32": "s", "35_25": "^", "35_32": "v"}[f"{_q['u']}_{_q['d']}"]
# the model each surface belongs to, for the D-1 reference and the figure legend
MODEL_OF: dict[str, str] = {"AD": "AD", "PF_C": "split", "PF_A": "split", "F2_relief": "split", "SJ_C": "split"}
for _q in FIELD_RUNS:
    MODEL_OF[_q["key"]] = _q["model"]
_ = PLAIN


def a25_run_dir() -> str:
    rid = os.environ.get("A25_RUN")
    if rid is None or rid == "A25_RUN_PLACEHOLDER":
        rid = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_a25_ttv_independent_D"
        os.environ["A25_RUN"] = rid
    path = os.path.join(RESULTS_ROOT, rid)
    os.makedirs(path, exist_ok=True)
    return path


def out_path(*parts: str) -> str:
    p = os.path.join(a25_run_dir(), *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def a23_path(*parts: str) -> str:
    return a23_out_path(*parts)


# ----------------------------------------------------------------------------- the fixed values from the domain record

def fixed_values(dom: dict[str, Any]) -> dict[str, Any]:
    meas = dom["rec"]["measured"]
    ks = float(meas["ks"])
    return {"ks": ks, "K0": {u: U_VALUES[u] / ks for u in U_VALUES}, "K0_primary": U_PRIMARY / ks, "D_relief": float(meas["D_relief"]),
            "D_crest": float(meas["crest"]["D_form"]), "C_crest_domain": float(meas["crest"]["C_ht_Lf"]["median"]),
            "C_crest_poly": float(meas["crest"]["C_ht_Lf_in_polygon"]["median"]), "m": M, "threshold_C_m2": THRESHOLD_C,
            "D_field": D_FIELD, "D_field_sens": D_FIELD_SENS, "U_primary": U_PRIMARY, "U_sens": U_SENS}


def d_profile_values(fv: dict[str, Any]) -> tuple[np.ndarray, dict[str, float]]:
    """The 40 log-spaced D values plus the four named ones (44), sorted; the named ones returned by name."""
    grid = np.logspace(math.log10(D_PROFILE_RANGE[0]), math.log10(D_PROFILE_RANGE[1]), N_PROFILE)
    named = {"field D (Heimsath et al. 1999)": D_FIELD, "field D, measured densities": D_FIELD_SENS, "crest D": fv["D_crest"], "relief D": fv["D_relief"]}
    allv = np.unique(np.concatenate([grid, np.array(list(named.values()))]))
    return allv, named


def r_grid() -> np.ndarray:
    lo = np.logspace(math.log10(R_COARSE_LO[0]), math.log10(R_COARSE_LO[1]), R_COARSE_LO[2], endpoint=False)
    dense = np.logspace(math.log10(R_DENSE[0]), math.log10(R_DENSE[1]), R_DENSE[2])
    hi = np.logspace(math.log10(R_COARSE_HI[0]), math.log10(R_COARSE_HI[1]), R_COARSE_HI[2])[1:]
    return np.unique(np.concatenate([lo, dense, hi]))


# ----------------------------------------------------------------------------- the AD quadratic in y = U/D at fixed r

def ad_terms(obs: np.ndarray, red: dict[str, Any], masks: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """For each mask: n, gg = sum g^2 / n, gr = sum g (obs - h) / n, rr = sum (obs - h)^2 / n, so that mse(y) = rr - 2 y gr + y^2 gg."""
    res = obs - red["h"]
    g = red["g"]
    ok = np.isfinite(res) & np.isfinite(g)
    out: dict[str, dict[str, float]] = {}
    for lab, mk in masks.items():
        q = ok & mk
        n = int(q.sum())
        gq, rq = g[q], res[q]
        out[lab] = {"n": n, "gg": float(gq @ gq) / n, "gr": float(gq @ rq) / n, "rr": float(rq @ rq) / n}
    return out


def ad_mse(t: dict[str, float], y: float) -> float:
    return float(t["rr"] - 2.0 * y * t["gr"] + y * y * t["gg"])


def ad_best_y(t: dict[str, float]) -> tuple[float, float]:
    y = t["gr"] / t["gg"]
    return float(y), ad_mse(t, y)


def parabola_min_log(lr: np.ndarray, f: np.ndarray) -> float:
    """Vertex of the parabola through three (log10 r, f) points, clamped to the outer two."""
    (x0, x1, x2), (y0, y1, y2) = lr, f
    d = (x0 - x1) * (x0 - x2) * (x1 - x2)
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / d
    b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / d
    if a <= 0:
        return float(lr[int(np.argmin(f))])
    return float(np.clip(-b / (2 * a), min(x0, x2), max(x0, x2)))


# ----------------------------------------------------------------------------- surfaces

def load_a23_surfaces(dom: dict[str, Any]) -> dict[str, np.ndarray]:
    S: dict[str, np.ndarray] = {"obs": dom["Z"]}
    for f in ("fixed", "AD", "SJ_C"):
        p = a23_path("fits", f"{f}_surfaces.npz")
        if os.path.exists(p):
            z = np.load(p)
            for k in z.files:
                S[k] = z[k].astype(float)
    return {k: S[k] for k in A23_SURFACES if k in S}


def load_field_surfaces() -> dict[str, np.ndarray]:
    S: dict[str, np.ndarray] = {}
    for f in ("split_field_surfaces.npz", "AD_field_surfaces.npz"):
        p = out_path("fits", f)
        if os.path.exists(p):
            z = np.load(p)
            for k in z.files:
                S[k] = z[k].astype(float)
    return S


def a23_fits() -> dict[str, dict[str, Any]]:
    """The five Addendum 23 fits: K, D, misfit inside the polygon, by surface key."""
    fx = load_json(a23_path("fits", "fixed.json"))
    out: dict[str, dict[str, Any]] = {k: {"K": v["K"], "D": v["D"], "mse_poly": v["mse_poly"], "K_over_K0": v["K_over_K0"], "U": fx["U"]} for k, v in fx["models"].items()}
    for name in ("AD", "SJ_C"):
        pr = load_json(a23_path("fits", f"{name}.json"))
        o = pr["optimum_poly"]
        out[name] = {"K": o["K"], "D": o["D"], "mse_poly": o["mse"], "K_over_K0": o["K"] / pr["K0"], "U": pr["U"]}
    return out


# ----------------------------------------------------------------------------- crest set, hillslope cells

def crest_sets(dom: dict[str, Any]) -> dict[str, Any]:
    from a19_common import segments_of
    bits = np.load(a23_path("domain", "domain.npz"))["crest_counted_bits"]
    shape = dom["shape"]
    counted = np.unpackbits(bits)[: shape[0] * shape[1]].reshape(shape).astype(bool)
    seg = segments_of(counted)
    in_poly = counted & dom["poly"]
    rows, cols = np.nonzero(in_poly)
    return {"counted": counted, "in_poly": in_poly, "seg": seg, "rows": rows, "cols": cols, "seg_at": seg[rows, cols], "n_counted": int(counted.sum()), "n_in_poly": int(rows.size),
            "n_segments_in_poly": int(np.unique(seg[rows, cols]).size)}


def hillslope_cells(dom: dict[str, Any], crest_counted: np.ndarray) -> dict[str, Any]:
    from scipy.ndimage import distance_transform_edt
    dist = distance_transform_edt(~crest_counted)
    mask = dom["domain"] & dom["poly"] & np.isfinite(dom["A"]) & (dom["A"] < HILLSLOPE_A_MAX_M2) & (dist > CREST_DIST_MIN_M)
    return {"mask": mask, "dist_to_crest": dist, "n": int(mask.sum())}


# ----------------------------------------------------------------------------- the two crest curvature estimators, steepness

def curvature_a(Zs: np.ndarray) -> np.ndarray:
    """The Addendum 23 estimator: minus the least-squares quadratic total curvature over an 11 m window (positive = convex)."""
    from lemcvt.measure.hilltop_curvature import total_curvature
    return -total_curvature(Zs, W_F, 1.0, 1.0)


def full_window_mask(Zs: np.ndarray, w: int = W_F) -> np.ndarray:
    from scipy.ndimage import uniform_filter
    v = np.isfinite(Zs).astype(float)
    return uniform_filter(v, size=2 * w + 1, mode="constant", cval=0.0) > 1 - 1e-9


def block_mean_min(Z: np.ndarray, b: int, min_frac: float = BLOCK_MIN_VALID_FRAC) -> np.ndarray:
    ny, nx = (Z.shape[0] // b) * b, (Z.shape[1] // b) * b
    blk = Z[:ny, :nx].reshape(ny // b, b, nx // b, b)
    valid = np.isfinite(blk)
    cnt = valid.sum(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(valid, blk, 0.0).sum(axis=(1, 3)) / cnt
    mean[cnt < min_frac * b * b] = np.nan
    return mean


def curvature_b_grid(Zs: np.ndarray, b: int = HEIMSATH_B_M) -> np.ndarray:
    """Heimsath et al. (1999) eq. 6 on the b m block mean: [2(E2+E4+E6+E8) + (E1+E3+E7+E9) - 12 E5] / (4 b^2), returned as
    minus the Laplacian (positive = convex) on the block grid (NaN on the block grid's edge and where a neighbour is NaN)."""
    Zb = block_mean_min(Zs, b)
    lap = np.full(Zb.shape, np.nan)
    E5 = Zb[1:-1, 1:-1]
    edges = Zb[:-2, 1:-1] + Zb[2:, 1:-1] + Zb[1:-1, :-2] + Zb[1:-1, 2:]
    corners = Zb[:-2, :-2] + Zb[:-2, 2:] + Zb[2:, :-2] + Zb[2:, 2:]
    lap[1:-1, 1:-1] = (2.0 * edges + corners - 12.0 * E5) / (4.0 * b * b)
    return -lap


def curvature_b_at(Cb: np.ndarray, rows: np.ndarray, cols: np.ndarray, b: int = HEIMSATH_B_M) -> np.ndarray:
    br, bc = rows // b, cols // b
    out = np.full(rows.size, np.nan)
    ok = (br < Cb.shape[0]) & (bc < Cb.shape[1])
    out[ok] = Cb[br[ok], bc[ok]]
    return out


def segment_median(vals: np.ndarray, seg: np.ndarray) -> dict[str, Any]:
    from a19_common import segment_bootstrap_median
    return segment_bootstrap_median(np.asarray(vals, float), np.asarray(seg), N_BOOT_SEG, seed=SEED)


def gradient_sigma(Zs: np.ndarray, sigma_m: float = SIGMA_STEEP_M) -> np.ndarray:
    Zsm = gaussian_smooth_nan(Zs, sigma_m)
    zy, zx = np.gradient(Zsm, 1.0)
    return np.hypot(zx, zy)


def own_crest_set(Zs: np.ndarray, road_mask: np.ndarray, poly: np.ndarray) -> dict[str, Any]:
    """The Addendum 19/23 hilltop rules on this surface's own filled 1 m D8 (no segment filter; numerical zeros dropped), inside the polygon."""
    from a19_common import hilltop_set, segments_of
    fr = fill_and_route(Zs, 1.0)
    C = curvature_a(Zs)
    hs = hilltop_set(Zs, fr["A"], fr["FD"], 1.0, 1.0, HILLTOP_A_C, w_f=W_F, road_mask=road_mask, segment_min_px=50, C_at_Lf=C)
    counted = hs["masks"]["roadfree"] & np.isfinite(C) & (C > 1e-9)
    seg = segments_of(counted)
    inp = counted & poly
    cb = segment_median(C[inp], seg[inp])
    return {"n_counted": int(counted.sum()), "n_in_poly": int(inp.sum()), "C_median": cb.get("median"), "ci68": cb.get("ci68"), "n_segments": cb.get("n_segments"),
            "set_counts": {k: v for k, v in hs.items() if k.startswith("n_")}, "mask": inp}


# ----------------------------------------------------------------------------- misfit baselines (2.5)

def plane_fit_mse(Z: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    rr, cc = np.nonzero(mask & np.isfinite(Z))
    G = np.column_stack([cc.astype(float), rr.astype(float), np.ones(rr.size)])
    z = Z[rr, cc]
    coef, *_ = np.linalg.lstsq(G, z, rcond=None)
    res = z - G @ coef
    return {"mse": float(res @ res / res.size), "n": int(res.size), "slope_x": float(coef[0]), "slope_y": float(coef[1]), "gradient": float(math.hypot(coef[0], coef[1]))}


def lidar_window_smoothed(dom: dict[str, Any], sigma_m: float, margin: int = BASELINE_MARGIN_M) -> np.ndarray:
    """The full-site 1 m lidar around the box (margin cells each side), Gaussian-smoothed, cut back to the box."""
    from scipy.ndimage import gaussian_filter
    fr, fc = dom["rec"]["box"]["full_rows"], dom["rec"]["box"]["full_cols"]
    r0, r1, c0, c1 = max(fr[0] - margin, 0), fr[1] + margin, max(fc[0] - margin, 0), fc[1] + margin
    import rasterio
    with rasterio.open(TTV_FULL["filled"]) as ds:
        r1, c1 = min(r1, ds.height), min(c1, ds.width)
        nod = ds.nodata
    Z = read_window(TTV_FULL["filled"], r0, r1, c0, c1).astype(float)
    if nod is not None:
        Z[Z == nod] = np.nan
    Z[Z < -1e4] = np.nan
    Zs = gaussian_smooth_nan(Z, sigma_m)
    _ = gaussian_filter
    out = Zs[fr[0] - r0: fr[1] - r0, fc[0] - c0: fc[1] - c0]
    assert out.shape == tuple(dom["shape"]), (out.shape, dom["shape"])
    return out


def mse_masked(Zm: np.ndarray, Z: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    ok = mask & np.isfinite(Zm) & np.isfinite(Z)
    d = Zm[ok] - Z[ok]
    return {"mse": float(d @ d / d.size), "n": int(d.size), "n_mask": int(mask.sum())}


# ----------------------------------------------------------------------------- the figure-4 window

def best_window(crest_in_poly: np.ndarray, valid: np.ndarray, side: int = WINDOW_M) -> tuple[int, int, int]:
    """(row0, col0, side) of the side x side window with every cell valid that holds the most crest pixels."""
    from scipy.ndimage import uniform_filter
    v = uniform_filter(valid.astype(float), size=side, mode="constant", cval=0.0)
    cnt = uniform_filter(crest_in_poly.astype(float), size=side, mode="constant", cval=0.0) * side * side
    cnt[v < 1 - 1e-9] = -1
    k = int(np.argmax(cnt))
    rc, cc = divmod(k, cnt.shape[1])
    return rc - side // 2, cc - side // 2, side


_ = (json, bounds_box, domain_ad_model, domain_profiler, dump, hillshade, json_ready, load_domain, mse_at, reduce_mask, slurm_record, terms_of, ROAD_BUFFER_HILLTOP_M)
