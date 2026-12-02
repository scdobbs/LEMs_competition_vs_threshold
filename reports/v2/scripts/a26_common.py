#!/usr/bin/env python3
"""Addendum 26 (Tennessee Valley: nonlinear hillslopes at the field diffusivity; the AD fit against grid spacing): shared constants
and helpers for the a26_* scripts. Directive `reports/directives/2026-12-01T1225PST_v2_addendum_26_ttv_nonlinear_and_AD_spacing.md`;
its section 2-3 decisions and section 6 readings are constants here, fixed before any result.

Package change (directive 2.1, docs/numerics_changes.md N15): `partitioned_threshold_model_nonlinear(..., outlets=, noflux_outside=)`
with an explicit `channel_mask`, a `clip="tangent"` option for Newton, the mirrored slope stencil across a no-flux face, the
converged-at-start test and `flux_to_fixed` (tests/test_addendum26.py).

Choices made in applying the directive (every one is listed in the report's state check):
  - Part A runs on the Addendum 23 domain (its run directory, read only): the lidar, the four outlets, the polygon, the 876 m2
    network (net_C), the crest pixel set; K0 = U / k_s with the domain k_s (4.859) for both U values.
  - The nonlinear model: flux form, Newton (addendum 9 N11), the tangent clip (N15) so that an evaluation can start from the linear
    solution at the field D (whose slopes exceed S_c on most hillslope cells) and from the neighbouring S_c (continuation); every
    evaluation records both the addendum 9 clip fraction (every hillslope cell) and the addendum 10 one (hillslope cells not
    4-adjacent to a channel or outlet cell; a NaN neighbour is a divide, not a fixed cell, and does not exclude a cell).
  - Outcome classes: converged (Newton stopping test held and the interior clipped share < 1 %), no_steady_solution (interior
    clipped share >= 1 %), not_converged otherwise (addendum 10, 1.4). The stop rule: more than 30 % of a run's evaluations
    not_converged ends the run.
  - S_c grid: 20 log-spaced values from 0.4 to 2.0 plus the E*-R* value, visited from the largest down with continuation from the
    previous converged surface; S_c = 1e12 first as the linear check (it must reproduce the Addendum 25 field-value misfit); a ladder
    16, 10.6, 7.0, 4.6, 3.0 between the linear start and the grid (the direct Newton start at S_c = 2 from the linear solution, 28 % of
    the cells clipped and a first step of 400 m, had not converged after 33 iterations); Newton capped at 25 iterations (75 s each);
    refinement: a parabola in log S_c through the three grid points around the minimum, evaluated and iterated up to
    REFINE_MAX times.
  - A4 (K and S_c fitted): K / K0 on a small log grid around 1 at the A1 S_c neighbourhood, then one parabolic refinement in each.
  - Misfit: mean squared elevation error over the domain cells inside the polygon (the Addendum 23 objective); whole domain beside it.
  - Part B grids: the full-site filled 1 m lidar block-meaned to 2, 4, 8 m (NaN-aware, remainder rows dropped, lattice origin the
    full-site origin), pit-filled and D8-routed over the full site with the lemcvt conventions (data-edge cells as outlets); the
    polygon rasterised with cell centres on each lattice; outlets = polygon cells with A >= 1e4 m2 whose receiver is outside the
    polygon; the domain = the union of their basins; nested exits are domain cells; the box cut as Addendum 23.
  - Part B networks: the 12 m head cells of the full-site 876 m2 rule (Addendum 21 statistics) -> the Addendum 23 1 m seed (the
    largest-area 1 m cell of the block inside the 1 m domain) -> the coarse cell holding that seed -> everything downstream on the
    coarse D8.
  - Part B fits: AD exactly as Addendum 23 (200 log-uniform r, closed-form U/D on the polygon cells, bounded Brent); split closed form
    from the Gram terms; the Addendum 18 K/D box; K0 reference the 1 m value; k_s re-measured by chi-z on each grid as a sensitivity.
  - Part B measures: the AD surface of each grid resampled to 1 m by bilinear interpolation on the 1 m domain lattice for the crest
    curvature at the lidar's crest pixels; the channel steepness ratio with the resolution-sweep estimators (ks_mod_from_modeled /
    ks_obs_from_observed, theta = 0.33) on each grid's own area and D8 above 1e4 m2; the AD channel-cell load = D laplacian(z_AD)
    (the diffusive influx per unit cell area, m/yr) at the cells with A >= 1e4 m2 (and the 876 m2 network as a sensitivity).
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
os.environ.setdefault("A25_RUN", "20261201T175636Z_a25_ttv_independent_D")
from a23_common import (  # noqa: E402
    C_F,
    COLOUR,
    FULL_ORIGIN,
    RESULTS_ROOT,
    SCRATCH,
    SEED,
    TTV_FULL,
    W_F,
    M,
    bounds_box,
    dump,
    hillshade,
    json_ready,
    load_domain,
    load_json,
    slurm_record,
)
from a23_common import out_path as a23_out_path  # noqa: E402
from a25_common import (  # noqa: E402
    D2_RANGE,
    D3_RANGE,
    D_FIELD,
    D_FIELD_SENS,
    U_PRIMARY,
    U_SENS,
    a23_fits,
    crest_sets,
    curvature_a,
    fixed_values,
    gradient_sigma,
    hillslope_cells,
    segment_median,
)
from a25_common import out_path as a25_out_path  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DIRECTIVE = "reports/directives/2026-12-01T1225PST_v2_addendum_26_ttv_nonlinear_and_AD_spacing.md"
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a26")
JOB_DIR = os.path.join(SCRATCH, "lemcvt_jobs", "a26")

# ----------------------------------------------------------------------------- Part A (section 2)
SC_GRID = np.geomspace(0.4, 2.0, 20)
SC_LINEAR = 1e12                                   # the linear check (D_eff == D bit for bit; the Addendum 25 field-value misfit)
SC_LADDER = np.geomspace(16.0, 2.0, 6)[:-1]        # continuation from the linear start: 16, 10.6, 7.0, 4.6, 3.0, then the grid's 2.0
NEWTON_MAX_ITER_DOMAIN = 25                        # 75 s per iteration on the domain (the timing probe); the addendum 9 cap of 50 is too costly
CLIP = "tangent"
FORM = "flux"
REFINE_MAX = 6
STOP_NOT_CONVERGED_FRAC = 0.30
INTERIOR_CLIP_FRAC = 0.01
PART_A_BUDGET_CORE_H = 150.0
A4_K_GRID = np.array([0.7, 0.85, 1.0, 1.2, 1.4])   # K / K0

RUNS: dict[str, dict[str, Any]] = {
    "A1": {"U": U_PRIMARY, "D": D_FIELD, "K": "K0", "fitted": "S_c", "primary": True, "plain": "A1 (primary): U = 65 m/Myr, D = 0.0025 m²/yr, K = K₀, S_c fitted"},
    "A2": {"U": U_PRIMARY, "D": D_FIELD_SENS, "K": "K0", "fitted": "S_c", "primary": False, "plain": "A2: U = 65 m/Myr, D = 0.0032 m²/yr, K = K₀, S_c fitted"},
    "A3": {"U": U_SENS, "D": D_FIELD, "K": "K0", "fitted": "S_c", "primary": False, "plain": "A3: U = 35 m/Myr, D = 0.0025 m²/yr, K = K₀(35) = 35 / k_s, S_c fitted"},
    "A4": {"U": U_PRIMARY, "D": D_FIELD, "K": "fitted", "fitted": "S_c, K", "primary": False, "plain": "A4: U = 65 m/Myr, D = 0.0025 m²/yr, K and S_c fitted"},
    "A5": {"U": U_PRIMARY, "D": D_FIELD, "K": "K0", "fitted": "none", "primary": False, "plain": "A5: U = 65 m/Myr, D = 0.0025 m²/yr, K = K₀, S_c from E*–R* (nothing fitted)"},
}
SC_RUNS = ["A1", "A2", "A3"]

# ----------------------------------------------------------------------------- E*-R* (section 2.2)
N_BOOT_ERSTAR = 2000
ERSTAR_BINS = np.geomspace(0.1, 100.0, 16)

# ----------------------------------------------------------------------------- Part B (section 3)
SPACINGS = [2, 4, 8]
ALL_SPACINGS = [1, 2, 4, 8]
OUTLET_A_MIN_M2 = 1.0e4
KS_A_C = 1.0e3
LOAD_A_MIN_M2 = 1.0e4
AD_N_GRID = 200
KS_SWEEP_MIN_AREA = 1.0e4                           # the directive's "10^4 m^2 network" for the steepness ratio
KS_SWEEP_VERTICAL_INTERVAL = 10

# ----------------------------------------------------------------------------- readings (section 6)
N1_FACTOR = 1.5
N2_FACTOR = 1.5
N2_LOW_SC = 0.8
N3_CREST_RANGE = D2_RANGE
N3_SLOPE_RANGE = D3_RANGE
G1_FACTOR = 2.0
G2_RANGE = (0.8, 1.25)
PLANE_BASELINE_KEY = "plane"

SPLIT_C, AD_C = COLOUR["PF_C"], COLOUR["AD"]
_ = (json, math, time, C_F, FULL_ORIGIN, SEED, TTV_FULL, W_F, bounds_box, dump, hillshade, json_ready, load_json, slurm_record, crest_sets, curvature_a,
     gradient_sigma, hillslope_cells, segment_median, a23_fits, fixed_values)


def a26_run_dir() -> str:
    rid = os.environ.get("A26_RUN")
    if rid is None or rid == "A26_RUN_PLACEHOLDER":
        rid = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_a26_ttv_nonlinear_and_AD_spacing"
        os.environ["A26_RUN"] = rid
    path = os.path.join(RESULTS_ROOT, rid)
    os.makedirs(path, exist_ok=True)
    return path


def out_path(*parts: str) -> str:
    p = os.path.join(a26_run_dir(), *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def a23_path(*parts: str) -> str:
    return a23_out_path(*parts)


def a25_path(*parts: str) -> str:
    return a25_out_path(*parts)


# ----------------------------------------------------------------------------- fixed values, references

def references() -> dict[str, Any]:
    """The Addendum 23 best fits (the N-1 references), the Addendum 25 field-value misfits (the linear check) and the baselines."""
    ref = a23_fits()
    sf = load_json(a25_path("fits", "split_field.json"))
    ma = load_json(a25_path("measures", "measures_A.json"))
    return {"best_split": ref["PF_C"]["mse_poly"], "best_AD": ref["AD"]["mse_poly"], "a23": ref, "split_field_runs": sf["runs"],
            "baseline": ma["baseline"]["rows"], "a25_measures_A": ma}


def run_parameters(dom: dict[str, Any], key: str) -> dict[str, Any]:
    fv = fixed_values(dom)
    q = RUNS[key]
    K0 = q["U"] / fv["ks"]
    return {"key": key, "U": q["U"], "D": q["D"], "K0": K0, "K": K0, "ks": fv["ks"], "fitted": q["fitted"], "primary": q["primary"], "plain": q["plain"]}


# ----------------------------------------------------------------------------- the nonlinear model on the domain

def domain_nonlinear_model(dom: dict[str, Any], U: float, K: float):
    from lemcvt.models.partitioned_nonlinear import partitioned_threshold_model_nonlinear
    return partitioned_threshold_model_nonlinear(dom["Z"], dom["A"], dom["FD"], 1.0, M, U, K, outlets=dom["outlets"], noflux_outside=True)


def keep_masks(gd, dom: dict[str, Any]) -> dict[str, np.ndarray]:
    n = gd["rev_j"].size
    return {"all": np.ones(n, dtype=bool), "poly": dom["poly"][gd["rev_j"], gd["rev_i"]]}


def adjacency_to_fixed_valid(gd, hs: np.ndarray, hmask_flat: np.ndarray) -> np.ndarray:
    """Hillslope cells with a 4-neighbour that is a valid fixed cell (channel or outlet); a NaN neighbour is a divide."""
    from lemcvt.models.nonlinear_newton import _neighbours
    adj = np.zeros(hs.size, dtype=bool)
    for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nk = _neighbours(gd, hs, di, dj)
        ok = nk >= 0
        adj[ok] |= ~hmask_flat[nk[ok]]
    return adj


def evaluate_nonlinear(f, dom: dict[str, Any], D: float, S_c: float, net_mask: np.ndarray, keep: dict[str, np.ndarray],
                       z_init: np.ndarray | None, U: float) -> tuple[dict[str, Any], np.ndarray]:
    """One steady solution of the split model with flux-form nonlinear hillslopes on the domain: the misfits, the outcome under both
    clip rules, the Newton record and the mass check. Returns ``(row, Z_grid)``."""
    from lemcvt.models.nonlinear_newton import d_eff, flux_to_fixed
    t0 = time.perf_counter()
    Z, cm2 = f(0.0, D, S_c, solver="newton", form=FORM, z_init=z_init, channel_mask=net_mask, clip=CLIP, newton_max_iter=NEWTON_MAX_ITER_DOMAIN)
    wall = time.perf_counter() - t0
    gd = f.grid_data
    hs = f.last_hillslope_indices
    z = f.last_z_flat
    out = f.last_outcome
    nw = f.last_newton or {}
    hmask = np.zeros(gd["n"], dtype=bool)
    hmask[hs] = True
    cm = cm2[gd["rev_j"], gd["rev_i"]]
    slopes = f.compute_slopes(z, hs)
    ratio = slopes / S_c
    De, _dD, clipped = d_eff(slopes, D, S_c, CLIP)          # the equations actually solved (the tangent clip above 0.99 S_c)
    adj = adjacency_to_fixed_valid(gd, hs, hmask)
    interior = ~adj
    frac_int = float(np.mean(clipped[interior])) if interior.any() else 0.0
    outcome = "no_steady_solution" if frac_int >= INTERIOR_CLIP_FRAC else ("converged" if out["converged"] else "not_converged")
    fx = flux_to_fixed(gd, hs, hmask, De, z, z, cm, z)
    obs = dom["Z"][gd["rev_j"], gd["rev_i"]].astype(float)
    row: dict[str, Any] = {"S_c": float(S_c), "D": float(D), "U": float(U), "outcome": outcome, "outcome_a9": out["outcome"], "converged": bool(out["converged"]),
                           "n_iter": int(out["n_iter"]), "stop_reason": out["stop_reason"], "rel_residual": nw.get("rel_residual"), "initial": nw.get("initial", "linear"),
                           "frac_clipped_all": float(np.mean(clipped)) if clipped.size else 0.0, "frac_clipped_interior": frac_int,
                           "n_clipped": int(clipped.sum()), "n_clipped_adjacent": int((clipped & adj).sum()), "n_hillslope": int(hs.size), "n_hillslope_adjacent": int(adj.sum()),
                           "max_slope_ratio": float(ratio.max()) if ratio.size else None, "frac_ratio_gt_0.5": float(np.mean(ratio > 0.5)), "frac_ratio_gt_0.9": float(np.mean(ratio > 0.9)),
                           "median_hillslope_slope": float(np.median(slopes)), "max_Deff_over_D": float(De.max() / D),
                           "flux_total_m3_yr": fx["total"], "flux_expected_m3_yr": U * fx["hillslope_area"], "flux_rel_error": float(fx["total"] / (U * fx["hillslope_area"]) - 1.0),
                           "n_channel": int(cm.sum()), "wall_s": wall, "t_per_iter_s": wall / max(int(out["n_iter"]), 1),
                           "t_jacobian_mean_s": float(np.mean([h.get("t_jacobian", np.nan) for h in nw.get("iterations", [])[1:]])) if out["n_iter"] else None,
                           "t_solve_mean_s": float(np.mean([h.get("t_solve", np.nan) for h in nw.get("iterations", [])[1:]])) if out["n_iter"] else None,
                           "t_line_search_mean_s": float(np.mean([h.get("t_line_search", np.nan) for h in nw.get("iterations", [])[1:]])) if out["n_iter"] else None,
                           "line_search_steps": [h.get("step") for h in nw.get("iterations", [])[1:]]}
    for lab, mk in keep.items():
        d = z[mk] - obs[mk]
        ok = np.isfinite(d)
        row[f"mse_{lab}"] = float(d[ok] @ d[ok] / ok.sum())
        row[f"n_{lab}"] = int(ok.sum())
    return row, Z


def to_grid_filled(dom: dict[str, Any], Z: np.ndarray) -> tuple[np.ndarray, int]:
    hole = np.isfinite(dom["Z"]) & ~np.isfinite(Z)
    Zf = Z.copy()
    Zf[hole] = dom["Z"][hole]
    return Zf, int(hole.sum())


def surface_path(run: str, S_c: float, K_over_K0: float | None = None) -> str:
    tag = f"{run}_sc{S_c:.6g}" + ("" if K_over_K0 is None else f"_k{K_over_K0:.4g}")
    return out_path("surfaces", f"{tag}.npy")


def parabola_min_log(lx: np.ndarray, f: np.ndarray) -> float:
    (x0, x1, x2), (y0, y1, y2) = lx, f
    d = (x0 - x1) * (x0 - x2) * (x1 - x2)
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / d
    b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / d
    if a <= 0:
        return float(lx[int(np.argmin(f))])
    return float(np.clip(-b / (2 * a), min(x0, x2), max(x0, x2)))


# ----------------------------------------------------------------------------- Part B helpers

def grid_dir(dx: int) -> str:
    return out_path("grids", f"dx{dx}", "x")[:-1]


def load_grid(dx: int) -> dict[str, Any]:
    """The Part B domain on the ``dx`` m grid written by a26_grids.py (dx = 1: the Addendum 23 domain in the same keys)."""
    if dx == 1:
        dom = load_domain()
        return {"dx": 1.0, "Z": dom["Z"], "A": dom["A"], "FD": dom["FD"], "domain": dom["domain"], "poly": dom["poly"], "outlets": dom["outlets"],
                "net_C": dom["net_C"], "x0": dom["x0"], "y1": dom["y1"], "rec": dom["rec"], "shape": dom["shape"], "a23": dom}
    z = np.load(os.path.join(grid_dir(dx), "grid.npz"))
    rec = load_json(os.path.join(grid_dir(dx), "grid.json"))
    shape = tuple(z["Z"].shape)

    def bits(k):
        return np.unpackbits(z[k])[: shape[0] * shape[1]].reshape(shape).astype(bool)

    return {"dx": float(dx), "Z": z["Z"].astype(float), "A": z["A"].astype(float), "FD": z["FD"].astype(np.uint8), "domain": bits("domain_bits"), "poly": bits("poly_bits"),
            "outlets": bits("fixed_bits"), "outlets_true": bits("outlets_bits"), "net_C": bits("net_C_bits"), "net_1e4": bits("net_1e4_bits"), "x0": float(rec["box"]["x0"]),
            "y1": float(rec["box"]["y1"]), "rec": rec, "shape": shape}


def md_polygon_on_lattice(shape: tuple[int, int], x0: float, y1: float, dx: float) -> np.ndarray:
    """The M&D study polygon rasterised with cell centres (ALL_TOUCHED=FALSE) on a lattice of ``dx`` m cells, upper-left (x0, y1)."""
    from a19_common import MD_GPKG
    from osgeo import gdal, ogr, osr
    gdal.UseExceptions()
    ogr.UseExceptions()
    osr.UseExceptions()
    ny, nx = shape
    ds = gdal.GetDriverByName("MEM").Create("", nx, ny, 1, gdal.GDT_Byte)
    ds.SetGeoTransform((x0, dx, 0.0, y1, 0.0, -dx))
    dst = osr.SpatialReference()
    dst.ImportFromEPSG(6339)
    dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    ds.SetProjection(dst.ExportToWkt())
    src = ogr.Open(MD_GPKG)
    lyr = src.GetLayerByName("study_area")
    gdal.RasterizeLayer(ds, [1], lyr, burn_values=[1], options=["ALL_TOUCHED=FALSE"])
    return ds.GetRasterBand(1).ReadAsArray().astype(bool)
