#!/usr/bin/env python3
"""Addendum 46 (Tennessee Valley: does the topography alone put the start of channels where they were mapped?): shared constants
and helpers for the a46_* scripts. Directive `reports/directives/2026-12-30_v2_addendum_46_ttv_fit_threshold_only.md`; its
section 2 values, section 3 rules and section 6 readings are constants here, fixed before any result. No package code and no
earlier addendum's file is changed; earlier run directories are read only.

The model (directive 2.1): the package's partitioned model with nonlinear creep in flux form, tangent clip, Newton
(lemcvt.models.partitioned_nonlinear, called exactly as a37_solve.py calls it for its control), on the Addendum 23 domain.
Channel cells carry the stream-power profile k_s A^-m integrated up from the held outlets on the lidar's D8; every other cell
solves 0 = U + div(D grad z / (1 - (|grad z| / S_c)^2)) with the channel and held cells as fixed neighbours; faces to the outside
carry no flux. Only the channel mask changes from run to run.

Parts A and B read no mapped head. The domain record and the Addendum 21 seed file hold the picks; no a46 script other than
a46_heads.py (Part C) reads a pick, a head, a path to a head or a hollow polygon.

Choices made in applying the directive (all listed in the report's appendix):
  Values
  - U, m, D and K are the repository's unrounded values (a36_common: D = 0.0025 x 65 / 35 = 0.00464286 m2/yr, k_s = 4.859088 from
    the Addendum 23 domain record, K = U / k_s = 1.33770e-5); the directive prints them rounded (0.004643, 4.859, 1.338e-5).
  - S3: k_s = 3.95, K = U / 3.95. S4: D = 0.0025 with S_c = 0.442.
  Networks (directive 2.2)
  - The 12 m blocks are Addendum 21's full-site grid (`grid12/grid12_arrays.npz`: filled block means of the full-site 1 m lidar,
    D8 with the data edge as outlets), the grid Addendum 23 built its networks from. Version 1 uses its area (`M_a0`, `Mdon_a0`);
    version 2 its area x slope^2 with the slope up the largest-area donor and the upstream maximum (`M_a2`, `Mdon_a2`). On 12 m
    blocks the Addendum 27 slope rule (10 m reach up the largest-area donor) is one donor step, which is that slope; a46_networks.py
    checks the two against Addendum 27's stored 12 m products.
  - A start block: statistic >= threshold and no donor block with statistic >= threshold (a21_common.criterion_sets). Its seed is
    the largest-area 1 m domain cell of the block; the channel set is every cell at or downstream of a seed on the lidar's 1 m D8
    (a21_common.mask_from_entries), as a23_domain.py built net_C and net_A.
  - 4 m grid: the Addendum 26/36 rule. The 1 m seeds are mapped to the 4 m cell that holds them; everything downstream on the 4 m
    grid's D8 is channel. The minimum area uses the 4 m grid's D8 area.
  - Minimum area: A_min = (k_s / S_c)^(1/m) with the case's own k_s and S_c; channel cells with grid D8 area under A_min become
    hillslope (a32_common.apply_min_area, which checks that the network stays closed downstream).
  - Starts: the channel cells that no channel cell drains into (a32_common.channel_tops), after the minimum area, inside the
    study area. A_start = the median over them of the area of the 12 m full-site block that holds the cell.
  - Share removed = cells removed by the minimum area / cells before it (whole domain).
  - "Cannot tell apart" (3.1): cells in one of two neighbouring networks and not the other / cells of the larger one < 2 %.
  Solving (directive 3.2)
  - Linear: the package's own S_c = 1e12 solve. Ladder: first rung 1.5 x the largest gradient of the linear surface (the solver's
    slope stencil, all unknown cells), then 12 equal steps in log S_c to the target (a43_common.ladder's rule; one rung if the
    first rung would be at or under the target). A solve that is not accepted is retried at half the step in log S_c, up to 4
    halvings (a37_solve.py's loop). Newton cap 60 per solve, package tolerances.
  - Accepted: Newton converged; or relative residual <= 1e-5 and |mass-balance error| <= 1e-4 (flagged). Otherwise failed: the
    threshold has no nonlinear surface and is left out of the fit; its last accepted S_c is reported.
  Misfit (directive 3.3)
  - Main: mean over the study-area cells of the domain of (model - lidar)^2, held and channel cells included.
  - Second: each surface minus its own normalised Gaussian mean (sigma 50 m, cells outside the domain carry no weight), then the
    same mean square.
  - Relief: highest minus lowest study-area cell. Hillslope gradient: the scorecard measure (a43_common.gradient_median: median
    2 m-smoothed gradient on the Addendum 34b interior hillslope cells of the 876 m2 network, a fixed set of cells for every
    threshold; 4 m surfaces are brought to 1 m bilinearly first).
  Best value (directive 3.4)
  - Parabola through the lowest misfit and its two neighbours in ln(threshold); the best threshold is its lowest point, kept
    between the two neighbours. If the lowest misfit is at an end of the ladder (or its neighbour has no accepted surface), the
    best threshold is that ladder value. A_start of the best threshold: linear interpolation of ln A_start against ln threshold.
  - Squares: 200 m squares on the domain lattice (origin the domain's upper-left corner); a square is every study-area cell in it.
    2,000 draws of the squares with replacement, numpy default_rng(46); 2.5th to 97.5th percentile of the draws' A_start.
  Cost
  - Every process writes elapsed seconds x billed CPUs to <run>/ledger/. No solve starts once the sum is at GUARD_START_CORE_H.
"""
from __future__ import annotations

import glob
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _k, _v in {"A21_RUN": "20261123T184712Z_a21_ttv_channel_head_test", "A23_RUN": "20261124T173105Z_a23_ttv_domain_roads_heads_channelization",
               "A26_RUN": "20261201T202633Z_a26_ttv_nonlinear_and_AD_spacing", "A27_RUN": "20261202T172144Z_a27_ttv_head_test",
               "A34C_RUN": "20261208T203543Z_a34c_ttv_K_D_scorecard", "A35_RUN": "20261210T183455Z_a35_ttv_slope_area_heads_map",
               "A36_RUN": "20261211T181538Z_a36_ttv_published_AD_fixes", "A37_RUN": "20261214T185437Z_a37_ttv_hergarten_nonlinear",
               "A42_RUN": "20261228T231908Z_a42_ttv_competition", "A45_RUN": "20261230T223522Z_a45_ttv_hillslope_length"}.items():
    os.environ.setdefault(_k, _v)
import a36_common as c36  # noqa: E402
from a23_common import RESULTS_ROOT, SCRATCH, dump, json_ready, load_json, slurm_record  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DIRECTIVE = "reports/directives/2026-12-30_v2_addendum_46_ttv_fit_threshold_only.md"
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a46")
JOB_DIR = os.path.join(SCRATCH, "lemcvt_jobs", "a46")

# ----------------------------------------------------------------------------- directive 2.1 (held throughout)
U = c36.U                              # 6.5e-5 m/yr
M = c36.M                              # 0.33
D_MAIN = c36.D                         # 0.00464286 m2/yr
S_C_MAIN = 0.554                       # Addendum 45 (95 % interval 0.494 to 0.640)
KS_EXPECT = 4.859
A_MIN_EXPECT, A_MIN_TOL = 721.0, 2.0
SC_LINEAR = 1e12
B12 = 12

# ----------------------------------------------------------------------------- directive 3.1
THRESHOLDS = {"v1": (1000.0, 1500.0, 2200.0, 3200.0, 4700.0, 6800.0, 10000.0, 15000.0, 22000.0, 32000.0, 47000.0, 68000.0, 100000.0),
              "v2": (200.0, 300.0, 440.0, 650.0, 950.0, 1400.0, 2000.0, 3000.0, 4400.0, 6500.0)}
STAT_KEY = {"v1": "a0", "v2": "a2"}
VERSION_PLAIN = {"v1": "area", "v2": "area x slope^2"}
SAME_NETWORK_SHARE = 0.02

# ----------------------------------------------------------------------------- directive 3.2
SC0_FACTOR = 1.5
N_GEOMETRIC = 12
MAX_HALVINGS = 4
LINEAR_FROM_FACTOR = 16.0
NEWTON_CAP = 60
FLAG_MAX_REL_RESIDUAL = 1e-5
FLAG_MAX_MASS_ERROR = 1e-4

# ----------------------------------------------------------------------------- directive 3.3, 3.4
SIGMA_SECOND_M = 50.0
SQUARE_M = 200.0
N_BOOT = 2000
SEED = 46
NEAR_BEST = 0.05

# ----------------------------------------------------------------------------- directive 3.5
CASES: dict[str, dict[str, Any]] = {
    "main": {"S_c": S_C_MAIN, "ks": None, "D": D_MAIN, "plain": "main case"},
    "S1": {"S_c": 0.494, "ks": None, "D": D_MAIN, "plain": "S_c 0.494"},
    "S2": {"S_c": 0.640, "ks": None, "D": D_MAIN, "plain": "S_c 0.640"},
    "S3": {"S_c": S_C_MAIN, "ks": 3.95, "D": D_MAIN, "plain": "k_s 3.95"},
    "S4": {"S_c": 0.442, "ks": None, "D": 0.0025, "plain": "D 0.0025 with S_c 0.442"},
}
SENS_DX = 4

# ----------------------------------------------------------------------------- directive 2.3, 5, 6
CHECK_SC = 0.50
CHECK_RMS_M = 0.01
GUARD_CORE_H = 100.0                   # the directive's guard
# Steve, 30 December (in the session, after the printed estimate of about 120 core-h with version 2): a total of 120 core-h is
# accepted so that version 2 can run. No solve starts once the ledger is at the start guard; version 2 jobs are given a lower
# start guard (A46_GUARD_START in their job) so that version 1 and its added thresholds finish first.
# Later the same day, after the revised estimate of about 145 core-h: Steve approved 150 core-h in total so that version 2
# can be finished, version 1 first.
# 31 December: the guard stopped six added thresholds (two of version 1 part-way, four of version 2 not started) at 145.2 core-h
# on the ledger. Steve, in the session, after an estimate of 15 to 25 more core-h: finish them. No solve starts once the ledger
# is at 170 core-h.
GUARD_RAISED_CORE_H = 170.0
GUARD_START_CORE_H = float(os.environ.get("A46_GUARD_START", "170"))
F1_MAX_RATIO = 3.0
F2_RANGE = (0.67, 1.5)
F3_SENS_FACTOR = 2.0
F3_GRID_FACTOR = 1.25
F4_RANGE = (0.67, 1.5)


def run_dir() -> str:
    rid = os.environ.get("A46_RUN")
    if not rid:
        raise SystemExit("A46_RUN is not set")
    p = os.path.join(RESULTS_ROOT, rid)
    os.makedirs(p, exist_ok=True)
    return p


def out_path(*parts: str) -> str:
    p = os.path.join(run_dir(), *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def rpath(env: str, *parts: str) -> str:
    return os.path.join(RESULTS_ROOT, os.environ[env], *parts)


def stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


class Ledger:
    """Elapsed seconds x billed CPUs of this process; used() sums every process's file in <run>/ledger/."""

    def __init__(self, tag: str):
        self.t0 = time.time()
        self.cpus = int((os.environ.get("SLURM_JOB_CPUS_PER_NODE") or os.environ.get("SLURM_CPUS_PER_TASK") or "1").split("(")[0].split(",")[0])
        job = os.environ.get("SLURM_JOB_ID", f"login{os.getpid()}")
        self.path = out_path("ledger", f"{job}_{tag}_{os.getpid()}.json")
        self.tag = tag
        self.tick()

    def tick(self) -> None:
        tmp = self.path + ".tmp"                               # written whole, then renamed: a reader never sees half a file
        dump({"tag": self.tag, "core_s": (time.time() - self.t0) * self.cpus, "cpus": self.cpus, "job": os.environ.get("SLURM_JOB_ID")}, tmp)
        os.replace(tmp, self.path)

    def used(self) -> float:
        self.tick()
        tot = 0.0
        for p in glob.glob(os.path.join(os.path.dirname(self.path), "*.json")):
            for _try in range(5):
                try:
                    tot += float(load_json(p)["core_s"])
                    break
                except (ValueError, OSError):                  # a file of an older process caught mid-write
                    time.sleep(0.2)
        return tot / 3600.0


# ----------------------------------------------------------------------------- values

def case_values(case: str) -> dict[str, Any]:
    """U, m, D, k_s, K, S_c and A_min of one case."""
    fv = c36.field_values()
    assert abs(fv["ks"] - KS_EXPECT) < 5e-4, fv["ks"]
    cs = CASES[case]
    ks = float(cs["ks"]) if cs["ks"] is not None else float(fv["ks"])
    S_c = float(cs["S_c"])
    am = (ks / S_c) ** (1.0 / M)
    if case == "main":
        assert abs(am - A_MIN_EXPECT) <= A_MIN_TOL, am
    return {"case": case, "U": U, "m": M, "D": float(cs["D"]), "ks": ks, "K0": U / ks, "S_c": S_c, "A_min": float(am)}


def key_of(version: str, dx: int, case: str, thr: float) -> str:
    return f"{version}_dx{dx}_{case}_T{thr:g}"


def group_of(version: str, dx: int, case: str) -> str:
    return f"{version}_dx{dx}_{case}"


def thresholds_of(version: str, dx: int, case: str) -> list[float]:
    """The directive's ladder plus the thresholds added after the first pass (written by a46_fit.py --refine)."""
    t = list(THRESHOLDS[version])
    p = out_path("fit", f"refine_{group_of(version, dx, case)}.json")
    if os.path.exists(p):
        t += [float(x) for x in load_json(p)["added"]]
    return sorted(set(t))


# ----------------------------------------------------------------------------- grids and networks

def load_grid(dx: int) -> dict[str, Any]:
    G = c36.load_grid(dx)
    if dx == 1:
        b = G["rec"]["box"]
        G["full_r0"], G["full_c0"] = int(b["full_rows"][0]), int(b["full_cols"][0])          # 1 m full-site rows and columns
    else:
        b = G["rec"]["box"]
        G["full_r0"], G["full_c0"] = int(b["full_rows_b"][0]), int(b["full_cols_b"][0])      # rows and columns of the dx m full-site lattice
    return G


def grid12() -> dict[str, np.ndarray]:
    g = np.load(rpath("A21_RUN", "grid12", "grid12_arrays.npz"))
    return {k: g[k] for k in ("A", "FD", "S1", "M_a0", "Mdon_a0", "M_a2", "Mdon_a2")}


def seeds_full(g12: dict[str, np.ndarray], version: str, thr: float, dom: dict[str, Any]) -> dict[str, np.ndarray]:
    """1 m seeds (full-site rows and columns) of the start blocks of one threshold: the largest-area 1 m domain cell of each block
    (a23_domain.networks, a26_grids.seeds_1m)."""
    from a21_common import criterion_sets
    k = STAT_KEY[version]
    _ch, hd = criterion_sets(g12[f"M_{k}"], g12[f"Mdon_{k}"], float(thr))
    fr0, fc0 = dom["rec"]["box"]["full_rows"][0], dom["rec"]["box"]["full_cols"][0]
    ny, nx = dom["shape"]
    A = dom["A"]
    rows, cols = [], []
    for rb, cb in zip(*(v.tolist() for v in np.nonzero(hd)), strict=True):
        r_lo, r_hi, c_lo, c_hi = rb * B12 - fr0, rb * B12 - fr0 + B12, cb * B12 - fc0, cb * B12 - fc0 + B12
        if r_hi <= 0 or c_hi <= 0 or r_lo >= ny or c_lo >= nx:
            continue
        r_lo, r_hi, c_lo, c_hi = max(r_lo, 0), min(r_hi, ny), max(c_lo, 0), min(c_hi, nx)
        sub = A[r_lo:r_hi, c_lo:c_hi]
        if not np.isfinite(sub).any():
            continue
        j = int(np.nanargmax(sub))
        rows.append(fr0 + r_lo + j // sub.shape[1])
        cols.append(fc0 + c_lo + j % sub.shape[1])
    return {"rows_full": np.array(rows, dtype=int), "cols_full": np.array(cols, dtype=int), "n_start_blocks_full_site": int(hd.sum())}


def block_area_at(G: dict[str, Any], g12: dict[str, np.ndarray], flat: np.ndarray) -> np.ndarray:
    """Area of the 12 m full-site block that holds the centre of each grid cell (flat indices of G's lattice)."""
    d = int(G["dx"])
    ny, nx = G["Z"].shape
    r, c = flat // nx, flat % nx
    fr = (G["full_r0"] + r) * d + d // 2
    fc = (G["full_c0"] + c) * d + d // 2
    return g12["A"][fr // B12, fc // B12].astype(float)


def build_network(G: dict[str, Any], dom1: dict[str, Any], g12: dict[str, np.ndarray], version: str, thr: float, a_min: float) -> dict[str, Any]:
    """The channel mask of one threshold on grid G (directive 2.2) and what the report gives for it."""
    from a21_common import mask_from_entries
    from a32_common import apply_min_area, channel_tops
    d = int(G["dx"])
    ny, nx = G["Z"].shape
    sd = seeds_full(g12, version, thr, dom1)
    if d == 1:
        rs, cs = sd["rows_full"] - G["full_r0"], sd["cols_full"] - G["full_c0"]
    else:
        rs, cs = sd["rows_full"] // d - G["full_r0"], sd["cols_full"] // d - G["full_c0"]
    on = (rs >= 0) & (rs < ny) & (cs >= 0) & (cs < nx)
    on &= G["domain"][np.clip(rs, 0, ny - 1), np.clip(cs, 0, nx - 1)]
    before = mask_from_entries(rs[on], cs[on], G["A"], G["FD"])
    net, cut = apply_min_area(before, G, a_min)
    poly = G["poly"] & G["domain"]
    tops = channel_tops(net, G)
    tops_in = tops[poly.ravel()[tops]]
    a12 = block_area_at(G, g12, tops_in)
    a12 = a12[np.isfinite(a12)]
    tops_b = channel_tops(before, G)
    tops_b = tops_b[poly.ravel()[tops_b]]
    a12_b = block_area_at(G, g12, tops_b)
    a12_b = a12_b[np.isfinite(a12_b)]
    q = np.percentile(a12, [25, 50, 75]) if a12.size else [np.nan] * 3
    rec = {"version": version, "A_crit": float(thr), "dx": d, "A_min": float(a_min), "n_start_blocks_full_site": sd["n_start_blocks_full_site"], "n_seeds_in_domain": int(on.sum()),
           "n_channel_before": int(before.sum()), "n_removed": int(cut.sum()), "share_removed": float(cut.sum() / max(int(before.sum()), 1)), "n_channel": int(net.sum()),
           "n_channel_study_area": int((net & poly).sum()), "n_starts": int(tops_in.size), "n_starts_domain": int(tops.size), "A_start": float(q[1]), "A_start_q25": float(q[0]), "A_start_q75": float(q[2]),
           "n_starts_before_min_area": int(tops_b.size), "A_start_before_min_area": float(np.median(a12_b)) if a12_b.size else None}
    return {"net": net, "before": before, "tops": tops, "tops_in": tops_in, "rec": rec}


# ----------------------------------------------------------------------------- the solve rule

def ladder(max_slope: float, S_c: float) -> list[float]:
    s0 = SC0_FACTOR * float(max_slope)
    if s0 <= S_c:
        return [float(S_c)]
    r = [float(s0 * (S_c / s0) ** (k / N_GEOMETRIC)) for k in range(N_GEOMETRIC + 1)]
    r[-1] = float(S_c)
    return r


def verdict(converged: bool, rel_residual: float | None, mass_err: float | None) -> str:
    if converged:
        return "accepted"
    ok = (rel_residual is not None and np.isfinite(rel_residual) and rel_residual <= FLAG_MAX_REL_RESIDUAL
          and mass_err is not None and np.isfinite(mass_err) and abs(mass_err) <= FLAG_MAX_MASS_ERROR)
    return "accepted_flagged" if ok else "failed"


# ----------------------------------------------------------------------------- the best value

def best_threshold(x: np.ndarray, y: np.ndarray) -> tuple[float, int, bool]:
    """(ln threshold of the best value, index of the lowest misfit, True if it is at an end). x = ln thresholds, ascending; y may be
    2-D (draws x thresholds), then arrays are returned."""
    y = np.atleast_2d(y)
    i = np.argmin(y, axis=1)
    n = x.size
    at_end = (i == 0) | (i == n - 1)
    ic = np.clip(i, 1, n - 2)
    rows = np.arange(y.shape[0])
    x0, x1, x2 = x[ic - 1], x[ic], x[ic + 1]
    y0, y1, y2 = y[rows, ic - 1], y[rows, ic], y[rows, ic + 1]
    den = (x0 - x1) * (x0 - x2) * (x1 - x2)
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
    b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / den
    with np.errstate(invalid="ignore", divide="ignore"):
        xv = np.where(a > 0, -b / (2 * a), x1)
    xv = np.clip(xv, x0, x2)
    xv = np.where(at_end, x[i], xv)
    return xv, i, at_end


_ = (json_ready, slurm_record)
