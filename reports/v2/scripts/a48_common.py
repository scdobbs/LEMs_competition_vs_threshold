#!/usr/bin/env python3
"""Addendum 48 (Coos Bay: does the topography recover the channel threshold measured there?): shared constants and helpers for
the a48_* scripts. Directive `reports/directives/2027-01-01_v2_addendum_48_coos_bay_recover_field_threshold.md`; its section 1
values, section 2 and 3 rules and section 5 readings are constants here, fixed before any result. No package code and no
earlier file is changed; earlier run directories are read only. Everything is on 4 m grids. No a48 script reads a mapped head,
a pick, the `channels` / `channel_heads` layers of `md1989_fig3.gpkg` or Steve's 67 heads; the digitized Coos Bay heads
(`reports/directives/coos_bay_heads_md1988_fig1a_digitized.csv`) are read by a48_figs.py only, which refuses to run before
fit.json is written.

The model is Addendum 46's version 2 (a46_common's docstring): the package's partitioned model with nonlinear creep in flux
form, tangent clip, Newton; channel cells carry k_s A^-m integrated up from the held outlets on the lidar's D8; the network of
a threshold is every cell at or downstream of the start blocks of area x slope^2 (slope up the largest-area donor, upstream
maximum) on the 12 m blocks, less the cells under the minimum area; held outlets, no-flux edges. a46_common.build_network,
a46_common.best_threshold and a46_common.verdict are imported and called, not copied.

Choices made in applying the directive (all listed in the report's appendix):
  Cases
  - "TTV": Tennessee Valley case A of Addendum 47 (Addendum 46's "main" values: U 65 m/Myr, D 0.00464286 m2/yr, k_s 4.859088,
    S_c 0.554, minimum area 721 m2) on the Addendum 26/36 4 m grid, networks by the Addendum 26/36 rule as a46_common builds
    them (1 m seeds mapped to the 4 m cell that holds them).
  - "CB": U 1e-4 m/yr, D 0.0016 m2/yr (D/U 16 m), S_c 1.25, m 0.33, k_s the step 1 record's unrounded 7.045448 (the directive
    prints 7.05; K = U / k_s = 1.41936e-5 against the printed 1.418e-5), minimum area (k_s / S_c)^(1/m) = 188.7 m2.
  - "CBS1": D 0.00225 m2/yr (D/U 22.5 m) with S_c 1.35. "CBS2": k_s 6.586287 (step 1 record, channels of at least 1e5 m2).
    Each with its own minimum area.
  The Coos Bay 4 m grid (a48_prep.py; built as a26_grids.py built Tennessee Valley's)
  - The step 1 full-box filled 1 m surface (TIN of ground points), block means at 4 m on the box's own lattice, pit-filled
    (Addendum 14 priority flood) and D8-routed over the whole box. The domain is rebuilt on the 4 m grid by step 1's own rule
    (cb1_domain.py), as a26_grids.py rebuilt Tennessee Valley's: exits of the registered mapped area at 1e4 m2 or more, each
    outlet moved down its own flow path under one area cap, the smallest cap that brings the basins to 3 km2. (Taking the
    4 m cells that hold the three 1 m outlets does not work: the 4 m flow paths join a few cells away from the 1 m ones and
    the western basin, with most of the mapped area, is lost.) The result must be within 3 % of the step 1 domain's 5.146 km2
    and cover at least 95 % of it and of the mapped area, else the script stops.
  - 12 m blocks: block means of the same 1 m surface at 12 m, filled and routed (a21_common.coarse_grid), slope up the
    largest-area donor over one block (a21_common.donor_slope), area x slope^2 with its upstream maximum
    (a21_common.head_statistic_coarse): Addendum 21's construction, on the step 1 box.
  - Seeds: the largest-area 1 m cell of the step 1 domain in each start block, mapped to the 4 m cell that holds it.
  Scoring (directive 3.2; both sites)
  - Ground: at TTV the study-area cells of the domain (as Addenda 46 and 47; held and channel cells included); at Coos Bay
    every domain cell that is not held (channel cells included; "held" = the outlets and any cell held for want of a
    4-connected path to an outlet).
  - Local misfit: each surface minus its own normalised Gaussian mean (sigma 50 m = 12.5 cells; cells outside the domain carry
    no weight), model minus lidar, squared, averaged over the ground (a47_local.py's local error). Widths 30 and 80 m: the same.
  - All elevations: mean of (model - lidar)^2 over the ground. The lidar is the grid's filled 4 m surface.
  - Best value: parabola through the lowest misfit and its two solved neighbours in ln(threshold), kept between them; at an end
    of the solved thresholds the best value is that threshold (a46_common.best_threshold).
  - Draws: 200 m squares on the grid's lattice, 2,000 draws with replacement, numpy default_rng(48), one set of draws per
    site used for every threshold, case, score and width. Interval: 2.5th to 97.5th percentile of the draws' best value.
  - "Worse": misfit at least 10 % above the lowest, and the 95 % interval of (misfit at the named threshold minus misfit at
    the threshold that is lowest in the full data), over the same draws, excludes zero (Addendum 47's difference interval).
  - Starts: channel cells that no channel cell drains into, after the minimum area, on the ground. Start area and slope: the
    12 m block that holds the cell (its area; its slope up the largest-area donor).
  - Relief: highest minus lowest ground cell. Hillslope gradient: median of the centred-difference gradient on the 4 m
    surface over a fixed set of cells, the ground cells that are not channel, held, or next to either (4 neighbours) in the
    densest ladder network of the site's main case and have four domain neighbours. (Not the 1 m scorecard measure of
    Addendum 46: Coos Bay has no 1 m model grid.)
  - Same test: two neighbouring thresholds whose networks differ by under 2 % (cells in one and not the other / cells of the
    larger).
  - Votes (report only; a47_local.py Part 2 at 4 m): connected groups (8 neighbours) of channel cells added at each step down;
    groups under 12 m of channel length (3 cells) dropped; ground within 50 m, nearest group; the vote is the change in mean
    squared local error there. Pooled, fixed before any result: the steps at or below the lower field limit (higher threshold
    <= 440 m2 at TTV as in Addendum 47, <= 300 m2 at Coos Bay) and those above the upper part (lower threshold >= 1,400 m2 at
    TTV, >= 2,000 m2 at Coos Bay).
  Solving (directive 3.1)
  - Every threshold first by Addendum 46's route (linear solve, ladder in S_c: first rung 1.5 x the largest linear gradient,
    12 equal steps in log S_c, failed step halved up to 4 times, Newton cap 60). A threshold that fails is then solved by
    Addendum 47's lifting route from the accepted surface of the next higher threshold (a47_solve.lift, unchanged: 10 steps,
    4 halvings, time-step finish). a47_solve's functions are called with A47_RUN pointed at this run directory, so that they
    write here and never in Addendum 47's.
  - Route check, once per site that uses the lifting route: the lowest threshold accepted by the ladder whose next higher
    threshold is also accepted is solved again by the lifting route; root mean square difference at most 0.01 m.
  - Accepted: Newton converged; or relative residual <= 1e-5 and |mass-balance error| <= 1e-4 (flagged). Otherwise failed:
    untested, left out of every fit, no value filled in.
  Cost
  - Every process writes elapsed seconds x billed CPUs to <run>/ledger/. No solve starts once the sum is at 40 core-h.
"""
from __future__ import annotations

import glob
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("A46_RUN", "20261230T230836Z_a46_ttv_fit_threshold")
os.environ.setdefault("CB1_RUN", "20261230T202131Z_cb1_coos_bay_steepness")
import a46_common as c46  # noqa: E402
from a23_common import RESULTS_ROOT, SCRATCH, dump, json_ready, load_json, slurm_record  # noqa: E402

REPO = c46.REPO
DIRECTIVE = "reports/directives/2027-01-01_v2_addendum_48_coos_bay_recover_field_threshold.md"
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a48")
JOB_DIR = os.path.join(SCRATCH, "lemcvt_jobs", "a48")
HEADS_CSV = os.path.join(REPO, "reports", "directives", "coos_bay_heads_md1988_fig1a_digitized.csv")
CB1_DIR = os.path.join(RESULTS_ROOT, os.environ["CB1_RUN"])
CB1_FULL_FILLED = os.path.join(SCRATCH, "cb1", "grid", "CB_1m_tin_filled.tif")
CB1_FULL_BOX = (407300.0, 4810400.0, 412300.0, 4815400.0)      # x0, y0, x1, y1 of the step 1 box (EPSG:3717)

DX = 4
B12 = c46.B12
M = c46.M

# ----------------------------------------------------------------------------- directive 1
CB_U = 1.0e-4
CB_D = 0.0016
CB_SC = 1.25
CB_KS_EXPECT = 7.05
CB_A_MIN_EXPECT, CB_A_MIN_TOL = 189.0, 2.0
CASES: dict[str, dict[str, Any]] = {
    "TTV": {"site": "TTV", "plain": "Tennessee Valley, case A"},
    "CB": {"site": "CB", "plain": "Coos Bay"},
    "CBS1": {"site": "CB", "plain": "Coos Bay, S1: D/U 22.5 m with S_c 1.35"},
    "CBS2": {"site": "CB", "plain": "Coos Bay, S2: k_s from channels of at least 1e5 m2"},
}
SITE_PLAIN = {"TTV": "Tennessee Valley", "CB": "Coos Bay"}

# ----------------------------------------------------------------------------- directive 2, 3.1, 3.3
LADDER = {
    "TTV": (200.0, 300.0, 440.0, 650.0, 950.0, 1400.0, 2000.0, 3000.0, 4400.0, 6500.0),
    "CB": (100.0, 140.0, 200.0, 300.0, 440.0, 650.0, 950.0, 1400.0, 2000.0, 3000.0, 4400.0, 6500.0),
    "CBS1": (200.0, 300.0, 440.0, 650.0, 950.0, 1400.0, 2000.0, 3000.0),
    "CBS2": (200.0, 300.0, 440.0, 650.0, 950.0, 1400.0, 2000.0, 3000.0),
}
SAME_NETWORK_SHARE = 0.02
CHECK_RMS_M = 0.01
OLD_STEPS, OLD_HALVINGS = c46.N_GEOMETRIC, c46.MAX_HALVINGS        # 12, 4

# ----------------------------------------------------------------------------- directive 2 (the 4 m test), 3.2, 5
TTV_1M = {"local": 754.0, "all": 1023.0}
PARTA_FACTOR = 1.5
PARTA_RANGE = {"local": (503.0, 1131.0), "all": (682.0, 1535.0)}
PARTA_HIGH, PARTA_LOW = 4400.0, 300.0
WORSE = 0.10
SIGMA_M = 50.0
SIGMAS_REPORT = (30.0, 80.0)
SQUARE_M = 200.0
N_BOOT = 2000
SEED = 48
FIELD_RANGE = {"TTV": (500.0, 4000.0), "CB": (300.0, 2000.0)}
FIELD_MEDIAN = {"TTV": 1500.0, "CB": 923.0}
VOTE_MIN_LENGTH_M = 12.0
VOTE_GROUND_M = 50.0
VOTE_LOW_MAX_HI = {"TTV": 440.0, "CB": 300.0}
VOTE_HIGH_MIN_LO = {"TTV": 1400.0, "CB": 2000.0}
SCORES = ("local", "all")

# ----------------------------------------------------------------------------- directive 4
GUARD_CORE_H = 40.0


def run_dir() -> str:
    rid = os.environ.get("A48_RUN")
    if not rid:
        raise SystemExit("A48_RUN is not set")
    p = os.path.join(RESULTS_ROOT, rid)
    os.makedirs(p, exist_ok=True)
    return p


def out_path(*parts: str) -> str:
    p = os.path.join(run_dir(), *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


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
        tmp = self.path + ".tmp"
        dump({"tag": self.tag, "core_s": (time.time() - self.t0) * self.cpus, "cpus": self.cpus, "job": os.environ.get("SLURM_JOB_ID")}, tmp)
        os.replace(tmp, self.path)

    def used(self) -> float:
        self.tick()
        return ledger_total()


def ledger_total() -> float:
    tot = 0.0
    for p in glob.glob(os.path.join(run_dir(), "ledger", "*.json")):
        for _try in range(5):
            try:
                tot += float(load_json(p)["core_s"])
                break
            except (ValueError, OSError):
                time.sleep(0.2)
    return tot / 3600.0


# ----------------------------------------------------------------------------- values, keys

def cb_ks(a_c: int) -> float:
    return float(load_json(os.path.join(CB1_DIR, "ks_tin", "ks_CB.json"))["ks_a23_estimator"][str(a_c)]["ks"])


def case_values(case: str) -> dict[str, Any]:
    """U, m, D, k_s, K, S_c and the minimum channel area of one case."""
    if case == "TTV":
        v = c46.case_values("main")
        assert abs(v["ks"] - 4.859) < 5e-4 and abs(v["A_min"] - 721.0) <= 2.0 and v["S_c"] == 0.554, v
        return v | {"case": case}
    ks_main = cb_ks(1000)
    assert abs(ks_main - CB_KS_EXPECT) < 5e-3, ks_main
    U, D, S_c, ks = CB_U, CB_D, CB_SC, ks_main
    if case == "CBS1":
        D, S_c = 22.5 * CB_U, 1.35
    elif case == "CBS2":
        ks = cb_ks(100000)
    else:
        assert case == "CB", case
    a_min = (ks / S_c) ** (1.0 / M)
    if case == "CB":
        assert abs(a_min - CB_A_MIN_EXPECT) <= CB_A_MIN_TOL, a_min
        assert abs(D / U - 16.0) < 1e-9
    return {"case": case, "U": U, "m": M, "D": float(D), "ks": float(ks), "K0": U / ks, "S_c": float(S_c), "A_min": float(a_min)}


def site_of(case: str) -> str:
    return CASES[case]["site"]


def key_of(case: str, thr: float) -> str:
    return f"{case}_T{thr:g}"


def thresholds_of(case: str) -> list[float]:
    """The directive's ladder plus the thresholds added around the lowest local misfit (a48_fit.py --refine; Coos Bay main case)."""
    t = list(LADDER[case])
    p = os.path.join(run_dir(), "fit", f"refine_{case}.json")
    if os.path.exists(p):
        t += [float(x) for x in load_json(p)["added"]]
    return sorted(set(t))


# ----------------------------------------------------------------------------- grids

def _bits(z: Any, k: str, shape: tuple[int, int]) -> np.ndarray:
    return np.unpackbits(z[k])[: shape[0] * shape[1]].reshape(shape).astype(bool)


def load_site(site: str) -> dict[str, Any]:
    """{"G": the 4 m grid (with "fixed", "valid", "score": the scored ground), "dom1": the 1 m domain record that the seeds are
    picked on, "g12": the 12 m blocks (A, S1, M_a2, Mdon_a2)}."""
    if site == "TTV":
        G = c46.load_grid(DX)
        G["score"] = G["poly"] & G["valid"]
        return {"G": G, "dom1": c46.load_grid(1)["a23"], "g12": c46.grid12()}
    assert site == "CB", site
    z = np.load(os.path.join(run_dir(), "grids", "CB_dx4.npz"))
    rec = load_json(os.path.join(run_dir(), "grids", "CB_dx4.json"))
    shape = tuple(z["Z"].shape)
    domain = _bits(z, "domain_bits", shape)
    fixed = _bits(z, "fixed_bits", shape)
    G: dict[str, Any] = {"dx": float(DX), "Z": z["Z"].astype(float), "A": z["A"].astype(float), "FD": z["FD"].astype(np.uint8), "domain": domain, "valid": domain, "poly": domain.copy(),
                         "outlets": fixed, "fixed": fixed, "outlets_true": _bits(z, "outlets_bits", shape), "x0": float(rec["box"]["x0"]), "y1": float(rec["box"]["y1"]), "rec": rec, "shape": shape,
                         "full_r0": int(rec["box"]["full_rows_b"][0]), "full_c0": int(rec["box"]["full_cols_b"][0])}
    assert (np.isfinite(G["A"]) == domain).all() and (np.isfinite(G["Z"]) == domain).all()
    G["score"] = domain & ~fixed
    d1 = np.load(os.path.join(CB1_DIR, "domain", "domain_tin.npz"))
    s1 = tuple(d1["Z"].shape)
    dm1 = _bits(d1, "domain_bits", s1)
    r0 = int(round(CB1_FULL_BOX[3] - float(d1["y1"])))
    c0 = int(round(float(d1["x0"]) - CB1_FULL_BOX[0]))
    dom1 = {"shape": s1, "A": np.where(dm1, d1["A"].astype(float), np.nan), "rec": {"box": {"full_rows": [r0, r0 + s1[0]], "full_cols": [c0, c0 + s1[1]]}}}
    g = np.load(os.path.join(run_dir(), "grids", "CB_grid12.npz"))
    return {"G": G, "dom1": dom1, "g12": {k: g[k] for k in ("A", "FD", "S1", "M_a2", "Mdon_a2")}}


def network(S: dict[str, Any], case: str, thr: float) -> dict[str, Any]:
    """The channel mask of one threshold of one case (cached in <run>/networks/<key>.npz and .json; a46_common.build_network)."""
    key = key_of(case, thr)
    pz, pj = out_path("networks", f"{key}.npz"), out_path("networks", f"{key}.json")
    G = S["G"]
    shape = G["Z"].shape
    if os.path.exists(pz) and os.path.exists(pj):
        return {"net": np.unpackbits(np.load(pz)["net"])[: shape[0] * shape[1]].reshape(shape).astype(bool), "rec": load_json(pj)}
    v = case_values(case)
    N = c46.build_network(G, S["dom1"], S["g12"], "v2", thr, v["A_min"])
    ti = N["tops_in"]
    nx = shape[1]
    d = int(G["dx"])
    fr = (G["full_r0"] + ti // nx) * d + d // 2
    fc = (G["full_c0"] + ti % nx) * d + d // 2
    s12 = S["g12"]["S1"][fr // B12, fc // B12].astype(float)
    s12 = s12[np.isfinite(s12)]
    rec = N["rec"] | {"case": case, "S_start": float(np.median(s12)) if s12.size else None, "n_channel_ground": int((N["net"] & G["score"]).sum())}
    tmp = f"{pz}.{os.getpid()}.tmp.npz"                       # written whole, then renamed: two jobs may build the same network
    np.savez_compressed(tmp, net=np.packbits(N["net"]))
    os.replace(tmp, pz)
    tmpj = f"{pj}.{os.getpid()}.tmp"
    dump(json_ready(rec), tmpj)
    os.replace(tmpj, pj)
    return {"net": N["net"], "rec": rec}


def surface_path(case: str, thr: float) -> str | None:
    p = os.path.join(run_dir(), "surfaces", f"{key_of(case, thr)}_nl.npz")
    return p if os.path.exists(p) else None


def solve_record(case: str, thr: float) -> dict[str, Any] | None:
    p = os.path.join(run_dir(), "solve", f"{key_of(case, thr)}.json")
    return load_json(p) if os.path.exists(p) else None


def accepted(case: str) -> list[float]:
    """The thresholds of a case with an accepted surface, ascending."""
    return [t for t in thresholds_of(case) if (solve_record(case, t) or {}).get("status") == "done" and surface_path(case, t)]


verdict = c46.verdict
best_threshold = c46.best_threshold
_ = (json_ready, slurm_record, dump)
