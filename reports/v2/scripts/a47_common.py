#!/usr/bin/env python3
"""Addendum 47 (Tennessee Valley: does the topography alone recover the channel threshold measured in the field?): shared
constants and helpers for the a47_* scripts. Directive `reports/directives/2026-12-31_v2_addendum_47_ttv_recover_field_threshold.md`;
its section 1 values, section 3 rules and section 5 readings are constants here, fixed before any result. No package code and
no earlier file is changed; earlier run directories are read only. No a47 script reads a mapped head, a pick, a path to a head,
a hollow polygon, or the `channels` / `channel_heads` layers of `md1989_fig3.gpkg`.

The model is Addendum 46's version 2 (a46_common's docstring): the package's partitioned model with nonlinear creep in flux
form, tangent clip, Newton, on the Addendum 23 domain at 1 m; channel cells carry k_s A^-m integrated up from the held outlets;
the network of a threshold is every cell at or downstream of the start blocks of area x slope^2 on the 12 m blocks, less the
cells under the minimum area. a46_common's functions are imported and called, not copied.

Choices made in applying the directive (all listed in the report's appendix):
  Cases (directive 1)
  - Case A is Addendum 46's "main" case (k_s 4.859088 from the Addendum 23 domain record, K = U / k_s, A_min 721 m2). Case B is
    its "S3" values (k_s 3.95, K = U / 3.95, A_min 385 m2), here on the 1 m grid with area x slope^2. U, m, D, S_c as Addendum 46.
  - Case A surfaces of Addendum 46 (650 to 6,500 m2 and its four added thresholds 738, 837, 1,081, 1,230) are reused as stored.
  Part A (directive 2)
  - Sources: every channel cell of the network and every held outlet cell, at its model elevation (the channel profile
    integrated up from the outlets). Paths: 8 neighbours over the domain cells, step length 1 or sqrt(2) m, cost S_c x length.
    A channel cell breaks the rule if the lowest cost reaching it is more than 1e-6 m under its own elevation. Its partner is
    the source its lowest-cost path starts from; the pair's distance is the straight-line distance between the two cells.
    The excess height is the cell's elevation minus that lowest cost.
  Solving (directive 3.2)
  - "old": Addendum 46's route unchanged (linear solve, first rung 1.5 x the largest gradient, 12 equal steps in log S_c, a
    failed step halved up to 4 times, Newton cap 60). Used for the check at 950 m2 and for case B from 650 m2 up.
  - Route 1, "neighbour": one Newton solve at S_c 0.554 (cap 60) from the accepted surface of the next higher threshold; the
    package sets the new channel cells to their profile elevations. On failure a threshold is inserted halfway in log between
    the start and the target, up to 3 insertions per target; an inserted threshold that solves is a solved threshold like any
    other (it is scored and listed as "inserted").
  - Route 2, "march": the same start; implicit Euler steps of dz/dt = U + div(q), one Newton step each (matrix J - I/dt), the
    step growing as the residual falls (dt = 1,000 yr x first residual / current residual, at most x 4 per step; a step whose
    residual is not finite or grows more than 10-fold is repeated with the base quartered). When the relative residual is
    under 1e-4 the package's own Newton solve (no time term) is run from the marched surface; if it converges, that is the
    surface. If not, the march goes on from the marched surface to a residual 10 times lower and Newton is tried again, down
    to 1e-8 (or 200 steps, or dt over 1e12 yr), where the last Newton try's outcome is the verdict by the unchanged rule.
  - Route 3, "fine": the old route with 24 steps in log S_c and up to 6 halvings. Never run: the lifting route worked.
  - "lift" (Steve's notes of 2026-12-31 on the interim report; the route kept for every threshold below 650 m2): from the
    accepted surface of the next higher threshold at S_c 0.554, the channel cells of the new network are moved to their
    target heights in 10 equal steps with a steady solve at each; a failed step is halved up to 4 times. An in-between step
    passes on at a relative residual <= 1e-3 and a last Newton update <= 5 m. The final step is the package's own solve and
    is judged by the unchanged acceptance rule; if it stalls at a residual <= 1e-3 it is finished with time steps as in
    route 2 (first step 1 yr). A threshold that only gets near a solution keeps that surface, labelled "not accepted"
    (report only, untested). The surface at every kept step is saved. Routes 1 and 2 failed at 1 m and are recorded as such.
  - Case B at 200 m2: the steady solve after 23 time steps met the acceptance rule as flagged; the time steps after it
    stalled, the job was cancelled and a47_register_flagged.py registered that surface (nothing is solved there).
  Report-only checks asked for by Steve on 2027-01-01, each chosen after seeing results (R-1 to R-3 do not change):
  a47_fit.py --low-check, a47_state_check.py, a47_outside.py, a47_map_figs.py, a47_map_low_figs.py, a47_road_part1.py,
  a47_local.py. Their notes are in reports/v2/20270101T*.
  - Accepted: Newton converged; or relative residual <= 1e-5 and |mass-balance error| <= 1e-4 (flagged). Otherwise failed:
    the threshold is untested, is left out of every fit and no value is filled in.
  Scores (directive 3.3)
  - Main: mean over the study-area cells of the domain of (model - lidar)^2 (Addendum 46's main misfit; the stored Addendum 46
    values are reproduced as a check). Second: main minus (mean of model - lidar)^2 over the same cells.
  - Starts, median start area, relief and hillslope gradient over the lidar's: as Addendum 46.
  - Best value: parabola through the lowest misfit and its two solved neighbours in ln(threshold), kept between them; at an end
    of the solved thresholds the best value is that threshold (a46_common.best_threshold).
  - Draws: 200 m squares on the domain lattice, 2,000 draws with replacement, numpy default_rng(46), one set of draws used for
    every threshold, both cases and both scores. Interval: 2.5th to 97.5th percentile of the draws' best value.
  - Good-fit range: around the lowest solved misfit, the thresholds where the misfit, interpolated linearly in ln(threshold)
    between solved thresholds, is at most 1.10 x the lowest; a side that reaches the last solved threshold without crossing is
    reported as open there. A failed threshold between two solved ones is interpolated across and named.
  - Difference intervals (R-2, R-3): per draw, misfit at the named threshold minus misfit at the threshold that is lowest in
    the full data (a fixed threshold, not each draw's own lowest, which would make the difference non-negative by construction).
  Cost
  - Every process writes elapsed seconds x billed CPUs to <run>/ledger/. No solve starts once the sum is at 130 core-h.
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
import a46_common as c46  # noqa: E402
from a23_common import RESULTS_ROOT, SCRATCH, dump, json_ready, load_json, slurm_record  # noqa: E402

REPO = c46.REPO
DIRECTIVE = "reports/directives/2026-12-31_v2_addendum_47_ttv_recover_field_threshold.md"
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a47")
JOB_DIR = os.path.join(SCRATCH, "lemcvt_jobs", "a47")
A46_DIR = os.path.join(RESULTS_ROOT, os.environ["A46_RUN"])

# ----------------------------------------------------------------------------- directive 1
S_C = c46.S_C_MAIN                     # 0.554
CASE46 = {"A": "main", "B": "S3"}      # the Addendum 46 case that holds each case's values
CASE_LABEL = {"A": "steepness from all channels", "B": "steepness from large channels only"}
KS_EXPECT = {"A": 4.859, "B": 3.95}
A_MIN_EXPECT = {"A": 721.0, "B": 385.0}

# ----------------------------------------------------------------------------- directive 3.1
A_NEW = (550.0, 440.0, 360.0, 300.0, 250.0, 200.0)
A_REUSED = (650.0, 738.0, 837.0, 950.0, 1081.0, 1230.0, 1400.0, 2000.0, 3000.0, 4400.0, 6500.0)
B_LADDER = (200.0, 300.0, 440.0, 650.0, 950.0, 1400.0, 2000.0, 3000.0, 4400.0, 6500.0)
B_TOP_EXTRA = (9500.0, 14000.0)

# ----------------------------------------------------------------------------- directive 3.2
NEWTON_CAP = c46.NEWTON_CAP            # 60
MAX_INSERTS = 3
FINE_STEPS, FINE_HALVINGS = 24, 6
OLD_STEPS, OLD_HALVINGS = c46.N_GEOMETRIC, c46.MAX_HALVINGS    # 12, 4
MARCH_DT0_YR = 1.0e3
MARCH_GROW_MAX = 4.0
MARCH_REJECT_FACTOR = 10.0
MARCH_MAX_STEPS = 200
MARCH_TRY_REL = 1e-4
MARCH_DONE_REL = 1e-8
MARCH_DONE_DT = 1e12
CHECK_RMS_M = 0.01

# ----------------------------------------------------------------------------- directive 3.3, 5
SQUARE_M = c46.SQUARE_M
N_BOOT = c46.N_BOOT
SEED = c46.SEED
GOOD_FIT = 0.10
MD_RANGE = (500.0, 4000.0)
MD89 = {"n": 63, "median": 1500.0, "q25": 1052.0, "q75": 2184.0, "min": 590.0, "max": 3481.0}
PARTA_TOL_M = 1e-6
PARTA_BINS_M = (5.0, 12.0)

# ----------------------------------------------------------------------------- directive 4
GUARD_CORE_H = 130.0
GUARD_START_CORE_H = float(os.environ.get("A47_GUARD_START", str(GUARD_CORE_H)))


def run_dir() -> str:
    rid = os.environ.get("A47_RUN")
    if not rid:
        raise SystemExit("A47_RUN is not set")
    p = os.path.join(RESULTS_ROOT, rid)
    os.makedirs(p, exist_ok=True)
    return p


def out_path(*parts: str) -> str:
    p = os.path.join(run_dir(), *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def p46(*parts: str) -> str:
    return os.path.join(A46_DIR, *parts)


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
        tot = 0.0
        for p in glob.glob(os.path.join(os.path.dirname(self.path), "*.json")):
            for _try in range(5):
                try:
                    tot += float(load_json(p)["core_s"])
                    break
                except (ValueError, OSError):
                    time.sleep(0.2)
        return tot / 3600.0


def ledger_total() -> float:
    tot = 0.0
    for p in glob.glob(os.path.join(run_dir(), "ledger", "*.json")):
        tot += float(load_json(p)["core_s"])
    return tot / 3600.0


# ----------------------------------------------------------------------------- values, keys, networks

def case_values(case: str) -> dict[str, Any]:
    v = c46.case_values(CASE46[case])
    assert abs(v["ks"] - KS_EXPECT[case]) < 5e-4 and abs(v["A_min"] - A_MIN_EXPECT[case]) <= 2.0 and v["S_c"] == S_C, v
    return v | {"case": case}


def key_of(case: str, thr: float) -> str:
    return f"{case}_T{thr:g}"


def key46(thr: float) -> str:
    return c46.key_of("v2", 1, "main", thr)


def extra_thresholds(case: str) -> dict[float, str]:
    """Thresholds beyond the directive's lists: {threshold: 'added' (around the lowest misfit, 3.1) | 'inserted' (route 1)}."""
    out: dict[float, str] = {}
    for p in sorted(glob.glob(os.path.join(run_dir(), "extra", f"{case}_T*.json"))):
        r = load_json(p)
        out[float(r["threshold"])] = r["kind"]
    return out


def add_extra(case: str, thr: float, kind: str, why: str) -> None:
    p = out_path("extra", f"{key_of(case, thr)}.json")
    if not os.path.exists(p):
        dump({"case": case, "threshold": float(thr), "kind": kind, "why": why, "time": stamp()}, p)


def thresholds_of(case: str) -> list[float]:
    """Every threshold of a case: the directive's, Addendum 46's (case A), and the ones added or inserted here."""
    t = list(A_NEW + A_REUSED) if case == "A" else list(B_LADDER)
    t += list(extra_thresholds(case))
    return sorted(set(t))


def is_reused(case: str, thr: float) -> bool:
    return case == "A" and thr in A_REUSED


def network(G: dict[str, Any], g12: dict[str, np.ndarray], case: str, thr: float) -> dict[str, Any]:
    """The channel mask of one threshold (cached in <run>/networks/<key>.npz and .json; a46_common.build_network)."""
    key = key_of(case, thr)
    pz, pj = out_path("networks", f"{key}.npz"), out_path("networks", f"{key}.json")
    shape = G["Z"].shape
    if os.path.exists(pz) and os.path.exists(pj):
        net = np.unpackbits(np.load(pz)["net"])[: shape[0] * shape[1]].reshape(shape).astype(bool)
        return {"net": net, "rec": load_json(pj)}
    v = case_values(case)
    dom1 = G["a23"] if "a23" in G else c46.load_grid(1)["a23"]              # the 4 m grid (code test only) has no 1 m domain record
    N = c46.build_network(G, dom1, g12, "v2", thr, v["A_min"])
    if case == "A" and int(G["dx"]) == 1:
        z = np.load(p46("networks", "v2_dx1_main.npz"))
        if f"T{thr:g}" in z.files:                                          # Addendum 46 built this network: it must be the same
            old = np.unpackbits(z[f"T{thr:g}"])[: shape[0] * shape[1]].reshape(shape).astype(bool)
            assert (old == N["net"]).all(), f"network of {key} differs from Addendum 46's"
    tmp = pz + ".tmp.npz"
    np.savez_compressed(tmp, net=np.packbits(N["net"]))
    os.replace(tmp, pz)
    dump(json_ready(N["rec"] | {"case": case}), pj)
    return {"net": N["net"], "rec": N["rec"]}


def surface_path(case: str, thr: float, kind: str = "nl") -> str | None:
    """The accepted surface of a threshold: this run's, or Addendum 46's for the reused case A thresholds. None if there is none."""
    if is_reused(case, thr):
        p = p46("surfaces", f"{key46(thr)}_{kind}.npz")
        return p if os.path.exists(p) else None
    p = os.path.join(run_dir(), "surfaces", f"{key_of(case, thr)}_{kind}.npz")
    return p if os.path.exists(p) else None


def solve_record(case: str, thr: float) -> dict[str, Any] | None:
    p = p46("solve", f"{key46(thr)}.json") if is_reused(case, thr) else os.path.join(run_dir(), "solve", f"{key_of(case, thr)}.json")
    return load_json(p) if os.path.exists(p) else None


verdict = c46.verdict
best_threshold = c46.best_threshold
_ = (json_ready, slurm_record, dump)
