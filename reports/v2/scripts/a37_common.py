#!/usr/bin/env python3
"""Addendum 37 (Tennessee Valley: Hergarten's (2020) rescaling with nonlinear creep): shared constants and helpers for the a37_*
scripts. Directive `reports/directives/2026-12-14T1045PST_v2_addendum_37_ttv_hergarten_nonlinear_creep.md`; its section 0.2 values,
section 1.2 rules and section 5 readings are constants here, fixed before any result. No package code and no earlier addendum's file
is changed; the Addendum 36 run directory, the Addendum 23 domain and the Addendum 26 grids are read only.

The new model is the steady state, on every cell that is not a held outlet, of

    0 = U + div( D grad z / (1 - (|grad z| / S_c)^2) ) - cK_i (z_i - z_recv(i)) / dL_i,
    cK_i = K0 A_i^m sqrt(2 A_c) / d  where A_i >= A_c,  0 elsewhere

(Addendum 36's A5 with the creep law changed and nothing else). Grids, D8 receivers and areas, held outlets and no-flux faces are
Addendum 36 Part A's (a36_common.load_grid, a36_common.Operators, a36_common.coefficients).

What section 1.1 found, and what is done about it (no package change):
  - The package's flux-form Newton solver (lemcvt.models.nonlinear_newton: HillslopeSystem, newton_solve) holds every channel cell
    at a fixed elevation; its system has no incision term on an unknown cell. So the split solver cannot be used as it is.
  - newton_solve itself only needs a system object with state() and jacobian(). IncisionSystem below is HillslopeSystem with the
    hillslope set = every valid cell that is not a held outlet, no fixed channel cells, and the linear incision operator
    diag(cK) M_adv0 (the package's AD advection stencil, a36_common.Operators) added to the matrix and the right-hand side. The
    incision term is linear in z, so the Jacobian is the package's Jacobian plus the same operator. The discrete creep operator,
    the slope stencil, the tangent clip, the line search and the stopping test are the package's, unchanged.
  - The three tests of directive 1.1 are in a37_tests.py.

Choices made in applying the directive (all listed in the report's appendix):
  - The linear start on each grid is Addendum 36's A5 solve made again in float64 (a36_common.Operators.solve, the same code); the
    stored Addendum 36 surface is float32 and is used only as a check on it.
  - Newton cap 60 iterations per continuation step (Addendum 32's cap); package tolerance: relative residual <= 1e-10 and largest
    update <= 1e-6 m.
  - Mass-balance error: (total incision + creep flux into the held cells) / (U x the area of the unknown cells) - 1. Incision at a
    cell is cK (z - z_recv) / dL x the cell area; the creep flux into the held cells is the package's flux_to_fixed.
  - Cells at the tangent clip: |grad z| / S_c > 0.99 at the package's cell-centre slope stencil. "Excluding" drops every cell with
    A >= A_c, every held cell, and their 4-neighbours (for the split control: the cells 4-adjacent to a channel or held cell, as
    Addenda 10 and 26).
  - The nonlinear split control is solved on net_C as it is on each grid, without the minimum-area rule, so that it matches
    Addendum 36's linear split control cell for cell (directive 1.3); the net_C cells under A_min are counted.
  - Added, not in the directive: NSmin, the same control on net_C less its cells with A < A_min (Addendum 32's minimum-area rule),
    because the directed control stopped at S_c 0.7 on the 8 m grid (the first grid run).
  - Paste a37-2 (14 December): the first ladder's stops are not results. The ladder now starts at 1.5 x the starting surface's largest
    gradient and steps geometrically to 0.50 (ladder2, with step halving in a37_solve.py); NSmin is the control and NS is dropped.
    The first-ladder records stay in <run>/solve/, the second ladder's are in <run>/solve2/.
  - Cost guard: every process writes its elapsed seconds x CPUs to <run>/ledger/; a continuation step starts only while the ledger's
    sum is under GUARD_START_CORE_H (below the directive's 40 so that the steps in flight in other jobs and the measures still fit).
  - Paste a37-3 (15 December): H5000 at 1 m is resumed under a new guard of 20 core-hours for that item alone. Its processes write to
    <run>/ledger_a37_3/ (a37_solve.py --item-guard 20 --ledger-sub ledger_a37_3); a solve starts only if the item's sum plus the wall
    time of the job's previous solve is under the guard, and the job's Slurm time limit (1 CPU) is the guard itself.
"""
from __future__ import annotations

import glob
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("A36_RUN", "20261211T181538Z_a36_ttv_published_AD_fixes")
from a23_common import RESULTS_ROOT, SCRATCH  # noqa: E402
from a36_common import (  # noqa: E402
    F2_AT_1M,
    F2_VARIATION,
    KS_A_MIN,
    SPACINGS,
    D,
    M,
    Operators,
    U,
    coefficients,
    dump,
    field_values,
    json_ready,
    load_grid,
    load_json,
    overlap,
    slurm_record,
    steepness,
)
from a36_common import out_path as a36_out  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DIRECTIVE = "reports/directives/2026-12-14T1045PST_v2_addendum_37_ttv_hergarten_nonlinear_creep.md"
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a37")
JOB_DIR = os.path.join(SCRATCH, "lemcvt_jobs", "a37")

# ----------------------------------------------------------------------------- section 0.2 and 1.2 (fixed before any result)
S_C = 0.50
LADDER = (2.0, 1.0, 0.7, 0.6, 0.55, 0.50)
SC_LINEAR = 1e12
A_MIN_EXPECT, A_MIN_TOL = 983.0, 5.0
NEWTON_CAP = 60
FLAG_MAX_REL_RESIDUAL = 1e-5
FLAG_MAX_MASS_ERROR = 1e-4
CLIP_CONVERGED_SHARE = 0.01
GUARD_CORE_H = 40.0
GUARD_START_CORE_H = 34.0
F5_TOL = 0.10
LIDAR_SPREAD = (0.92, 1.12)

# ----------------------------------------------------------------------------- paste a37-2 (the continuation fix)
SC0_FACTOR = 1.5               # the first rung: 1.5 x the largest |grad z| of the starting surface (all unknown cells)
N_GEOMETRIC = 12               # then 12 equal steps in log S_c down to 0.50 (13 solves with the first rung)
MAX_HALVINGS = 4               # a failed solve: half the step (in log S_c) and retry, up to 4 times
LINEAR_FROM_FACTOR = 16.0      # for halving the first step, the linear start counts as S_c = 16 x the first rung (D_eff within 0.2 % of D)
SOLVER_CHECK_MAX_ITER = 5      # "a few Newton steps"


def ladder2(max_slope: float) -> list[float]:
    s0 = SC0_FACTOR * float(max_slope)
    assert s0 > S_C, s0
    r = [float(s0 * (S_C / s0) ** (k / N_GEOMETRIC)) for k in range(N_GEOMETRIC + 1)]
    r[-1] = S_C
    return r


def slope_stats(s: np.ndarray, rj_hs: np.ndarray, ri_hs: np.ndarray, shape: tuple[int, int], unknown: np.ndarray, beside: np.ndarray) -> dict[str, Any]:
    """Largest |grad z| and its 99.9th percentile at the solver's own slope stencil: all unknown cells, and leaving out the channel
    and held cells and their 4-neighbours (the same exclusion as clip_shares)."""
    from scipy.ndimage import binary_dilation
    g = np.full(shape, np.nan)
    g[rj_hs, ri_hs] = s
    excl = binary_dilation(beside, structure=CROSS)
    out: dict[str, Any] = {}
    for lab, mk in (("all", unknown), ("excluding", unknown & ~excl)):
        v = g[mk]
        v = v[np.isfinite(v)]
        out[lab] = {"n": int(v.size), "max": float(v.max()), "p999": float(np.percentile(v, 99.9)), "median": float(np.median(v))}
    return out


MODELS: dict[str, dict[str, Any]] = {
    "H5000": {"kind": "hergarten", "A_c": 5000.0, "a36": "A5_5000", "plain": "Hergarten's fix with nonlinear creep, A_c = 5,000 m²", "role": "primary"},
    "H10000": {"kind": "hergarten", "A_c": 10000.0, "a36": "A5_10000", "plain": "Hergarten's fix with nonlinear creep, A_c = 10,000 m²", "role": "sensitivity"},
    # dropped by paste a37-2 (kept so that its first-ladder records can be read)
    "NS": {"kind": "split", "a36": "split", "plain": "Nonlinear split model on the lidar's network as it is (dropped)", "role": "dropped control"},
    # added after the 8 m run (not in the directive): NS stopped at S_c 0.7 there, so the same control with the minimum-area rule
    "NSmin": {"kind": "split", "a36": "split", "min_area": True, "plain": "Nonlinear split model on the lidar's network less its cells under A_min", "role": "control"},
}
REUSED = {"plain": "Plain AD", "A5_5000": "Hergarten's fix with linear diffusion, A_c = 5,000 m²", "A5_10000": "Hergarten's fix with linear diffusion, A_c = 10,000 m²",
          "split": "Linear split model on the lidar's network"}


def a37_run_dir() -> str:
    rid = os.environ.get("A37_RUN")
    if not rid:
        raise SystemExit("A37_RUN is not set")
    path = os.path.join(RESULTS_ROOT, rid)
    os.makedirs(path, exist_ok=True)
    return path


def out_path(*parts: str) -> str:
    p = os.path.join(a37_run_dir(), *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def a_min(ks: float) -> float:
    """The minimum channel area (k_s / S_c)^(1/m): below it the channel slope k_s A^-m is above S_c."""
    am = (ks / S_C) ** (1.0 / M)
    assert abs(am - A_MIN_EXPECT) < A_MIN_TOL, am
    return float(am)


# ----------------------------------------------------------------------------- the cost guard

class Ledger:
    """Elapsed seconds x CPUs of this process, rewritten at every call of tick(); used() sums every process's file."""

    def __init__(self, tag: str, sub: str = "ledger"):
        self.t0 = time.time()
        # the CPUs Slurm bills (a 32 GB request on serc is given 2), not the 1 the process uses (paste a37-2: sacct is the measure)
        self.cpus = int((os.environ.get("SLURM_JOB_CPUS_PER_NODE") or os.environ.get("SLURM_CPUS_PER_TASK") or "1").split("(")[0].split(",")[0])
        job = os.environ.get("SLURM_JOB_ID", f"login{os.getpid()}")
        self.path = out_path(sub, f"{job}_{tag}_{os.getpid()}.json")
        self.tag = tag
        self.tick()

    def tick(self) -> None:
        dump({"tag": self.tag, "core_s": (time.time() - self.t0) * self.cpus, "cpus": self.cpus, "job": os.environ.get("SLURM_JOB_ID")}, self.path)

    def used(self) -> float:
        self.tick()
        return sum(float(load_json(p)["core_s"]) for p in glob.glob(os.path.join(os.path.dirname(self.path), "*.json"))) / 3600.0


# ----------------------------------------------------------------------------- the model

def build_model(G: dict[str, Any], K0: float, U_: float = U):
    """The package's nonlinear model object on one grid (its grid data, slope stencil and, for the split control, its solver)."""
    from lemcvt.models.partitioned_nonlinear import partitioned_threshold_model_nonlinear
    return partitioned_threshold_model_nonlinear(G["Z"], G["A"], G["FD"], float(G["dx"]), M, U_, K0, outlets=G["fixed"], noflux_outside=True)


def make_incision_system(f, M_adv0, cK_flat: np.ndarray, D_: float, S_c: float, U_: float):
    """HillslopeSystem (flux form, tangent clip) over every valid cell that is not held, plus the linear incision operator."""
    from scipy.sparse import diags

    from lemcvt.models.common import _boundary_anchor
    from lemcvt.models.nonlinear_newton import HillslopeSystem

    class IncisionSystem(HillslopeSystem):
        def state(self, z_flat: np.ndarray) -> dict[str, Any]:
            st = super().state(z_flat)
            Mx = (st["M"] + self.Adv_hh).tocsr()
            b = st["b"] + self.b_adv
            F = Mx @ z_flat[self.hs] - b
            nb, nF = float(np.linalg.norm(b)), float(np.linalg.norm(F))
            st.update({"M": Mx, "b": b, "F": F, "normF": nF, "rel": nF / nb if nb > 0 else float("nan"), "max_abs_over_U": float(np.max(np.abs(F)) / abs(self.U))})
            return st

    gd = f.grid_data
    n = int(gd["n"])
    bc_inds, bc_vals, _k_out = _boundary_anchor(gd)
    bc_inds = np.asarray(bc_inds)
    hmask = np.ones(n, dtype=bool)
    hmask[bc_inds] = False
    hs = np.nonzero(hmask)[0]
    h2r = np.full(n, -1, dtype=int)
    h2r[hs] = np.arange(hs.size)
    cmask = np.zeros(n, dtype=bool)
    assert np.isfinite(cK_flat).all() and (cK_flat >= 0).all() and cK_flat.shape == (n,)
    system = IncisionSystem("flux", gd, hs, h2r, hmask, D_, S_c, bc_vals, cmask, bc_vals, U_, f.compute_slopes, clip="tangent")
    Adv = (diags(cK_flat) @ M_adv0).tocsr()                     # row i: -cK_i (z_i - z_recv(i)) / dL_i
    system.Adv = Adv
    system.Adv_hh = Adv[hs][:, hs].tocsr()
    zf = np.zeros(n)
    zf[bc_inds] = bc_vals[bc_inds]
    system.b_adv = -(Adv[hs] @ zf)
    system.bc_inds, system.bc_vals_all = bc_inds, bc_vals
    return system


def start_vector(system, z_flat: np.ndarray) -> np.ndarray:
    z = np.asarray(z_flat, dtype=float).copy()
    z[system.bc_inds] = system.bc_vals_all[system.bc_inds]
    return z


def mass_balance(system, z: np.ndarray, st: dict[str, Any]) -> dict[str, float]:
    """Total incision plus the creep flux into the held cells against U x the area of the unknown cells (m3/yr)."""
    from lemcvt.models.nonlinear_newton import flux_to_fixed
    gd = system.gd
    cell = float(gd["dx"] * gd["dy"])
    inc = -(system.Adv[system.hs] @ z)
    fx = flux_to_fixed(gd, system.hs, system.hmask, st["D_eff"], z, z, system.cmask, z)
    expected = system.U * system.hs.size * cell
    total = float(inc.sum() * cell + fx["total"])
    return {"incision_m3_yr": float(inc.sum() * cell), "creep_to_held_m3_yr": float(fx["total"]), "expected_m3_yr": float(expected), "rel_error": total / expected - 1.0,
            "n_incision_negative": int((inc < 0).sum()), "incision_share": float(inc.sum() * cell / expected)}


def verdict(converged: bool, rel_residual: float | None, mass_err: float | None) -> str:
    """Directive 1.2 (the Addendum 32 rule)."""
    if converged:
        return "accepted"
    ok = (rel_residual is not None and np.isfinite(rel_residual) and rel_residual <= FLAG_MAX_REL_RESIDUAL
          and mass_err is not None and np.isfinite(mass_err) and abs(mass_err) <= FLAG_MAX_MASS_ERROR)
    return "accepted_flagged" if ok else "failed"


def to_grid(gd: dict, z: np.ndarray, shape: tuple[int, int], fill: float = np.nan, dtype=float) -> np.ndarray:
    Zg = np.full(shape, fill, dtype=dtype)
    Zg[gd["rev_j"], gd["rev_i"]] = z
    return Zg


CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


def clip_shares(clipped_grid: np.ndarray, unknown: np.ndarray, beside: np.ndarray, poly: np.ndarray) -> dict[str, Any]:
    """Shares of the unknown cells at the clip: all cells, and leaving out `beside` (channel and held cells and their 4-neighbours)."""
    from scipy.ndimage import binary_dilation
    excl = binary_dilation(beside, structure=CROSS)
    keep = unknown & ~excl
    out: dict[str, Any] = {"n_unknown": int(unknown.sum()), "n_clipped": int((clipped_grid & unknown).sum()), "share_all": float((clipped_grid & unknown).sum() / max(int(unknown.sum()), 1)),
                           "n_unknown_excluding": int(keep.sum()), "n_clipped_excluding": int((clipped_grid & keep).sum()), "share_excluding": float((clipped_grid & keep).sum() / max(int(keep.sum()), 1))}
    kp = keep & poly
    out["share_excluding_study_area"] = float((clipped_grid & kp).sum() / max(int(kp.sum()), 1))
    return out


_ = (F2_AT_1M, F2_VARIATION, KS_A_MIN, SPACINGS, Operators, coefficients, field_values, json_ready, load_grid, overlap, slurm_record, steepness, a36_out)
