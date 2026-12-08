#!/usr/bin/env python3
"""Addendum 34 (Tennessee Valley: does the nonlinear split model recover D, and is the hillslope form transience?): shared constants
and helpers for the a34_* scripts. Directive `reports/directives/2026-12-07T1015PST_v2_addendum_34_ttv_free_D_and_transience.md`;
its section 1-2 rules and section 4 readings are constants here, fixed before any result. No package code is changed.

Choices made in applying the directive (every one is listed in the report's appendix):
  Part A
  - One evaluation = the Addendum 29 pilot's (`a29_pilot.evaluate`: Addendum 26's with the Newton cap as an argument), with D an
    argument. "Converged" is the package's Newton test (relative residual <= 1e-10 and largest update <= 1e-6 m).
  - The first solve at each D starts from the Addendum 26 A1 surface as stored (S_c 0.561321, D 0.0025; the network and K are
    unchanged, so there is nothing to carry). A solve that does not converge is recorded and the next starts from the last
    converged surface at that D (from the A1 surface while none has converged), as in the Addendum 29 pilot.
  - The check solve: the directive's ladder has 0.56, not 0.561321, so at D = 0.0025 one extra solve at S_c 0.561321 is made from
    the converged surface in hand after the 0.58 step (what the Addendum 29 pilot did). It is not on the ladder: no later solve
    starts from it and it is not a candidate for S_c,1% or S_c,best.
  - Shares at the limit ("at the limit" = slope above 0.99 S_c, where the tangent clip acts): (a) this addendum's rule, interior
    hillslope cells inside the M&D study area that are not valley floor (Addendum 32's L-2 measure; the floor is the 1605 report's,
    138,244 cells on the lidar with the lidar's network); (b) Addendum 26's rule, every interior hillslope cell of the domain.
    Interior = not 4-adjacent to a channel or outlet cell.
  - S_c,1% = the lowest ladder S_c with a Newton-converged solve and share (a) <= 1 %. S_c,best = the Newton-converged ladder solve
    with the lowest misfit. A D with no such solve has no entry.
  - "Within 5 % of the minimum": misfit <= 1.05 x the lowest misfit at S_c,1% over the ladder's D values; the range is the
    smallest and largest ladder D of the contiguous run around the best D that qualifies (no interpolation between ladder values).
  - Guard: before each solve the summed wall time of every Part A solve of every D so far (1 CPU each) is compared with 60
    core-hours; the K check counts toward the same total.
  - K check: at the best D and its S_c,1%, K / K0 stepped from 1.0 by 0.05 each way while the misfit falls (at least one step each
    way), each solve from the previous converged surface carried to the new channel elevations (Addendum 28's smooth correction,
    the start Addendum 27's K chain needed); the fitted K / K0 is the vertex of the parabola through the three lowest points.
  - D-1 is read on the ladder as written (factor <= 2 holds); a range that reaches the first or last ladder D is flagged open.
  Part B
  - 1D finite volume, 1 m cells, a no-flux face at the divide (x = 0) and the channel node at x = L held at the lowering base
    level; elevations are relative to the channel. Linear steady profile: z = U (L^2 - x^2) / (2 D). The transient is stepped with
    backward Euler at 100 yr steps (unconditionally stable; the step is 2e-4 of the slowest decay time at the shortest L).
    "Within 1 % of its new steady state": the largest |z - z_steady| over the profile <= 1 % of the new steady relief.
  - The nonlinear steady profile in closed form from q(x) = U x: S = (-D + sqrt(D^2 + 4 (U x / S_c)^2)) / (2 U x / S_c^2),
    integrated on the cell faces (no clip is needed in 1D: S < S_c everywhere).
  - RMS difference: over the nodes x = 0.5 ... L - 0.5 m of the two relief-normalised profiles (each divided by its own relief),
    as a share of relief (so of 1).
  - Lidar profiles (only if T-1 holds): Addendum 25's crest pixels inside the study area (crest_sets), the lidar's 1 m D8 to the
    first cell of the lidar's network (Addendum 23 mask); length = D8 path length; a road crossing = any path cell within the
    Addendum 23 road buffer. The median length of every kept profile (40 to 200 m, no road) is L.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("A27_RUN", "20261202T172144Z_a27_ttv_head_test")
os.environ.setdefault("A28_RUN", "20261203T010403Z_a28_ttv_hollow_bracket_test")
os.environ.setdefault("A29_RUN", "20261203T172250Z_a29_ttv_upper_hollow_threshold_nonlinear_pilot")
import a29_common  # noqa: E402,F401  (sets the earlier run-id defaults)
from a23_common import RESULTS_ROOT, SCRATCH  # noqa: E402
from a28_common import NSC_SC  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DIRECTIVE = "reports/directives/2026-12-07T1015PST_v2_addendum_34_ttv_free_D_and_transience.md"
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a34")
JOB_DIR = os.path.join(SCRATCH, "lemcvt_jobs", "a34")

# ----------------------------------------------------------------------------- Part A (section 1)
D_LADDER = (0.0010, 0.0015, 0.0020, 0.0025, 0.0030, 0.0035, 0.0040, 0.0050, 0.0065, 0.0080, 0.0100)
SC_LADDER = (1.00, 0.90, 0.80, 0.75, 0.70, 0.65, 0.62, 0.60, 0.58, 0.56, 0.54, 0.52, 0.50, 0.48, 0.45)
NEWTON_CAP = 60
D_FIELD = 0.0025
U_CHANNEL = 65e-6
U_RIDGE = 35e-6
CHECK_SC = NSC_SC                    # 0.561321
CHECK_AFTER_SC = 0.58
CHECK_SHARE = 0.0089                 # Addendum 26's rule at the check solve, to two figures in per cent
CHECK_MISFIT = 550.6
SHARE_RULE = 0.01
GUARD_CORE_H = 60.0
S_PER_NEWTON_ITER = 76.0             # Addenda 28, 29
WITHIN = 1.05
N0_EXPECT = 20995

# ----------------------------------------------------------------------------- Part B (section 2)
DX_1D = 1.0
DT_1D_YR = 100.0
SAVE_EVERY_YR = 5000.0
STEADY_TOL = 0.01
L_FACTORS = (0.5, 1.0, 2.0)
PROFILE_LEN_M = (40.0, 200.0)
N_PROFILES = 30
PROFILE_SEED = 34

# ----------------------------------------------------------------------------- readings (section 4)
D1_MAX_FACTOR = 2.0
D2_FACTOR = 1.5
D2_TARGETS = {"a": D_FIELD, "b": D_FIELD * U_CHANNEL / U_RIDGE}
T1_MIN_RMS = 0.02

OLD_C, NEW_C = "0.45", "#2166ac"


def run_dir() -> str:
    rid = os.environ.get("A34_RUN")
    if not rid:
        raise SystemExit("A34_RUN is not set")
    path = os.path.join(RESULTS_ROOT, rid)
    os.makedirs(path, exist_ok=True)
    return path


def out_path(*parts: str) -> str:
    p = os.path.join(run_dir(), *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def d_tag(D: float) -> str:
    return f"D{D:.4f}"


def sc_key(S_c: float) -> str:
    return f"{S_c:.6g}"


def nonlinear_steady_1d(L: float, D: float, S_c: float, U: float, dx: float = DX_1D) -> tuple[np.ndarray, np.ndarray]:
    """(x at the nodes 0.5 dx ... L - 0.5 dx and the channel node L, z above the channel) of the steady hillslope with flux
    D S / (1 - (S / S_c)^2) = U x. The slope is evaluated on the faces between nodes (and the half-cell to the channel)."""
    n = int(round(L / dx))
    xn = np.concatenate([(np.arange(n) + 0.5) * dx, [L]])
    xf = np.concatenate([np.arange(1, n) * dx, [L - 0.25 * dx]])       # faces between nodes; the last interval is half a cell
    q = U * np.concatenate([np.arange(1, n) * dx, [n * dx]])           # flux through each face = U x (area upslope of the face)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = q / S_c ** 2
        S = np.where(q > 0, (-D + np.sqrt(D * D + 4 * a * q)) / (2 * a), 0.0)
    step = np.concatenate([np.full(n - 1, dx), [0.5 * dx]])
    z = np.concatenate([np.cumsum((S * step)[::-1])[::-1], [0.0]])
    _ = xf
    return xn, z


def linear_steady_1d(L: float, D: float, U: float, dx: float = DX_1D) -> tuple[np.ndarray, np.ndarray]:
    """The same finite-volume steady profile with linear flux (discrete, so that the transient relaxes to it exactly)."""
    n = int(round(L / dx))
    xn = np.concatenate([(np.arange(n) + 0.5) * dx, [L]])
    S = U * np.arange(1, n + 1) * dx / D
    step = np.concatenate([np.full(n - 1, dx), [0.5 * dx]])
    z = np.concatenate([np.cumsum((S * step)[::-1])[::-1], [0.0]])
    return xn, z
