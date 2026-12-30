#!/usr/bin/env python3
"""Addendum 45 (Tennessee Valley: do creep and a channel threshold together predict where channels begin?): shared constants and
helpers for the a45_* scripts. Directive `reports/directives/2026-12-30_v2_addendum_45_ttv_what_sets_hillslope_length.md`; its
section 0.3 values, section 2 to 5 rules and section 6 readings are constants here, fixed before any result. Lidar and mapped
heads only: no landscape model, no solve. No earlier file is changed; earlier run directories are read only.

Choices made in applying the directive (all listed in the report's appendix):
  Grid and paths
  - The lidar's 12 m block grid and the 67 divide-to-head paths are those of Addendum 42 (a42_common.block_products, build_paths):
    D8 area A, the M&D-style slope S (a27_common.md_products, 10 m reach up the largest-area donor), T = A S^2 and its upstream
    maximum M. Distance is along the path through block centres, from the centre of the divide block; at and above the head it
    equals the block's longest upslope D8 distance L (a40c_measure.path_lengths).
  Part A blocks
  - Inside the study area: every 1 m cell of the block is in the Addendum 23 domain and in the M&D polygon.
  - Catchment above a head: the head block (Addendum 42's, the largest-area block of the 3 x 3 around the mapped point) and every
    block draining to it on the block grid's D8. Hollow polygon: any 1 m cell centre of the block inside any of Steve's 67 polygons.
  - Channel: every block at or downstream of a head block on the block grid's D8; "next to" = the 8 neighbours.
  - Road: any 1 m cell of the block within ROAD_BUFFER_M of a TIGER road line (the Addendum 23 road distance and the 10 m buffer
    it used for its hillslope and crest sets). The count with no buffer is reported beside it.
  - Planar: a / L with a = D-infinity area / block width (lemcvt.hydro.dinf on the filled block surface, the block's own cell
    included) and L the longest upslope D8 distance; kept where PLANAR[0] <= a / L <= PLANAR[1].
  - A block whose slope is not above 0 (a filled flat) cannot enter a log error; it is removed and counted.
  - Hillslope = the blocks that drain (block D8) to one channel link; a link runs from a head block or from a block below a
    junction of channel blocks to the next junction. A block that leaves the grid without meeting a channel is grouped by the block
    where it leaves.
  Part A fit
  - Predicted slope of steady creep at distance L: S = 2 q / (1 + sqrt(1 + 4 q^2 / S_c^2)), q = L U / D (the positive root of
    S / (1 - (S / S_c)^2) = q); linear: S = q.
  - S_c is searched on a grid of step SC_STEP from 0.3 to 3; the best value is the first grid value with the lowest median
    |ln(S observed / S predicted)|. "At an edge" = the first or the last grid value.
  - Bootstrap: N_BOOT draws of whole hillslopes with replacement (as many hillslopes as there are), numpy default_rng(SEED); the
    interval is the 2.5th to 97.5th percentile of the refitted S_c. The same draws serve A1, A3 and the report-only refit.
  - A3: D/U on DU_GRID (log spaced) and S_c on a step of SC_STEP_A3.
  - Added before any result, report only: A1 refitted with D/U = 38.5 m, for use beside the D/U sensitivity of Part B.
  Parts B and C
  - A rule's quantity is read at the path's nodes (block centres) and taken as linear between them. The predicted head is the
    first point where it reaches the constant; a value that is not a number counts as 0. Beyond the path's end (150 m of path
    below the head) the rule is "never reached" and takes the path's end.
  - The constant is the median of the quantity at the training heads' head blocks. For the creep predictions it is C = the median
    of the measured A S^2 (S <= 0 counted as 0) at the training heads; the quantity is A x (creep slope at that distance)^2.
  - Main split: N_SPLIT random halves (34 train, 33 test) from numpy default_rng(SEED). Spatial split: scipy.cluster.vq.kmeans2
    on the mapped heads' coordinates, k = 8, minit "++", seed SEED (scikit-learn is not in the environment).
  - Error of a head = its mean |ln(H predicted / H)| over the splits in which it was held out. "Median as a factor" = exp of the
    median over heads; "signed median" = exp of the median over heads of the mean ln(H predicted / H); meters = the median over
    heads of the mean |H predicted - H|.
  - Comparing two rules: the mean over heads of (error of rule a - error of rule b); interval from N_COMPARE draws of heads (main
    split) or of the 8 groups (spatial split) with replacement, default_rng(SEED), 2.5th to 97.5th percentile.
  - Flux sensitivity: A / W in place of L, with A the path's measured area at that point and W the width of Steve's hollow polygon
    at the head as Addendum 28 measured it (`bracket/field.json`, fill_width_m); hollows with W = 0 are left out of that row.
  - Added check: Spearman rank correlation of H with the path's drop over its first 48 m divided by 48 m (filled block surface,
    linear between block centres); N_SHUFFLE shuffles of H, two-sided.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("A28_RUN", "20261203T010403Z_a28_ttv_hollow_bracket_test")
import a42_common as c42  # noqa: E402
from a23_common import RESULTS_ROOT, SCRATCH, dump, json_ready, load_json, slurm_record  # noqa: E402

REPO = c42.REPO
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a45")
JOB_DIR = os.path.join(SCRATCH, "lemcvt_jobs", "a45")

# ----------------------------------------------------------------------------- fixed before any result (directive 0.3, 1 to 6)
U = 65e-6                           # m/yr
D = 0.004643                        # m2/yr
D_SENS = 0.0025
K = 1.338e-5
M = 0.33
LAM = D / U                         # 71.4 m
LAM_SENS = D_SENS / U               # 38.5 m
B = 12
CHECK = {"n_usable": 67, "median_H_m": 152.0, "median_head_area_m2": 6048.0}
C_KNOWN = 876.0
ROAD_BUFFER_M = 10.0
PLANAR = (0.67, 1.5)
L_MIN = 24.0
MIN_BLOCKS, MIN_HILLSLOPES = 100, 5
SC_RANGE, SC_STEP, SC_STEP_A3 = (0.3, 3.0), 0.002, 0.02
DU_GRID = np.geomspace(10.0, 1000.0, 61)
N_BOOT = 2000
SEED = 45
SC_REPORTED = {"Addendum 26 E*-R*": 0.345, "paper": 0.50}
FIXED_M = (48.0, 72.0, 96.0)
N_SPLIT, N_TRAIN = 2000, 34
K_GROUPS = 8
N_COMPARE = 5000
N_SHUFFLE = 10000
T1_RATIO = 1.5
BAND = (0.8, 1.25)
BELOW_M = c42.BELOW_M


def sc_grid(step: float = SC_STEP) -> np.ndarray:
    n = int(round((SC_RANGE[1] - SC_RANGE[0]) / step))
    return np.round(SC_RANGE[0] + step * np.arange(n + 1), 6)


def run_dir() -> str:
    rid = os.environ.get("A45_RUN")
    if not rid:
        raise SystemExit("A45_RUN is not set")
    p = os.path.join(RESULTS_ROOT, rid)
    os.makedirs(p, exist_ok=True)
    return p


def out_path(*parts: str) -> str:
    p = os.path.join(run_dir(), *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def cost(tag: str, t0: float) -> None:
    cpus = int((os.environ.get("SLURM_JOB_CPUS_PER_NODE") or os.environ.get("SLURM_CPUS_PER_TASK") or "1").split("(")[0].split(",")[0])
    dump({"tag": tag, "core_s": (time.time() - t0) * cpus, "cpus": cpus, "job": os.environ.get("SLURM_JOB_ID")}, out_path("ledger", f"{os.environ.get('SLURM_JOB_ID', 'login')}_{tag}.json"))


# ----------------------------------------------------------------------------- creep on a planar slope

def s_linear(q: Any) -> np.ndarray:
    return np.asarray(q, dtype=float)


def s_nonlinear(q: Any, S_c: float) -> np.ndarray:
    """The positive root S of S / (1 - (S / S_c)^2) = q."""
    q = np.asarray(q, dtype=float)
    return 2.0 * q / (1.0 + np.sqrt(1.0 + 4.0 * q * q / (S_c * S_c)))


def quart(v: Any) -> dict[str, Any]:
    return c42.quart(v)


# ----------------------------------------------------------------------------- the grid, the paths, what is read along them

def grid_and_paths() -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    from a24_common import load_box
    dom = load_box()
    P = c42.block_products(dom)
    paths = c42.build_paths(dom, P)
    return dom, P, paths


def receivers(P: dict[str, Any]) -> np.ndarray:
    """Flat receiver of every block on the block grid's D8 (-1 for none), as a42_common.build_paths makes it."""
    from a21_common import receiver_flat
    ok = np.isfinite(P["A"].ravel())
    recv = np.where(ok, receiver_flat(P["FD"]), -1)
    recv[(recv >= 0) & ~ok[np.clip(recv, 0, None)]] = -1
    return recv


def first_reach(s: np.ndarray, q: np.ndarray, c: float, end: float) -> tuple[float, bool]:
    """The first distance at which q (linear between nodes, not-a-number as 0) reaches c; (end, True) if it does not by `end`."""
    hit = q >= c
    i = int(np.argmax(hit))
    if not hit[i]:
        return end, True
    d = float(s[i]) if i == 0 else float(s[i - 1] + (c - q[i - 1]) / (q[i] - q[i - 1]) * (s[i] - s[i - 1]))
    return (end, True) if d > end else (d, False)


_ = (json_ready, load_json, slurm_record)
