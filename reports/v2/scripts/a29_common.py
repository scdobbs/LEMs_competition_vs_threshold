#!/usr/bin/env python3
"""Addendum 29 (Tennessee Valley: the upper hollow measured to a line, the "too high" reading and the hollow-by-hollow comparison, a
self-calibrated threshold, and a nonlinear solver pilot): shared constants and helpers for the a29_* scripts. Directive
`reports/directives/2026-12-03T0930PST_v2_addendum_29_ttv_upper_hollow_threshold_nonlinear_pilot.md`; its section 2-5 decisions and
section 7 readings are constants here, fixed before any result. No package code is changed.

Choices made in applying the directive (every one is listed in the report's appendix):
  The upper hollow (2)
  - The head line is Addendum 28's fill-width line unchanged (through the mapped head, perpendicular to the chord from the head cell
    to the downslope path cell 20 m along; the piece of it inside the polygon that holds the head, or the nearest piece), read from
    the Addendum 28 record. Its cells are every 1 m cell the segment passes through (supercover, so a D8 path cannot step across
    it diagonally); a line cell whose centre is outside the polygon is still a line cell.
  - U_L: polygon cells that are not line cells and whose lidar 1 m D8 path reaches a line cell with every cell before it inside the
    polygon. The flow length of a U_L cell is the D8 path length (centre to centre) to the first line cell reached.
  - U_G: polygon cells that are not line cells, with (cell centre - line midpoint) . (-v) > 0 (v the downslope path direction),
    in the 8-connected pieces that touch a line cell.
  - Lower fill: the polygon cells that are not U_L (line cells inside the polygon are lower fill).
  The re-scored starts (3)
  - u (primary): over U_L cells that are channel and whose D8 path to the line runs through channel cells only (the line cell itself
    is not required to be channel, as the head disk was not in Addendum 28), the largest flow length. u with U_G: over U_G cells
    that are channel and whose lidar D8 path reaches a line cell through channel cells only within 2,000 steps (the path is not
    held inside the polygon), the largest path length.
  - d, the lateral tolerance (5 m), the hold (5 m), p, the classes and the 5 m / 15 m tolerance sensitivities: Addendum 28's code.
  - Delta = p(model) - p(real landscape through the same rule), both at the primary 10 m tolerance; the 5 m and 15 m "tolerances" of
    section 3.3 are the widths of the band on Delta, not a re-measurement of p.
  The self-calibrated threshold (4)
  - C_self = the median over the 67 heads of the rule's own statistic on the lidar: M (the upstream maximum of A S^2 on the 12 m
    block-mean of the domain lidar, full-site lattice, exactly `a27_heads.mask_from_surface`'s products) at the block holding the
    Addendum 28 head cell.
  The nonlinear pilot (5)
  - One evaluation = Addendum 26's `evaluate_nonlinear` with the Newton cap as an argument (60); "converged" for the continuation
    is the Newton stopping test alone; S_c,1% uses Newton converged and at most 1 % of interior hillslope cells at the clip.
  - Start of the ladder: the Addendum 26 A1 surface (S_c 0.561321, the lidar's network) carried to the network as Addendum 28
    section F.12 (the harmonic extension over the hillslope cells of the change at the new channel cells). A solve that does not
    converge is recorded and the next starts from the last converged surface (from the carried start if none has converged yet).
  - The cap check (N1) runs as a fourth job so that it does not wait for the N1 ladder; both of its solves start from the carried
    start (as the two Addendum 28 solves did).
  - Guard: before each solve the summed wall time of every pilot solve of every network so far (1 CPU each) is compared with 50
    core-hours.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("A27_RUN", "20261202T172144Z_a27_ttv_head_test")
os.environ.setdefault("A28_RUN", "20261203T010403Z_a28_ttv_hollow_bracket_test")
import a28_common  # noqa: E402,F401  (sets the earlier run-id defaults; its loaders check both data hashes on every read)
from a23_common import RESULTS_ROOT, SCRATCH  # noqa: E402
from a28_common import C_STAR, HEADS_V2_SHA256, HOLLOWS_SHA256, NSC_SC  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DIRECTIVE = "reports/directives/2026-12-03T0930PST_v2_addendum_29_ttv_upper_hollow_threshold_nonlinear_pilot.md"
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a29")
VIEWER_HTML = os.path.join(REPO, "reports", "v2", "viewer", "a29_ttv_hollows.html")
JOB_DIR = os.path.join(SCRATCH, "lemcvt_jobs", "a29")

# ----------------------------------------------------------------------------- the upper hollow (section 2)
LIST_RATIO = (0.5, 2.0)              # list a hollow when U_L / U_G is outside this
LIST_UL_SHARE = 0.10                 # ... or when U_L is under this share of the polygon
UG_MAX_STEPS = 2000

# ----------------------------------------------------------------------------- the re-scored starts (section 3)
MODELS = ["OBS", "AD1", "SCF", "NL1", "SC", "PF_C", "AD1_dx2", "AD1_dx4", "AD1_dx8"]
PRIMARY = ["AD1", "SCF", "NL1"]
CSELF_MODELS = ["OBS", "SCF", "NL1"]
PLAIN = {
    "OBS": "Real landscape through the same rule",
    "AD1": "AD model",
    "SCF": "Linear split model, self-consistent, K and D held",
    "NL1": "Nonlinear split model, one pass",
    "SC": "Linear split model, self-consistent, K and D re-fitted",
    "PF_C": "Split model as fitted (the lidar's network)",
    "AD1_dx2": "AD model at 2 m",
    "AD1_dx4": "AD model at 4 m",
    "AD1_dx8": "AD model at 8 m",
}
TOL_M = 10.0
TOL_SENS_M = (5.0, 15.0)
DELTA_BANDS_M = (10.0, 5.0, 15.0)

# ----------------------------------------------------------------------------- readings (section 7)
H1_MARGIN = 0.3                      # class-1 share with U_L exceeds the real landscape's by at least this
C1_MAX_ABS_M = 10.0                  # at C_self the real landscape's median p within this of the head
C2_MIN_SPAN_M = 30.0                 # at C_self the middle half of the real landscape's p spans at least this
N1_MAX_SC = 0.62
N2_MIN_ENRICHMENT = 2.0
CSELF_A24 = 627.0                    # Addendum 24's C_self of the 12 m variant (64 picks), for the 15 % comparison
CSELF_TOL = 0.15

# ----------------------------------------------------------------------------- the nonlinear pilot (section 5)
SC_LADDER = (1.00, 0.90, 0.80, 0.75, 0.70, 0.65, 0.62, 0.60, 0.58, NSC_SC)
NEWTON_CAP = 60
CAP_CHECK_SC = (NSC_SC, NSC_SC * 1.02)            # 0.561321 and 0.5725 (Addendum 28's first two solves on the pass-1 network)
PILOT_GUARD_CORE_H = 50.0
CLIP_RULE = 0.01
BUFFER_M = 20.0
NETWORKS = {"N0": "the lidar's network (control)", "N1": "the pass-1 network", "N2": "the pass-2 network of the added variant"}
N_EXPECT = {"N0": 20995, "N1": 22427, "N2": 24635}
S_PER_NEWTON_ITER = 76.0             # Addendum 28: 449 s for 6 iterations, 1,886-1,958 s for 25

_ = (C_STAR, HEADS_V2_SHA256, HOLLOWS_SHA256)


def a29_run_dir() -> str:
    rid = os.environ.get("A29_RUN")
    if not rid:
        raise SystemExit("A29_RUN is not set")
    path = os.path.join(RESULTS_ROOT, rid)
    os.makedirs(path, exist_ok=True)
    return path


def out_path(*parts: str) -> str:
    p = os.path.join(a29_run_dir(), *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def a28_path(*parts: str) -> str:
    return os.path.join(RESULTS_ROOT, os.environ["A28_RUN"], *parts)


def stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def network_mask(name: str, dom: dict[str, Any]) -> np.ndarray:
    """The fixed networks of section 5 (checked against the directive's cell counts)."""
    from a28_common import unpack
    if name == "N0":
        m = dom["net_C"].copy()
    elif name == "N1":
        m = unpack(np.load(a28_path("selfcons", "NSC_masks.npz"))["it1"], dom["shape"])
        assert np.array_equal(m, unpack(np.load(a28_path("selfcons", "NSCL_masks.npz"))["it1"], dom["shape"]))
    elif name == "N2":
        m = unpack(np.load(a28_path("selfcons", "NSCL_masks.npz"))["it2"], dom["shape"])
    else:
        raise ValueError(name)
    assert int(m.sum()) == N_EXPECT[name], (name, int(m.sum()))
    return m
