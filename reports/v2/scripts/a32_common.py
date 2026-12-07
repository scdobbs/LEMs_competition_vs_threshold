#!/usr/bin/env python3
"""Addendum 32 (Tennessee Valley: the nonlinear split model on its own channel network, with a minimum channel area): shared
constants and helpers for the a32_* scripts. Directive
`reports/directives/2026-12-04T0830PST_v2_addendum_32_ttv_nonlinear_selfconsistent_amin.md`; its section 2 rules and section 5
readings are constants here, fixed before any result. No package code is changed.

Choices made in applying the directive (every one is listed in the report's appendix):
  - A_min = (k_s / S_c)^(1/m), k_s = U / K0 from the Addendum 23 record (asserted 4.859), S_c = 0.561321, m = 0.33; asserted
    692.5 +- 1 m2. The minimum-area rule removes every channel cell whose Addendum 23 1 m lidar D8 area is under A_min; because
    D8 area grows downstream, what remains is still closed downstream (asserted by the receiver check of the 1840 report).
  - "Share changed" in a pass = cells that differ between this pass's network and the previous pass's (both after the
    minimum-area rule) / the previous network's cells (Addendum 28's measure). Pass 0 has no share changed.
  - Settled: share changed under 0.5 % at a pass >= 1 (that pass is still solved, as in Addendum 28, and is the scored pass).
    Cycle: this pass's network within 0.5 % of the network of a pass at least two back (pass 0 included); period = the gap.
  - A solve is "converged" by the package's Newton test (relative residual <= 1e-10 and largest update <= 1e-6 m); "accepted and
    flagged" when not converged but relative residual <= 1e-5 and |mass-balance error| <= 1e-4; else "failed".
  - Start of a solve: the previous pass's surface (as stored, float32) plus Addendum 28's smooth correction (the harmonic
    extension over the hillslope cells of the change at the cells that become channel); cells that leave the network keep their
    current elevation and become hillslope unknowns. Pass 0 starts from the Addendum 26 A1 surface the same way.
  - Retry (once per pass, only after a failed first solve): from the same start, S_c 0.65, 0.60, 0.58, 0.561321 in turn, each
    solve started from the last iterate of the one before (whatever its outcome); only the last (0.561321) is judged.
  - Interior cell, cell at the limit: the Addendum 29 pilot's. Valley floor: the 1605 report's rule (on the lidar, with the
    lidar's untrimmed network). Hillslope share = interior non-floor cells at the limit / interior non-floor cells (L-2's
    measure); floor share = interior floor cells at the limit / interior floor cells.
  - Guard: before each solve the summed wall time of every solve so far (1 CPU) is compared with 40 core-hours.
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
os.environ.setdefault("A29_RUN", "20261203T172250Z_a29_ttv_upper_hollow_threshold_nonlinear_pilot")
import a29_common  # noqa: E402,F401  (sets the earlier run-id defaults; the data hashes are checked by the a28 loaders)
from a23_common import RESULTS_ROOT, SCRATCH, M  # noqa: E402
from a28_common import ITER_MAX, ITER_TOL, NSC_SC  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DIRECTIVE = "reports/directives/2026-12-04T0830PST_v2_addendum_32_ttv_nonlinear_selfconsistent_amin.md"
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a32")
JOB_DIR = os.path.join(SCRATCH, "lemcvt_jobs", "a32")

RUN_NAME = os.environ.get("A32_RUN_NAME", "NLS")   # NLS: the directive's run (the package's Newton). NLP: added, the same loop with the pseudo-transient solver of a32_ptc.py
assert RUN_NAME in ("NLS", "NLP"), RUN_NAME
PLAIN_NAME = "Nonlinear split model, self-consistent" + ("" if RUN_NAME == "NLS" else " (pseudo-transient solver, added)")
A_MIN_EXPECT = 692.5
A_MIN_TOL = 1.0
KS_EXPECT = 4.859
NEWTON_CAP = 60
FLAG_MAX_REL_RESIDUAL = 1e-5
FLAG_MAX_MASS_ERROR = 1e-4
RETRY_LADDER = (0.65, 0.60, 0.58, NSC_SC)
GUARD_CORE_H = 40.0
S_PER_NEWTON_ITER = 76.0              # Addendum 29
N0_EXPECT = 20995
L1_MAX_PERIOD = 3
L2_MAX_SHARE = 0.010
CONTROL_HILLSLOPE_SHARE = 0.0066      # the lidar's network without the rule, study area (1840 report, Table 2)
CONTROL_FLOOR_CLIPPED = 6383

assert ITER_MAX == 20 and ITER_TOL == 0.005


def run_dir() -> str:
    rid = os.environ.get("A32_RUN")
    if not rid:
        raise SystemExit("A32_RUN is not set")
    path = os.path.join(RESULTS_ROOT, rid)
    os.makedirs(path, exist_ok=True)
    return path


def out_path(*parts: str) -> str:
    p = os.path.join(run_dir(), *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def a_min(dom: dict[str, Any]) -> tuple[float, float]:
    from a26_common import run_parameters
    ks = float(run_parameters(dom, "A1")["ks"])
    assert abs(ks - KS_EXPECT) < 5e-4, ks
    am = (ks / NSC_SC) ** (1.0 / M)
    assert abs(am - A_MIN_EXPECT) < A_MIN_TOL, am
    return am, ks


def apply_min_area(mask: np.ndarray, dom: dict[str, Any], am: float) -> tuple[np.ndarray, np.ndarray]:
    """(network after the minimum-area rule, the cells it removes). Checks that the result is closed downstream."""
    from a21_common import receiver_flat
    cut = mask & ~(dom["A"] >= am)
    out = mask & ~cut
    recv = receiver_flat(dom["FD"])
    cells = np.flatnonzero(out)
    r = recv[cells]
    has = r >= 0
    ok = ~has
    rr = r[has]
    ok[has] = out.ravel()[rr] | dom["outlets"].ravel()[rr] | ~dom["domain"].ravel()[rr]
    assert bool(ok.all()), f"{int((~ok).sum())} channel cells drain to a non-channel cell after the minimum-area rule"
    return out, cut


def channel_tops(mask: np.ndarray, dom: dict[str, Any]) -> np.ndarray:
    """Flat indices of the channel cells that no channel cell drains into (the network's upper ends)."""
    from a21_common import receiver_flat
    recv = receiver_flat(dom["FD"])
    cells = np.flatnonzero(mask)
    r = recv[cells]
    has_donor = np.zeros(mask.size, dtype=bool)
    has_donor[r[r >= 0]] = True
    return cells[~has_donor[cells]]
