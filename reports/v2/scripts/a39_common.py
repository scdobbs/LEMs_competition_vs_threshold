#!/usr/bin/env python3
"""Addendum 39 (Allegheny Plateau and Gabilan Mesa: does S_c explain the gentle nonlinear hillslopes, and what makes the
slope-area dip?): shared constants and helpers for the a39_* scripts. Directive
`reports/directives/2026-12-18T0840PST_v2_addendum_39_ap_gm_sc_test_and_dip.md`. No package code and no earlier addendum's file or
output is changed; the Addendum 38 scripts are reused by import and its run directory is only read.

Part 1 is a test of an explanation chosen after the Addendum 38 results were seen. Its S_c values are not field values: they are
the E*-R* values with the hillslopes traced to the cells with A >= 1e3 m2 (Addendum 38 Table 6, "not used" row), as the directive
gives them: 0.312 at the Allegheny Plateau and 0.561 at Gabilan Mesa.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a38_common  # noqa: E402,F401  (sets the earlier run-id defaults; A38_RUN must be set)
from a23_common import RESULTS_ROOT, SCRATCH  # noqa: E402

REPO = a38_common.REPO
DIRECTIVE = "reports/directives/2026-12-18T0840PST_v2_addendum_39_ap_gm_sc_test_and_dip.md"
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a39")
JOB_DIR = os.path.join(SCRATCH, "lemcvt_jobs", "a39")

SC_NEW = {"AP": 0.312, "GM": 0.561}          # directive section 1, item 1
SC_TTV = 0.50                                 # directive section 1, item 2
NAME = "NLS"                                  # the nonlinear split run at the second S_c (files NLS*.json, NLS_it<k>.npy)
DIP_BINS = tuple(range(23, 30))               # the 0.1-decade bins from 10^2.3 (200) to 10^3.0 (1,000) m2
NEAR_NETWORK_CELLS = 2                        # "next to the network": within 2 cells (Chebyshev), directive section 2, item 1
LOW_FACTOR = 0.5                              # mapped cells: slope below half the lidar's median of the bin


def run_dir() -> str:
    rid = os.environ.get("A39_RUN")
    if not rid:
        raise SystemExit("A39_RUN is not set")
    assert rid.endswith("_a39_ap_gm_sc"), rid
    path = os.path.join(RESULTS_ROOT, rid)
    os.makedirs(path, exist_ok=True)
    return path


def out_path(*parts: str) -> str:
    p = os.path.join(run_dir(), *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p
