#!/usr/bin/env python3
"""Addendum 28 (Tennessee Valley: the colluvial-hollow bracket test, with a self-consistent nonlinear split model and a second AD
channel rule): shared constants and helpers for the a28_* scripts. Directive
`reports/directives/2026-12-02T1700PST_v2_addendum_28_ttv_hollow_bracket_test.md`; its section 2-5 decisions and section 8 readings
are constants here, fixed before any result. No package code is changed.

Choices made in applying the directive (every one is listed in the report's appendix):
  Self-consistent runs (4.1)
  - The head rule on a model surface is Addendum 27's `mask_from_surface` unchanged (b* = 12 m on the full-site lattice, the
    M&D-style slope over 10 m, C* = 876.3 m2 read from the Addendum 27 scale record, not recomputed).
  - "Share changed" between two masks is the number of cells in one and not the other over the size of the earlier mask (Addendum
    27). Converged: share changed < 0.5 % against the previous iteration. Cycle: share changed < 0.5 % against any mask before the
    previous one; its length is the distance to the latest such mask.
  - SCF (linear, K and D held): the split surface at K = 0.893 K0, D = 0.0198 (the Addendum 23 fit's exact values) on each new mask
    by the exact reduction of the mask route (Addendum 21); its misfit from the Gram terms.
  - NSC (nonlinear, D, K, S_c held): each solve is the Addendum 26 evaluation (flux form, Newton, tangent clip, 25 iterations at
    most). "Steady" is Addendum 26's class "converged": the Newton stopping test held and less than 1 % of the interior hillslope
    cells are at the clip. The start of a solve on a new mask: the previous iteration's steady surface plus the harmonic extension
    over the new hillslope cells of the change at the new channel cells (the model's channel elevation minus the previous surface
    there; zero on cells that stay channel, because K is held). This is Addendum 27's carried start (the difference of two linear
    split surfaces, in which the source term cancels) written for a change of mask instead of a change of K; cells that stop
    being channel start at their previous elevation.
  - The S_c ladder inside an iteration: 0.561321 first; if that evaluation is not steady, S_c x 1.02, x 1.02^2, ... (at most 10
    steps). A step starts from the previous step's surface when its Newton iteration converged (it was over the clip rule only),
    otherwise from the carried start again. Every iteration starts again at 0.561321.
  - Guard: the run stops when the summed wall time of its evaluations passes 120 core-hours.
"""
from __future__ import annotations

import csv
import hashlib
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("A23_RUN", "20261124T173105Z_a23_ttv_domain_roads_heads_channelization")
os.environ.setdefault("A24_RUN", "20261130T224654Z_a24_ttv_head_finder_diagnostics")
os.environ.setdefault("A25_RUN", "20261201T175636Z_a25_ttv_independent_D")
os.environ.setdefault("A26_RUN", "20261201T202633Z_a26_ttv_nonlinear_and_AD_spacing")
os.environ.setdefault("A27_RUN", "20261202T172144Z_a27_ttv_head_test")
from a23_common import RESULTS_ROOT, SCRATCH  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DIRECTIVE = "reports/directives/2026-12-02T1700PST_v2_addendum_28_ttv_hollow_bracket_test.md"
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a28")
VIEWER_HTML = os.path.join(REPO, "reports", "v2", "viewer", "a28_ttv_hollows.html")
JOB_DIR = os.path.join(SCRATCH, "lemcvt_jobs", "a28")

# ----------------------------------------------------------------------------- the field data (section 2)
HEADS_V2 = os.path.join(REPO, "data", "ttv", "ttv_heads_manual_steve_20261203.csv")
HOLLOWS = os.path.join(REPO, "data", "ttv", "ttv_hollows_manual_steve_20261203.csv")
HEADS_V1 = os.path.join(REPO, "data", "ttv", "ttv_heads_manual_steve_20261119.csv")
HEADS_V2_SHA256 = "566a9317a8d69d6890625bf6ebf0d383477174f70b7894ff01b5c654da068d78"
HOLLOWS_SHA256 = "091cbadbd5c56883fc184c9bb9d7582bfc2aeeb24c60a043c588eeccc63e8b13"
HEADS_V1_SHA256 = "ac87de3d4ca1f479e6eb2ceda2fedb033740b3d8f37186fd267329d5e4e702b6"
N_HEADS = 67
HEAD_INSIDE_TOL_M = 2.0

# ----------------------------------------------------------------------------- the field bracket (section 3)
LATERAL_M = 5.0                      # between the smoothed path and the 1 m lidar D8 (Addendum 27)
LATERAL_SENS_M = (2.5, 10.0)
PATH_DOWN_M = 300.0
PATH_SIGMA_M = 6.0
REENTRY_M = 30.0
TOE_ZERO_M = 2.0
WIDTH_DIR_M = 20.0
MD_WIDTH_MEDIAN, MD_WIDTH_MIDDLE = 30.0, (20.0, 45.0)
F1_RANGE = (0.67, 1.5)

# ----------------------------------------------------------------------------- the models (section 4)
C_STAR = 876.3                       # held (directive 0.2); the code reads the unrounded Addendum 27 value and checks it rounds to this
B_STAR = 12
AD_SHARE, AD_SHARE_SENS = 0.5, (0.25, 0.75)
AD2_FACTOR, AD2_FACTOR_SENS = 1.0, 2.0
SCF_K_OVER_K0 = 0.8930082247845739   # the Addendum 23 fit (directive: 0.893 x K0)
SCF_D = 0.019762597061187125         # the Addendum 23 fit (directive: 0.0198 m2/yr)
NSC_SC = float(np.geomspace(0.4, 2.0, 20)[4])   # 0.561321
NSC_SC_STEP = 1.02
NSC_SC_MAX_STEPS = 10
NSC_GUARD_CORE_H = 120.0
ITER_MAX = 20
ITER_TOL = 0.005
S_PER_NEWTON_ITER = 80.0             # the Addendum 27 carried K chain: 10-11 iterations in 745-820 s

# ----------------------------------------------------------------------------- the bracket test (section 5)
HOLD_M = 5.0
U_MIN_M = 10.0
TOL_M = 10.0
TOL_SENS_M = (5.0, 15.0)
NO_CHANNEL_M = 300.0
MD_RANGE_T = (500.0, 4000.0)
B0_MIN = 0.6
B1_MIN, B1_MAX_CLASS1 = 0.6, 10
B2_MARGIN = 0.2
B3_MAX_CYCLE = 3
CLASS_PLAIN = {1: "too high", 2: "at the mapped head", 3: "within the fill", 4: "retreated"}
PRIMARY = ["AD1", "AD2", "SC", "SCF", "NSC"]
MODELS = ["OBS", "AD1", "AD2", "SC", "SCF", "NSC", "NSCL", "NL1", "PF_C", "AD1_dx2", "AD1_dx4", "AD1_dx8"]
PLAIN = {
    "OBS": "Real landscape through the same rule (reference)",
    "AD1": "AD model, rule 1 (incision at least half of uplift)",
    "AD2": "AD model, rule 2 (incision exceeds its own diffusion)",
    "SC": "Linear split model, self-consistent (K, D re-fitted each pass)",
    "SCF": "Linear split model, self-consistent, K and D held",
    "NSC": "Nonlinear split model, self-consistent",
    "NSCL": "Nonlinear split model, self-consistent, slope-limit share not capped (added variant)",
    "NL1": "Nonlinear split model, one pass (reference)",
    "PF_C": "Split model as fitted (channels copied from the lidar; reference)",
    "AD1_dx2": "AD model, rule 1, fitted at 2 m",
    "AD1_dx4": "AD model, rule 1, fitted at 4 m",
    "AD1_dx8": "AD model, rule 1, fitted at 8 m",
}


def a28_run_dir() -> str:
    rid = os.environ.get("A28_RUN")
    if not rid:
        raise SystemExit("A28_RUN is not set")
    path = os.path.join(RESULTS_ROOT, rid)
    os.makedirs(path, exist_ok=True)
    return path


def out_path(*parts: str) -> str:
    p = os.path.join(a28_run_dir(), *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def a27_path(*parts: str) -> str:
    return os.path.join(RESULTS_ROOT, os.environ["A27_RUN"], *parts)


def stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def c_star() -> float:
    """The unrounded C* of the Addendum 27 scale record (876.3 m2 in the directive); stop if it does not round to the directive's."""
    from a23_common import load_json
    c = load_json(a27_path("scale", "scale.json"))["chosen"]
    assert int(c["b_star"]) == B_STAR, c
    assert abs(float(c["C_star"]) - C_STAR) < 0.05, c
    return float(c["C_star"])


def heads_v2() -> list[dict[str, Any]]:
    got = sha256_file(HEADS_V2)
    if got != HEADS_V2_SHA256:
        raise SystemExit(f"heads v2 checksum differs: {got}")
    with open(HEADS_V2) as f:
        rows = list(csv.DictReader(f))
    assert [r["pick_id"] for r in rows] == [str(i) for i in range(1, N_HEADS + 1)]
    return [{"pick_id": int(r["pick_id"]), "x": float(r["x_epsg6339"]), "y": float(r["y_epsg6339"]), "origin": r["origin"], "uncertain": int(r["uncertain"] or 0), "note": r["note"]} for r in rows]


def heads_v1() -> list[dict[str, Any]]:
    got = sha256_file(HEADS_V1)
    if got != HEADS_V1_SHA256:
        raise SystemExit(f"heads v1 checksum differs: {got}")
    with open(HEADS_V1) as f:
        rows = list(csv.DictReader(f))
    return [{"pick_id": int(r["pick_id"]), "x": float(r["x_epsg6339"]), "y": float(r["y_epsg6339"])} for r in rows]


def hollows() -> list[dict[str, Any]]:
    """The 67 traced polygons: pick_id, the exterior ring as an (n, 2) array of EPSG:6339 x, y, and the tracing tool's own columns
    (kept for cross-checks only; nothing derived is taken from them)."""
    got = sha256_file(HOLLOWS)
    if got != HOLLOWS_SHA256:
        raise SystemExit(f"hollows checksum differs: {got}")
    with open(HOLLOWS) as f:
        rows = list(csv.DictReader(f))
    assert [r["pick_id"] for r in rows] == [str(i) for i in range(1, N_HEADS + 1)]
    out = []
    for r in rows:
        w = r["wkt_epsg6339"].strip()
        assert w.startswith("POLYGON ((") and w.endswith("))") and w.count("(") == 2, w[:40]
        pts = np.array([[float(v) for v in p.split()] for p in w[len("POLYGON (("):-2].split(",")])
        out.append({"pick_id": int(r["pick_id"]), "ring": pts, "tool": {k: r[k] for k in r if k not in ("wkt_epsg6339",)}})
    return out


def unpack(bits: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return np.unpackbits(bits)[: shape[0] * shape[1]].reshape(shape).astype(bool)


def pct(v: np.ndarray) -> dict[str, float | None]:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"median": None, "q25": None, "q75": None, "n": 0}
    return {"median": float(np.median(v)), "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75)), "n": int(v.size)}
