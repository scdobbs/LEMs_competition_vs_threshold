#!/usr/bin/env python3
"""Addendum 42 (Tennessee Valley: does competition between creep and incision set where channels begin?): shared constants and
helpers for the a42_* scripts. Directive `reports/directives/2026-12-28_v2_addendum_42_ttv_competition_or_threshold.md`; its
section 1 measures and section 5 readings are constants here, fixed before any result. No package code and no earlier addendum's
file is changed; earlier run directories are read only.

Choices made in applying the directive (all listed in the report's appendix):
  Paths
  - One path per mapped head, on the lidar's 12 m block grid (a27_common.md_products on the Addendum 35 block lattice, the grid
    of a40c_measure.py). The head block is the largest-area block of the 3 x 3 blocks around the mapped point (a40c). Above the
    head the path is the longest upslope D8 path (a40c_measure.path_lengths) traced donor by donor to a block with no donor; below
    the head it follows the block grid's D8 receivers until 150 m of path, cut at exactly 150 m. The path is the line through the
    block centres; distance is measured along it from the centre of the divide block.
  - The path is sampled every 2 m. A path is usable if its divide-to-head distance is over 0 and it has at least 24 m of path
    below the head.
  Curvature
  - Every surface is cut to the domain, smoothed on its own grid with a Gaussian of sigma 8 m (cells outside the domain carry no
    weight), then brought to 4 m by block means (1 m: 4 x 4; 2 m: 2 x 2; 4 m: as it is); the 8 m grid keeps its spacing. The
    Laplacian is the 9-point stencil (4 x the edge neighbours + the corner neighbours - 20 x the centre) / (6 h^2); a cell without
    all 8 neighbours has none. Along a path it is read by bilinear interpolation; a sample with no value counts as not positive.
  - V is the distance of the first sample with Laplacian > 0 whose next 24 m of path are all positive. "none" if there is none on
    the path (including where fewer than 24 m of path are left).
  - A median of V over the paths counts "none" as farther than any distance (so a median can itself be "none"); the median over
    the paths that have a V is reported beside it.
  Balance (12 m blocks of the lidar, one surface for all three terms)
  - I/U = K0 A^m S / U with the block's D8 area and M&D-style slope (a27_common.upslope_slope, 10 m reach; S <= 0 counts as 0).
  - C/U = D x Laplacian / U, the same 9-point stencil on the filled 12 m block-mean surface (the surface A and S come from).
  - Nonlinear creep: C = div(D grad z / (1 - (|grad z| / S_c)^2)) from the four face fluxes of the block; the gradient at a face
    is the difference across it and the mean of the two blocks' centred differences along it. A block is left out where any of its
    four face gradients is 0.45 or more.
  - B = I / (U + C); a block with U + C <= 0 has no B (counted).
  - Windows: "between V and H" V <= s < H; "at the head" the head block; "last 50 m above" -50 <= s - H < 0; "first 50 m
    below" 0 < s - H <= 50. Each path gives one median per window; the reported median and middle half are over paths.
  - C-6: |median below - median above| > (75th - 25th percentile of the paths' medians above).
  Part B
  - a37_common.make_incision_system with the plain coefficient K0 A^m on every cell (a36_common.coefficients("plain")).
  - Cost: every process writes elapsed seconds x billed CPUs to <run>/ledger/; a step starts only while the sum plus the last
    step's cost is under GUARD_CORE_H.
"""
from __future__ import annotations

import glob
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _k, _v in {"A34C_RUN": "20261208T203543Z_a34c_ttv_K_D_scorecard", "A35_RUN": "20261210T183455Z_a35_ttv_slope_area_heads_map",
               "A36_RUN": "20261211T181538Z_a36_ttv_published_AD_fixes", "A37_RUN": "20261214T185437Z_a37_ttv_hergarten_nonlinear"}.items():
    os.environ.setdefault(_k, _v)
import a36_common as c36  # noqa: E402
from a23_common import RESULTS_ROOT, SCRATCH, dump, json_ready, load_json, slurm_record  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a42")
JOB_DIR = os.path.join(SCRATCH, "lemcvt_jobs", "a42")

# ----------------------------------------------------------------------------- fixed before any result (directive 0.4, 1, 5)
U, M, D = c36.U, c36.M, c36.D
S_C = 0.50
D_OTHER = (0.0025, 0.0059)
B = 12                              # block size (m)
BELOW_M = 150.0
DS = 2.0                            # path sampling (m)
SIGMA_M, SIGMA_SENS = 8.0, (4.0, 12.0)
RUN_M, RUN_SENS = 24.0, (12.0, 48.0)
LAP_GRID_M = 4
SLOPE_NL_MAX = 0.45
WINDOW_M = 50.0
MATCH = (0.67, 1.5)
C1_SPREAD = 1.25
C5_RANGE = (0.8, 1.25)
MD_HEAD_AREA, AREA_CHECK_FACTOR = 7400.0, 1.5
LC_BAND = (23.0, 39.0)
GUARD_CORE_H = 60.0
SPACINGS_B = (8, 4, 2, 1)
ONE_M_ONLY_IF_2M_UNDER_CORE_H = 10.0
CASES = [(SIGMA_M, RUN_M)] + [(s, RUN_M) for s in SIGMA_SENS] + [(SIGMA_M, r) for r in RUN_SENS]


def case_key(sigma: float, run: float) -> str:
    return f"s{sigma:g}_r{run:g}"


MAIN = case_key(SIGMA_M, RUN_M)


def l_c(D_: float, K: float) -> float:
    return float((D_ / K) ** (1.0 / (2.0 * M + 1.0)))


def run_dir() -> str:
    rid = os.environ.get("A42_RUN")
    if not rid:
        raise SystemExit("A42_RUN is not set")
    p = os.path.join(RESULTS_ROOT, rid)
    os.makedirs(p, exist_ok=True)
    return p


def out_path(*parts: str) -> str:
    p = os.path.join(run_dir(), *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def rpath(env: str, *parts: str) -> str:
    return os.path.join(RESULTS_ROOT, os.environ[env], *parts)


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
        dump({"tag": self.tag, "core_s": (time.time() - self.t0) * self.cpus, "cpus": self.cpus, "job": os.environ.get("SLURM_JOB_ID")}, self.path)

    def used(self) -> float:
        self.tick()
        return sum(float(load_json(p)["core_s"]) for p in glob.glob(os.path.join(os.path.dirname(self.path), "*.json"))) / 3600.0


# ----------------------------------------------------------------------------- curvature

def laplacian9(Z: np.ndarray, h: float) -> np.ndarray:
    """9-point Laplacian; NaN where the cell or any of its 8 neighbours is NaN or off the array."""
    out = np.full(Z.shape, np.nan)
    c = Z[1:-1, 1:-1]
    edge = Z[:-2, 1:-1] + Z[2:, 1:-1] + Z[1:-1, :-2] + Z[1:-1, 2:]
    corner = Z[:-2, :-2] + Z[:-2, 2:] + Z[2:, :-2] + Z[2:, 2:]
    out[1:-1, 1:-1] = (4.0 * edge + corner - 20.0 * c) / (6.0 * h * h)
    return out


def smoothed_laplacian(Z: np.ndarray, d: float, x0: float, y1: float, sigma_m: float) -> dict[str, Any]:
    """Z on a grid of spacing d (NaN outside the domain) -> the Laplacian field of the directive and its lattice."""
    from a21_common import block_mean
    from a23_common import gaussian_smooth_nan
    Zs = gaussian_smooth_nan(np.asarray(Z, dtype=float), sigma_m / d)
    if d < LAP_GRID_M:
        b = int(round(LAP_GRID_M / d))
        ny, nx = (Zs.shape[0] // b) * b, (Zs.shape[1] // b) * b
        v = np.isfinite(Zs[:ny, :nx]).reshape(ny // b, b, nx // b, b).all(axis=(1, 3))
        Zs = np.where(v, block_mean(Zs, b), np.nan)                 # a 4 m cell needs all of its fine cells
        h = float(LAP_GRID_M)
    else:
        h = float(d)
    return {"lap": laplacian9(Zs, h), "h": h, "x0": float(x0), "y1": float(y1)}


def sample(F: dict[str, Any], x: np.ndarray, y: np.ndarray, key: str = "lap") -> np.ndarray:
    """Bilinear interpolation of a cell-centred field at world points; NaN where any of the four cells is NaN or off the grid."""
    A = F[key]
    ny, nx = A.shape
    fr = (F["y1"] - y) / F["h"] - 0.5
    fc = (x - F["x0"]) / F["h"] - 0.5
    r0, c0 = np.floor(fr).astype(int), np.floor(fc).astype(int)
    wr, wc = fr - r0, fc - c0
    ok = (r0 >= 0) & (c0 >= 0) & (r0 + 1 < ny) & (c0 + 1 < nx)
    r0c, c0c = np.clip(r0, 0, ny - 2), np.clip(c0, 0, nx - 2)
    v = (A[r0c, c0c] * (1 - wr) * (1 - wc) + A[r0c, c0c + 1] * (1 - wr) * wc + A[r0c + 1, c0c] * wr * (1 - wc) + A[r0c + 1, c0c + 1] * wr * wc)
    return np.where(ok, v, np.nan)


def valley_start(s: np.ndarray, lap: np.ndarray, run_m: float) -> float | None:
    """Distance of the first sample with Laplacian > 0 whose next run_m of path are all positive; None if there is none."""
    pos = np.isfinite(lap) & (lap > 0)
    n = int(round(run_m / DS))
    if pos.size <= n:
        return None
    bad = np.concatenate([[0], np.cumsum(~pos)])
    full = (bad[n + 1:] - bad[:-(n + 1)]) == 0                     # samples i .. i + n all positive
    i = np.flatnonzero(full)
    return float(s[i[0]]) if i.size else None


def censored_median(v: list[float | None]) -> dict[str, Any]:
    """Median and quartiles with None counted as farther than any distance (a quantile can be None), and the same over the defined."""
    x = np.array([np.inf if q is None else q for q in v], dtype=float)
    n = x.size
    out: dict[str, Any] = {"n": int(n), "n_none": int(np.isinf(x).sum())}
    if n == 0:
        return out | {"median": None, "q25": None, "q75": None, "median_defined": None}
    q = np.percentile(x, [25, 50, 75], method="lower") if n else [np.inf] * 3
    qh = np.percentile(x, [25, 50, 75], method="higher")
    for name, lo, hi in zip(("q25", "median", "q75"), q, qh, strict=True):
        out[name] = None if not np.isfinite(hi) else float(0.5 * (lo + hi))
    f = x[np.isfinite(x)]
    out["median_defined"] = float(np.median(f)) if f.size else None
    out["q25_defined"], out["q75_defined"] = (float(np.percentile(f, 25)), float(np.percentile(f, 75))) if f.size else (None, None)
    return out


def quart(v: Any) -> dict[str, Any]:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0, "median": None, "q25": None, "q75": None}
    q = np.percentile(v, [25, 50, 75])
    return {"n": int(v.size), "median": float(q[1]), "q25": float(q[0]), "q75": float(q[2])}


def matches(a: float | None, b: float | None) -> tuple[bool, float | None]:
    if a is None or b is None or b == 0:
        return False, None
    r = a / b
    return bool(MATCH[0] <= r <= MATCH[1]), float(r)


# ----------------------------------------------------------------------------- the 12 m block grid, the paths

def block_products(dom: dict[str, Any]) -> dict[str, Any]:
    """The lidar's 12 m block grid exactly as a40c_measure.py made it, with the block lattice in world coordinates."""
    from a27_common import md_products
    off = tuple(int(v) for v in load_json(rpath("A35_RUN", "heads", "heads.json"))["off"])
    P = md_products(np.where(dom["domain"], dom["Z"], np.nan)[off[0]:, off[1]:], B)
    P["off"] = off
    P["h"] = float(B)
    P["x0"] = dom["x0"] + off[1]
    P["y1"] = dom["y1"] - off[0]
    return P


def creep_terms(Zf: np.ndarray, h: float, D_: float, S_c: float) -> dict[str, np.ndarray]:
    """On one grid: D x 9-point Laplacian, the flux-form nonlinear creep divergence, and the largest of each cell's four face gradients."""
    lin = D_ * laplacian9(Zf, h)
    ny, nx = Zf.shape
    gy_c = np.full(Zf.shape, np.nan)
    gx_c = np.full(Zf.shape, np.nan)
    gy_c[1:-1, :] = (Zf[2:, :] - Zf[:-2, :]) / (2 * h)
    gx_c[:, 1:-1] = (Zf[:, 2:] - Zf[:, :-2]) / (2 * h)
    # east faces (ny, nx-1): normal gradient across the face, tangential the mean of the two cells' centred differences
    gn_e = (Zf[:, 1:] - Zf[:, :-1]) / h
    s_e = np.hypot(gn_e, 0.5 * (gy_c[:, 1:] + gy_c[:, :-1]))
    gn_s = (Zf[1:, :] - Zf[:-1, :]) / h
    s_s = np.hypot(gn_s, 0.5 * (gx_c[1:, :] + gx_c[:-1, :]))
    with np.errstate(invalid="ignore", divide="ignore"):
        q_e = np.where(s_e < S_c, D_ * gn_e / (1.0 - (s_e / S_c) ** 2), np.nan)
        q_s = np.where(s_s < S_c, D_ * gn_s / (1.0 - (s_s / S_c) ** 2), np.nan)
    nl = np.full(Zf.shape, np.nan)
    nl[1:-1, 1:-1] = (q_e[1:-1, 1:] - q_e[1:-1, :-1] + q_s[1:, 1:-1] - q_s[:-1, 1:-1]) / h
    smax = np.full(Zf.shape, np.nan)
    with np.errstate(invalid="ignore"):
        smax[1:-1, 1:-1] = np.max(np.stack([s_e[1:-1, 1:], s_e[1:-1, :-1], s_s[1:, 1:-1], s_s[:-1, 1:-1]]), axis=0)   # NaN if any face has none
    return {"lin": lin, "nl": nl, "smax": smax}


def build_paths(dom: dict[str, Any], P: dict[str, Any]) -> list[dict[str, Any]]:
    """One path per mapped head (see the module docstring). Node arrays: block row and column, distance from the divide."""
    from a21_common import receiver_flat
    from a27_common import head_cell
    from a28_common import heads_v2
    from a40c_measure import path_lengths
    A, FD = P["A"], P["FD"]
    nyb, nxb = A.shape
    L = path_lengths(P)["longest"].ravel()
    af = A.ravel()
    ok = np.isfinite(af)
    recv = receiver_flat(FD)
    recv = np.where(ok, recv, -1)
    recv[(recv >= 0) & ~ok[np.clip(recv, 0, None)]] = -1
    src = np.flatnonzero(recv >= 0)
    order = np.argsort(recv[src], kind="stable")
    dsrc, drecv = src[order], recv[src][order]
    lo = np.searchsorted(drecv, np.arange(af.size), side="left")
    hi = np.searchsorted(drecv, np.arange(af.size), side="right")
    off = P["off"]

    def step(a: int, b_: int) -> float:
        return B * float(np.hypot(a // nxb - b_ // nxb, a % nxb - b_ % nxb))

    paths = []
    for hrow in heads_v2():
        r1 = int(np.floor(dom["y1"] - hrow["y"]))
        c1 = int(np.floor(hrow["x"] - dom["x0"]))
        R0, C0 = (r1 - off[0]) // B, (c1 - off[1]) // B
        R, C = head_cell(A, R0, C0)
        h = R * nxb + C
        up = [h]
        while True:
            u = up[-1]
            dn = dsrc[lo[u]:hi[u]]
            if dn.size == 0:
                break
            cand = np.array([L[c] + step(c, u) for c in dn.tolist()])
            up.append(int(dn[int(np.argmax(cand))]))
        up = up[::-1]                                                # divide block first, head block last
        down = []
        u = h
        dist = 0.0
        while dist < BELOW_M - 1e-9:
            r = int(recv[u])
            if r < 0:
                break
            dist += step(u, r)
            down.append(r)
            u = r
        nodes = np.array(up + down, dtype=np.int64)
        seg = np.array([step(int(a), int(b_)) for a, b_ in zip(nodes[:-1], nodes[1:], strict=True)])
        s = np.concatenate([[0.0], np.cumsum(seg)])
        ih = len(up) - 1
        assert abs(s[ih] - L[h]) < 1e-6, (hrow["pick_id"], s[ih], L[h])
        end = min(s[-1], s[ih] + BELOW_M)
        x = P["x0"] + (nodes % nxb + 0.5) * B
        y = P["y1"] - (nodes // nxb + 0.5) * B
        ss = np.arange(0.0, end + 1e-9, DS)
        paths.append({"pick_id": int(hrow["pick_id"]), "nodes": nodes, "s_nodes": s, "ih": ih, "H": float(s[ih]), "x_nodes": x, "y_nodes": y, "s": ss, "x": np.interp(ss, s, x), "y": np.interp(ss, s, y),
                      "below_m": float(end - s[ih]), "head_xy": (hrow["x"], hrow["y"]), "moved_by_3x3": bool((R, C) != (R0, C0)), "usable": bool(s[ih] > 0 and end - s[ih] >= RUN_M)})
    return paths


_ = (json_ready, slurm_record)
