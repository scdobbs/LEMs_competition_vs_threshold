#!/usr/bin/env python3
"""Addendum 40 (paste a40-1, 28 December): Tennessee Valley, is the AD model's hollow set by the landscape or by the grid?

Post-processing only. On each stored surface the five-point Laplacian of the model (the package's diffusion stencil, M_diff0 of
a36_common.Operators) is taken on the surface's own grid; the positive zone is the cells with Laplacian > 0, leaving out held
(outlet) cells and cells on the domain edge. Its width across the valley (W, on two fixed transects per hollow) and its length up
the valley (L, along a fixed axis per hollow) are measured at 1, 2, 4 and 8 m and compared with the 67 traced hollows.

Surfaces
  AD_<d>     primary: plain AD at field values (Addendum 36 Part A, fit/dx<d>_plain.npy, float64, stored; none re-solved)
  ADfit_<d>  report only: the fitted AD surfaces (Addendum 23 at 1 m; Addendum 26 Part B at 2, 4, 8 m; float32)
  ADsm_<d>   routing check, report only: plain AD on the smoothed lidar's own D8 (Addendum 36 report section 10, row S1; float32)
  NS_<d>     reference: the nonlinear split control (Addendum 37, NSmin, S_c 0.50), hillslope cells only (measure 7)
  LS_<d>     the linear split control (Addendum 36, float32), hillslope cells only (measure 7)
  LID11, AD11_<d>   measure 6: the 1 m lidar and the four AD surfaces brought to 1 m (bilinear), 11 m quadratic curvature window

Choices made in applying the paste (all listed in the report's appendix):
  - Head line: the Addendum 28 fill-width line (direction width_dir through the mapped head, version 2 heads); its cells are the
    Addendum 29 line cells (hollow/geom.npz). Upper hollows: the Addendum 29 U_L cells.
  - Axis: on the stored Addendum 24 D8 of the 1 m lidar smoothed at sigma 6 m (parta.npz, FD1_smoothed6), the cell with the longest
    D8 path to a line cell (paths stop at the first line cell); the axis is that path, measured from the line cell (s = 0) up to
    its first cell (the divide of the smoothed surface). Distances are centre to centre.
  - Transect 1: through the mapped head along the head line direction, 60 m each side. Transect 2: through the axis point at half
    the axis distance to the upper end of the traced hollow (the farthest axis cell inside the traced polygon), perpendicular to
    the chord between the axis points 10 m below and 10 m above it (clipped to the axis), 60 m each side.
  - A transect is sampled every 0.05 m; a sample takes the value of the grid cell that holds it. W = 0.05 m x the number of
    samples in the unbroken positive run that holds the largest-area cell (the grid's own D8 area; among the cells that are not
    left out). A cell that is outside the domain, held or on the domain edge is not positive.
  - Medians of W and L are over all 67 hollows, zeros included; p uses hollows with W > 0 on all four grids.
  - L: an axis point is positive if the centre of a positive cell is within 8 m (sensitivity 4 m). Going up from the head line,
    positive points are joined while the distance from the last one (or from the head line) is at most 8 m (also 8 m in the 4 m
    sensitivity). L is the distance of the last one joined.
  - Shares (measure 3): counted over 1 m cells; a 1 m cell takes the value of the grid cell that holds its centre. Hillslope
    outside the traced hollows: 1 m cells in the domain and the study area, outside all 67 traced polygons, with the 12 m block's
    D8 area (the Addendum 27 block-mean lattice of the domain lidar) under 6,000 m2.
  - Measure 6: total curvature of the least-squares quadratic over an 11 m window (lemcvt.measure.hilltop_curvature, half-width 5);
    positive where it is > 0; cells without a full window inside the domain are left out; areas are the 1 m lidar's.
usage: a40_measure.py [--estimate]
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _k, _v in {"A24_RUN": "20261130T224654Z_a24_ttv_head_finder_diagnostics", "A27_RUN": "20261202T172144Z_a27_ttv_head_test",
               "A28_RUN": "20261203T010403Z_a28_ttv_hollow_bracket_test", "A29_RUN": "20261203T172250Z_a29_ttv_upper_hollow_threshold_nonlinear_pilot",
               "A36_RUN": "20261211T181538Z_a36_ttv_published_AD_fixes", "A37_RUN": "20261214T185437Z_a37_ttv_hergarten_nonlinear"}.items():
    os.environ.setdefault(_k, _v)
import a36_common as c36  # noqa: E402
from a23_common import RESULTS_ROOT, _donor_csr, dump, json_ready, load_json, receiver_rc, slurm_record  # noqa: E402

SPACINGS = [1, 2, 4, 8]
HALF_M = 60.0
DS = 0.05
NEAR_M = 8.0
NEAR_SENS_M = 4.0
GAP_M = 8.0
REACH_SHARE = 0.9
AXIS_CHORD_M = 10.0
HILL_A12_MAX = 6000.0
BLOCK = 12
W_CURV = 5                      # 11 m window
NEAR_HEAD_M = 15.0              # added sensitivity (not a reading): the largest-area cell within 15 m of the transect's centre
DROP = 28


def run_dir() -> str:
    rid = os.environ.get("A40_RUN")
    if not rid:
        raise SystemExit("A40_RUN is not set")
    p = os.path.join(RESULTS_ROOT, rid)
    os.makedirs(p, exist_ok=True)
    return p


def out_path(*parts: str) -> str:
    p = os.path.join(run_dir(), *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def rpath(env: str, *parts: str) -> str:
    return os.path.join(RESULTS_ROOT, os.environ[env], *parts)


# ----------------------------------------------------------------------------- geometry (fixed once, from the 1 m lidar)

def build_geometry(dom: dict[str, Any]) -> dict[int, dict[str, Any]]:
    from matplotlib.path import Path
    f = {int(h["pick_id"]): h for h in load_json(rpath("A28_RUN", "bracket", "field.json"))["per_hollow"]}
    fz = np.load(rpath("A28_RUN", "bracket", "field.npz"))
    gz = np.load(rpath("A29_RUN", "hollow", "geom.npz"))
    FD = np.load(rpath("A24_RUN", "parta", "parta.npz"))["FD1_smoothed6"]
    ny, nx = dom["shape"]
    assert FD.shape == (ny, nx)
    x0, y1 = dom["x0"], dom["y1"]
    nr, nc, good = receiver_rc(FD)
    recv = np.where(good, nr.astype(np.int64) * nx + nc, -1).ravel()
    donors, starts = _donor_csr(recv, ny * nx)
    dist = np.full(ny * nx, -1.0)
    geo: dict[int, dict[str, Any]] = {}
    for pid in sorted(f):
        q = f[pid]
        line = gz[f"line_{pid}"].astype(np.int64)
        is_line = set(line.tolist())
        seen: list[int] = []
        stack = line.tolist()
        for u in stack:
            dist[u] = 0.0
            seen.append(u)
        best, best_d = -1, 0.0
        while stack:
            u = stack.pop()
            for v in donors[starts[u]:starts[u + 1]].tolist():
                if v in is_line or dist[v] >= 0:
                    continue
                dist[v] = dist[u] + math.hypot(v // nx - u // nx, v % nx - u % nx)
                seen.append(v)
                stack.append(v)
                if dist[v] > best_d:
                    best, best_d = v, dist[v]
        assert best >= 0, pid
        cells, d_ax = [], []
        u = best
        while True:
            cells.append(u)
            d_ax.append(dist[u])
            if u in is_line:
                break
            u = int(recv[u])
        n_up = len(seen) - len(line)
        dist[np.array(seen)] = -1.0
        cells_a = np.array(cells[::-1])
        s = np.array(d_ax[::-1])
        ax_xy = np.stack([x0 + cells_a % nx + 0.5, y1 - cells_a // nx - 0.5], axis=1)
        poly_cells = set(fz[f"poly_{pid}"].astype(np.int64).tolist())
        inpoly = np.array([c in poly_cells for c in cells_a.tolist()])
        s_up = float(s[inpoly].max()) if inpoly.any() else 0.0
        s_half = 0.5 * s_up
        i0 = int(np.argmin(np.abs(s - s_half)))
        ia = int(np.argmin(np.abs(s - max(s_half - AXIS_CHORD_M, 0.0))))
        ib = int(np.argmin(np.abs(s - min(s_half + AXIS_CHORD_M, s[-1]))))
        t = ax_xy[ib] - ax_xy[ia]
        t = t / np.hypot(*t)
        ring = fz[f"ring_{pid}"].astype(float)
        geo[pid] = {"pick_id": pid, "head_xy": (float(q["x"]), float(q["y"])), "t1_dir": (float(q["width_dir_east"]), float(q["width_dir_north"])),
                    "t2_xy": (float(ax_xy[i0, 0]), float(ax_xy[i0, 1])), "t2_dir": (float(-t[1]), float(t[0])), "axis_xy": ax_xy, "axis_s": s, "L_div": float(s[-1]),
                    "s_up": s_up, "axis_in_polygon": bool(inpoly.any()), "n_upstream_cells": n_up, "ring": ring, "path": Path(ring),
                    "a28_fill_width_m": float(q["fill_width_m"]), "head_in_polygon": bool(q["head_in_polygon"]), "UL": gz[f"UL_{pid}"].astype(np.int64),
                    "poly": fz[f"poly_{pid}"].astype(np.int64), "line": line}
    return geo


def transect(xy: tuple[float, float], d: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    s = -HALF_M + (np.arange(int(round(2 * HALF_M / DS))) + 0.5) * DS
    return np.stack([xy[0] + s * d[0], xy[1] + s * d[1]], axis=1), s


def run_about(flag: np.ndarray, i: int) -> tuple[int, int]:
    a = i
    while a > 0 and flag[a - 1]:
        a -= 1
    b = i
    while b < flag.size - 1 and flag[b + 1]:
        b += 1
    return a, b


def traced_width(g: dict[str, Any], pts: np.ndarray, s: np.ndarray) -> dict[str, Any]:
    ins = g["path"].contains_points(pts)
    if not ins.any():
        return {"W": 0.0, "holds_centre": False}
    i0 = int(np.argmin(np.abs(s)))
    holds = bool(ins[i0])
    if not holds:
        cand = np.nonzero(ins)[0]
        i0 = int(cand[np.argmin(np.abs(s[cand]))])
    a, b = run_about(ins, i0)
    return {"W": float((b - a + 1) * DS), "holds_centre": holds, "at_end": bool(a == 0 or b == ins.size - 1)}


# ----------------------------------------------------------------------------- one surface

class Lattice:
    def __init__(self, x0: float, y1: float, dx: float, shape: tuple[int, int]):
        self.x0, self.y1, self.dx, self.shape = float(x0), float(y1), float(dx), tuple(shape)

    def rc(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r = np.floor((self.y1 - xy[:, 1]) / self.dx).astype(np.int64)
        c = np.floor((xy[:, 0] - self.x0) / self.dx).astype(np.int64)
        ok = (r >= 0) & (r < self.shape[0]) & (c >= 0) & (c < self.shape[1])
        return np.clip(r, 0, self.shape[0] - 1), np.clip(c, 0, self.shape[1] - 1), ok


def width(lat: Lattice, pos: np.ndarray, incl: np.ndarray, A: np.ndarray, pts: np.ndarray, s: np.ndarray, near: float | None = None) -> dict[str, Any]:
    r, c, ok = lat.rc(pts)
    inc = ok & incl[r, c]
    if near is not None:
        inc_pick = inc & (np.abs(s) <= near)
    else:
        inc_pick = inc
    out: dict[str, Any] = {"n_left_out_samples": int((~inc).sum())}
    if not inc_pick.any():
        return out | {"W": None}
    a = np.where(inc_pick, A[r, c], -np.inf)
    i = int(np.argmax(a))
    same = (r == r[i]) & (c == c[i])
    flag = inc & pos[r, c]
    out |= {"A_max": float(a[i]), "s_max": float(s[same].mean())}
    if not flag[i]:
        return out | {"W": 0.0, "at_end": False}
    lo, hi = run_about(flag, i)
    return out | {"W": float((hi - lo + 1) * DS), "at_end": bool(lo == 0 or hi == flag.size - 1)}


def length(lat: Lattice, pos: np.ndarray, g: dict[str, Any], near: float) -> float:
    from scipy.spatial import cKDTree
    ax, s = g["axis_xy"], g["axis_s"]
    pad = near + lat.dx
    r_lo = max(int(math.floor((lat.y1 - ax[:, 1].max() - pad) / lat.dx)), 0)
    r_hi = min(int(math.ceil((lat.y1 - ax[:, 1].min() + pad) / lat.dx)) + 1, lat.shape[0])
    c_lo = max(int(math.floor((ax[:, 0].min() - pad - lat.x0) / lat.dx)), 0)
    c_hi = min(int(math.ceil((ax[:, 0].max() + pad - lat.x0) / lat.dx)) + 1, lat.shape[1])
    if r_hi <= r_lo or c_hi <= c_lo:
        return 0.0
    pr, pc = np.nonzero(pos[r_lo:r_hi, c_lo:c_hi])
    if pr.size == 0:
        return 0.0
    cen = np.stack([lat.x0 + (pc + c_lo + 0.5) * lat.dx, lat.y1 - (pr + r_lo + 0.5) * lat.dx], axis=1)
    dd, _ = cKDTree(cen).query(ax)
    last = 0.0
    for si in s[dd <= near + 1e-9]:
        if si - last <= GAP_M + 1e-9:
            last = float(si)
        else:
            break
    return last


def measure_surface(lat: Lattice, pos: np.ndarray, incl: np.ndarray, A: np.ndarray, geo: dict[int, dict[str, Any]], T: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    pos = pos & incl
    rows = []
    for pid, g in geo.items():
        q: dict[str, Any] = {"pick_id": pid}
        for k in ("t1", "t2"):
            pts, s = T[pid][k]
            w = width(lat, pos, incl, A, pts, s)
            wn = width(lat, pos, incl, A, pts, s, near=NEAR_HEAD_M)
            q |= {f"W_{k}": w["W"], f"W_{k}_at_end": w.get("at_end"), f"W_{k}_s_max": w.get("s_max"), f"W_{k}_A_max": w.get("A_max"), f"W_{k}_left_out": w["n_left_out_samples"], f"Wnear_{k}": wn["W"]}
        L8, L4 = length(lat, pos, g, NEAR_M), length(lat, pos, g, NEAR_SENS_M)
        q |= {"L": L8, "L_share": L8 / g["L_div"], "L4": L4, "L4_share": L4 / g["L_div"]}
        rows.append(q)
    return rows


def edge_cells(valid: np.ndarray) -> np.ndarray:
    p = np.pad(valid, 1, constant_values=False)
    allnb = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return valid & ~allnb


def five_point(Z: np.ndarray, dx: float) -> np.ndarray:
    p = np.pad(Z, 1, constant_values=np.nan)
    return (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * Z) / dx ** 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", action="store_true")
    a = ap.parse_args()
    if a.estimate:
        print("ESTIMATE a40: post-processing only. Loading the four grids and building the package's stencils (15 s at 1 m in Addendum 36), the geometry of 67 hollows, "
              "17 surfaces x 67 hollows x 2 transects and 2 axis passes, five 11 m curvature grids at 1 m, the 12 m block routing of the domain, two figures: "
              "about 20 min on 2 CPUs = 0.7 core-hours; job limit 1 h (2 core-hours); stop and report at 10.", flush=True)
        return
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("measure", "x")))
    fv = c36.field_values()
    K0, U, D = fv["K0"], c36.U, c36.D
    G = {d: c36.load_grid(d) for d in SPACINGS}
    dom = G[1]["a23"]
    ny, nx = dom["shape"]
    lat = {d: Lattice(G[d]["x0"], G[d]["y1"], d, G[d]["Z"].shape) for d in SPACINGS}
    print(f"grids loaded; K0 {K0:.6e} D {D:.6e} U {U:.2e} [{time.time() - t0:.0f} s]", flush=True)

    geo = build_geometry(dom)
    assert len(geo) == 67
    T = {pid: {"t1": transect(g["head_xy"], g["t1_dir"]), "t2": transect(g["t2_xy"], g["t2_dir"])} for pid, g in geo.items()}
    grec = []
    for pid, g in geo.items():
        tw1, tw2 = traced_width(g, *T[pid]["t1"]), traced_width(g, *T[pid]["t2"])
        g["traced_W_t1"], g["traced_W_t2"] = tw1["W"], tw2["W"]
        grec.append({k: g[k] for k in ("pick_id", "head_xy", "t1_dir", "t2_xy", "t2_dir", "L_div", "s_up", "axis_in_polygon", "n_upstream_cells", "a28_fill_width_m", "head_in_polygon", "traced_W_t1", "traced_W_t2")}
                    | {"traced_t1_holds_head": tw1["holds_centre"], "traced_t2_holds_axis": tw2["holds_centre"], "traced_t1_at_end": tw1.get("at_end"), "traced_t2_at_end": tw2.get("at_end"), "n_axis_cells": int(g["axis_s"].size)})
    np.savez_compressed(out_path("measure", "geom.npz"), **{f"axis_{pid}": np.column_stack([g["axis_xy"], g["axis_s"]]) for pid, g in geo.items()})
    tw = np.array([g["traced_W_t1"] for g in geo.values()])
    print(f"geometry: 67 axes, median distance head line to divide {np.median([g['L_div'] for g in geo.values()]):.0f} m, median upper end {np.median([g['s_up'] for g in geo.values()]):.0f} m; "
          f"traced width on transect 1 median {np.median(tw):.1f} m (Addendum 28 fill width median {np.median([g['a28_fill_width_m'] for g in geo.values()]):.1f} m) [{time.time() - t0:.0f} s]", flush=True)

    # the 1 m sets of measure 3
    UL_all = np.zeros(ny * nx, dtype=bool)
    UL_no28 = np.zeros(ny * nx, dtype=bool)
    traced = np.zeros(ny * nx, dtype=bool)
    for pid, g in geo.items():
        UL_all[g["UL"]] = True
        if pid != DROP:
            UL_no28[g["UL"]] = True
        traced[g["poly"]] = True
    UL_all, UL_no28, traced = UL_all.reshape(ny, nx), UL_no28.reshape(ny, nx), traced.reshape(ny, nx)
    from a27_common import md_products
    fr0, fc0 = int(dom["rec"]["box"]["full_rows"][0]), int(dom["rec"]["box"]["full_cols"][0])
    off_r, off_c = (-fr0) % BLOCK, (-fc0) % BLOCK
    P = md_products(np.where(dom["domain"], dom["Z"], np.nan)[off_r:, off_c:], BLOCK, with_M=False)
    rr, cc = np.indices((ny, nx))
    br, bc = (rr - off_r) // BLOCK, (cc - off_c) // BLOCK
    okb = (br >= 0) & (bc >= 0) & (br < P["A"].shape[0]) & (bc < P["A"].shape[1])
    A12 = np.full((ny, nx), np.nan)
    A12[okb] = P["A"][br[okb], bc[okb]]
    hill_out = dom["domain"] & dom["poly"] & ~traced & np.isfinite(A12) & (A12 < HILL_A12_MAX)
    sets = {"UL": UL_all & dom["domain"], "UL_no28": UL_no28 & dom["domain"], "hill_out": hill_out}
    xy1 = np.stack([dom["x0"] + cc.ravel() + 0.5, dom["y1"] - rr.ravel() - 0.5], axis=1)
    cellmap = {}
    for d in SPACINGS:
        r_, c_, ok_ = lat[d].rc(xy1)
        cellmap[d] = (r_.reshape(ny, nx), c_.reshape(ny, nx), ok_.reshape(ny, nx))
    del xy1, rr, cc, br, bc
    print(f"sets: U_L {sets['UL'].sum():,} cells (without hollow 28: {sets['UL_no28'].sum():,}); hillslope outside traced hollows {hill_out.sum():,}; traced {traced.sum():,}; "
          f"12 m lattice offset ({off_r}, {off_c}) [{time.time() - t0:.0f} s]", flush=True)

    def shares(d: int, pos: np.ndarray, incl: np.ndarray) -> dict[str, Any]:
        r_, c_, ok_ = cellmap[d]
        out: dict[str, Any] = {}
        for k, m in sets.items():
            inc = m & ok_ & incl[r_, c_]
            n = int(inc.sum())
            out[k] = {"n_1m_cells": n, "share_positive": float((pos[r_, c_] & inc).sum() / n) if n else None}
        for k in ("UL", "UL_no28"):
            a_, b_ = out[k]["share_positive"], out["hill_out"]["share_positive"]
            out[f"ratio_{k}_over_hill_out"] = (a_ / b_) if (a_ is not None and b_) else None
        return out

    rec: dict[str, Any] = {"fixed": {"U": U, "K0": K0, "D": D, "m": c36.M}, "geometry": grec, "surfaces": {}, "grids": {}, "sets": {k: int(v.sum()) for k, v in sets.items()},
                           "constants": {"half_m": HALF_M, "ds": DS, "near_m": NEAR_M, "near_sens_m": NEAR_SENS_M, "gap_m": GAP_M, "reach_share": REACH_SHARE, "hill_A12_max": HILL_A12_MAX, "near_head_m": NEAR_HEAD_M}}
    masks: dict[str, np.ndarray] = {}

    def add(key: str, d: int, kind: str, pos: np.ndarray, incl: np.ndarray, A: np.ndarray, extra: dict[str, Any] | None = None, lattice: Lattice | None = None, with_shares: bool = True) -> None:
        t1 = time.time()
        L = lattice or lat[d]
        rows = measure_surface(L, pos, incl, A, geo, T)
        q = {"dx": d, "kind": kind, "per_hollow": rows, "share_positive_all_included": float((pos & incl).sum() / incl.sum())} | (extra or {})
        if with_shares:
            q["shares"] = shares(d if lattice is None else 1, pos & incl, incl)
        rec["surfaces"][key] = q
        w1 = np.array([r["W_t1"] if r["W_t1"] is not None else np.nan for r in rows])
        Ls = np.array([r["L"] for r in rows])
        sh = q.get("shares", {})
        print(f"{key}: W transect 1 median {np.nanmedian(w1):.2f} m ({np.nanmedian(w1) / L.dx:.2f} cells; {int((w1 == 0).sum())} zero); L median {np.median(Ls):.0f} m; reach the divide {int((np.array([r['L_share'] for r in rows]) >= REACH_SHARE).sum())}; "
              f"positive share {q['share_positive_all_included']:.3f}; U_L {sh.get('UL', {}).get('share_positive')}, outside {sh.get('hill_out', {}).get('share_positive')} [{time.time() - t1:.0f} s; {time.time() - t0:.0f} s]", flush=True)
        dump(json_ready(rec), out_path("measure", "measure.json"))

    am = (fv["ks"] / 0.50) ** (1.0 / c36.M)
    Z1m: dict[int, np.ndarray] = {}
    for d in SPACINGS:
        g = G[d]
        valid, fixed = g["valid"], g["fixed"]
        incl = valid & ~fixed & ~edge_cells(valid)
        ops = c36.Operators(g)
        rj, ri = ops.rj, ops.ri

        def lap_of(Z: np.ndarray) -> np.ndarray:
            return ops.to_grid(ops.M_diff0 @ Z[rj, ri].astype(float))

        # primary: plain AD at field values
        Z = np.load(rpath("A36_RUN", "fit", f"dx{d}_plain.npy")).astype(float)
        assert Z.shape == g["Z"].shape and np.isfinite(Z[valid]).all()
        z = Z[rj, ri]
        lap_f, adv_f = ops.M_diff0 @ z, ops.M_adv0 @ z
        co = c36.coefficients("plain", g, K0, {})
        k = co["cK"][rj, ri]
        inc_f = -k * adv_f
        resid = U - inc_f + D * lap_f
        iflat = incl[rj, ri]
        dis = (lap_f > 0) != (inc_f > U)
        lap = ops.to_grid(lap_f)
        l5 = five_point(np.where(valid, Z, np.nan), float(d))
        chk = np.abs(l5[incl] - lap[incl]).max() / np.abs(lap[incl]).max()
        z32 = np.load(rpath("A36_RUN", "fit", f"dx{d}_surfaces.npz"))["plain"]
        lap32 = lap_of(z32)
        ident = {"n_included": int(iflat.sum()), "n_valid": int(valid.sum()), "n_held": int(fixed.sum()), "n_edge": int(edge_cells(valid).sum()),
                 "share_disagree": float(dis[iflat].mean()), "n_disagree": int(dis[iflat].sum()), "max_abs_residual_over_U": float(np.abs(resid[iflat]).max() / U),
                 "stencil_vs_numpy_five_point_rel": float(chk), "z_max": float(Z[valid].max()),
                 "float32_sign_disagree_share": float(((lap32 > 0) != (lap > 0))[incl].mean())}
        rec["grids"][str(d)] = ident
        print(f"{d} m: {ident['n_included']:,} cells counted ({ident['n_held']} held, {ident['n_edge']:,} edge left out); Laplacian > 0 against incision > U disagree on {ident['n_disagree']} cells "
              f"({ident['share_disagree']:.2e}); max |residual| / U {ident['max_abs_residual_over_U']:.1e}; stencil against numpy {chk:.1e}; float32 copy flips the sign on {ident['float32_sign_disagree_share']:.2e} [{time.time() - t0:.0f} s]", flush=True)
        pos = (lap > 0) & incl
        masks[f"AD_{d}"] = np.packbits(pos)
        masks[f"incl_{d}"] = np.packbits(incl)
        add(f"AD_{d}", d, "primary", pos, incl, g["A"], {"share_positive_by_area": {lab: float(pos[incl & (g["A"] >= lo) & (g["A"] < hi)].mean()) if (incl & (g["A"] >= lo) & (g["A"] < hi)).any() else None
                                                                                   for lab, lo, hi in (("under_100", 0, 1e2), ("100_1000", 1e2, 1e3), ("1000_10000", 1e3, 1e4), ("over_10000", 1e4, np.inf))}})
        Z1m[d] = Z
        # report only: fitted AD
        if d == 1:
            zf = np.load(rpath("A23_RUN", "fits", "AD_surfaces.npz"))["AD"]
            fr = load_json(rpath("A23_RUN", "fits", "AD.json"))
        else:
            zf = np.load(rpath("A26_RUN", "fits", f"dx{d}_AD_surface.npz"))["AD"]
            fr = load_json(rpath("A26_RUN", "fits", f"dx{d}_AD.json"))
        zf = np.where(valid & ~np.isfinite(zf), g["Z"], zf)
        add(f"ADfit_{d}", d, "report_only_fitted", (lap_of(zf) > 0) & incl, incl, g["A"], {"fit": {"optimum_poly": fr.get("optimum_poly"), "K_over_K0_poly": fr.get("K_over_K0_poly"), "D_at_bound_poly": fr.get("D_at_bound_poly")}, "dtype": "float32"})
        # routing check: plain AD on the smoothed lidar's own D8
        p_s = rpath("A36_RUN", "fit", f"dx{d}_a4f_surfaces.npz")
        if os.path.exists(p_s):
            zs = np.load(p_s)["S1"]
            arr = np.load(rpath("A36_RUN", "fit", f"dx{d}_a4f_arrays.npz"))
            As = arr["A_d8"].astype(float)
            assert np.isfinite(zs[valid]).all()
            add(f"ADsm_{d}", d, "routing_check", (lap_of(zs) > 0) & incl, incl, np.where(np.isfinite(As), As, -np.inf), {"dtype": "float32", "areas": "D8 areas of the smoothed lidar's own routing (dx_a4f_arrays.npz, A_d8)"})
        else:
            rec["surfaces"][f"ADsm_{d}"] = {"missing": True}
        # measure 7: the split controls, hillslope cells only
        sub = "solve2" if d == 1 else "solve"
        zn = np.load(rpath("A37_RUN", sub, f"NSmin_dx{d}_last.npz"))
        assert abs(float(zn["S_c"]) - 0.50) < 1e-9
        net_min = g["net_C"] & valid & ~(g["A"] < am)
        zl = np.load(rpath("A36_RUN", "fit", f"dx{d}_surfaces.npz"))["split"]
        for key, zz, net in ((f"NS_{d}", zn["Z"].astype(float), net_min), (f"LS_{d}", zl.astype(float), g["net_C"] & valid)):
            zz = np.where(valid & ~np.isfinite(zz), g["Z"], zz)
            hs = incl & ~net
            lp = lap_of(zz)
            q = {"dx": d, "kind": "split_control_hillslope_cells", "n_network": int(net.sum()), "n_hillslope_cells": int(hs.sum()), "share_positive_hillslope": float((lp > 0)[hs].mean()),
                 "shares": shares(d, (lp > 0) & hs, hs), "laplacian_median_hillslope": float(np.median(lp[hs])), "minus_U_over_D": -U / D}
            rec["surfaces"][key] = q
            masks[key] = np.packbits((lp > 0) & hs)
            print(f"{key}: hillslope cells with Laplacian > 0: {q['share_positive_hillslope']:.4f}; in U_L {q['shares']['UL']['share_positive']}; outside the traced hollows {q['shares']['hill_out']['share_positive']}; "
                  f"median Laplacian {q['laplacian_median_hillslope']:.4g} (-U/D {-U / D:.4g}) [{time.time() - t0:.0f} s]", flush=True)
        dump(json_ready(rec), out_path("measure", "measure.json"))

    # measure 6: the 11 m curvature window on the 1 m lattice
    from a25_common import full_window_mask
    from a26_measures import resample_to_1m

    from lemcvt.measure.hilltop_curvature import total_curvature
    lat1 = lat[1]
    for key, d in [("LID11", 0)] + [(f"AD11_{d}", d) for d in SPACINGS]:
        if d == 0:
            Zs = dom["Z"]
        elif d == 1:
            Zs = Z1m[1]
        else:
            Zs = resample_to_1m(np.where(G[d]["valid"], Z1m[d], np.nan), G[d], dom)
        Zs = np.where(dom["domain"], Zs, np.nan)
        C = total_curvature(Zs, W_CURV, 1.0, 1.0)
        incl = full_window_mask(Zs) & dom["domain"] & ~dom["outlets"] & np.isfinite(C)
        pos = (C > 0) & incl
        masks[key] = np.packbits(pos)
        add(key, max(d, 1), "curvature_11m_window", pos, incl, dom["A"], {"source_grid_m": d if d else "lidar", "n_included": int(incl.sum())}, lattice=lat1)
    np.savez_compressed(out_path("measure", "masks.npz"), **masks)
    rec["wall_s"] = time.time() - t0
    dump(json_ready(rec), out_path("measure", "measure.json"))
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
