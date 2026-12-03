#!/usr/bin/env python3
"""Addendum 28, the field bracket (directive section 3) and the bracket test (sections 4 and 5).

  --stage field   per hollow, from Steve's heads (version 2) and traced colluvial hollows alone: the head cell, the downslope
                  reference path, the toe and the toe distance T, the upper hollow and the lower fill, the upslope extent, the fill
                  width at the head; reading F-1; the version 1 -> 2 head differences.
  --stage test    each model's channel cells (4), its downslope start d, upslope extent u, signed position p and class in every
                  hollow (5), A S^2 on the lidar at each start, the sensitivities, and the readings B-0 to B-3.
Outputs <A28 run>/bracket/{field.json,field.npz,test.json,per_hollow.parquet,masks.npz}.

Choices made in applying the directive (listed in the report's appendix):
  - A polygon cell is a 1 m cell of the domain box whose centre is inside the traced polygon. A head is "inside" if it is in the
    polygon or within 2 m of its boundary.
  - Head cell: the cell with the largest lidar 1 m D8 area among the cells whose centre is within 5 m of the head.
  - "Within 5 m of the head cell" (upper hollow, u): the cells whose centre is within 5 m of the head cell's centre (the head disk).
  - The downslope reference path starts at the head cell and follows the D8 of the lidar smoothed at 6 m (Addendum 24's routing,
    read from its run) for 300 m. Path cells in the first 2 m count as inside the polygon (the head-inside tolerance); when the
    head cell lies outside the polygon although the head is inside it, the first 5 m do (the head cell may be 5 m from the head).
    Toe = the last path cell before the first cell outside the polygon; T = the path distance to it; T <= 2 m is set to 0. A path
    that never leaves the polygon within 300 m has T = its length (flagged).
  - Upper hollow: polygon cells whose lidar 1 m D8 path reaches the head disk through polygon cells only. A flow length to the
    head cell = the D8 path length to the first cell of the head disk plus that cell's straight distance to the head cell.
  - Fill width at the head: on the line through the head point perpendicular to the chord from the head cell to the downslope path
    cell 20 m along, the length of the piece of the polygon that holds the head (the nearest piece when the head is outside); the
    total length of the line inside the polygon is recorded beside it.
  - d: the first path cell (from the head cell) where some channel cell of the model lies within the lateral tolerance (centre to
    centre) and this keeps holding over the next 5 m of path (Addendum 27's walk); "no channel" if none within the path.
  - u: over upper-hollow cells that are channel and whose D8 path to the head disk runs through channel cells of the upper hollow
    only, the largest flow length to the head cell; the cell that attains it is the model's position when p > 0.
  - p = +u if u exceeds the tolerance (10 m), else -d. The tolerance sensitivities (5, 15 m) change both this and the class
    limits. Classes as the directive's table; "no channel" with u within the tolerance is class 4 and has no p.
  - Summaries of p are over the hollows that have one; for reading B-2 a hollow without a channel is given p = -300 m (the search
    length).
  - AD rule 2: K A^m S > |D lap z| with lap z the sum over the valid 4-neighbours of (z_n - z) on the AD surface (the model's
    no-flux five-point stencil, 1 m cells), A the lidar 1 m D8 area and S the drop of the AD surface to the lidar D8 receiver.
  - The coarse AD grids (2, 4, 8 m) are read on the 1 m grid at the coarse cell holding each 1 m cell centre.
  - A S^2 at a position: the Addendum 27 measurement (the 12 m lidar cell holding it, the largest-area cell of the 3 x 3 block,
    the 10 m upslope slope). At the 67 heads the position is the head point's own 1 m cell (as Addendum 27 at the picks).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a23_common import (  # noqa: E402
    DCOL,
    DROW,
    RESULTS_ROOT,
    M,
    U,
    dump,
    json_ready,
    load_domain,
    load_json,
    receiver_rc,
    slurm_record,
)
from a23_common import out_path as a23_out  # noqa: E402
from a24_common import a16_table1_rows, path_1m  # noqa: E402
from a26_common import load_grid  # noqa: E402
from a27_common import a26_path, head_cell  # noqa: E402
from a28_common import (  # noqa: E402
    AD2_FACTOR,
    AD2_FACTOR_SENS,
    AD_SHARE,
    AD_SHARE_SENS,
    B0_MIN,
    B1_MAX_CLASS1,
    B1_MIN,
    B2_MARGIN,
    B3_MAX_CYCLE,
    B_STAR,
    F1_RANGE,
    HEAD_INSIDE_TOL_M,
    HOLD_M,
    LATERAL_M,
    LATERAL_SENS_M,
    MD_RANGE_T,
    MODELS,
    NO_CHANNEL_M,
    PATH_DOWN_M,
    PLAIN,
    PRIMARY,
    REENTRY_M,
    TOE_ZERO_M,
    TOL_M,
    TOL_SENS_M,
    WIDTH_DIR_M,
    a27_path,
    c_star,
    heads_v1,
    heads_v2,
    hollows,
    out_path,
    pct,
    unpack,
)

A24 = os.path.join(RESULTS_ROOT, os.environ["A24_RUN"])
A16_TABLE1 = os.path.join(RESULTS_ROOT, "20261118T185206Z_a16_tile_finish", "md_georef", "md1989_table1.csv")


# ----------------------------------------------------------------------------- geometry helpers

def disk_offsets(radius: float) -> tuple[np.ndarray, np.ndarray]:
    r = int(np.ceil(radius))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    ok = xx ** 2 + yy ** 2 <= radius ** 2 + 1e-9
    return yy[ok], xx[ok]


def rasterise(ring_rc: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Cells (rows, cols) whose centre is inside the ring given in continuous index coordinates (row, col)."""
    from matplotlib.path import Path
    r0, c0 = np.floor(ring_rc.min(axis=0)).astype(int) - 1
    r1, c1 = np.ceil(ring_rc.max(axis=0)).astype(int) + 1
    r0, c0, r1, c1 = max(r0, 0), max(c0, 0), min(r1, shape[0]), min(c1, shape[1])
    rr, cc = np.mgrid[r0:r1, c0:c1]
    inside = Path(ring_rc).contains_points(np.column_stack([rr.ravel() + 0.5, cc.ravel() + 0.5]))
    return rr.ravel()[inside], cc.ravel()[inside]


def ring_distance(ring_xy: np.ndarray, x: float, y: float) -> float:
    a, b = ring_xy[:-1], ring_xy[1:]
    ab = b - a
    t = np.clip(((x - a[:, 0]) * ab[:, 0] + (y - a[:, 1]) * ab[:, 1]) / np.maximum((ab ** 2).sum(axis=1), 1e-12), 0, 1)
    return float(np.hypot(a[:, 0] + t * ab[:, 0] - x, a[:, 1] + t * ab[:, 1] - y).min())


def ring_area(ring_xy: np.ndarray) -> float:
    x, y = ring_xy[:, 0], ring_xy[:, 1]
    return float(abs(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])) / 2.0)


def line_pieces(ring_xy: np.ndarray, x: float, y: float, nx_: float, ny_: float) -> list[tuple[float, float]]:
    """The pieces (t0, t1) of the line (x, y) + t (nx_, ny_) inside the ring (t in metres; the direction is a unit vector)."""
    a, b = ring_xy[:-1], ring_xy[1:]
    ex, ey = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
    den = nx_ * ey - ny_ * ex
    ok = np.abs(den) > 1e-12
    wx, wy = a[:, 0] - x, a[:, 1] - y
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (wx * ey - wy * ex) / den
        s = (wx * ny_ - wy * nx_) / den
    hit = ok & (s >= 0) & (s < 1)
    ts = np.sort(t[hit])
    return [(float(ts[i]), float(ts[i + 1])) for i in range(0, ts.size - 1, 2)]


# ----------------------------------------------------------------------------- stage: field

def load_common() -> dict[str, Any]:
    dom = load_domain()
    FDs = np.load(os.path.join(A24, "parta", "parta.npz"))["FD1_smoothed6"]
    assert FDs.shape == dom["shape"], (FDs.shape, dom["shape"])
    dom["FDs"] = FDs
    return dom


def stage_field(dom: dict[str, Any], t0: float) -> None:
    hv2, hv1, hol = heads_v2(), heads_v1(), hollows()
    x0, y1 = dom["x0"], dom["y1"]
    ny, nx = dom["shape"]
    A = np.where(dom["domain"], dom["A"], np.nan)
    nr, nc, good = receiver_rc(dom["FD"])
    a27ax = {q["pick_id"]: q for q in load_json(a27_path("heads", "axes.json"))["per_pick"]}
    dy5, dx5 = disk_offsets(LATERAL_M)
    v1 = {q["pick_id"]: q for q in hv1}
    diffs = []
    for h in hv2:
        o = v1.get(h["pick_id"])
        mv = None if o is None else float(np.hypot(h["x"] - o["x"], h["y"] - o["y"]))
        if o is None or mv > 1e-6:
            diffs.append({"pick_id": h["pick_id"], "change": "new" if o is None else "moved", "moved_m": mv, "x_v1": None if o is None else o["x"], "y_v1": None if o is None else o["y"],
                          "x_v2": h["x"], "y_v2": h["y"], "origin": h["origin"]})
    arrays: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    for h, g in zip(hv2, hol, strict=True):
        pid = h["pick_id"]
        assert g["pick_id"] == pid
        ring = g["ring"]
        ring_rc = np.column_stack([y1 - ring[:, 1], ring[:, 0] - x0])
        pr, pc = rasterise(ring_rc, (ny, nx))
        poly = np.zeros((ny, nx), dtype=bool)
        poly[pr, pc] = True
        r, c = int(np.floor(y1 - h["y"])), int(np.floor(h["x"] - x0))
        from matplotlib.path import Path
        head_in_exact = bool(Path(ring_rc).contains_point((y1 - h["y"], h["x"] - x0)))
        out_by = 0.0 if head_in_exact else ring_distance(ring, h["x"], h["y"])
        # 1. the head cell
        rr, cc = r + dy5, c + dx5
        cen = np.hypot(rr + 0.5 - (y1 - h["y"]), cc + 0.5 - (h["x"] - x0)) <= LATERAL_M
        rr, cc = rr[cen], cc[cen]
        k = int(np.nanargmax(A[rr, cc]))
        hr, hc = int(rr[k]), int(cc[k])
        # 2. the downslope reference path
        cells, dist = path_1m(dom["FDs"], hr, hc, max_m=PATH_DOWN_M)
        cells = cells.astype(int)
        ins = poly[cells[:, 0], cells[:, 1]]
        lead = LATERAL_M if (not poly[hr, hc] and out_by <= HEAD_INSIDE_TOL_M) else HEAD_INSIDE_TOL_M
        ins_t = ins | (dist <= lead + 1e-9)
        ex = np.nonzero(~ins_t)[0]
        if ex.size:
            e = int(ex[0])
            i_toe = e - 1
            reenter = bool(np.any(ins[(dist > dist[e]) & (dist <= dist[e] + REENTRY_M)]))
            no_exit = False
        else:
            i_toe, reenter, no_exit = len(dist) - 1, False, True
        T = float(dist[i_toe])
        if T <= TOE_ZERO_M + 1e-9:
            T, i_toe = 0.0, 0
        # 4-5. the upper hollow and the flow lengths to the head cell
        disk = np.zeros((ny, nx), dtype=bool)
        dr_, dc_ = hr + dy5, hc + dx5
        okd = (dr_ >= 0) & (dr_ < ny) & (dc_ >= 0) & (dc_ < nx)
        disk[dr_[okd], dc_[okd]] = True
        flow = np.full((ny, nx), np.nan)
        state = np.zeros((ny, nx), dtype=np.int8)          # 0 unknown, 1 reaches the head disk through polygon cells, 2 does not
        state[disk] = 1
        flow[disk] = np.hypot(np.nonzero(disk)[0] - hr, np.nonzero(disk)[1] - hc)
        for a, b in zip(pr.tolist(), pc.tolist(), strict=True):
            if state[a, b]:
                continue
            chain = []
            ca, cb = a, b
            while True:
                if state[ca, cb]:
                    res = int(state[ca, cb])
                    break
                if not poly[ca, cb]:
                    res = 2
                    state[ca, cb] = 2
                    break
                chain.append((ca, cb))
                if not good[ca, cb]:
                    res = 2
                    break
                ca, cb = int(nr[ca, cb]), int(nc[ca, cb])
            nxt = (ca, cb)
            for qa, qb in reversed(chain):
                state[qa, qb] = res
                if res == 1:
                    flow[qa, qb] = flow[nxt] + np.hypot(qa - nxt[0], qb - nxt[1])
                nxt = (qa, qb)
        upper = poly & (state == 1)
        ur, uc = np.nonzero(upper)
        fl = flow[ur, uc]
        order = np.argsort(fl, kind="stable")
        ur, uc, fl = ur[order], uc[order], fl[order]
        idx = np.full((ny, nx), -1, dtype=np.int64)
        idx[ur, uc] = np.arange(ur.size)
        rcv = np.where(disk[ur, uc], -2, idx[nr[ur, uc], nc[ur, uc]])     # -2: the cell is in the head disk (base); -1: its receiver is a disk cell outside the polygon (base)
        base = disk[ur, uc] | disk[nr[ur, uc], nc[ur, uc]]
        rcv = np.where(base, -2, rcv)
        assert not np.any(rcv == -1), f"hollow {pid}: an upper-hollow cell's receiver is neither upper hollow nor the head disk"
        extent = float(fl.max()) if fl.size else 0.0
        # 6. the fill width at the head
        j20 = int(np.searchsorted(dist, WIDTH_DIR_M - 1e-9))
        j20 = min(max(j20, 1), len(dist) - 1)
        vx, vy = float(cells[j20, 1] - cells[0, 1]), float(-(cells[j20, 0] - cells[0, 0]))       # east, north
        vn = np.hypot(vx, vy)
        px, py = -vy / vn, vx / vn
        pieces = line_pieces(ring, h["x"], h["y"], px, py)
        total_w = float(sum(b - a for a, b in pieces))
        if pieces:
            hold = [q for q in pieces if q[0] <= 0 <= q[1]]
            piece = hold[0] if hold else min(pieces, key=lambda q: min(abs(q[0]), abs(q[1])))
            width = float(piece[1] - piece[0])
        else:
            piece, width = (0.0, 0.0), 0.0
        ax = a27ax.get(pid)
        rows.append({"pick_id": pid, "x": h["x"], "y": h["y"], "row": r, "col": c, "origin": h["origin"], "in_domain": bool(dom["domain"][r, c]), "in_md_polygon": bool(dom["poly"][r, c]),
                     "head_in_polygon": head_in_exact, "head_outside_by_m": out_by, "head_cell_row": hr, "head_cell_col": hc, "head_cell_area_m2": float(A[hr, hc]),
                     "head_cell_dist_m": float(np.hypot(hr + 0.5 - (y1 - h["y"]), hc + 0.5 - (h["x"] - x0))), "head_cell_in_polygon": bool(poly[hr, hc]), "lead_m": lead,
                     "polygon_area_m2": ring_area(ring), "polygon_cells": int(pr.size), "upper_cells": int(upper.sum()), "lower_cells": int(pr.size - upper.sum()),
                     "upslope_extent_m": extent, "T_m": T, "toe_row": int(cells[i_toe, 0]), "toe_col": int(cells[i_toe, 1]), "path_len_m": float(dist[-1]), "no_exit_within_path": no_exit,
                     "reenters_within_30m": reenter, "fill_width_m": width, "fill_width_total_m": total_w, "n_width_pieces": len(pieces), "width_t0": piece[0], "width_t1": piece[1],
                     "width_dir_east": px, "width_dir_north": py, "a27_axis_above_m": None if ax is None else float(ax["L_above_m"]),
                     "tool_area_m2": float(g["tool"]["area_m2"]), "tool_head_inside": int(g["tool"]["head_inside"]), "tool_head_outside_by_m": float(g["tool"]["head_outside_by_m"]),
                     "polygon_cells_outside_domain": int((poly & ~dom["domain"]).sum())})
        arrays[f"path_{pid}"] = cells.astype(np.int32)
        arrays[f"pdist_{pid}"] = dist.astype(np.float32)
        arrays[f"poly_{pid}"] = (pr.astype(np.int64) * nx + pc).astype(np.int32)
        arrays[f"upper_{pid}"] = (ur.astype(np.int64) * nx + uc).astype(np.int32)
        arrays[f"uflow_{pid}"] = fl.astype(np.float32)
        arrays[f"urecv_{pid}"] = rcv.astype(np.int32)
        arrays[f"ring_{pid}"] = ring
    df = pd.DataFrame(rows)
    t1w = _table1_width()
    fw = df.fill_width_m.to_numpy()
    f1 = float(np.median(fw) / np.median(t1w["width"]))
    both = df.a27_axis_above_m.notna()
    rec = {"n": len(rows), "per_hollow": rows, "v1_to_v2": diffs,
           "summary": {k: pct(df[k].to_numpy()) for k in ("polygon_area_m2", "upper_cells", "lower_cells", "upslope_extent_m", "T_m", "fill_width_m", "fill_width_total_m", "head_cell_dist_m", "head_cell_area_m2")}
           | {"a27_axis_above_m": pct(df.a27_axis_above_m.dropna().to_numpy()), "upslope_extent_m_heads_1_64": pct(df.upslope_extent_m[both].to_numpy())},
           "counts": {"heads_in_polygon": int(df.head_in_polygon.sum()), "heads_outside_within_2m": int(((~df.head_in_polygon) & (df.head_outside_by_m <= HEAD_INSIDE_TOL_M)).sum()),
                      "heads_outside_beyond_2m": int((df.head_outside_by_m > HEAD_INSIDE_TOL_M).sum()), "head_cell_outside_polygon": int((~df.head_cell_in_polygon).sum()),
                      "T_zero": int((df.T_m == 0).sum()), "T_under_10": int((df.T_m < 10).sum()), "reenters_within_30m": int(df.reenters_within_30m.sum()), "no_exit_within_path": int(df.no_exit_within_path.sum()),
                      "extent_exceeds_a27_axis": int((df.upslope_extent_m[both] > df.a27_axis_above_m[both]).sum()), "n_with_a27_axis": int(both.sum()),
                      "heads_in_domain": int(df.in_domain.sum()), "heads_in_md_polygon": int(df.in_md_polygon.sum()), "width_more_than_one_piece": int((df.n_width_pieces > 1).sum()),
                      "hollows_with_cells_outside_domain": int((df.polygon_cells_outside_domain > 0).sum())},
           "table1_width": {"n": int(t1w["width"].size), **pct(t1w["width"]), "source": t1w["source"]},
           "F1": {"median_width_m": float(np.median(fw)), "table1_median_m": float(np.median(t1w["width"])), "ratio": f1, "range": list(F1_RANGE), "holds": bool(F1_RANGE[0] <= f1 <= F1_RANGE[1])},
           "tool_check": {"max_abs_area_diff_m2": float(np.max(np.abs(df.polygon_area_m2 - df.tool_area_m2))), "head_inside_agrees": int((df.head_in_polygon.astype(int) == df.tool_head_inside).sum())}}
    np.savez_compressed(out_path("bracket", "field.npz"), **arrays)
    dump(json_ready(rec), out_path("bracket", "field.json"))
    s = rec["summary"]
    print(f"field bracket, {len(rows)} hollows: polygon area median {s['polygon_area_m2']['median']:,.0f} m2; upper hollow {s['upper_cells']['median']:,.0f} cells, lower fill {s['lower_cells']['median']:,.0f}; "
          f"upslope extent {s['upslope_extent_m']['median']:.0f} m ({s['upslope_extent_m']['q25']:.0f}-{s['upslope_extent_m']['q75']:.0f}); T {s['T_m']['median']:.0f} m ({s['T_m']['q25']:.0f}-{s['T_m']['q75']:.0f}); "
          f"fill width {s['fill_width_m']['median']:.0f} m ({s['fill_width_m']['q25']:.0f}-{s['fill_width_m']['q75']:.0f}) against Table 1 {rec['table1_width']['median']:.0f} "
          f"({rec['table1_width']['q25']:.0f}-{rec['table1_width']['q75']:.0f}); F-1 ratio {f1:.2f} -> {'holds' if rec['F1']['holds'] else 'fails'}", flush=True)
    print(f"counts: {rec['counts']}; tool check {rec['tool_check']}; v1 -> v2: {[(q['pick_id'], q['change'], None if q['moved_m'] is None else round(q['moved_m'], 1)) for q in diffs]} [{time.time() - t0:.0f} s]", flush=True)


def _table1_width() -> dict[str, Any]:
    import csv
    with open(A16_TABLE1) as f:
        rd = list(csv.DictReader(f))
    assert "colluvial_fill_width_m" in rd[0]
    return {"width": np.array([float(r["colluvial_fill_width_m"]) for r in rd]), "source": "the fourth column of the Addendum 16 transcription of M&D (1989) Table 1"}


# ----------------------------------------------------------------------------- stage: test

def load_field() -> tuple[pd.DataFrame, dict[int, dict[str, np.ndarray]], dict[str, Any]]:
    rec = load_json(out_path("bracket", "field.json"))
    z = np.load(out_path("bracket", "field.npz"))
    df = pd.DataFrame(rec["per_hollow"]).set_index("pick_id")
    H = {int(pid): {"path": z[f"path_{pid}"].astype(int), "dist": z[f"pdist_{pid}"].astype(float), "upper": z[f"upper_{pid}"].astype(np.int64), "uflow": z[f"uflow_{pid}"].astype(float),
                    "urecv": z[f"urecv_{pid}"].astype(np.int64)} for pid in df.index}
    return df, H, rec


def near(cond: np.ndarray, r_cells: float) -> np.ndarray:
    from scipy.ndimage import distance_transform_edt
    if not cond.any():
        return np.zeros(cond.shape, dtype=bool)
    return distance_transform_edt(~cond) <= r_cells + 1e-9


def walk(c: np.ndarray, dist: np.ndarray) -> int | None:
    for i in np.nonzero(c)[0].tolist():
        j = int(np.searchsorted(dist, dist[i] + HOLD_M + 1e-9, side="right"))
        if c[i:j].all():
            return i
    return None


def ad_fields(dom: dict[str, Any]) -> dict[str, Any]:
    """Rule 1 and rule 2 quantities of the fitted AD model on the 1 m box: incision E = K A^m S and the diffusion term D lap z."""
    ad = load_json(a23_out("fits", "AD.json"))["optimum_poly"]
    Z = np.load(a23_out("fits", "AD_surfaces.npz"))["AD"].astype(float)
    nr, nc, good = receiver_rc(dom["FD"])
    rr, cc = np.indices(dom["shape"])
    d = np.hypot(nr - rr, nc - cc).astype(float)
    S = np.full(dom["shape"], np.nan)
    ok = good & dom["domain"]
    S[ok] = (Z[ok] - Z[nr[ok], nc[ok]]) / d[ok]
    with np.errstate(invalid="ignore"):
        E = ad["K"] * np.power(dom["A"], M) * S
    Zd = np.where(dom["domain"], Z, np.nan)
    lap = np.zeros(dom["shape"])
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nb = np.full(dom["shape"], np.nan)
        src = Zd[max(dr, 0):dom["shape"][0] + min(dr, 0), max(dc, 0):dom["shape"][1] + min(dc, 0)]
        nb[max(-dr, 0):dom["shape"][0] + min(-dr, 0), max(-dc, 0):dom["shape"][1] + min(-dc, 0)] = src
        lap += np.where(np.isfinite(nb), nb - Zd, 0.0)
    lap[~dom["domain"]] = np.nan
    return {"E": np.nan_to_num(E, nan=-np.inf), "Dlap": ad["D"] * lap, "K": ad["K"], "D": ad["D"]}


def coarse_ad(dom: dict[str, Any], dx: int, share: float) -> tuple[np.ndarray, dict[str, Any]]:
    G = load_grid(dx)
    f = load_json(a26_path("fits", f"dx{dx}_AD.json"))["optimum_poly"]
    Zg = np.load(a26_path("fits", f"dx{dx}_AD_surface.npz"))["AD"].astype(float)
    nr, nc, good = receiver_rc(G["FD"])
    rr, cc = np.indices(G["shape"])
    d = np.hypot(nr - rr, nc - cc) * dx
    S = np.full(G["shape"], np.nan)
    ok = good & G["domain"] & np.isfinite(Zg)
    ok &= np.isfinite(Zg[np.clip(nr, 0, G["shape"][0] - 1), np.clip(nc, 0, G["shape"][1] - 1)])
    S[ok] = (Zg[ok] - Zg[nr[ok], nc[ok]]) / d[ok]
    with np.errstate(invalid="ignore"):
        Eg = np.nan_to_num(f["K"] * np.power(G["A"], M) * S, nan=-np.inf)
    ny, nx = dom["shape"]
    y = dom["y1"] - np.arange(ny) - 0.5
    x = dom["x0"] + np.arange(nx) + 0.5
    R = np.floor((G["y1"] - y) / dx).astype(int)
    C = np.floor((x - G["x0"]) / dx).astype(int)
    okr, okc = (R >= 0) & (R < G["shape"][0]), (C >= 0) & (C < G["shape"][1])
    out = np.zeros((ny, nx), dtype=bool)
    sub = Eg[np.clip(R, 0, G["shape"][0] - 1)][:, np.clip(C, 0, G["shape"][1] - 1)] >= share * U
    out[np.ix_(okr, okc)] = sub[np.ix_(okr, okc)]
    return out & dom["domain"], {"K": f["K"], "D": f["D"]}


def selfcons_masks(name: str, shape: tuple[int, int]) -> tuple[dict[str, Any] | None, dict[int, np.ndarray]]:
    pj, pz = out_path("selfcons", f"{name}.json"), out_path("selfcons", f"{name}_masks.npz")
    if not (os.path.exists(pj) and os.path.exists(pz)):
        return None, {}
    z = np.load(pz)
    return load_json(pj), {int(k[2:]): unpack(z[k], shape) for k in z.files}


def classify(p: float, T: float, tol: float) -> int:
    if not np.isfinite(p):
        return 4
    if p > tol:
        return 1
    if p >= -tol:
        return 2
    if p >= -(T + tol):
        return 3
    return 4


def stage_test(dom: dict[str, Any], t0: float) -> None:
    from scipy.stats import ks_2samp
    C = c_star()
    df, H, frec = load_field()
    ids = df.index.tolist()
    ny, nx = dom["shape"]
    K0 = float(dom["rec"]["measured"]["K0"])
    bx = dom["rec"]["box"]
    fr0, fc0 = int(bx["full_rows"][0]), int(bx["full_cols"][0])
    zb = np.load(a27_path("scale", f"lidar_b{B_STAR}.npz"))
    Lb = {"A": zb["A"].astype(float), "S": zb["S"].astype(float), "R0": int(zb["R0"]), "C0": int(zb["C0"])}

    def read_T(r: int, c: int) -> tuple[float, float, float]:
        R, Cc = (fr0 + r) // B_STAR - Lb["R0"], (fc0 + c) // B_STAR - Lb["C0"]
        hr, hc = head_cell(Lb["A"], R, Cc)
        a, s = float(Lb["A"][hr, hc]), float(Lb["S"][hr, hc])
        return a, s, (a * max(s, 0.0) ** 2 if np.isfinite(s) else 0.0)

    T_heads = np.array([read_T(int(df.row[p]), int(df.col[p]))[2] for p in ids])
    dump({"pick_id": ids, "T": T_heads.tolist()}, out_path("bracket", "heads_AS2.json"))
    # ---- the models' channel cells
    cond: dict[str, np.ndarray] = {}
    info: dict[str, Any] = {}
    ad = ad_fields(dom)
    dmn = dom["domain"]
    cond["AD1"] = ad["E"] >= AD_SHARE * U
    for s in AD_SHARE_SENS:
        cond[f"AD1_share{s:g}"] = ad["E"] >= s * U
    with np.errstate(invalid="ignore"):
        cond["AD2"] = (ad["E"] > AD2_FACTOR * np.abs(ad["Dlap"])) & dmn
        cond["AD2_x2"] = (ad["E"] > AD2_FACTOR_SENS * np.abs(ad["Dlap"])) & dmn
    info["AD1"] = {"K_over_K0": ad["K"] / K0, "D": ad["D"], "share_of_domain_cells": float(cond["AD1"][dmn].mean())}
    info["AD2"] = {"share_of_domain_cells": float(cond["AD2"][dmn].mean()), "share_of_domain_cells_x2": float(cond["AD2_x2"][dmn].mean()),
                   "share_of_rule1_cells_also_rule2": float((cond["AD1"] & cond["AD2"])[dmn].sum() / max(cond["AD1"][dmn].sum(), 1)),
                   "median_abs_Dlap_over_U": float(np.nanmedian(np.abs(ad["Dlap"][dmn])) / U), "median_E_over_U": float(np.median(ad["E"][dmn & np.isfinite(ad["E"])]) / U)}
    for dx in (2, 4, 8):
        cond[f"AD1_dx{dx}"], q = coarse_ad(dom, dx, AD_SHARE)
        info[f"AD1_dx{dx}"] = {"K_over_K0": q["K"] / K0, "D": q["D"], "share_of_domain_cells": float(cond[f"AD1_dx{dx}"][dmn].mean())}
    m27 = np.load(a27_path("heads", "masks.npz"))
    for k28, k27 in (("SC", "SC"), ("NL1", "NL1"), ("PF_C", "PF_C"), ("OBS", "obs_rule")):
        cond[k28] = unpack(m27[k27], dom["shape"])
        info[k28] = {"n_mask": int(cond[k28].sum()), "source": f"Addendum 27 masks.npz:{k27}"}
    assert np.array_equal(cond["PF_C"], dom["net_C"])
    by_iter: dict[str, dict[int, np.ndarray]] = {}
    sc_rec: dict[str, Any] = {}
    for name in ("SCF", "NSC", "NSCL"):
        rec, masks = selfcons_masks(name, dom["shape"])
        if rec is None:
            continue
        sc_rec[name] = rec
        if rec["status"] not in ("running", "converged", "cycle", "max_iter") or not any("mse_poly" in q for q in rec["iterations"]):
            info[name] = {"status": rec["status"], "scored_iteration": None, "finished": rec["status"] != "running", "no_surface": True}
            if any(k >= 1 for k in masks):
                # the networks the stopped run found (including the one it could not be solved on): classes for the report's table only, no model row
                by_iter[name + "_networks"] = {k: v for k, v in masks.items() if k >= 1}
            continue      # the run stopped (or has not finished a pass): there is no model surface to read a network from
        masks = {k: v for k, v in masks.items() if k == 0 or any(q["iteration"] == k and "mse_poly" in q for q in rec["iterations"])}
        scored = rec.get("used_iteration") or max(k for k in masks)
        by_iter[name] = {k: v for k, v in masks.items() if k >= 1}
        cond[name] = masks[scored]
        info[name] = {"status": rec["status"], "scored_iteration": scored, "n_mask": int(masks[scored].sum()), "finished": rec["status"] != "running", "cycle_length": rec.get("cycle_length")}
    sc_all = np.load(a27_path("heads", "selfcons_masks_all.npz"))
    by_iter["SC"] = {int(q[2:]): unpack(sc_all[q], dom["shape"]) for q in sc_all.files}
    assert np.array_equal(by_iter["SC"][20], cond["SC"])
    np.savez_compressed(out_path("bracket", "masks.npz"), **{k: np.packbits(v) for k, v in cond.items()})
    print("channel cells ready: " + "; ".join(f"{k} {int(v[dmn].sum()):,}" for k, v in cond.items()) + f" [{time.time() - t0:.0f} s]", flush=True)
    print(f"AD rule 2: {info['AD2']}", flush=True)

    def measure(mask: np.ndarray, lateral: float, tol: float) -> list[dict[str, Any]]:
        cn = near(mask, lateral)
        flat = mask.ravel()
        rows = []
        for pid in ids:
            h = H[pid]
            T = float(df.T_m[pid])
            i = walk(cn[h["path"][:, 0], h["path"][:, 1]], h["dist"])
            d = None if i is None else float(h["dist"][i])
            ch = flat[h["upper"]]
            okc = np.zeros(ch.size, dtype=bool)
            rc = h["urecv"]
            for j in np.nonzero(ch)[0].tolist():
                okc[j] = rc[j] == -2 or okc[rc[j]]
            if okc.any():
                j = int(np.nonzero(okc)[0][-1])              # the cells are sorted by flow length
                u, upos = float(h["uflow"][j]), int(h["upper"][j])
            else:
                u, upos = 0.0, -1
            if u > tol:
                p, pr_, pc_ = u, upos // nx, upos % nx
            elif d is not None:
                p, pr_, pc_ = (-d if d > 0 else 0.0), int(h["path"][i, 0]), int(h["path"][i, 1])
            else:
                p, pr_, pc_ = np.nan, -1, -1
            cls = classify(p, T, tol)
            out_d = 0.0
            pp = p if np.isfinite(p) else -NO_CHANNEL_M
            out_d = max(0.0, pp - tol, -(T + tol) - pp)
            row = {"pick_id": pid, "T_m": T, "d_m": np.nan if d is None else d, "u_m": u, "p_m": p, "class": cls, "no_channel": bool(d is None), "row": pr_, "col": pc_, "outside_m": out_d,
                   "upper_cells": int(ch.size), "upper_channel_cells": int(ch.sum()), "upper_connected_cells": int(okc.sum())}
            if pr_ >= 0:
                a_, s_, t_ = read_T(pr_, pc_)
                row.update({"A_start": a_, "S_start": s_, "T_start": t_})
            else:
                row.update({"A_start": np.nan, "S_start": np.nan, "T_start": np.nan})
            rows.append(row)
        return rows

    def summarise(rows: list[dict[str, Any]], full: bool = True, subset: list[int] | None = None) -> dict[str, Any]:
        d = pd.DataFrame(rows)
        if subset is not None:
            d = d[d.pick_id.isin(subset)]
        n = len(d)
        counts = {str(k): int((d["class"] == k).sum()) for k in (1, 2, 3, 4)}
        out: dict[str, Any] = {"n": n, "counts": counts, "shares": {k: v / n for k, v in counts.items()}, "share_23": (counts["2"] + counts["3"]) / n, "n_no_channel": int(d.no_channel.sum()),
                               "n_no_p": int((~np.isfinite(d.p_m)).sum()), "p": pct(d.p_m.to_numpy()), "median_outside_m": float(np.median(d.outside_m))}
        out["B1"] = {"share_23_ok": bool(out["share_23"] >= B1_MIN), "class1_ok": bool(counts["1"] < B1_MAX_CLASS1), "holds": bool(out["share_23"] >= B1_MIN and counts["1"] < B1_MAX_CLASS1)}
        if not full:
            return out
        g = d[(d.T_m >= 10.0) & np.isfinite(d.p_m)]
        out["p_over_T"] = {"n": int(len(g)), "median": float(np.median(g.p_m / g.T_m)) if len(g) else None}
        out["d"], out["u"] = pct(d.d_m.to_numpy()), pct(d.u_m.to_numpy())
        out["upper_channel_share"] = {"pooled": float(d.upper_channel_cells.sum() / max(d.upper_cells.sum(), 1)), "median_per_hollow": float(np.median(d.upper_channel_cells / np.maximum(d.upper_cells, 1))),
                                      "connected_pooled": float(d.upper_connected_cells.sum() / max(d.upper_cells.sum(), 1))}
        Ts = d.T_start.to_numpy()
        Ts = Ts[np.isfinite(Ts)]
        Th = T_heads if subset is None else T_heads[[ids.index(q) for q in subset]]
        if Ts.size:
            ks = ks_2samp(Ts, Th)
            med = float(np.median(Ts))
            out["AS2"] = {"n": int(Ts.size), "median": med, "q25": float(np.percentile(Ts, 25)), "q75": float(np.percentile(Ts, 75)), "median_over_heads": med / float(np.median(Th)),
                          "share_in_md_range": float(np.sum((Ts >= MD_RANGE_T[0]) & (Ts <= MD_RANGE_T[1])) / n), "ks_D": float(ks.statistic), "ks_p": float(ks.pvalue)}
        return out

    t1 = a16_table1_rows()
    T1 = np.array([r[1] * r[0] ** 2 for r in t1])
    out: dict[str, Any] = {"C_star": C, "b_star": B_STAR, "lateral_m": LATERAL_M, "tol_m": TOL_M, "hold_m": HOLD_M, "plain": PLAIN, "info": info, "models": {}, "sensitivity": {}, "by_iteration": {},
                           "n_T_zero": int((df.T_m == 0).sum()), "selfcons": sc_rec,
                           "heads": {"n": len(ids), "AS2": pct(T_heads), "share_in_md_range": float(np.mean((T_heads >= MD_RANGE_T[0]) & (T_heads <= MD_RANGE_T[1]))),
                                     "AS2_heads_1_64": pct(T_heads[[i for i, q in enumerate(ids) if q <= 64]])},
                           "table1": {"AS2": pct(T1), "share_in_md_range": float(np.mean((T1 >= MD_RANGE_T[0]) & (T1 <= MD_RANGE_T[1])))}}
    allrows: list[dict[str, Any]] = []
    keys = [k for k in MODELS if k in cond]
    for k in keys:
        rows = measure(cond[k], LATERAL_M, TOL_M)
        allrows += [r | {"model": k} for r in rows]
        out["models"][k] = summarise(rows) | {"plain": PLAIN[k]}
        q = out["models"][k]
        print(f"{PLAIN[k]}: classes 1/2/3/4 = {q['counts']['1']}/{q['counts']['2']}/{q['counts']['3']}/{q['counts']['4']} (share in 2 + 3 {q['share_23']:.2f}); p median "
              f"{q['p']['median'] if q['p']['median'] is None else round(q['p']['median'], 1)} m; no channel {q['n_no_channel']}; upper hollow channel share {q['upper_channel_share']['pooled']:.2f}; "
              f"A S^2 median {q.get('AS2', {}).get('median', float('nan')):.0f} ({q.get('AS2', {}).get('median_over_heads', float('nan')):.2f} x the heads') [{time.time() - t0:.0f} s]", flush=True)
    pd.DataFrame(allrows).to_parquet(out_path("bracket", "per_hollow.parquet"), index=False)
    # ---- sensitivities
    for tol in TOL_SENS_M:
        out["sensitivity"][f"tol_{tol:g}"] = {k: summarise(measure(cond[k], LATERAL_M, tol), full=False) for k in keys}
    for lat in LATERAL_SENS_M:
        out["sensitivity"][f"lateral_{lat:g}"] = {k: summarise(measure(cond[k], lat, TOL_M), full=False) for k in keys}
    first64 = [q for q in ids if q <= 64]
    by_model = {k: [r for r in allrows if r["model"] == k] for k in keys}
    out["sensitivity"]["heads_1_64"] = {k: summarise(by_model[k], full=True, subset=first64) for k in keys}
    out["sensitivity"]["AD1_share"] = {f"{s:g}": summarise(measure(cond[f"AD1_share{s:g}"], LATERAL_M, TOL_M)) for s in AD_SHARE_SENS}
    out["sensitivity"]["AD2_x2"] = summarise(measure(cond["AD2_x2"], LATERAL_M, TOL_M))
    print(f"sensitivities done [{time.time() - t0:.0f} s]", flush=True)
    # ---- every iteration of the self-consistent runs
    for name, masks in by_iter.items():
        its = []
        for it in sorted(masks):
            s = summarise(measure(masks[it], LATERAL_M, TOL_M), full=False)
            its.append({"iteration": it, "n_mask": int(masks[it].sum()), "shares": s["shares"], "counts": s["counts"], "share_23": s["share_23"], "p_median": s["p"]["median"], "median_outside_m": s["median_outside_m"]})
        out["by_iteration"][name] = its
        print(f"{name} by iteration (share in classes 2 + 3 / median p): " + "; ".join(f"{q['iteration']}: {q['share_23']:.2f}/{q['p_median'] if q['p_median'] is None else round(q['p_median'])}" for q in its), flush=True)
    # ---- readings
    md = out["models"]
    rd: dict[str, Any] = {"B0": {"share_23": md["OBS"]["share_23"], "min": B0_MIN, "holds": bool(md["OBS"]["share_23"] >= B0_MIN), "counts": md["OBS"]["counts"]},
                          "B1": {k: {"share_23": md[k]["share_23"], "class1": md[k]["counts"]["1"], **md[k]["B1"]} for k in keys}}
    if "NSC" in md and "SCF" in md:
        c1 = bool(md["NSC"]["share_23"] - md["SCF"]["share_23"] >= B2_MARGIN)
        c2 = bool(md["NSC"]["median_outside_m"] < md["SCF"]["median_outside_m"])
        rd["B2"] = {"share_23_NSC": md["NSC"]["share_23"], "share_23_SCF": md["SCF"]["share_23"], "margin": B2_MARGIN, "share_clause": c1, "median_outside_NSC_m": md["NSC"]["median_outside_m"],
                    "median_outside_SCF_m": md["SCF"]["median_outside_m"], "distance_clause": c2, "holds": bool(c1 and c2)}
    for nm, tag in (("NSCL", "_NSCL"),):
        if nm in md and "SCF" in md:
            c1 = bool(md[nm]["share_23"] - md["SCF"]["share_23"] >= B2_MARGIN)
            c2 = bool(md[nm]["median_outside_m"] < md["SCF"]["median_outside_m"])
            rd["B2" + tag] = {"share_23": md[nm]["share_23"], "share_23_SCF": md["SCF"]["share_23"], "share_clause": c1, "median_outside_m": md[nm]["median_outside_m"],
                              "median_outside_SCF_m": md["SCF"]["median_outside_m"], "distance_clause": c2, "holds": bool(c1 and c2)}
        if nm in sc_rec:
            r = sc_rec[nm]
            rd["B3" + tag] = {"status": r["status"], "cycle_length": r.get("cycle_length"), "finished": r["status"] != "running",
                              "holds": bool(r["status"] == "converged" or (r["status"] == "cycle" and r.get("cycle_length", 99) <= B3_MAX_CYCLE))}
    if "NSC" in sc_rec:
        r = sc_rec["NSC"]
        rd["B3"] = {"status": r["status"], "cycle_length": r.get("cycle_length"), "holds": bool(r["status"] == "converged" or (r["status"] == "cycle" and r.get("cycle_length", 99) <= B3_MAX_CYCLE)),
                    "finished": r["status"] != "running"}
    rd["F1"] = frec["F1"]
    out["readings"] = rd
    out["primary"] = PRIMARY
    dump(json_ready(out), out_path("bracket", "test.json"))
    print(f"readings: B-0 {rd['B0']}; B-1 " + ", ".join(f"{k} {'holds' if rd['B1'][k]['holds'] else 'fails'}" for k in keys if k in PRIMARY) + f"; B-2 {rd.get('B2')}; B-3 {rd.get('B3')} [{time.time() - t0:.0f} s]", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["field", "test", "all"])
    a = p.parse_args()
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("bracket", "x")))
    dom = load_common()
    print(f"domain {dom['shape']}: {dom['domain'].sum():,} cells [{time.time() - t0:.0f} s]", flush=True)
    if a.stage in ("field", "all"):
        stage_field(dom, t0)
    if a.stage in ("test", "all"):
        stage_test(dom, t0)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


_ = (DCOL, DROW)

if __name__ == "__main__":
    main()
