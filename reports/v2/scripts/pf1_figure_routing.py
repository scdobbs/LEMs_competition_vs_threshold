#!/usr/bin/env python3
"""Paper Figure 1, second version (Steve, 29 December): the catchments digitized and the flow routing shown.

As pf1_figure.py (first version, hollow HOLLOW at Tennessee Valley, no model solves, the barred layers never read), with:

  the surface   the 1 m lidar sampled on the block at STEP m; the shading is computed on the block at STEP m (light from the
                geographic northwest), not interpolated from a 1 m hillshade
  the routing   on the lidar smoothed with a Gaussian of SMOOTH m, at 1 m, inside the block only: priority-flood filling, D8 steepest descent,
                drainage area in m2 (so areas count only ground inside the block)
  the head      the mapped pick, moved to the nearest cell with at least A_HEAD m2 (the hollow's own flow line; the pick
                itself has 56 m2 on this routing and sits beside that line). The move is printed and stored
  catchments    (1) the catchment of the head; (2) the side slopes that drain straight to the channel below the head;
                (3) each tributary that joins that channel with at least A_TRIB m2; (4) ground that leaves the block
                another way. One outline is drawn, around (1) and (2) together, and only they carry the hillslope tint
                and the creep arrows
  flow lines    the flow paths with at least A_NET m2 in the head's catchment, thin solid lines, wider with area; the
                channel below the head is the heavy line. Other mapped heads and other flow lines are not drawn
  the look      the drawn surface is smoothed over DISPLAY_SMOOTH m only (the routing uses SMOOTH m); light from the
                northwest with steeper ground a little darker; contours every CONTOUR_M m, heavier every CONTOUR_INDEX m

Data: the topography, the mapped heads, the hollow outline, the catchment outlines, the flow lines, the directions of the
creep arrows, the sections of panel C. Schematic: the tints, the positions and length of the arrows, the soil supply arrows
of panel C, which process acts where.

Writes reports/v2/figures/paper_fig1/fig1_process_cartoon_routing.png (600 dpi) and .svg, and <run>/fig1_routing.json.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402
from mpl_toolkits.mplot3d import proj3d  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter, map_coordinates, uniform_filter1d  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a35_pubstyle as ps  # noqa: E402
import a28_common as a28  # noqa: E402
from a17_common import hillshade  # noqa: E402
from a23_common import receiver_rc  # noqa: E402
from a24_common import load_box  # noqa: E402
from a29_hollow import load_a28_field  # noqa: E402

RUN_DIR = os.path.join(os.environ["LEMCVT_RESULTS"], "20261230T000000Z_pf1_process_cartoon")
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "paper_fig1")
HOLLOW = 41
U0, U1, BELOW, ABOVE, STEP = -92.0, 112.0, 100.0, 190.0, 0.5
VE = 1.5
VIEW = (35.0, -64.0)
BASE_M = 14.0
HS_AZ = ((315.0, 3.0), (270.0, 1.0), (0.0, 1.0))
HS_ALT = 42.0
GREY_LO, GREY_HI = 0.42, 1.0
CHAN_HALF, CREEP_SIGMA, ARROW_M, ARROW_GRID = 3.0, 5.0, 15.0, 21.0
SMOOTH, A_HEAD, A_NET, A_TRIB, PAD = 2.0, 2000.0, 400.0, 1000.0, 12.0
DISPLAY_SMOOTH, CONTOUR_M, CONTOUR_INDEX = 1.0, 2.0, 10.0
C_FLOW = "#4F93D2"
SECTION_BELOW, SECTION_HALF = 30.0, 28.0
C_CREEP, C_INC, C_HEAD = "#B9772B", "#1B5DA6", "#D0021B"         # creep, incision (both panels), the channel head
C_CREEP_DARK = "#7A4A12"
W_MM, H_MM = 178.0, 104.0
PT = 7.0
HALO = [pe.withStroke(linewidth=1.6, foreground="w")]


def rgbf(c: str) -> np.ndarray:
    from matplotlib.colors import to_rgb
    return np.array(to_rgb(c))


def mix(c: np.ndarray, w: float) -> np.ndarray:
    """c lightened toward white: w = 1 gives c, w = 0 white."""
    return 1.0 - w * (1.0 - c)


def route(Z: np.ndarray) -> dict[str, np.ndarray]:
    """Priority-flood filling with a small gradient, D8 steepest descent and drainage area on a 1 m grid; the edge cells are outlets."""
    import heapq
    ny, nx = Z.shape
    filled = Z.copy()
    closed = np.zeros(Z.shape, dtype=bool)
    heap: list[tuple[float, int, int]] = []
    for r in range(ny):
        for c in range(nx):
            if r in (0, ny - 1) or c in (0, nx - 1):
                heap.append((float(Z[r, c]), r, c))
                closed[r, c] = True
    heapq.heapify(heap)
    nb = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    while heap:
        z, r, c = heapq.heappop(heap)
        for dr, dc in nb:
            r2, c2 = r + dr, c + dc
            if 0 <= r2 < ny and 0 <= c2 < nx and not closed[r2, c2]:
                closed[r2, c2] = True
                filled[r2, c2] = max(float(Z[r2, c2]), z + 1e-4)
                heapq.heappush(heap, (float(filled[r2, c2]), r2, c2))
    pad = np.pad(filled, 1, constant_values=np.inf)
    best = np.zeros(Z.shape)
    recv = -np.ones(Z.shape, dtype=np.int64)
    rr, cc = np.indices(Z.shape)
    for dr, dc in nb:
        drop = (filled - pad[1 + dr:1 + dr + ny, 1 + dc:1 + dc + nx]) / np.hypot(dr, dc)
        better = drop > best
        best = np.where(better, drop, best)
        recv = np.where(better, (rr + dr) * nx + (cc + dc), recv)
    edge = np.zeros(Z.shape, dtype=bool)
    edge[[0, -1], :] = True
    edge[:, [0, -1]] = True
    recv[edge] = -1
    assert bool((recv[~edge] >= 0).all()), "an interior cell has no receiver"
    order = np.argsort(filled, axis=None)[::-1]
    area = np.ones(Z.size)
    rf = recv.ravel()
    for k in order.tolist():
        if rf[k] >= 0:
            area[rf[k]] += area[k]
    return {"recv": rf, "area": area.reshape(Z.shape), "order": order, "filled": filled, "pit_cells": int((filled > Z + 1e-9).sum())}


def upstream(R: dict[str, np.ndarray], seeds: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """The cells whose flow path passes through a seed cell (the seeds included)."""
    flag = np.zeros(shape[0] * shape[1], dtype=bool)
    flag[seeds] = True
    rf = R["recv"]
    for k in R["order"][::-1].tolist():                     # from the lowest cell up: a receiver is settled before its donors
        if rf[k] >= 0 and flag[rf[k]]:
            flag[k] = True
    return flag.reshape(shape)


def build(dom: dict[str, Any], f: Any, fz: Any, pid: int) -> dict[str, Any]:
    ny, nx = dom["shape"]
    x0, y1 = dom["x0"], dom["y1"]
    q = f.loc[pid]
    path, dist = fz[f"path_{pid}"].astype(int), fz[f"pdist_{pid}"].astype(float)
    j = min(int(np.searchsorted(dist, 100.0)), len(dist) - 1)
    up = fz[f"upper_{pid}"].astype(np.int64)
    hx, hy = float(q.x), float(q.y)
    v = np.array([x0 + (up % nx).mean() + 0.5 - (x0 + path[j, 1] + 0.5), y1 - (up // nx).mean() - 0.5 - (y1 - path[j, 0] - 0.5)])
    v /= np.hypot(*v)
    a = np.array([v[1], -v[0]])
    Zd = dom["Z"].astype(float)
    Zd = np.where(np.isfinite(Zd), Zd, np.nanmean(Zd))
    npad = int(PAD / STEP)
    up_ = np.arange(U0 - PAD, U1 + PAD + 1e-9, STEP)
    sp_ = np.arange(-BELOW - PAD, ABOVE + PAD + 1e-9, STEP)
    Up, Sp = np.meshgrid(up_, sp_)
    Rp, Cp = y1 - (hy + Up * a[1] + Sp * v[1]) - 0.5, (hx + Up * a[0] + Sp * v[0]) - x0 - 0.5
    core = (slice(npad, -npad), slice(npad, -npad))
    ri, ci = np.clip(np.rint(Rp[core]).astype(int), 0, ny - 1), np.clip(np.rint(Cp[core]).astype(int), 0, nx - 1)
    assert bool(dom["domain"][ri, ci].all()), "the block leaves the domain"
    Zraw = map_coordinates(Zd, [Rp, Cp], order=3, mode="nearest")
    Z = gaussian_filter(Zraw, DISPLAY_SMOOTH / STEP)[core]             # the surface that is drawn
    Zr = gaussian_filter(Zraw, SMOOTH / STEP)[core]                    # the surface that is routed
    u, s = up_[npad:-npad], sp_[npad:-npad]
    U, S = Up[core], Sp[core]
    # shading on the block's own grid: the light's direction in block coordinates
    gs, gu = np.gradient(Z * VE, STEP)
    nrm = np.sqrt(gu ** 2 + gs ** 2 + 1.0)
    acc = np.zeros(Z.shape)
    for az, w in HS_AZ:
        le, ln, lz = np.sin(np.radians(az)) * np.cos(np.radians(HS_ALT)), np.cos(np.radians(az)) * np.cos(np.radians(HS_ALT)), np.sin(np.radians(HS_ALT))
        lu, ls_ = le * a[0] + ln * a[1], le * v[0] + ln * v[1]
        acc += w * np.clip((-gu * lu - gs * ls_ + lz) / nrm, 0.0, 1.0)
    hs = acc / sum(w for _a, w in HS_AZ)
    lo, hi = np.percentile(hs, [0.5, 99.5])
    hs = np.clip((hs - lo) / (hi - lo), 0.0, 1.0)
    slope = np.hypot(gu, gs) / VE
    grey = GREY_LO + (GREY_HI - GREY_LO) * (0.78 * hs + 0.22 * (1.0 - np.clip(slope / 0.9, 0.0, 1.0)))

    def to_us(xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
        return np.column_stack([(xx - hx) * a[0] + (yy - hy) * a[1], (xx - hx) * v[0] + (yy - hy) * v[1]])

    # ---- the 1 m routing grid: every second node of the display grid
    k2 = int(round(1.0 / STEP))
    Z1, u1, s1 = Zr[::k2, ::k2], u[::k2], s[::k2]
    n1y, n1x = Z1.shape
    R = route(Z1)
    A = R["area"]
    us_of = lambda idx: np.column_stack([u1[np.asarray(idx) % n1x], s1[np.asarray(idx) // n1x]])     # noqa: E731
    U1g, S1g = np.meshgrid(u1, s1)
    dpk = np.hypot(U1g, S1g)
    on_line = (A >= A_HEAD) & (dpk <= 30.0)
    assert bool(on_line.any()), "no flow line with A_HEAD m2 within 30 m of the pick"
    ih = int(np.argmin(np.where(on_line, dpk, np.inf)))            # the pick moved to the nearest cell of the hollow's flow line
    i_pick = int(np.argmin(dpk))
    wide = np.where(dpk <= 30.0, A, -1.0)
    i_big = int(np.argmax(wide))
    main = [ih]
    while R["recv"][main[-1]] >= 0:
        main.append(int(R["recv"][main[-1]]))
    main = np.array(main)
    headc = upstream(R, np.array([ih]), Z1.shape)
    is_main = np.zeros(Z1.size, dtype=bool)
    is_main[main] = True
    cand = np.nonzero((A.ravel() >= A_TRIB) & ~is_main & (R["recv"] >= 0))[0]
    junc = [int(k) for k in cand if is_main[R["recv"][k]] and not headc.ravel()[k]]
    tribs = [upstream(R, np.array([k]), Z1.shape) for k in junc]
    trib_any = np.zeros(Z1.shape, dtype=bool)
    for t in tribs:
        trib_any |= t
    basin = upstream(R, main, Z1.shape)
    direct = basin & ~headc & ~trib_any
    from scipy.ndimage import binary_dilation
    direct = binary_dilation(binary_erosion(direct, iterations=3), iterations=3) & direct      # slivers narrower than 6 m are not drawn as side slopes
    other = ~basin
    zone = np.zeros(Z1.shape, dtype=np.int8)                 # 1 head catchment, 2 direct side slopes, 3 tributaries, 0 other
    zone[trib_any], zone[direct], zone[headc] = 3, 2, 1
    # ---- flow lines: every path with at least A_NET m2, traced from its source to a line already drawn
    net = A.ravel() >= A_NET
    has_donor = np.zeros(Z1.size, dtype=bool)
    dn = R["recv"][net & (R["recv"] >= 0)]
    has_donor[dn[net[dn]]] = True                             # network cells that receive from a network cell
    donors_net = np.zeros(Z1.size, dtype=bool)
    src_all = np.nonzero(net)[0]
    for k in src_all.tolist():
        if R["recv"][k] >= 0 and net[R["recv"][k]]:
            donors_net[R["recv"][k]] = True
    sources = [k for k in src_all.tolist() if not donors_net[k]]
    sources.sort(key=lambda k: -float(R["filled"].ravel()[k]))
    seen = is_main.copy()
    lines = []
    for k in sources:
        if seen[k]:
            continue
        ln = [k]
        while R["recv"][ln[-1]] >= 0 and not seen[ln[-1]]:
            seen[ln[-1]] = True
            ln.append(int(R["recv"][ln[-1]]))
        seen[ln[-1]] = True
        if len(ln) < (20 if zone.ravel()[ln[0]] != 0 else 45):
            continue
        xy = us_of(ln)
        sm = xy.astype(float)
        for _ in range(3):
            sm = np.column_stack([uniform_filter1d(sm[:, 0], 11, mode="nearest"), uniform_filter1d(sm[:, 1], 11, mode="nearest")])
            sm[0], sm[-1] = xy[0], xy[-1]
        lines.append({"us": sm, "zone": int(zone.ravel()[ln[0]]), "area": float(A.ravel()[ln[-2]]), "cells": len(ln)})
    mxy = us_of(main)
    chan = np.column_stack([uniform_filter1d(mxy[:, 0], 9, mode="nearest"), uniform_filter1d(mxy[:, 1], 9, mode="nearest")])
    chan[0], chan[-1] = mxy[0], mxy[-1]
    # ---- the hollow polygon and the other mapped heads
    pf = fz[f"poly_{pid}"].astype(np.int64)
    pm = np.zeros((ny, nx), dtype=bool)
    pm[pf // nx, pf % nx] = True
    poly1 = pm[ri[::k2, ::k2], ci[::k2, ::k2]]
    ring = np.asarray(fz[f"ring_{pid}"], dtype=float)
    ring_us = to_us(ring[:, 0], ring[:, 1])
    others = []
    for h in a28.heads_v2():
        if h["pick_id"] != pid:
            p_ = to_us(np.array([h["x"]]), np.array([h["y"]]))[0]
            if U0 + 4 < p_[0] < U1 - 4 and -BELOW + 4 < p_[1] < ABOVE - 4:
                others.append({"pick_id": h["pick_id"], "us": p_.tolist(), "zone": int(zone[int(round(p_[1] + BELOW)), int(round(p_[0] - U0))])})
    band1 = np.zeros(Z1.size, dtype=bool)
    band1[main] = True
    band1 = distance_transform_edt(~band1.reshape(Z1.shape)) <= CHAN_HALF
    # ---- the section across the valley SECTION_BELOW m below the head (the raw 1 m lidar, bilinear)
    i30 = int(np.searchsorted(dist, SECTION_BELOW))
    i0, i1 = int(np.searchsorted(dist, SECTION_BELOW - 6.0)), int(np.searchsorted(dist, SECTION_BELOW + 6.0))
    t = (path[i1] - path[i0]).astype(float)
    t /= np.hypot(*t)
    n = np.array([-t[1], t[0]])
    xs = np.arange(-SECTION_HALF + 0.5, SECTION_HALF, 1.0)
    sec = map_coordinates(Zd, [path[i30, 0] + xs * n[0], path[i30, 1] + xs * n[1]], order=1, mode="nearest")

    def big(m: np.ndarray) -> np.ndarray:                     # a 1 m mask on the display grid
        return np.repeat(np.repeat(m, k2, axis=0), k2, axis=1)[:Z.shape[0], :Z.shape[1]]

    out_edge = "front" if abs(mxy[-1, 1] + BELOW) < 1.5 else "not the front edge"
    info = {"pit_cells_filled": R["pit_cells"], "area_at_pick_m2": float(A.ravel()[i_pick]), "area_at_head_m2": float(A.ravel()[ih]), "head_moved_m": float(dpk.ravel()[ih]),
            "largest_area_within_30m_m2": float(A.ravel()[i_big]), "that_cell_from_pick_m": float(dpk.ravel()[i_big]), "that_cell_us": us_of([i_big])[0].tolist(),
            "head_catchment_m2": float(headc.sum()), "polygon_m2": float(poly1.sum()), "polygon_share_in_head_catchment": float((poly1 & headc).sum() / max(poly1.sum(), 1)),
            "polygon_share_by_zone": {name: float((poly1 & (zone == z_)).sum() / max(poly1.sum(), 1)) for z_, name in ((1, "head catchment"), (2, "direct side slopes"), (3, "tributaries"), (0, "other"))},
            "direct_side_slopes_m2": float(direct.sum()), "tributaries": [{"area_m2": float(A.ravel()[k]), "joins_m_below_head": float(-us_of([int(R["recv"][k])])[0][1]), "us": us_of([k])[0].tolist()} for k in junc],
            "other_m2": float(other.sum()), "channel_leaves_block_at": out_edge, "channel_end_us": mxy[-1].tolist(), "flow_lines": len(lines), "other_mapped_heads_in_block": others}
    return {"u": u, "s": s, "U": U, "S": S, "Z": Z, "grey": grey, "poly": big(poly1), "ring": ring_us, "chan": chan, "band": big(band1), "zone": big(zone), "zone1": zone, "u1": u1, "s1": s1,
            "tribs1": tribs, "lines": lines, "v": v, "a": a, "sec_x": xs, "sec_z": sec, "azimuth_deg": float(np.degrees(np.arctan2(v[0], v[1])) % 360.0), "head_xy": (hx, hy), "info": info,
            "head_us": us_of([ih])[0], "others": others}


def soft(m: np.ndarray, sig_px: float) -> np.ndarray:
    return gaussian_filter(m.astype(float), sig_px)


def surface_rgb(B: dict[str, Any], mode: str, step: float) -> np.ndarray:
    px = 1.0 / step
    creep, inc = rgbf(C_CREEP), rgbf(C_INC)
    g = B["grey"][..., None]
    w_hol = soft(B["poly"] & ~B["band"], 0.8 * px)[..., None]
    w_ch = soft(B["band"], 0.8 * px)[..., None]
    w_hs = soft(((B["zone"] == 1) | (B["zone"] == 2)) & ~B["poly"] & ~B["band"], 1.0 * px)[..., None]
    if mode == "A":
        t_hs, t_hol, t_ch = mix(creep, 0.24), mix(creep, 0.62), mix(inc, 0.60)
        tint = 1.0 + w_hs * (t_hs - 1.0) + w_hol * (t_hol - 1.0) + w_ch * (t_ch - 1.0)
    elif mode == "mixed":
        tint = np.ones(3) * mix(0.5 * (creep + inc), 0.85) + 0.0 * w_hs
    else:
        tint = mix(creep, 0.80) + w_ch * (mix(inc, 0.95) - mix(creep, 0.80))
    return np.clip(g * tint, 0.0, 1.0)


def draw_block(ax: Any, B: dict[str, Any], rgb: np.ndarray, zoom: float, stride: int = 1) -> dict[str, Any]:
    ax.computed_zorder = False
    Z, u, s = B["Z"], B["u"], B["s"]
    zb = float(Z.min()) - BASE_M
    sl = (slice(None, None, stride), slice(None, None, stride))
    surf = ax.plot_surface(B["U"][sl], B["S"][sl], Z[sl], facecolors=rgb[sl], rstride=1, cstride=1, shade=False, antialiased=False, linewidth=0, zorder=1)
    surf.set_rasterized(True)
    front = [(u[0], s[0], zb)] + [(uu, s[0], zz) for uu, zz in zip(u[::4], Z[0, ::4])] + [(u[-1], s[0], Z[0, -1]), (u[-1], s[0], zb)]
    right = [(u[-1], s[0], zb)] + [(u[-1], ss, zz) for ss, zz in zip(s[::4], Z[::4, -1])] + [(u[-1], s[-1], Z[-1, -1]), (u[-1], s[-1], zb)]
    for poly_, col in ((front, "0.90"), (right, "0.78")):
        pc = Poly3DCollection([poly_], facecolors=col, edgecolors="0.2", linewidths=0.5, zorder=3)
        ax.add_collection3d(pc)
    back = [(u[0], ss, zz) for ss, zz in zip(s[::4], Z[::4, 0])] + [(u[0], s[-1], Z[-1, 0])] + [(uu, s[-1], zz) for uu, zz in zip(u[::4], Z[-1, ::4])] + [(u[-1], s[-1], Z[-1, -1])]
    bk = np.array(back)
    ax.plot(bk[:, 0], bk[:, 1], bk[:, 2], color="0.2", lw=0.5, zorder=4)
    ax.set_xlim(u[0], u[-1])
    ax.set_ylim(s[0], s[-1])
    zspan = float(Z.max()) - zb
    ax.set_zlim(zb, zb + zspan)
    ax.set_box_aspect((u[-1] - u[0], s[-1] - s[0], zspan * VE), zoom=zoom)
    ax.view_init(*VIEW)
    ax.set_axis_off()
    ax.patch.set_alpha(0.0)
    zi = RegularGridInterpolator((s, u), Z, bounds_error=False, fill_value=None)
    return {"zb": zb, "z": lambda uu, ss: zi(np.column_stack([np.atleast_1d(ss), np.atleast_1d(uu)]))}


def projector(ax: Any, B: dict[str, Any], K: dict[str, Any]) -> Any:
    """(u, s[, z]) -> the 3D axes' 2D data coordinates, and a test of whether a surface point is in view (not behind a ridge)."""
    M = ax.get_proj()
    fig_inv = ax.figure.transFigure.inverted()
    X2, Y2, D = proj3d.proj_transform(B["U"].ravel(), B["S"].ravel(), B["Z"].ravel(), M)
    X2, Y2, D = np.asarray(X2), np.asarray(Y2), np.asarray(D)
    front_d, back_d = D.reshape(B["Z"].shape)[0].mean(), D.reshape(B["Z"].shape)[-1].mean()
    sign = 1.0 if front_d < back_d else -1.0                       # after the sign, smaller is nearer the eye
    nb = 500
    ex = (X2.min(), X2.max(), Y2.min(), Y2.max())
    bx = np.clip(((X2 - ex[0]) / (ex[1] - ex[0]) * (nb - 1)).astype(int), 0, nb - 1)
    by = np.clip(((Y2 - ex[2]) / (ex[3] - ex[2]) * (nb - 1)).astype(int), 0, nb - 1)
    zbuf = np.full((nb, nb), np.inf)
    np.minimum.at(zbuf, (by, bx), sign * D)
    tol = 0.02 * abs(back_d - front_d)

    def P(uu: Any, ss: Any, zz: Any = None, lift: float = 0.6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        uu, ss = np.atleast_1d(np.asarray(uu, float)), np.atleast_1d(np.asarray(ss, float))
        zz = K["z"](uu, ss) + lift if zz is None else np.atleast_1d(np.asarray(zz, float))
        x2, y2, d = proj3d.proj_transform(uu, ss, zz, M)
        x2, y2, d = np.asarray(x2), np.asarray(y2), np.asarray(d)
        ff = fig_inv.transform(ax.transData.transform(np.column_stack([x2, y2])))
        ix = np.clip(((x2 - ex[0]) / (ex[1] - ex[0]) * (nb - 1)).astype(int), 0, nb - 1)
        iy = np.clip(((y2 - ex[2]) / (ex[3] - ex[2]) * (nb - 1)).astype(int), 0, nb - 1)
        return ff[:, 0], ff[:, 1], sign * d <= zbuf[iy, ix] + tol

    return P


def line3(ax: Any, K: dict[str, Any], us: np.ndarray, lift: float = 0.6, **kw: Any) -> None:
    z = K["z"](us[:, 0], us[:, 1]) + lift
    ax.plot(us[:, 0], us[:, 1], z, **kw)


def outlines(mask1: np.ndarray, u1: np.ndarray, s1: np.ndarray) -> list[np.ndarray]:
    """The outline of a 1 m mask as smooth lines in block (u, s); pieces along the block's edge are dropped."""
    from contourpy import contour_generator
    out = []
    for ln in contour_generator(x=u1, y=s1, z=gaussian_filter(mask1.astype(float), 1.2)).lines(0.5):
        if len(ln) < 20:
            continue
        inside = (ln[:, 0] > u1[0] + 1.5) & (ln[:, 0] < u1[-1] - 1.5) & (ln[:, 1] > s1[0] + 1.5) & (ln[:, 1] < s1[-1] - 1.5)
        cuts = np.nonzero(np.diff(inside.astype(int)) != 0)[0] + 1
        for piece, ok in zip(np.split(ln, cuts), np.split(inside, cuts)):
            if ok.all() and len(piece) >= 12:
                out.append(piece)
    return out


def panel_a(fig: Any, ax: Any, ov: Any, B: dict[str, Any]) -> dict[str, Any]:
    K = draw_block(ax, B, surface_rgb(B, "A", STEP), zoom=ZOOM_A)
    fig.canvas.draw()
    P = projector(ax, B, K)
    creep, inc = C_CREEP_DARK, C_INC
    z1 = B["zone1"]
    # contours of the drawn surface (data), only where they are in view
    from contourpy import contour_generator
    cg = contour_generator(x=B["u"], y=B["s"], z=B["Z"])
    n_cont = 0
    for lev in np.arange(np.ceil(B["Z"].min() / CONTOUR_M) * CONTOUR_M, B["Z"].max(), CONTOUR_M):
        index = abs(lev / CONTOUR_INDEX - round(lev / CONTOUR_INDEX)) < 1e-6
        for ln in cg.lines(float(lev)):
            if len(ln) < 8:
                continue
            _x, _y, vis = P(ln[:, 0], ln[:, 1], np.full(len(ln), lev), lift=0.0)
            cuts = np.nonzero(np.diff(vis.astype(int)) != 0)[0] + 1
            for piece, ok in zip(np.split(ln, cuts), np.split(vis, cuts)):
                if ok.all() and len(piece) >= 24:
                    ax.plot(piece[:, 0], piece[:, 1], np.full(len(piece), lev + 0.25), color="0.22", lw=0.42 if index else 0.2, alpha=0.75 if index else 0.6, zorder=4.5)
                    n_cont += 1
    # the watershed divide (data): one outline, the ground that drains to the head or to the channel below it
    for ln in outlines((z1 == 1) | (z1 == 2), B["u1"], B["s1"]):
        line3(ax, K, ln, color="0.1", lw=0.9, zorder=6)
    # the hollow outline (data)
    ring = B["ring"]
    dens = np.vstack([np.column_stack([np.linspace(p[0], q[0], 12), np.linspace(p[1], q[1], 12)]) for p, q in zip(ring[:-1], ring[1:])])
    line3(ax, K, dens, color=C_CREEP_DARK, lw=0.9, ls=(0, (4, 1.6)), zorder=7, solid_capstyle="round")
    # flow lines in the head's catchment (data): thin solid lines, wider with area
    for ln in B["lines"]:
        if ln["zone"] == 1:
            line3(ax, K, ln["us"], color=C_FLOW, lw=0.7 + 0.5 * np.log10(max(ln["area"], A_NET) / A_NET), zorder=8, solid_capstyle="round")
    # creep arrows: steepest descent of the surface smoothed over CREEP_SIGMA m, on the head's catchment and the channel's side slopes
    px = 1.0 / STEP
    zs = gaussian_filter(B["Z"], CREEP_SIGMA * px)
    gs, gu = np.gradient(zs, STEP)
    gi_u = RegularGridInterpolator((B["s"], B["u"]), gu, bounds_error=False, fill_value=0.0)
    gi_s = RegularGridInterpolator((B["s"], B["u"]), gs, bounds_error=False, fill_value=0.0)
    hs_mask = ((B["zone"] == 1) | (B["zone"] == 2)) & ~B["poly"] & ~B["band"]
    d_in = distance_transform_edt(hs_mask) * STEP
    mi = RegularGridInterpolator((B["s"], B["u"]), d_in, bounds_error=False, fill_value=0.0)
    n_arrows = 0
    for s0 in np.arange(-BELOW + 10.0, ABOVE - 6.0, ARROW_GRID):
        for u0 in np.arange(U0 + 8.0, U1 - 6.0, ARROW_GRID):
            p0 = np.array([u0 + (0.5 * ARROW_GRID if int(round((s0 + BELOW) / ARROW_GRID)) % 2 else 0.0), s0])
            if mi([[p0[1], p0[0]]])[0] < 2.5:
                continue
            pts = [p0]
            for _ in range(int(ARROW_M)):
                g = np.array([gi_u([[pts[-1][1], pts[-1][0]]])[0], gi_s([[pts[-1][1], pts[-1][0]]])[0]])
                if np.hypot(*g) < 0.05:
                    break
                pts.append(pts[-1] - g / np.hypot(*g))
            pts = np.array(pts)
            if len(pts) < ARROW_M * 0.8 or not (U0 + 3 < pts[-1][0] < U1 - 3 and -BELOW + 3 < pts[-1][1] < ABOVE - 3):
                continue
            x2, y2, vis = P(pts[[0, -1], 0], pts[[0, -1], 1])
            if not vis.all():
                continue
            ov.add_patch(FancyArrowPatch((x2[0], y2[0]), (x2[1], y2[1]), arrowstyle="-|>,head_length=2.6,head_width=1.2", mutation_scale=1.0, lw=0.8, color=creep, shrinkA=0, shrinkB=0, zorder=8, clip_on=False))
            n_arrows += 1
    # incision: a solid blue line from the head
    line3(ax, K, B["chan"], color=inc, lw=2.0, zorder=9, solid_capstyle="round")
    # the channel head: the strongest mark; other mapped heads in the block, smaller
    hx2, hy2, _ = P(B["head_us"][0], B["head_us"][1], lift=1.0)
    ov.plot(hx2, hy2, marker="o", ms=7.5, mfc=C_HEAD, mec="w", mew=1.3, zorder=20, ls="none", clip_on=False)
    ov.plot(hx2, hy2, marker="o", ms=9.6, mfc="none", mec="k", mew=0.6, zorder=19, ls="none", clip_on=False)
    # label anchors, found on the data
    hc1 = np.argwhere(z1 == 1)
    top = hc1[np.argmax(hc1[:, 0])]
    d1 = distance_transform_edt((z1 == 1) & ~B["poly"][::2, ::2][:z1.shape[0], :z1.shape[1]])
    hsl = np.unravel_index(int(np.argmax(d1)), z1.shape)
    dp = distance_transform_edt(B["poly"][::2, ::2][:z1.shape[0], :z1.shape[1]])
    hol = np.unravel_index(int(np.argmax(dp)), z1.shape)
    hl = [ln for ln in B["lines"] if ln["zone"] == 1]
    ofl = max(hl, key=lambda ln: ln["cells"])["us"] if hl else B["chan"][:2]
    anchors = {"divide": (B["u1"][top[1]], B["s1"][top[0]] + 2.0), "hillslope": (B["u1"][hsl[1]], B["s1"][hsl[0]]), "hollow": (B["u1"][hol[1]] + 6.0, B["s1"][hol[0]] + 10.0),
               "overland": tuple(ofl[len(ofl) // 2]), "head": tuple(B["head_us"]), "channel": tuple(B["chan"][int(0.62 * len(B["chan"]))])}
    for key, text, xy_fig, kw in LABELS:
        x2, y2, _ = P(*anchors[key])
        ov.annotate(text, xy=(x2[0], y2[0]), xycoords="data", xytext=xy_fig, textcoords="data", ha=kw.get("ha", "left"), va=kw.get("va", "center"), fontsize=PT, fontweight=kw.get("weight", "normal"), zorder=30,
                    arrowprops={"arrowstyle": "-", "lw": 0.55, "color": "0.1", "shrinkA": 1.5, "shrinkB": 1.0}, annotation_clip=False)
    # scale bar (along the front edge of the block) and north arrow (north on the ground plane, as seen in this view)
    zb = K["zb"]
    x2, y2, _ = P([U1 - 62.0, U1 - 12.0], [-BELOW, -BELOW], [zb, zb])
    ov.plot(x2, y2 - 0.012, color="k", lw=1.6, solid_capstyle="butt", zorder=30, clip_on=False)
    ang = np.degrees(np.arctan2((y2[1] - y2[0]) * H_MM, (x2[1] - x2[0]) * W_MM))
    ov.text(x2.mean(), y2.mean() - 0.022, "50 m", ha="center", va="top", fontsize=PT, zorder=30, rotation=ang, rotation_mode="anchor")
    north = np.array([B["a"][1], B["v"][1]])
    x2, y2, _ = P([-14 * north[0], 14 * north[0]], [-14 * north[1], 14 * north[1]], [zb, zb])
    x2, y2 = x2 - x2.mean() + NORTH_AT[0], y2 - y2.mean() + NORTH_AT[1]
    ov.add_patch(FancyArrowPatch((x2[0], y2[0]), (x2[1], y2[1]), arrowstyle="-|>,head_length=3.2,head_width=1.5", mutation_scale=1.0, lw=1.0, color="k", shrinkA=0, shrinkB=0, zorder=30, clip_on=False))
    ov.text(x2[1] + 0.3 * (x2[1] - x2[0]), y2[1] + 0.3 * (y2[1] - y2[0]), "N", ha="center", va="center", fontsize=PT, fontweight="bold", zorder=30)
    return {"creep_arrows": n_arrows, "contour_pieces": n_cont, "anchors": {k: [float(v_) for v_ in val] for k, val in anchors.items()}}


def panel_b(fig: Any, ax: Any, ov: Any, B: dict[str, Any], mode: str) -> None:
    K = draw_block(ax, B, surface_rgb(B, mode, STEP), zoom=ZOOM_B, stride=2)
    if mode == "partitioned":
        fig.canvas.draw()
        P = projector(ax, B, K)
        x2, y2, _ = P(B["head_us"][0], B["head_us"][1], lift=1.0)
        ov.plot(x2, y2, marker="o", ms=4.6, mfc=C_HEAD, mec="w", mew=0.8, zorder=20, ls="none", clip_on=False)


def panel_c(ax: Any, B: dict[str, Any], width: float, show_scale: bool) -> None:
    xs, z = B["sec_x"], B["sec_z"]
    n = int(round(width))
    zc = z.reshape(-1, n).mean(axis=1)
    xc = xs.reshape(-1, n).mean(axis=1)
    base = z.min() - 5.0
    k = int(np.argmin(zc))
    creep, inc = rgbf(C_CREEP), rgbf(C_INC)
    for i, (x_, z_) in enumerate(zip(xc, zc)):
        ax.add_patch(Rectangle((x_ - width / 2, base * VE), width, (z_ - base) * VE, facecolor=mix(inc, 0.95) if i == k else mix(creep, 0.45), edgecolor="0.25" if width > 1 else mix(creep * 0.6, 0.8), lw=0.4 if width > 1 else 0.15, zorder=2))
    ax.add_patch(Rectangle((xc[k] - width / 2, base * VE), width, (zc[k] - base) * VE, facecolor="none", edgecolor="k", lw=0.9, zorder=5))
    # equal soil arrows into the channel cell from both sides (schematic)
    L = 13.0
    for sg in (-1.0, 1.0):
        x_end = xc[k] + sg * (width / 2 + 0.6)
        x_sta = x_end + sg * L
        z_sta, z_end = np.interp(x_sta, xs, z) + 2.4, max(np.interp(x_end, xs, z), zc[k]) + 2.4
        ax.add_patch(FancyArrowPatch((x_sta, z_sta * VE), (x_end, z_end * VE), arrowstyle="-|>,head_length=2.6,head_width=1.2", mutation_scale=1.0, lw=0.9, color=C_CREEP_DARK, shrinkA=0, shrinkB=0, zorder=8))
    ax.set_xlim(-SECTION_HALF - 0.5, SECTION_HALF + 0.5)
    ax.set_ylim(base * VE, (z.max() + 4.0) * VE)
    ax.set_aspect("equal", adjustable="box", anchor="S")
    ax.axis("off")
    ax.text(0.5, 1.0, f"{n} m grid", transform=ax.transAxes, ha="center", va="bottom", fontsize=PT)
    if show_scale:
        ax.plot([-SECTION_HALF, -SECTION_HALF + 10.0], [(base - 1.6) * VE] * 2, color="k", lw=1.2, clip_on=False, solid_capstyle="butt")
        ax.text(-SECTION_HALF + 5.0, (base - 2.4) * VE, "10 m", ha="center", va="top", fontsize=PT)


# layout knobs set by eye on the rendered figure
ZOOM_A, ZOOM_B = 0.97, 0.88
NORTH_AT = (0.075, 0.80)                                    # figure fraction
LABELS = [                                                  # anchor key, text, text position in figure fraction
    ("divide", "divide", (0.30, 0.955), {"ha": "center", "va": "bottom"}),
    ("hillslope", "hillslope:\nsoil creep", (0.015, 0.60), {"ha": "left"}),
    ("hollow", "hollow:\nsoil collects", (0.44, 0.90), {"ha": "left"}),
    ("overland", "overland flow,\nlittle sediment", (0.455, 0.16), {"ha": "left"}),
    ("head", "channel head", (0.02, 0.36), {"ha": "left", "weight": "bold"}),
    ("channel", "channel:\nincision", (0.015, 0.165), {"ha": "left"}),
]


def main() -> None:
    t0 = time.time()
    ps.apply()
    matplotlib.rcParams["svg.fonttype"] = "none"
    os.makedirs(FIG_DIR, exist_ok=True)
    dom = load_box()
    f, fz = load_a28_field()
    assert int({h["pick_id"]: h for h in a28.heads_v2()}[HOLLOW]["uncertain"]) == 0
    B = build(dom, f, fz, HOLLOW)
    print(json.dumps(B["info"], indent=1))
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
    axA = fig.add_axes([-0.035, -0.03, 0.66, 1.08], projection="3d")
    ov = fig.add_axes([0, 0, 1, 1], zorder=50)
    ov.set_xlim(0, 1)
    ov.set_ylim(0, 1)
    ov.axis("off")
    ov.patch.set_alpha(0.0)
    info = panel_a(fig, axA, ov, B)
    for i, (mode, title, sub) in enumerate((("mixed", "Mixed model", "creep + incision everywhere"), ("partitioned", "Partitioned model", "creep above the head,\nincision below it"))):
        x0 = 0.612 + i * 0.193
        ax = fig.add_axes([x0 - 0.03, 0.545, 0.25, 0.40], projection="3d")
        panel_b(fig, ax, ov, B, mode)
        fig.text(x0 + 0.095, 0.965, title, ha="center", va="top", fontsize=PT, fontweight="bold")
        fig.text(x0 + 0.095, 0.545, sub, ha="center", va="top", fontsize=PT)
    for i, wdt in enumerate((8.0, 1.0)):
        ax = fig.add_axes([0.625 + i * 0.19, 0.105, 0.175, 0.20])
        panel_c(ax, B, wdt, show_scale=(i == 0))
    fig.text(0.805, 0.012, "same soil, narrower channel cell", ha="center", va="bottom", fontsize=PT, style="italic")
    # key to the two colors (panels B and C)
    kx, ky = 0.635, 0.405
    for j, (col, name) in enumerate(((mix(rgbf(C_CREEP), 0.80), "creep"), (mix(rgbf(C_INC), 0.95), "incision"), (mix(0.5 * (rgbf(C_CREEP) + rgbf(C_INC)), 0.85), "both"))):
        fig.patches.append(Rectangle((kx + j * 0.115, ky), 0.022, 0.03, transform=fig.transFigure, facecolor=col, edgecolor="0.2", lw=0.4))
        fig.text(kx + j * 0.115 + 0.028, ky + 0.015, name, ha="left", va="center", fontsize=PT)
    for letter, (x, y) in (("A", (0.008, 0.985)), ("B", (0.615, 0.985)), ("C", (0.615, 0.37))):
        fig.text(x, y, letter, ha="left", va="top", fontsize=ps.PT_PANEL, fontweight="bold")
    png, svg = os.path.join(FIG_DIR, "fig1_process_cartoon_routing.png"), os.path.join(FIG_DIR, "fig1_process_cartoon_routing.svg")
    fig.savefig(png, dpi=600, facecolor="w")
    fig.savefig(svg, dpi=600, facecolor="w")
    import matplotlib.image as mpimg
    im = mpimg.imread(png)[..., :3]
    mpimg.imsave(os.path.join(RUN_DIR, "fig1_process_cartoon_routing_gray.png"), 0.2126 * im[..., 0] + 0.7152 * im[..., 1] + 0.0722 * im[..., 2], cmap="gray", vmin=0.0, vmax=1.0)
    q = f.loc[HOLLOW]
    rec = {"hollow": HOLLOW, "head_xy_epsg6339": B["head_xy"], "head_cell_area_m2": float(q.head_cell_area_m2), "view_toward_deg": B["azimuth_deg"], "block_m": [U0, U1, -BELOW, ABOVE], "VE": VE,
           "relief_in_block_m": float(B["Z"].max() - B["Z"].min()), "section_relief_m": float(B["sec_z"].max() - B["sec_z"].min()), "channel_shown_m_below_head": float(-B["chan"][:, 1].min()),
           "luminance": {"creep": ps.luminance(C_CREEP), "incision": ps.luminance(C_INC)}, "svg_bytes": os.path.getsize(svg), "smooth_m": SMOOTH} | info | B["info"]
    with open(os.path.join(RUN_DIR, "fig1_routing.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps(rec, indent=1))
    print(f"wrote {png}\nwrote {svg}\ndone [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
