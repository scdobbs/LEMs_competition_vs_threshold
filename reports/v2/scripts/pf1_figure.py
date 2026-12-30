#!/usr/bin/env python3
"""Paper Figure 1, step 2: a 3D process cartoon on real topography, Tennessee Valley, hollow HOLLOW (Steve's pick).

No model solves. Data: the 1 m lidar on the Addendum 23 domain, Steve's mapped head and hand-drawn hollow polygon for the
hollow (a28_common; checksums checked), and the lidar flow path below the head stored by Addendum 28. The `channels` and
`channel_heads` layers of md1989_fig3.gpkg are never read.

Block: cut along the hollow's own axis (pf1_candidates.py's axis: from the flow-path point 100 m below the head to the
centroid of the polygon's cells above the head, through the head), U0..U1 m across, BELOW m below the head to ABOVE m above
it, resampled to STEP m with cubic interpolation. Vertical exaggeration VE in the blocks and in the sections.

Data in the figure: the topography, the mapped head, the hollow outline, the flow path below the head, the directions of the creep arrows and of the
overland-flow lines in the hollow (steepest descent of the lidar smoothed over CREEP_SIGMA m; the flow lines start at three
points of the polygon; from FLOW_BEND m above the head they are drawn to the mapped head, which is schematic) and the sections of panel C (the lidar along a line across the valley
SECTION_BELOW m below the head; 1 m cells and their means over 8 m).
Schematic: the tints, the positions and length of the arrows, the soil supply arrows of panel C, which process acts where.

Tints: hollow = the polygon; channel = within CHAN_HALF m of the flow path below the head; hillslope = the cells of the block
whose D8 path reaches the polygon or the flow path below the head, less those two.

Writes reports/v2/figures/paper_fig1/fig1_process_cartoon.png (600 dpi) and .svg (the surfaces as images; text, arrows and
outlines editable), and a grayscale preview in the run directory.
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
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates, uniform_filter1d  # noqa: E402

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
HS_AZ = ((225.0, 1.0), (270.0, 1.5), (315.0, 2.5), (360.0, 1.5), (45.0, 0.6))
HS_ALT = 50.0
GREY_LO, GREY_HI = 0.50, 1.0
CHAN_HALF, CREEP_SIGMA, ARROW_M, ARROW_GRID = 3.0, 5.0, 15.0, 21.0
FLOW_BEND = 30.0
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


def build(dom: dict[str, Any], f: Any, fz: Any, pid: int, step: float) -> dict[str, Any]:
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
    u = np.arange(U0, U1 + 1e-9, step)
    s = np.arange(-BELOW, ABOVE + 1e-9, step)
    U, S = np.meshgrid(u, s)
    R, C = y1 - (hy + U * a[1] + S * v[1]) - 0.5, (hx + U * a[0] + S * v[0]) - x0 - 0.5
    Zd = dom["Z"].astype(float)
    Zd = np.where(np.isfinite(Zd), Zd, np.nanmean(Zd))                # ground outside the domain is never inside the block (asserted below)
    assert bool(dom["domain"][np.clip(np.rint(R).astype(int), 0, ny - 1), np.clip(np.rint(C).astype(int), 0, nx - 1)].all()), "the block leaves the domain"
    Z = map_coordinates(Zd, [R, C], order=3, mode="nearest")
    acc = np.zeros(Zd.shape)
    for az, w in HS_AZ:
        acc += w * np.nan_to_num(hillshade(Zd, 1.0, azimuth=az, altitude=HS_ALT, z_factor=VE), nan=0.5)
    hs = map_coordinates(acc / sum(w for _a, w in HS_AZ), [R, C], order=1, mode="nearest")
    lo, hi = np.percentile(hs, [1.0, 99.5])
    grey = GREY_LO + (GREY_HI - GREY_LO) * np.clip((hs - lo) / (hi - lo), 0.0, 1.0)
    ri, ci = np.clip(np.rint(R).astype(int), 0, ny - 1), np.clip(np.rint(C).astype(int), 0, nx - 1)

    def to_us(rr: np.ndarray, cc: np.ndarray) -> np.ndarray:
        dx_, dy_ = x0 + cc + 0.5 - hx, y1 - rr - 0.5 - hy
        return np.column_stack([dx_ * a[0] + dx_ * 0 + dy_ * a[1], dx_ * v[0] + dy_ * v[1]])

    pf = fz[f"poly_{pid}"].astype(np.int64)
    pm = np.zeros((ny, nx), dtype=bool)
    pm[pf // nx, pf % nx] = True
    poly = pm[ri, ci]
    ring = np.asarray(fz[f"ring_{pid}"], dtype=float)
    ring_us = np.column_stack([(ring[:, 0] - hx) * a[0] + (ring[:, 1] - hy) * a[1], (ring[:, 0] - hx) * v[0] + (ring[:, 1] - hy) * v[1]])
    pus = to_us(path[:, 0], path[:, 1])
    keep = (pus[:, 1] >= -BELOW - 1.0) & (pus[:, 0] > U0) & (pus[:, 0] < U1)
    n_keep = int(np.argmin(keep)) if not keep.all() else len(keep)
    chan = np.column_stack([uniform_filter1d(pus[:n_keep, 0], 9, mode="nearest"), uniform_filter1d(pus[:n_keep, 1], 9, mode="nearest")])
    chan[0] = pus[0]
    # the channel band and the hillslopes that drain to this hollow or this channel (D8 on the 1 m lidar)
    cm = np.zeros((ny, nx), dtype=bool)
    cm[path[:n_keep, 0], path[:n_keep, 1]] = True
    target = pm | cm
    nr, nc, good = receiver_rc(dom["FD"])
    rr, cc = ri.copy().ravel(), ci.copy().ravel()
    hit = target[rr, cc].copy()
    for _ in range(600):
        g = good[rr, cc] & ~hit
        if not g.any():
            break
        r2, c2 = nr[rr[g], cc[g]], nc[rr[g], cc[g]]
        rr[g], cc[g] = r2, c2
        hit |= target[rr, cc]
    catch = hit.reshape(U.shape)
    dchan = distance_transform_edt(~cm)[ri, ci]
    band = (dchan <= CHAN_HALF) & (S <= 2.0)
    # flow lines in the hollow: D8 from three cells of the polygon to the head
    # the section across the valley SECTION_BELOW m below the head (1 m lidar, bilinear)
    i30 = int(np.searchsorted(dist, SECTION_BELOW))
    i0, i1 = int(np.searchsorted(dist, SECTION_BELOW - 6.0)), int(np.searchsorted(dist, SECTION_BELOW + 6.0))
    t = (path[i1] - path[i0]).astype(float)
    t /= np.hypot(*t)
    n = np.array([-t[1], t[0]])
    xs = np.arange(-SECTION_HALF + 0.5, SECTION_HALF, 1.0)
    sec = map_coordinates(Zd, [path[i30, 0] + xs * n[0], path[i30, 1] + xs * n[1]], order=1, mode="nearest")
    return {"u": u, "s": s, "U": U, "S": S, "Z": Z, "grey": grey, "poly": poly, "ring": ring_us, "chan": chan, "band": band, "catch": catch, "v": v, "a": a,
            "sec_x": xs, "sec_z": sec, "azimuth_deg": float(np.degrees(np.arctan2(v[0], v[1])) % 360.0), "head_xy": (hx, hy)}


def soft(m: np.ndarray, sig_px: float) -> np.ndarray:
    return gaussian_filter(m.astype(float), sig_px)


def surface_rgb(B: dict[str, Any], mode: str, step: float) -> np.ndarray:
    px = 1.0 / step
    creep, inc = rgbf(C_CREEP), rgbf(C_INC)
    g = B["grey"][..., None]
    w_hol = soft(B["poly"] & ~B["band"], 1.2 * px)[..., None]
    w_ch = soft(B["band"], 0.8 * px)[..., None]
    w_hs = soft(B["catch"] & ~B["poly"] & ~B["band"], 1.5 * px)[..., None]
    if mode == "A":
        t_hs, t_hol, t_ch = mix(creep, 0.20), mix(creep, 0.62), mix(inc, 0.60)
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


def panel_a(fig: Any, ax: Any, ov: Any, B: dict[str, Any]) -> dict[str, Any]:
    K = draw_block(ax, B, surface_rgb(B, "A", STEP), zoom=ZOOM_A)
    fig.canvas.draw()
    P = projector(ax, B, K)
    creep, inc = C_CREEP_DARK, C_INC
    # the hollow outline (data)
    ring = B["ring"]
    dens = np.vstack([np.column_stack([np.linspace(p[0], q[0], 12), np.linspace(p[1], q[1], 12)]) for p, q in zip(ring[:-1], ring[1:])])
    line3(ax, K, dens, color=C_CREEP_DARK, lw=0.9, ls=(0, (4, 1.6)), zorder=6, solid_capstyle="round")
    # creep arrows: steepest descent of the smoothed lidar, on the hillslopes that drain to this hollow or this channel
    px = 1.0 / STEP
    zs = gaussian_filter(B["Z"], CREEP_SIGMA * px)
    gs, gu = np.gradient(zs, STEP)
    gi_u = RegularGridInterpolator((B["s"], B["u"]), gu, bounds_error=False, fill_value=0.0)
    gi_s = RegularGridInterpolator((B["s"], B["u"]), gs, bounds_error=False, fill_value=0.0)
    hs_mask = B["catch"] & ~B["poly"] & ~B["band"]
    d_out = distance_transform_edt(hs_mask) * STEP                                   # distance into the hillslope from its edges
    mi = RegularGridInterpolator((B["s"], B["u"]), d_out, bounds_error=False, fill_value=0.0)
    n_arrows = 0
    for s0 in np.arange(-BELOW + 12.0, ABOVE - 8.0, ARROW_GRID):
        for k, u0 in enumerate(np.arange(U0 + 10.0, U1 - 8.0, ARROW_GRID)):
            p0 = np.array([u0 + (0.5 * ARROW_GRID if int(round((s0 + BELOW) / ARROW_GRID)) % 2 else 0.0), s0])
            if mi([[p0[1], p0[0]]])[0] < 3.0:
                continue
            pts = [p0]
            for _ in range(int(ARROW_M / 1.0)):
                g = np.array([gi_u([[pts[-1][1], pts[-1][0]]])[0], gi_s([[pts[-1][1], pts[-1][0]]])[0]])
                if np.hypot(*g) < 0.05:
                    break
                pts.append(pts[-1] - g / np.hypot(*g) * 1.0)
            pts = np.array(pts)
            if len(pts) < ARROW_M * 0.8 or not (U0 + 3 < pts[-1][0] < U1 - 3 and -BELOW + 3 < pts[-1][1] < ABOVE - 3):
                continue
            x2, y2, vis = P(pts[[0, -1], 0], pts[[0, -1], 1])
            if not vis.all():
                continue
            ov.add_patch(FancyArrowPatch((x2[0], y2[0]), (x2[1], y2[1]), arrowstyle="-|>,head_length=2.6,head_width=1.2", mutation_scale=1.0, lw=0.8, color=creep, shrinkA=0, shrinkB=0, zorder=8, clip_on=False))
            n_arrows += 1
    # overland flow: thin dashed blue lines down the hollow to the head (D8 flow lines)
    from scipy.ndimage import binary_erosion
    ins = binary_erosion(B["poly"], iterations=int(6 * px))
    ps_, pu_ = B["S"][ins], B["U"][ins]
    mid = np.abs(ps_ - 0.62 * ps_.max()) < 2.0
    seeds = [(pu_[np.argmax(ps_)], ps_.max()), (pu_[mid].min(), ps_[mid][np.argmin(pu_[mid])]), (pu_[mid].max(), ps_[mid][np.argmax(pu_[mid])])]
    joins: list[float] = []
    for sd in seeds:
        pts = [np.array(sd, dtype=float)]
        for _ in range(600):
            if pts[-1][1] <= FLOW_BEND:
                break
            g = np.array([gi_u([[pts[-1][1], pts[-1][0]]])[0], gi_s([[pts[-1][1], pts[-1][0]]])[0]])
            if np.hypot(*g) < 1e-3:
                break
            pts.append(pts[-1] - g / np.hypot(*g) * 1.0)
        assert pts[-1][1] <= FLOW_BEND + 1.0, "a flow line of the hollow stalls above the bend"
        joins.append(float(pts[-1][0]))                                 # how far to the side of the head the lidar's line runs at FLOW_BEND
        p0, p1, p2 = pts[-1], np.array([0.25 * pts[-1][0], 0.4 * FLOW_BEND]), np.zeros(2)       # schematic: the last FLOW_BEND m are drawn to the head
        tt = np.linspace(0.0, 1.0, 30)[1:, None]
        fl = np.vstack([np.array(pts), (1 - tt) ** 2 * p0 + 2 * (1 - tt) * tt * p1 + tt ** 2 * p2])
        line3(ax, K, fl, color=inc, lw=0.7, ls=(0, (2.2, 1.6)), zorder=7)
    # incision: a solid blue line from the head
    line3(ax, K, B["chan"], color=inc, lw=2.0, zorder=9, solid_capstyle="round")
    # the channel head: the strongest mark
    hx2, hy2, _ = P(0.0, 0.0, lift=1.0)
    ov.plot(hx2, hy2, marker="o", ms=7.5, mfc=C_HEAD, mec="w", mew=1.3, zorder=20, ls="none", clip_on=False)
    ov.plot(hx2, hy2, marker="o", ms=9.6, mfc="none", mec="k", mew=0.6, zorder=19, ls="none", clip_on=False)

    def label(text: str, us: tuple[float, float], xy_ax: tuple[float, float], ha: str = "left", va: str = "center", color: str = "k", weight: str = "normal") -> None:
        x2, y2, _ = P(us[0], us[1])
        bb = ax.get_position()
        ov.annotate(text, xy=(x2[0], y2[0]), xycoords="data", xytext=xy_ax, textcoords="data", ha=ha, va=va, fontsize=PT, color=color, fontweight=weight, zorder=30,
                    arrowprops={"arrowstyle": "-", "lw": 0.55, "color": "0.1", "shrinkA": 1.5, "shrinkB": 1.0}, path_effects=HALO, annotation_clip=False)

    for text, us, xy_ax, kw in LABELS:
        label(text, us, xy_ax, **kw)
    # scale bar (along the front edge of the block) and north arrow (on the ground plane)
    zb = K["zb"]
    x2, y2, _ = P([U1 - 62.0, U1 - 12.0], [-BELOW, -BELOW], [zb, zb])
    ov.plot(x2, y2 - 0.012, color="k", lw=1.6, solid_capstyle="butt", zorder=30, clip_on=False)
    ang = np.degrees(np.arctan2((y2[1] - y2[0]) * H_MM, (x2[1] - x2[0]) * W_MM))
    ov.text(x2.mean(), y2.mean() - 0.022, "50 m", ha="center", va="top", fontsize=PT, zorder=30, rotation=ang, rotation_mode="anchor")
    north = np.array([B["a"][1], B["v"][1]])                                      # geographic north in block (u, s)
    x2, y2, _ = P([-14 * north[0], 14 * north[0]], [-14 * north[1], 14 * north[1]], [zb, zb])      # north on the ground plane, as seen in this view
    x2, y2 = x2 - x2.mean() + NORTH_AT[0], y2 - y2.mean() + NORTH_AT[1]
    ov.add_patch(FancyArrowPatch((x2[0], y2[0]), (x2[1], y2[1]), arrowstyle="-|>,head_length=3.2,head_width=1.5", mutation_scale=1.0, lw=1.0, color="k", shrinkA=0, shrinkB=0, zorder=30, clip_on=False))
    ov.text(x2[1] + 0.3 * (x2[1] - x2[0]), y2[1] + 0.3 * (y2[1] - y2[0]), "N", ha="center", va="center", fontsize=PT, fontweight="bold", zorder=30)
    return {"creep_arrows": n_arrows, "flow_lines_offset_from_head_m_at_bend": joins}


def panel_b(fig: Any, ax: Any, ov: Any, B1: dict[str, Any], mode: str) -> None:
    K = draw_block(ax, B1, surface_rgb(B1, mode, 1.0), zoom=ZOOM_B)
    if mode == "partitioned":
        fig.canvas.draw()
        P = projector(ax, B1, K)
        x2, y2, _ = P(0.0, 0.0, lift=1.0)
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
LABELS = [                                                  # text, anchor in block (u, s), text position in figure fraction
    ("divide", (-18.0, 172.0), (0.30, 0.955), {"ha": "center", "va": "bottom"}),
    ("hillslope:\nsoil creep", (-58.0, 62.0), (0.015, 0.60), {"ha": "left"}),
    ("hollow:\nsoil collects", (30.0, 86.0), (0.44, 0.90), {"ha": "left"}),
    ("overland flow,\nlittle sediment", (16.0, 50.0), (0.455, 0.16), {"ha": "left"}),
    ("channel head", (0.0, 0.0), (0.02, 0.36), {"ha": "left", "weight": "bold"}),
    ("channel:\nincision", (-22.0, -62.0), (0.015, 0.165), {"ha": "left"}),
]


def main() -> None:
    t0 = time.time()
    ps.apply()
    matplotlib.rcParams["svg.fonttype"] = "none"
    os.makedirs(FIG_DIR, exist_ok=True)
    dom = load_box()
    f, fz = load_a28_field()
    assert int({h["pick_id"]: h for h in a28.heads_v2()}[HOLLOW]["uncertain"]) == 0
    B = build(dom, f, fz, HOLLOW, STEP)
    B1 = build(dom, f, fz, HOLLOW, 1.0)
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
        panel_b(fig, ax, ov, B1, mode)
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
    png, svg = os.path.join(FIG_DIR, "fig1_process_cartoon.png"), os.path.join(FIG_DIR, "fig1_process_cartoon.svg")
    fig.savefig(png, dpi=600, facecolor="w")
    fig.savefig(svg, dpi=600, facecolor="w")
    import matplotlib.image as mpimg
    im = mpimg.imread(png)[..., :3]
    mpimg.imsave(os.path.join(RUN_DIR, "fig1_process_cartoon_gray.png"), 0.2126 * im[..., 0] + 0.7152 * im[..., 1] + 0.0722 * im[..., 2], cmap="gray", vmin=0.0, vmax=1.0)
    q = f.loc[HOLLOW]
    rec = {"hollow": HOLLOW, "head_xy_epsg6339": B["head_xy"], "head_cell_area_m2": float(q.head_cell_area_m2), "view_toward_deg": B["azimuth_deg"], "block_m": [U0, U1, -BELOW, ABOVE], "VE": VE,
           "relief_in_block_m": float(B["Z"].max() - B["Z"].min()), "section_relief_m": float(B["sec_z"].max() - B["sec_z"].min()), "channel_shown_m_below_head": float(-B["chan"][:, 1].min()),
           "luminance": {"creep": ps.luminance(C_CREEP), "incision": ps.luminance(C_INC)}, "svg_bytes": os.path.getsize(svg)} | info
    with open(os.path.join(RUN_DIR, "fig1_process_cartoon.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps(rec, indent=1))
    print(f"wrote {png}\nwrote {svg}\ndone [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
