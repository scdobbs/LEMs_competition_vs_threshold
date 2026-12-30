#!/usr/bin/env python3
"""Paper Figure 1 (3D process cartoon on real topography, Tennessee Valley), step 1: choose the hollow.

No model solves. Data: the 1 m lidar on the Addendum 23 domain, Steve's 67 hand-picked heads and his 67 hand-drawn hollow
polygons (3 December 2026 files, EPSG:6339; read through a28_common, which checks their checksums) and the lidar flow path
below each head stored by Addendum 28 (<A28 run>/bracket/field.npz). The `channels` and `channel_heads` layers of
md1989_fig3.gpkg are never read.

For each of the 67 hollows a block is cut along the hollow's own axis: BLOCK_ACROSS m wide, from BLOCK_BELOW m below the head
to BLOCK_ABOVE m above it. The axis runs from the flow-path point BLOCK_BELOW m below the head to the centroid of the polygon's
cells above the head, and passes through the head.

Measures, per hollow:
  area        the lidar drainage area of the head cell of Addendum 28 (the cell of largest area next to the pick)
  slope       the gradient of the lidar smoothed with a Gaussian of SLOPE_SIGMA m, at the pick
  to_divide   the distance from the divide to the mapped head along the longest flow path (Addendum 40, stored)
  below       the share of the polygon's cells that lie downslope of the head along the block's axis (small when the head
              is at the polygon's lower end)
  incision    at stations every 5 m along the flow path below the head: the mean height of the ground INC_HALF m to either
              side of the path, minus the path. Reported: the share of the stations between 10 and 80 m below the head
              where it is at least INC_MIN m, and the median
  rough       the standard deviation of (lidar minus the lidar smoothed over ROUGH_SIGMA m) on the block outside the polygon
              and more than 10 m from the flow path: small on smooth hillslopes
  road        the smallest distance to a TIGER road from the polygon and the flow path to BLOCK_BELOW m below the head
              (Addendum 23's road raster); road_block: the same over the whole block. Trails that are not in TIGER are
              checked by eye on the rendered views
  nan         the share of the block outside the domain

Filters: nan < 5 %; no road within ROAD_MIN m of the polygon or the flow path; to_divide <= BLOCK_ABOVE - 20 m (the divide is in the block);
incision share >= INC_SHARE; the head inside its polygon; neither pick marked uncertain. Rank: |ln(area / median)| / (IQR of ln area) + the same for slope,
medians and ranges over the 67 mapped heads.

Usage: pf1_candidates.py            metrics, the table, and a look sheet of the best N_LOOK
       pf1_candidates.py --picks a,b,c    the sheet of three for Steve (reports/v2/figures/paper_fig1/fig1_candidates.png);
                                          with more than three picks, a grid of four per row (fig1_candidates_more.png)
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, gaussian_filter, map_coordinates  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a35_pubstyle as ps  # noqa: E402
import a28_common as a28  # noqa: E402
from a17_common import hillshade  # noqa: E402
from a24_common import load_box  # noqa: E402
from a29_hollow import load_a28_field  # noqa: E402

RUN_DIR = os.path.join(os.environ["LEMCVT_RESULTS"], "20261230T000000Z_pf1_process_cartoon")
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "paper_fig1")
BLOCK_ACROSS, BLOCK_BELOW, BLOCK_ABOVE = 300.0, 100.0, 220.0
SLOPE_SIGMA, ROUGH_SIGMA, INC_HALF, INC_MIN, ROAD_MIN = 4.0, 3.0, 8.0, 0.3, 15.0
INC_SHARE = 0.8
N_LOOK = 12
ZOOM = 0.88
CONTOUR_M = 5.0
C_CONTOUR = (0.25, 0.2, 0.15)
VIEW = (34.0, -68.0)
VE = float(sys.argv[sys.argv.index("--ve") + 1]) if "--ve" in sys.argv else 1.0      # vertical exaggeration of the blocks and of the shading
C_HOLLOW, C_CHAN, C_HEAD = (0.85, 0.45, 0.0), (0.0, 0.35, 0.75), (0.85, 0.0, 0.1)


def bilinear(a: np.ndarray, r: np.ndarray, c: np.ndarray, order: int = 1) -> np.ndarray:
    return map_coordinates(a, [r, c], order=order, mode="constant", cval=np.nan)


def block(dom: dict[str, Any], f: Any, fz: Any, pid: int, hs: np.ndarray) -> dict[str, Any]:
    ny, nx = dom["shape"]
    x0, y1 = dom["x0"], dom["y1"]
    q = f.loc[pid]
    path, dist = fz[f"path_{pid}"].astype(int), fz[f"pdist_{pid}"].astype(float)
    j = min(int(np.searchsorted(dist, BLOCK_BELOW)), len(dist) - 1)
    up = fz[f"upper_{pid}"].astype(np.int64)
    ur, uc = up // nx, up % nx
    hx, hy = float(q.x), float(q.y)
    bx, by = x0 + path[j, 1] + 0.5, y1 - path[j, 0] - 0.5            # the path point BLOCK_BELOW m below the head
    tx, ty = x0 + uc.mean() + 0.5, y1 - ur.mean() - 0.5              # the centroid of the polygon's cells above the head
    v = np.array([tx - bx, ty - by])
    v /= np.hypot(*v)                                                # upslope along the axis (east, north)
    a = np.array([v[1], -v[0]])                                      # across, to the viewer's right when looking upslope
    u = np.arange(-BLOCK_ACROSS / 2, BLOCK_ACROSS / 2 + 0.5, 1.0)
    s = np.arange(-BLOCK_BELOW, BLOCK_ABOVE + 0.5, 1.0)
    U, S = np.meshgrid(u, s)
    X, Y = hx + U * a[0] + S * v[0], hy + U * a[1] + S * v[1]
    R, C = y1 - Y - 0.5, X - x0 - 0.5
    Zs = np.where(dom["domain"], dom["Z"], np.nan)
    Z = bilinear(Zs, R, C)
    ri, ci = np.clip(np.rint(R).astype(int), 0, ny - 1), np.clip(np.rint(C).astype(int), 0, nx - 1)
    inside = (R > -0.5) & (R < ny - 0.5) & (C > -0.5) & (C < nx - 0.5)
    pf = fz[f"poly_{pid}"].astype(np.int64)
    pm = np.zeros((ny, nx), dtype=bool)
    pm[pf // nx, pf % nx] = True
    poly = pm[ri, ci] & inside

    def to_us(rr: np.ndarray, cc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dx_, dy_ = x0 + cc + 0.5 - hx, y1 - rr - 0.5 - hy
        return dx_ * a[0] + dy_ * a[1], dx_ * v[0] + dy_ * v[1]

    pu, psd = to_us(path[:, 0], path[:, 1])
    return {"pid": pid, "u": u, "s": s, "U": U, "S": S, "Z": Z, "hs": bilinear(hs, R, C), "poly": poly, "path_u": pu, "path_s": psd, "path_d": dist,
            "path_rc": path, "v": v, "a": a, "road": np.where(inside, dom["road_dist"][ri, ci], np.nan), "azimuth_deg": float(np.degrees(np.arctan2(v[0], v[1])) % 360.0)}


def measures(dom: dict[str, Any], f: Any, B: dict[str, Any], G: np.ndarray, zs_r: np.ndarray, to_div: float) -> dict[str, Any]:
    pid = B["pid"]
    q = f.loc[pid]
    path, dist = B["path_rc"], B["path_d"]
    Z = dom["Z"]
    inc = []
    for d0 in np.arange(10.0, 80.0 + 1e-9, 5.0):
        i = int(np.searchsorted(dist, d0))
        i0, i1 = int(np.searchsorted(dist, d0 - 5.0)), min(int(np.searchsorted(dist, d0 + 5.0)), len(dist) - 1)
        if i >= len(dist) or i1 <= i0:
            inc.append(np.nan)
            continue
        t = (path[i1] - path[i0]).astype(float)
        t /= np.hypot(*t)
        n = np.array([-t[1], t[0]])
        zc = Z[path[i, 0], path[i, 1]]
        side = [bilinear(Z, np.array([path[i, 0] + sg * INC_HALF * n[0]]), np.array([path[i, 1] + sg * INC_HALF * n[1]]))[0] for sg in (-1.0, 1.0)]
        inc.append(float(np.mean(side) - zc))
    inc = np.array(inc)
    pm = np.zeros(B["Z"].shape, dtype=bool)
    iu = np.clip(np.rint(B["path_u"] - B["u"][0]).astype(int), 0, len(B["u"]) - 1)
    isd = np.clip(np.rint(B["path_s"] - B["s"][0]).astype(int), 0, len(B["s"]) - 1)
    okp = (np.abs(B["path_u"]) <= BLOCK_ACROSS / 2) & (B["path_s"] >= B["s"][0]) & (B["path_s"] <= B["s"][-1])
    pm[isd[okp], iu[okp]] = True
    far = distance_transform_edt(~pm) > 10.0
    pm100 = np.zeros_like(pm)
    ok100 = okp & (B["path_d"] <= BLOCK_BELOW)
    pm100[isd[ok100], iu[ok100]] = True
    near = (B["poly"] | pm100) & np.isfinite(B["road"])                # the hollow polygon and the flow path to BLOCK_BELOW m below the head
    sel = far & ~B["poly"] & np.isfinite(B["Z"]) & np.isfinite(zs_r)
    rough = float(np.std((B["Z"] - zs_r)[sel])) if sel.sum() > 100 else np.nan
    return {"pick_id": pid, "area_m2": float(q.head_cell_area_m2), "slope": float(G[int(q.row), int(q.col)]), "to_divide_m": float(to_div),
            "below_share": float(np.mean(B["S"][B["poly"]] < 0.0)) if B["poly"].any() else np.nan, "polygon_area_m2": float(q.polygon_area_m2), "head_in_polygon": bool(q.head_in_polygon),
            "incision_min_m": float(np.nanmin(inc)) if np.isfinite(inc).any() else np.nan, "incision_median_m": float(np.nanmedian(inc)) if np.isfinite(inc).any() else np.nan,
            "incision_share": float(np.mean(inc[np.isfinite(inc)] >= INC_MIN)) if np.isfinite(inc).any() else 0.0,
            "rough_m": rough, "road_min_m": float(np.nanmin(B["road"][near])) if near.any() else np.nan, "road_block_min_m": float(np.nanmin(B["road"])), "nan_share": float(np.mean(~np.isfinite(B["Z"]))), "relief_m": float(np.nanmax(B["Z"]) - np.nanmin(B["Z"])),
            "axis_azimuth_deg": B["azimuth_deg"], "x": float(q.x), "y": float(q.y)}


def draw(ax: Any, B: dict[str, Any], zspan: float, stride: int = 1, label: str = "") -> None:
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    Z = B["Z"].copy()
    g = B["hs"]
    lo, hi = np.nanpercentile(g, [1, 99])
    g = 0.38 + 0.6 * np.clip((g - lo) / (hi - lo), 0, 1)
    rgb = np.repeat(np.nan_to_num(g, nan=1.0)[..., None], 3, axis=2)
    lev = np.floor(np.nan_to_num(Z, nan=-9999.0) / CONTOUR_M)                      # contours: where the level changes between neighboring cells
    con = np.zeros(Z.shape, dtype=bool)
    con[:-1, :] |= lev[:-1, :] != lev[1:, :]
    con[:, :-1] |= lev[:, :-1] != lev[:, 1:]
    con &= np.isfinite(Z)
    rgb[con] = 0.45 * rgb[con] + 0.55 * np.array(C_CONTOUR)
    edge = B["poly"] & ~binary_erosion(B["poly"], iterations=2)
    rgb[edge] = C_HOLLOW
    ch = np.zeros(Z.shape, dtype=bool)
    ok = (B["path_s"] >= B["s"][0]) & (np.abs(B["path_u"]) <= BLOCK_ACROSS / 2)
    ch[np.clip(np.rint(B["path_s"][ok] - B["s"][0]).astype(int), 0, Z.shape[0] - 1), np.clip(np.rint(B["path_u"][ok] - B["u"][0]).astype(int), 0, Z.shape[1] - 1)] = True
    rgb[binary_dilation(ch, iterations=1)] = C_CHAN
    hd = np.hypot(B["U"], B["S"])
    rgb[hd <= 5.5] = (1, 1, 1)
    rgb[hd <= 4.0] = C_HEAD
    zb = np.nanmin(Z) - 8.0
    Zp = np.where(np.isfinite(Z), Z, np.nan)
    sl = (slice(None, None, stride), slice(None, None, stride))
    ax.plot_surface(B["U"][sl], B["S"][sl], Zp[sl], facecolors=rgb[sl], rstride=1, cstride=1, shade=False, antialiased=False, linewidth=0)
    u, s = B["u"], B["s"]
    zf, zr = np.nan_to_num(Z[0, :], nan=zb), np.nan_to_num(Z[:, -1], nan=zb)
    front = [(u[0], s[0], zb)] + [(uu, s[0], zz) for uu, zz in zip(u, zf)] + [(u[-1], s[0], zb)]
    right = [(u[-1], s[0], zb)] + [(u[-1], ss, zz) for ss, zz in zip(s, zr)] + [(u[-1], s[-1], zb)]
    for poly_, col in ((front, "0.86"), (right, "0.74")):
        pc = Poly3DCollection([poly_], facecolors=col, edgecolors="0.25", linewidths=0.5)
        pc.set_zorder(50)
        ax.add_collection3d(pc)
    ax.plot([u[0] + 10, u[0] + 60], [s[0], s[0]], [zb, zb], color="k", lw=1.6, zorder=60)
    ax.text(u[0] + 35, s[0], zb - 6, "50 m", ha="center", va="top", fontsize=7, zorder=61)
    ax.set_xlim(u[0], u[-1])
    ax.set_ylim(s[0], s[-1])
    ax.set_zlim(zb, zb + zspan)
    ax.set_box_aspect((u[-1] - u[0], s[-1] - s[0], zspan * VE), zoom=ZOOM)
    ax.patch.set_alpha(0.0)
    ax.view_init(*VIEW)
    ax.set_axis_off()
    if label:
        ax.text2D(0.5, 0.985, label, transform=ax.transAxes, ha="center", va="top", fontsize=7.5)


def compass(az: float) -> str:
    return f"looking toward {az:03.0f}\N{DEGREE SIGN} ({['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'][int(((az + 22.5) % 360) // 45)]})"


def main() -> None:
    t0 = time.time()
    ps.apply()
    os.makedirs(RUN_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    dom = load_box()
    f, fz = load_a28_field()
    heads = {h["pick_id"]: h for h in a28.heads_v2()}
    holl = {h["pick_id"]: h for h in a28.hollows()}
    Zs = np.where(dom["domain"], dom["Z"], np.nan)
    zf = np.where(np.isfinite(Zs), Zs, np.nanmean(Zs))
    gy, gx = np.gradient(gaussian_filter(zf, SLOPE_SIGMA))
    G = np.hypot(gx, gy)
    zr = np.where(dom["domain"], gaussian_filter(zf, ROUGH_SIGMA), np.nan)
    hs = hillshade(Zs, 1.0, azimuth=315.0, altitude=45.0, z_factor=VE)
    a40 = np.load(os.path.join(os.environ["LEMCVT_RESULTS"], os.environ["A40C_RUN"], "arrays.npz"))["mapped_longest"]
    ids = f.index.tolist()
    blocks, rows = {}, []
    for k, pid in enumerate(ids):
        B = block(dom, f, fz, pid, hs)
        R, C = dom["y1"] - (f.loc[pid].y + B["U"] * B["a"][1] + B["S"] * B["v"][1]) - 0.5, (f.loc[pid].x + B["U"] * B["a"][0] + B["S"] * B["v"][0]) - dom["x0"] - 0.5
        m = measures(dom, f, B, G, bilinear(zr, R, C), a40[k])
        m["uncertain"] = int(heads[pid]["uncertain"]) + int(holl[pid]["tool"]["uncertain"] or 0)
        blocks[pid] = B
        rows.append(m)
    la, lsl = np.log([r["area_m2"] for r in rows]), np.log([r["slope"] for r in rows])
    ma, msl = np.median(la), np.median(lsl)
    ia, isl = np.subtract(*np.percentile(la, [75, 25])), np.subtract(*np.percentile(lsl, [75, 25]))
    for r in rows:
        r["score"] = float(abs(np.log(r["area_m2"]) - ma) / ia + abs(np.log(r["slope"]) - msl) / isl)
        r["fails"] = [n for n, bad in (("outside domain", r["nan_share"] >= 0.05), ("road", r["road_min_m"] < ROAD_MIN), ("divide not in block", r["to_divide_m"] > BLOCK_ABOVE - 20),
                                       ("channel not incised", r["incision_share"] < INC_SHARE), ("uncertain", r["uncertain"] > 0), ("head outside polygon", not r["head_in_polygon"])) if bad]
    rows.sort(key=lambda r: (len(r["fails"]) > 0, r["score"]))
    med = {"area_m2": float(np.exp(ma)), "slope": float(np.exp(msl)), "area_q25_q75": np.exp(np.percentile(la, [25, 75])).tolist(), "slope_q25_q75": np.exp(np.percentile(lsl, [25, 75])).tolist()}
    print(f"67 mapped heads: median area {med['area_m2']:,.0f} m2 ({med['area_q25_q75'][0]:,.0f} to {med['area_q25_q75'][1]:,.0f}); median slope {med['slope']:.3f} ({med['slope_q25_q75'][0]:.3f} to {med['slope_q25_q75'][1]:.3f})")
    print(f"{sum(not r['fails'] for r in rows)} of 67 pass every filter")
    print("id  area_m2  slope  score  to_div  below  inc_share  inc_med  rough  road  road_block  nan   relief  fails")
    for r in rows:
        print(f"{r['pick_id']:2d}  {r['area_m2']:7,.0f}  {r['slope']:.3f}  {r['score']:5.2f}  {r['to_divide_m']:5.0f}  {r['below_share']:.2f}  {r['incision_share']:6.2f}  {r['incision_median_m']:6.2f}  {r['rough_m']:.3f}  {r['road_min_m']:5.0f}  {r['road_block_min_m']:5.0f}  {r['nan_share']:.3f}  {r['relief_m']:5.0f}  {'; '.join(r['fails'])}")
    with open(os.path.join(RUN_DIR, "candidates.json"), "w") as fh:
        json.dump({"medians": med, "rows": rows, "block": [BLOCK_ACROSS, BLOCK_BELOW, BLOCK_ABOVE]}, fh, indent=1)
    picks = [int(v) for v in sys.argv[sys.argv.index("--picks") + 1].split(",")] if "--picks" in sys.argv else None
    by = {r["pick_id"]: r for r in rows}
    if picks is None:
        show = sorted([r for r in rows if not r["fails"]], key=lambda r: r["below_share"])[:N_LOOK]
        show = [r["pick_id"] for r in show]
        zspan = max(by[p]["relief_m"] for p in show) + 10.0
        fig = plt.figure(figsize=(17.8 * ps.CM * 2.0, 17.8 * ps.CM * 1.5))
        for i, p in enumerate(show):
            ax = fig.add_subplot(3, 4, i + 1, projection="3d")
            r = by[p]
            draw(ax, blocks[p], zspan, stride=2, label=f"{p}: {r['area_m2']:,.0f} m$^2$, slope {r['slope']:.2f}, score {r['score']:.2f}, below {r['below_share']:.2f}\n{compass(r['axis_azimuth_deg'])}")
        fig.subplots_adjust(0, 0, 1, 1, 0, 0)
        out = os.path.join(RUN_DIR, "look_sheet.png")
        fig.savefig(out, dpi=200, facecolor="w")
        print("wrote", out)
    else:
        zspan = max(by[p]["relief_m"] for p in picks) + 10.0
        n = len(picks)
        global ZOOM
        ZOOM = 0.88 if n <= 3 else 0.80
        ncol = 3 if n <= 3 else 4
        nrow = int(np.ceil(n / ncol))
        rh = 8.0 if n <= 3 else 6.3                                   # cm per row of panels
        H = rh * nrow + 0.6
        fig = plt.figure(figsize=(17.8 * ps.CM, H * ps.CM))
        leg = 0.6 / H
        for i, p in enumerate(picks):
            r_, c_ = divmod(i, ncol)
            top = 1.0 - r_ * (1.0 - leg) / nrow
            hgt = (1.0 - leg) / nrow
            ax = fig.add_axes([c_ / ncol - 0.035, top - hgt * 1.06, 1 / ncol + 0.07, hgt * 1.12], projection="3d")
            r = by[p]
            draw(ax, blocks[p], zspan, stride=1)
            fig.text((c_ + 0.5) / ncol, top - 0.012, f"Hollow {p}", ha="center", va="top", fontsize=8, fontweight="bold")
            fig.text((c_ + 0.5) / ncol, top - 0.012 - 0.42 / H, f"area {r['area_m2']:,.0f} m$^2$, slope {r['slope']:.2f}\n{compass(r['axis_azimuth_deg'])}", ha="center", va="top", fontsize=7)
            if n <= 3:
                fig.text(c_ / ncol + 0.012, top - 0.012, "ABC"[i], ha="left", va="top", fontsize=ps.PT_PANEL, fontweight="bold")
        from matplotlib.lines import Line2D
        hnd = [Line2D([], [], marker="o", ls="none", mfc=C_HEAD, mec="w", ms=6, label="mapped channel head"), Line2D([], [], color=C_HOLLOW, lw=1.6, label="hollow outline (hand-drawn)"),
               Line2D([], [], color=C_CHAN, lw=1.6, label="lidar flow path below the head"),
               Line2D([], [], ls="none", label=f"contours every {CONTOUR_M:g} m; vertical exaggeration {VE:g}")]
        fig.legend(handles=hnd, loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.005), handletextpad=0.5, columnspacing=1.8)
        out = os.path.join(FIG_DIR, ("fig1_candidates" if n <= 3 else "fig1_candidates_more") + ("" if VE == 1.0 else f"_ve{VE:.1f}".replace(".", "p")) + ".png")
        fig.savefig(out, dpi=ps.DPI if n <= 3 else 400, facecolor="w")
        print("wrote", out)
    print(f"done [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
