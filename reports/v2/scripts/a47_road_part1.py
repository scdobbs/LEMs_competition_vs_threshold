#!/usr/bin/env python3
"""Addendum 47, road check at the central spot, Part 1 (Steve, 2027-01-01). Case A only, no new solves, report only: chosen
after seeing results; R-1 to R-3 do not change. No mapped head is read.

Is the spot near x 540138, y 4190564 (model about 100 m too high at 250, 300 and 360 m2) a road?
  1. The channel cells there that are in the 360 m2 network but not in the 440 m2 network: the connected groups (8 neighbors)
     of such cells with a cell within NEAR_M of the spot.
  2. Each group's cells are followed down the lidar's 1 m D8 flow path from the group's uppermost cell (smallest drainage
     area) to the first cell of the 440 m2 network: path length, drainage area along it, rise along it in the model (360 m2
     surface) and in the lidar.
  3. The share of the path cells within 10 m of a TIGER road or trail (the Addendum 23 road-distance grid and its 10 m buffer).
  4. One map: the 1 m lidar hillshade, the 360 and 440 m2 channels, the TIGER roads and trails.
Confirmed if at least half of the path (all groups' path cells together) lies within 10 m of a mapped road or trail.
Writes <run>/road/part1.json and reports/v2/figures/a47/figR1_*.png.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import a35_pubstyle as ps  # noqa: E402
import a47_common as c  # noqa: E402
from a47_common import dump, json_ready  # noqa: E402

import sys  # noqa: E402

# usage: a47_road_part1.py [west]   (no argument: the central spot; "west": the western patch, Steve's correction of 2027-01-01)
WEST = len(sys.argv) > 1 and sys.argv[1] == "west"
SPOT = (539474.0, 4191010.0) if WEST else (540138.0, 4190564.0)     # west: the largest error in the study area at 440, 550 and 1,081 m2 (model about 70 m too low)
TAG = "_west" if WEST else ""
NEAR_M = 75.0
ROAD_BUFFER_M = 10.0
HALF_M = 350.0


def main() -> None:
    from a17_common import hillshade
    from a21_common import receiver_flat
    from a23_common import ROAD_BUFFER_HILLTOP_M
    from scipy.ndimage import binary_dilation, label
    assert ROAD_BUFFER_HILLTOP_M == ROAD_BUFFER_M
    ps.apply()
    os.makedirs(c.FIG_DIR, exist_ok=True)
    G = c.c46.load_grid(1)
    g12 = c.c46.grid12()
    ny, nx = G["Z"].shape
    x0, y1 = G["x0"], G["y1"]
    rd = G["a23"]["road_dist"]
    assert rd.shape == (ny, nx)
    n360, n440 = c.network(G, g12, "A", 360.0)["net"], c.network(G, g12, "A", 440.0)["net"]
    new = n360 & ~n440
    rs, cs = int(round(y1 - SPOT[1] - 0.5)), int(round(SPOT[0] - x0 - 0.5))
    lab, n_lab = label(new, structure=np.ones((3, 3)))
    rr, cc = np.nonzero(new)
    near = np.hypot(rr - rs, cc - cs) <= NEAR_M
    groups = sorted(set(lab[rr[near], cc[near]].tolist()))
    dmin = np.hypot(rr - rs, cc - cs)
    print(f"nearest cell that is channel at 360 m2 but not at 440 m2: {dmin.min():.0f} m from the spot", flush=True)
    ae440 = np.abs(np.where(G["valid"], np.load(c.surface_path("A", 440.0))["Z"].astype(float) - G["Z"], np.nan))
    polyv = G["poly"] & G["valid"]
    patch = polyv & (ae440 >= np.quantile(ae440[polyv], 0.95))                 # the 5 % of study-area cells with the largest error at 440 m2 (figure I9)
    plab, _n = label(patch, structure=np.ones((3, 3)))
    patch_here = (plab == plab[rs, cs]) & patch if plab[rs, cs] > 0 else np.zeros_like(patch)
    if patch_here.any():
        print(f"the patch of largest error at 440 m2 that holds the spot: {int(patch_here.sum()):,} cells; {100 * float((rd[patch_here] <= ROAD_BUFFER_M).mean()):.1f} % of them within 10 m of a TIGER road; "
              f"{int((n440 & patch_here).sum()):,} channel cells of the 440 m2 network in it, {100 * float((rd[n440 & patch_here] <= ROAD_BUFFER_M).mean()) if (n440 & patch_here).any() else 0:.1f} % of those within 10 m", flush=True)
    recv = receiver_flat(G["FD"])
    Zm = np.load(c.surface_path("A", 360.0))["Z"].astype(float)
    Zl, A = G["Z"].astype(float), G["A"]
    e = Zm - Zl
    print(f"spot: row {rs}, col {cs}; model minus lidar there at 360 m2 {e[rs, cs]:+.1f} m; in the study area: {bool(G['poly'][rs, cs])}; distance to a road {rd[rs, cs]:.0f} m", flush=True)
    print(f"{int(new.sum()):,} cells are channel at 360 m2 but not at 440 m2, in {n_lab} groups; {len(groups)} group(s) within {NEAR_M:g} m of the spot", flush=True)
    paths, rows = [], []
    for g in groups:
        cells = np.flatnonzero((lab == g).ravel())
        k = int(cells[np.argmin(A.ravel()[cells])])
        path = [k]
        while not n440.ravel()[path[-1]] and recv[path[-1]] >= 0:
            path.append(int(recv[path[-1]]))
        p = np.array(path)
        pr, pc = p // nx, p % nx
        L = float(np.hypot(np.diff(pr), np.diff(pc)).sum())
        on = p[:-1] if n440.ravel()[p[-1]] else p                       # the path proper: up to, not including, the 440 m2 network
        d = rd.ravel()[on]
        row = {"group": int(g), "n_group_cells": int(cells.size), "n_path_cells": int(on.size), "path_in_group_share": float(np.isin(on, cells).mean()), "joins_440_network": bool(n440.ravel()[p[-1]]),
               "length_m": L, "area_top_m2": float(A.ravel()[p[0]]), "area_end_m2": float(A.ravel()[on[-1]]), "area_at_junction_m2": float(A.ravel()[p[-1]]),
               "rise_model_m": float(Zm.ravel()[p[0]] - Zm.ravel()[p[-1]]), "rise_lidar_m": float(Zl.ravel()[p[0]] - Zl.ravel()[p[-1]]),
               "model_minus_lidar_top_m": float(e.ravel()[p[0]]), "model_minus_lidar_junction_m": float(e.ravel()[p[-1]]), "largest_model_minus_lidar_on_path_m": float(e.ravel()[on].max()),
               "mean_slope_model": float((Zm.ravel()[p[0]] - Zm.ravel()[p[-1]]) / max(L, 1e-9)), "mean_slope_lidar": float((Zl.ravel()[p[0]] - Zl.ravel()[p[-1]]) / max(L, 1e-9)),
               "n_within_10m_of_road": int((d <= ROAD_BUFFER_M).sum()), "share_within_10m_of_road": float((d <= ROAD_BUFFER_M).mean()), "median_road_distance_m": float(np.median(d)),
               "top_x": float(x0 + pc[0] + 0.5), "top_y": float(y1 - pr[0] - 0.5), "junction_x": float(x0 + pc[-1] + 0.5), "junction_y": float(y1 - pr[-1] - 0.5),
               "top_distance_to_spot_m": float(np.hypot(pr[0] - rs, pc[0] - cs))}
        rows.append(row)
        paths.append(on)
        print(f"group {g}: {cells.size} cells; path {on.size} cells, {L:.0f} m, {100 * row['path_in_group_share']:.0f} % of it in the group; drainage area {row['area_top_m2']:,.0f} to {row['area_end_m2']:,.0f} m2 "
              f"(junction {row['area_at_junction_m2']:,.0f}); rise model {row['rise_model_m']:.1f} m, lidar {row['rise_lidar_m']:.1f} m; model minus lidar at the top {row['model_minus_lidar_top_m']:+.1f} m, at the junction "
              f"{row['model_minus_lidar_junction_m']:+.1f} m; within 10 m of a road {100 * row['share_within_10m_of_road']:.0f} % (median distance {row['median_road_distance_m']:.0f} m)", flush=True)
    allp = np.unique(np.concatenate(paths)) if paths else np.array([], dtype=int)
    share = float((rd.ravel()[allp] <= ROAD_BUFFER_M).mean()) if allp.size else None
    confirmed = bool(share is not None and share >= 0.5)
    print(f"all paths together: {allp.size} cells; " + (f"{100 * share:.1f} % within 10 m of a TIGER road or trail; rule (at least half): {'CONFIRMED' if confirmed else 'NOT CONFIRMED'}" if share is not None else "no path to test"), flush=True)
    roads_rec = G["a23"]["rec"].get("roads", {})
    out = {"what": "Addendum 47 road check, Part 1; report only; chosen after seeing results; R-1 to R-3 do not change", "spot": SPOT, "near_m": NEAR_M, "buffer_m": ROAD_BUFFER_M, "groups": rows,
           "n_path_cells": int(allp.size), "share_within_10m": share, "confirmed_by_rule": confirmed, "tiger": {k: roads_rec.get(k) for k in ("n_features", "mtfcc", "trail_classes_present", "source")}, "time": c.stamp()}
    dump(json_ready(out), c.out_path("road", f"part1{TAG}.json"))

    # ---- the map
    r0, r1, c0, c1 = max(rs - int(HALF_M), 0), min(rs + int(HALF_M), ny), max(cs - int(HALF_M), 0), min(cs + int(HALF_M), nx)
    hs = hillshade(np.where(G["valid"], Zl, np.nan), 1.0)[r0:r1, c0:c1]
    ext = (x0 + c0, x0 + c1, y1 - r1, y1 - r0)
    fig = plt.figure(figsize=(ps.W2, ps.W2 * (r1 - r0) / (c1 - c0) + 1.5 * ps.CM))
    ax = fig.add_axes((0.01, 1.1 * ps.CM / fig.get_figheight(), 0.98, 1.0 - 1.75 * ps.CM / fig.get_figheight()))
    ax.imshow(hs, cmap="gray", vmin=0.1, vmax=1.0, extent=ext, interpolation="bilinear", zorder=0)

    def layer(mask, rgb, it, z):
        m = binary_dilation(mask, iterations=it)[r0:r1, c0:c1] if it else mask[r0:r1, c0:c1]
        rgba = np.zeros(m.shape + (4,))
        rgba[m] = rgb + (1.0,)
        ax.imshow(rgba, extent=ext, interpolation="nearest", zorder=z)

    layer(rd <= 0.75, (0.80, 0.47, 0.65), 1, 2)                          # TIGER line cells
    layer(n440, (0.0, 0.447, 0.698), 1, 3)
    layer(new, (0.90, 0.62, 0.0), 1, 4)
    xs, ys = x0 + np.arange(c0, c1) + 0.5, y1 - np.arange(r0, r1) - 0.5
    ax.contour(xs, ys, rd[r0:r1, c0:c1], levels=[ROAD_BUFFER_M], colors=[(0.80, 0.47, 0.65)], linewidths=0.5, linestyles="--", zorder=5)
    ax.contour(xs, ys, (G["poly"] & G["valid"])[r0:r1, c0:c1].astype(float), levels=[0.5], colors="k", linewidths=0.6, zorder=5)
    if WEST and patch_here.any():
        from scipy.ndimage import gaussian_filter
        ax.contour(xs, ys, gaussian_filter(patch_here[r0:r1, c0:c1].astype(float), 4.0), levels=[0.5], colors="w", linewidths=1.6, zorder=5)
        ax.contour(xs, ys, gaussian_filter(patch_here[r0:r1, c0:c1].astype(float), 4.0), levels=[0.5], colors="k", linewidths=0.7, linestyles=":", zorder=6)
    for on in paths:
        ax.plot(x0 + on % nx + 0.5, y1 - on // nx - 0.5, color="k", lw=0.5, zorder=6)
    ax.plot([SPOT[0]], [SPOT[1]], ls="none", marker="x", ms=7, mec="w", mew=2.4, zorder=7)
    ax.plot([SPOT[0]], [SPOT[1]], ls="none", marker="x", ms=6.4, mec="k", mew=1.0, zorder=8)
    ax.plot([ext[0] + 30, ext[0] + 130], [ext[2] + 25] * 2, color="k", lw=1.4, solid_capstyle="butt", zorder=9)
    ax.text(ext[0] + 80, ext[2] + 32, "100 m", fontsize=ps.PT_TICK, ha="center", va="bottom", zorder=9)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    from matplotlib.lines import Line2D
    leg = [Line2D([], [], color=(0.0, 0.447, 0.698), lw=1.6, label="channels at 440 m$^2$"), Line2D([], [], color=(0.90, 0.62, 0.0), lw=1.6, label="channels added at 360 m$^2$"),
           Line2D([], [], color="k", lw=0.5, label="path traced from the added channels"), Line2D([], [], color=(0.80, 0.47, 0.65), lw=1.6, label="TIGER roads and trails"),
           Line2D([], [], color=(0.80, 0.47, 0.65), lw=0.5, ls="--", label="10 m from a road or trail"), Line2D([], [], ls="none", marker="x", ms=6, mec="k", mew=1.0, label="the spot"),
           Line2D([], [], color="k", lw=0.6, label="study area")]
    if WEST:
        leg.append(Line2D([], [], color="k", lw=0.7, ls=":", label="patch of largest error at 440 m$^2$"))
    fig.legend(handles=leg, loc="lower center", ncol=4, frameon=False, fontsize=ps.PT_TICK, handlelength=1.8, columnspacing=1.2, labelspacing=0.3)
    fig.suptitle("Is the western patch of largest error a road?" if WEST else "Is the spot where the low thresholds fail a road?", x=0.01, ha="left", fontsize=ps.PT_AXIS, y=0.995)
    p = ps.save(fig, c.FIG_DIR, c.out_path("pub", "x")[:-2], "figR2_is_the_western_patch_of_largest_error_a_road" if WEST else "figR1_is_the_spot_where_the_low_thresholds_fail_a_road")
    plt.close(fig)
    print(p["png"], f"; TIGER on the domain: {out['tiger']}")


if __name__ == "__main__":
    main()
