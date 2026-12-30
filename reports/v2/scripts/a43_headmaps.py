#!/usr/bin/env python3
"""Addendum 43, follow-up (paste of 2026-12-29): maps of the channel heads at Tennessee Valley on every model. Stored surfaces
only; no solve.

Surfaces (1 m unless said):
  LID   real landscape, the head rule applied to the lidar
  ML    mixed model, linear creep                  <A36 run>/fit/dx1_plain.npy
  MN    mixed model, nonlinear creep, 2 m grid     <A42 run>/solve/NLAD_dx2_last.npz (S_c 0.50); the 1 m surface is used instead
                                                   only if its record says S_c 0.50 was reached
  LS    partitioned, linear creep, own network     <A34C run>/du71/LS71_it20.npy
  NL    partitioned, nonlinear creep, own network  <A34C run>/du71/NL71_it5.npy
  ML2   mixed model, linear creep, 2 m grid        <A36 run>/fit/dx2_plain.npy (table only)
Head rule: area x slope2 of at least 876 m2 on 12 m blocks, unsnapped, inside the study area, exactly as a43_heads.py (a coarse
surface is first brought to the 1 m lattice). Matching: along the lidar's 1 m flow paths to the 67 mapped heads (a28 field
table; the channels and channel_heads layers of md1989_fig3.gpkg are not read); a model head is matched if a mapped head is
within 50 m; precision = matched heads / heads, recall = mapped heads with a model head within 50 m / 67, F their harmonic mean.
Distance from the divide: the longest upslope D8 path on the lidar's 12 m blocks at the head's block.

Check first (exit 1 if any differs): heads 98, 320, 205, 436, 45; median distance 147, 34, 41, 65, 128 m; F 0.40, 0.11, 0.11,
0.21, 0.23; and the head cells of LID and LS against the stored Addendum 35 head cells. For NL the stored Addendum 35 head
cells are used as they are: that model's heads are the rule's network less cells under its minimum area (983 m2), and the
plain rule gives 62 heads, not the stored 45.

Figure 1  headmaps_on_lidar.png           five maps on the lidar's hillshade and one panel of distance from the divide
Figure 2  headmaps_on_own_topography.png  the same heads on each surface's own hillshade and contours
Writes the figures to reports/v2/figures/a43/, <run>/heads/headmaps.{json,npz}, <run>/post/headmaps_table.md.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a35_pubstyle as ps  # noqa: E402
from a43_common import HEAD_B, HEAD_C, c36, dump, json_ready, load_json, out_path, rpath  # noqa: E402

FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures", "a43")
ORDER = ("LID", "ML", "MN", "LS", "NL")
NAME = {"LID": "Real landscape", "ML": "Mixed, linear creep", "MN": "Mixed, nonlinear creep", "LS": "Partitioned, linear creep", "NL": "Partitioned, nonlinear creep",
        "ML2": "Mixed, linear creep"}
COLOR = {"LID": "0.15", "ML": ps.COLOR["AD"], "MN": "#E69F00", "LS": ps.COLOR["LS71"], "NL": ps.COLOR["NL71"]}
MARKER = {"LID": "D", "ML": "^", "MN": "v", "LS": "o", "NL": "s"}
EXPECT = {"n": {"LID": 98, "ML": 320, "MN": 205, "LS": 436, "NL": 45}, "distance": {"LID": 147, "ML": 34, "MN": 41, "LS": 65, "NL": 128},
          "F": {"LID": 0.40, "ML": 0.11, "MN": 0.11, "LS": 0.21, "NL": 0.23}}
EXPECT_MN = {2: (205, 41, 0.11), 1: (218, 34, 0.07)}       # the mixed model with nonlinear creep by grid: heads, distance, F of a43_heads.py (1 m: job 57501570)
X_MATCH = 50.0
CONTOUR_M = 20.0
CONTOUR_WIDE_M = 500.0
MAX_LINES = 60                      # a panel with more contour lines than this at 20 m takes the wider interval
MARGIN = 60
STRIDE = 2


def compute() -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    from a24_common import load_box
    from a26_measures import resample_to_1m
    from a27_common import md_products
    from a27_heads import mask_from_surface
    from a28_common import B_STAR, c_star
    from a29_hollow import load_a28_field
    from a33_common import FlowDistance
    from a33b_hitrate import N_MAPPED
    from a34c_heads import fscore
    from a40c_measure import path_lengths
    b, C = int(B_STAR), c_star()
    assert b == HEAD_B and abs(C - HEAD_C) < 0.05
    dom = load_box()
    ny, nx = dom["shape"]
    domain = dom["domain"]
    poly = (dom["poly"] & domain).ravel()
    hj = load_json(rpath("A35_RUN", "heads", "heads.json"))
    off = tuple(int(q) for q in hj["off"])
    PL = path_lengths(md_products(np.where(domain, dom["Z"], np.nan)[off[0]:, off[1]:], b))["longest"]
    nyb, nxb = PL.shape
    f, _fz = load_a28_field()
    mapped = f.head_cell_row.to_numpy(dtype=np.int64) * nx + f.head_cell_col.to_numpy(dtype=np.int64)
    assert mapped.size == N_MAPPED == 67
    fd = FlowDistance(dom, mapped)
    r1 = load_json(rpath("A42_RUN", "solve", "NLAD_dx1.json")) if os.path.exists(rpath("A42_RUN", "solve", "NLAD_dx1.json")) else {}
    mn_dx = 1 if r1.get("reached_target") else 2
    L = np.load(rpath("A42_RUN", "solve", f"NLAD_dx{mn_dx}_last.npz"))
    assert abs(float(L["S_c"]) - 0.5) < 1e-12
    src: dict[str, tuple[np.ndarray, int]] = {
        "LID": (dom["Z"], 1), "ML": (np.load(rpath("A36_RUN", "fit", "dx1_plain.npy")).astype(float), 1), "MN": (L["Z"].astype(float), mn_dx),
        "LS": (np.load(rpath("A34C_RUN", "du71", "LS71_it20.npy")).astype(float), 1), "NL": (np.load(rpath("A34C_RUN", "du71", "NL71_it5.npy")).astype(float), 1),
        "ML2": (np.load(rpath("A36_RUN", "fit", "dx2_plain.npy")).astype(float), 2)}
    M = load_json(out_path("measure", "TTV.json"))
    lid_relief = M["grids"]["1"]["lidar"]["relief_m"]
    relief = {"LID": 1.0, "ML": M["grids"]["1"]["linear"]["relief_m"] / lid_relief, "ML2": M["grids"]["2"]["linear"]["relief_m"] / M["grids"]["2"]["lidar"]["relief_m"],
              "MN": M["grids"][str(mn_dx)]["nonlinear"]["relief_m"] / M["grids"][str(mn_dx)]["lidar"]["relief_m"], "LS": M["stored_1m"]["LS"]["relief_ratio"], "NL": M["stored_1m"]["NL"]["relief_ratio"]}
    rec: dict[str, Any] = {"C_star": C, "block_m": b, "x_match_m": X_MATCH, "mn_grid_m": mn_dx, "surfaces": {}}
    arr: dict[str, np.ndarray] = {"mapped": mapped}
    Z1: dict[str, np.ndarray] = {}
    S35 = np.load(rpath("A35_RUN", "heads", "heads.npz"))
    assert np.array_equal(S35["mapped"].astype(np.int64), mapped)
    for k, (Z, d) in src.items():
        z1 = Z if d == 1 else resample_to_1m(np.where(c36.load_grid(d)["valid"], Z, np.nan), c36.load_grid(d), dom)
        Zd = np.where(domain, z1, np.nan)
        res = mask_from_surface(Zd, dom, b, C)
        tops = res["seed_rows"].astype(np.int64) * nx + res["seed_cols"]
        heads = tops[poly[tops]]
        if k == "NL":
            # the stored heads of this model are the rule's network less cells under its minimum area (983 m2; Addendum 35's
            # definition, kept in Addendum 40); the plain rule's count is kept beside for the record
            rec["NL_plain_rule_n_heads"] = int(heads.size)
            heads = S35["NL71_heads"].astype(np.int64)
            assert poly[heads].all()
        R, Cc = (heads // nx - off[0]) // b, (heads % nx - off[1]) // b
        assert ((R >= 0) & (Cc >= 0) & (R < nyb) & (Cc < nxb)).all()
        dist = PL[R, Cc]
        P = md_products(Zd[off[0]:, off[1]:], b)
        A, S = P["A"][R, Cc], P["S"][R, Cc]
        fin = np.isfinite(A) & np.isfinite(S)
        Dm = fd.matrix(heads).astype(np.float32).astype(float)
        matched = Dm.min(axis=1) <= X_MATCH
        hit = Dm.min(axis=0) <= X_MATCH
        prec, rcl = float(matched.mean()), float(hit.mean())
        rec["surfaces"][k] = {"name": NAME[k], "grid_m": d, "n_heads": int(heads.size), "n_matched": int(matched.sum()), "n_mapped_hit": int(hit.sum()), "precision": prec, "recall": rcl, "F": fscore(rcl, prec),
                              "area_median": float(np.median(A[fin])), "slope_median": float(np.median(S[fin])), "distance_q": [float(q) for q in np.percentile(dist, [5, 25, 50, 75, 95])],
                              "relief_ratio": float(relief[k])}
        arr |= {f"{k}_heads": heads, f"{k}_matched": matched, f"{k}_distance": dist}
        if k != "ML2":
            Z1[k] = Zd
        q = rec["surfaces"][k]
        print(f"{NAME[k]} ({d} m): {q['n_heads']} heads, {q['n_matched']} matched; precision {prec:.3f}, recall {rcl:.3f}, F {q['F']:.3f}; area {q['area_median']:,.0f} m2; slope {q['slope_median']:.2f}; "
              f"distance {q['distance_q'][2]:.0f} m; relief {q['relief_ratio']:.2f} x", flush=True)
    # the mapped heads' distance is the stored Addendum 40 one (longest path at the highest-area block of the 3 x 3 around the
    # mapped point; median 152 m); a mapped point's own block is often beside the hollow axis and reads far too short
    arr["mapped_distance"] = np.load(rpath("A40C_RUN", "arrays.npz"))["mapped_longest"].astype(float)
    assert arr["mapped_distance"].size == 67 and round(float(np.median(arr["mapped_distance"]))) == 152
    rec["mapped"] = {"n": 67, "distance_q": [float(q) for q in np.percentile(arr["mapped_distance"], [5, 25, 50, 75, 95])]}
    same = {k: bool(np.array_equal(np.sort(arr[f"{k}_heads"]), np.sort(S35[f"{k35}_heads"]))) for k, k35 in (("LID", "LID"), ("LS", "LS71"), ("NL", "NL71"))}
    s = rec["surfaces"]
    exp = {q: dict(EXPECT[q]) | {"MN": EXPECT_MN[mn_dx][i_]} for i_, q in enumerate(("n", "distance", "F"))}
    chk = {"n": {k: s[k]["n_heads"] == exp["n"][k] for k in ORDER}, "distance": {k: round(s[k]["distance_q"][2]) == exp["distance"][k] for k in ORDER},
           "F": {k: round(s[k]["F"], 2) == exp["F"][k] for k in ORDER}, "same_cells_as_addendum_35": same}
    rec["check"] = chk
    rec["check_ok"] = bool(all(all(v.values()) for v in chk.values()))
    print("CHECK:", chk, "->", "passes" if rec["check_ok"] else "FAILS", flush=True)
    return rec, arr, {"dom": dom, "Z1": Z1, "nx": nx}


def crop_box(dom: dict[str, Any]) -> tuple[int, int, int, int]:
    rr, cc = np.nonzero(dom["poly"] & dom["domain"])
    ny, nx = dom["shape"]
    return max(0, rr.min() - MARGIN), min(ny, rr.max() + MARGIN), max(0, cc.min() - MARGIN), min(nx, cc.max() + MARGIN)


def shade(Z: np.ndarray) -> np.ndarray:
    from a17_common import hillshade
    yy, xx = np.indices((101, 101))
    t = hillshade(40.0 - 0.01 * ((yy - 50.0) ** 2 + (xx - 50.0) ** 2), 1.0)
    assert np.nanmean(t[10:40, 10:40]) > np.nanmean(t[60:90, 60:90]), "the light is not from the northwest"
    return hillshade(Z, 1.0)


def furniture(ax: Any, dom: dict[str, Any], box: tuple[int, int, int, int], full: bool) -> None:
    r0, r1, c0, c1 = box
    ax.contour(np.arange(c0, c1), np.arange(r0, r1), (dom["poly"] & dom["domain"])[r0:r1, c0:c1].astype(float), levels=[0.5], colors="k", linewidths=0.5, zorder=4)
    ax.set_xlim(c0, c1)
    ax.set_ylim(r1, r0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if full:
        x0, y0 = c0 + 0.05 * (c1 - c0), r1 - 0.05 * (r1 - r0)
        ax.plot([x0, x0 + 500.0], [y0, y0], color="k", lw=1.2, solid_capstyle="butt", zorder=12)
        ax.text(x0 + 250.0, y0 - 0.02 * (r1 - r0), "500 m", ha="center", va="bottom", fontsize=ps.PT_TICK, zorder=12)
        xa, ya = c1 - 0.06 * (c1 - c0), r0 + 0.24 * (r1 - r0)
        ax.annotate("", xy=(xa, ya - 0.17 * (r1 - r0)), xytext=(xa, ya), arrowprops={"arrowstyle": "-|>", "color": "k", "lw": 0.8, "shrinkA": 0, "shrinkB": 0}, zorder=12)
        ax.text(xa, ya - 0.185 * (r1 - r0), "N", ha="center", va="bottom", fontsize=ps.PT_TICK, zorder=12)


def heads_on(ax: Any, k: str, arr: dict[str, np.ndarray], nx: int) -> None:
    h, m = arr[f"{k}_heads"], arr[f"{k}_matched"]
    ax.plot(h[~m] % nx, h[~m] // nx, ls="none", marker=MARKER[k], ms=2.3, mfc="none", mec=COLOR[k], mew=0.5, zorder=7)
    ax.plot(h[m] % nx, h[m] // nx, ls="none", marker=MARKER[k], ms=2.6, mfc=COLOR[k], mec="w", mew=0.25, zorder=8)
    mp = arr["mapped"]
    ax.plot(mp % nx, mp // nx, ls="none", marker="o", ms=3.4, mfc="none", mec="k", mew=0.45, zorder=9)


def label(ax: Any, letter: str, lines: str) -> None:
    ax.text(0.0, 1.02, letter, transform=ax.transAxes, fontsize=ps.PT_PANEL, fontweight="bold", ha="left", va="bottom")
    ax.text(0.085, 1.02, lines, transform=ax.transAxes, fontsize=ps.PT_LABEL, ha="left", va="bottom", linespacing=1.1)


def key(ax: Any) -> None:
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], ls="none", marker="o", ms=3.4, mfc="none", mec="k", mew=0.45), Line2D([], [], ls="none", marker="s", ms=2.6, mfc="0.3", mec="w", mew=0.25),
          Line2D([], [], ls="none", marker="s", ms=2.3, mfc="none", mec="0.3", mew=0.5), Line2D([], [], color="k", lw=0.5)]
    ax.legend(hs, ["mapped head (67)", "model head within 50 m of a mapped head", "model head not within 50 m", "study area"], loc="upper left", frameon=False, fontsize=ps.PT_LABEL, handlelength=1.2, borderaxespad=0.0,
              labelspacing=0.5)


def fig1(rec: dict[str, Any], arr: dict[str, np.ndarray], ctx: dict[str, Any], pdf_dir: str) -> dict[str, str]:
    dom, nx = ctx["dom"], ctx["nx"]
    box = crop_box(dom)
    r0, r1, c0, c1 = box
    hs = shade(np.where(dom["domain"], dom["Z"], np.nan))[r0:r1:STRIDE, c0:c1:STRIDE]
    asp = (r1 - r0) / (c1 - c0)
    w = ps.W2
    fig, axes = plt.subplots(2, 3, figsize=(w, 2 * (w / 3.0) * asp * 1.02 + 1.9 * ps.CM))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.03, wspace=0.04, hspace=0.20)
    fig.suptitle("Where does each model start its channels?", x=0.01, ha="left", fontsize=ps.PT_AXIS, y=0.995)
    for i, k in enumerate(ORDER):
        ax = axes.flat[i]
        ax.imshow(hs, cmap="gray", vmin=-0.9, vmax=1.0, extent=(c0, c1, r1, r0), interpolation="bilinear", zorder=1)
        furniture(ax, dom, box, full=(i == 0))
        heads_on(ax, k, arr, nx)
        s = rec["surfaces"][k]
        grid = f" ({s['grid_m']} m grid)" if s["grid_m"] != 1 else ""
        label(ax, "ABCDE"[i], f"{NAME[k]}{grid}\n{s['n_heads']} heads, F {s['F']:.2f}")
    ax = axes.flat[5]
    pos = ax.get_position()
    ax.set_position((pos.x0 + 0.115, pos.y0 + 0.40 * pos.height, pos.width - 0.125, 0.52 * pos.height))
    rows = [("mapped", "Mapped heads", "k", rec["mapped"]["distance_q"])] + [(k, NAME[k].replace("Partitioned, ", "Partitioned,\n").replace("Mixed, nonlinear", "Mixed,\nnonlinear"), COLOR[k], rec["surfaces"][k]["distance_q"]) for k in ORDER]
    for j, (_k, _nm, col, q) in enumerate(rows):
        y = len(rows) - 1 - j
        ax.plot([q[0], q[4]], [y, y], color=col, lw=ps.LW_WHISKER, zorder=3)
        ax.add_patch(plt.Rectangle((q[1], y - 0.26), q[3] - q[1], 0.52, fc="w", ec=col, lw=ps.LW_DATA * 0.7, zorder=4))
        ax.plot([q[2], q[2]], [y - 0.26, y + 0.26], color=col, lw=ps.LW_DATA * 1.3, zorder=5, solid_capstyle="butt")
        ax.text(q[4] + 6.0, y, f"{q[2]:.0f}", va="center", ha="left", fontsize=ps.PT_TICK, color="0.15")
    mq = rec["mapped"]["distance_q"]
    ax.axvspan(mq[1], mq[3], color="0.9", lw=0, zorder=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[1] for r in rows][::-1], fontsize=ps.PT_LABEL, linespacing=0.95)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(0.0, None)
    ax.set_xlabel("Distance from the divide (m)", fontsize=ps.PT_LABEL)
    ax.tick_params(labelsize=ps.PT_TICK)
    ax.text(-0.62, 1.07, "F", transform=ax.transAxes, fontsize=ps.PT_PANEL, fontweight="bold", ha="left", va="bottom")
    kax = fig.add_axes((pos.x0 + 0.01, pos.y0 + 0.0 * pos.height, pos.width, 0.24 * pos.height))
    kax.set_axis_off()
    key(kax)
    files = ps.save(fig, FIG_DIR, pdf_dir, "headmaps_on_lidar")
    plt.close(fig)
    return files


def fig2(rec: dict[str, Any], arr: dict[str, np.ndarray], ctx: dict[str, Any], pdf_dir: str, paper: bool = False) -> tuple[dict[str, str], dict[str, float]]:
    dom, nx, Z1 = ctx["dom"], ctx["nx"], ctx["Z1"]
    box = crop_box(dom)
    r0, r1, c0, c1 = box
    asp = (r1 - r0) / (c1 - c0)
    w = ps.W2
    fig, axes = plt.subplots(2, 3, figsize=(w, 2 * (w / 3.0) * asp * 1.02 + 1.9 * ps.CM))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.925 if paper else 0.885, bottom=0.03, wspace=0.04, hspace=0.27)
    if not paper:
        fig.suptitle("Does each model reproduce both the heads and the topography?", x=0.01, ha="left", fontsize=ps.PT_AXIS, y=0.995)
    interval: dict[str, float] = {}
    for i, k in enumerate(ORDER):
        ax = axes.flat[i]
        Z = Z1[k]
        ax.imshow(shade(Z)[r0:r1:STRIDE, c0:c1:STRIDE], cmap="gray", vmin=-0.9, vmax=1.0, extent=(c0, c1, r1, r0), interpolation="bilinear", zorder=1)
        Zc = Z[r0:r1:4, c0:c1:4]
        span = float(np.nanmax(Zc) - np.nanmin(Zc))
        iv = CONTOUR_M if span / CONTOUR_M <= MAX_LINES else CONTOUR_WIDE_M
        interval[k] = iv
        lev = np.arange(np.floor(np.nanmin(Zc) / iv) * iv, np.nanmax(Zc) + iv, iv)
        ax.contour(np.arange(c0, c1, 4) + 2.0, np.arange(r0, r1, 4) + 2.0, Zc, levels=lev, colors="0.15", linewidths=0.22, alpha=0.75, zorder=3)
        gap = dom["domain"] & dom["poly"] & ~np.isfinite(Z)
        if paper and gap.sum() > 200:
            # the paper version says what the white patch is: 1 m cells of the domain with no cell of this surface's grid
            from scipy.ndimage import label as cc_label
            lab, _n = cc_label(gap)
            big = int(np.argmax(np.bincount(lab[gap])))
            gr, gc = np.nonzero(lab == big)
            ax.annotate("no cells on\nthe 2 m grid", xy=(float(gc.mean()), float(gr.mean())), xytext=(float(gc.mean()) - 330.0, float(gr.mean()) + 150.0), fontsize=ps.PT_TICK, ha="center", va="center", linespacing=1.0,
                        arrowprops={"arrowstyle": "-", "color": "k", "lw": 0.4, "shrinkA": 1, "shrinkB": 0}, bbox={"fc": "w", "ec": "none", "pad": 0.6, "alpha": 0.85}, zorder=13)
        furniture(ax, dom, box, full=(i == 0))
        heads_on(ax, k, arr, nx)
        s = rec["surfaces"][k]
        grid = f" ({s['grid_m']} m grid)" if s["grid_m"] != 1 else ""
        label(ax, "ABCDE"[i], f"{NAME[k]}{grid}\n{s['n_heads']} heads, F {s['F']:.2f}\nrelief {s['relief_ratio']:.2f} × lidar; contours every {iv:.0f} m")
    ax = axes.flat[5]
    ax.set_axis_off()
    key(ax)
    files = ps.save(fig, FIG_DIR, pdf_dir, "headmaps_on_own_topography_paper" if paper else "headmaps_on_own_topography")
    plt.close(fig)
    return files, interval


def table(rec: dict[str, Any]) -> str:
    out = ["| Surface | Grid (m) | Heads | Matched heads | Precision | Recall | F | Median area (m²) | Median slope | Median distance from the divide (m) | Relief ÷ lidar |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in ("LID", "ML", "ML2", "MN", "LS", "NL"):
        s = rec["surfaces"][k]
        out.append(f"| {s['name']} | {s['grid_m']} | {s['n_heads']} | {s['n_matched']} | {s['precision']:.2f} | {s['recall']:.2f} | {s['F']:.2f} | {s['area_median']:,.0f} | {s['slope_median']:.2f} | {s['distance_q'][2]:.0f} | "
                   f"{s['relief_ratio']:.2f} |")
    q = rec["mapped"]["distance_q"]
    out.append(f"\nMapped heads (67), the stored Addendum 40 distance (3 x 3 block rule): median {q[2]:.0f} m, middle half {q[1]:.0f} to {q[3]:.0f}, 5th to 95th percentile {q[0]:.0f} to {q[4]:.0f}.")
    return "\n".join(out)


def main() -> None:
    t0 = time.time()
    ps.apply()
    os.makedirs(FIG_DIR, exist_ok=True)
    pdf_dir = os.path.dirname(out_path("pub", "x"))
    print("ESTIMATE a43_headmaps: the head rule on 6 surfaces, 6 flow-distance matrices, 10 map panels of about 2 x 3 km at 2 m: about 10 min on 2 CPUs = 0.3 core-h.", flush=True)
    rec, arr, ctx = compute()
    dump(json_ready(rec), out_path("heads", "headmaps.json"))
    np.savez_compressed(out_path("heads", "headmaps.npz"), **arr)
    if not rec["check_ok"]:
        print("STOP: the stored numbers are not reproduced", flush=True)
        sys.exit(1)
    f1 = fig1(rec, arr, ctx, pdf_dir)
    f2, interval = fig2(rec, arr, ctx, pdf_dir)
    rec["figures"] = {"fig1": f1, "fig2": f2, "contour_interval_m": interval}
    dump(json_ready(rec), out_path("heads", "headmaps.json"))
    md = table(rec)
    with open(out_path("post", "headmaps_table.md"), "w") as fh:
        fh.write(md + "\n")
    print(md, flush=True)
    print(f"contour intervals {interval}; {f1['png']}; {f2['png']}; done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
