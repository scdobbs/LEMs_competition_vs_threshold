#!/usr/bin/env python3
"""Addendum 29b (quick check on the Addendum 29 nonlinear pilot, Tennessee Valley): where are the interior hillslope cells at the
slope limit at S_c = 0.561321, on the lidar's network (N0), the model's own first-pass network (N1) and the second-pass network of
the added variant (N2)? Valley floors, hillslopes near a gained channel, or other hillslopes? Stored output only: no solve, no
package change. Reads the Addendum 29 run (pilot/ surfaces and clipped cells) and the Addendum 23 domain (lidar, the rasterised
M&D study-area polygon; the barred `channels` and `channel_heads` layers are not read by anything here).

Rules, fixed here before any result of this check was computed (every one is listed in the report):
  - Interior hillslope cell: Addendum 29's (the `interior` grid stored by a29_pilot.py: a hillslope cell not 4-adjacent to a fixed
    cell). Clipped cells: the stored clip grid of the S_c 0.561321 solve, intersected with it. The counts must equal pilot.json's.
  - Study area: the Addendum 23 raster of the M&D `study_area` polygon (dom["poly"]). Every count is given for the whole domain and
    for the cells inside it.
  - 12 m block-mean slope: the domain lidar (NaN outside the domain) averaged over 12 m blocks on the full-site lattice (the
    lattice of the head rule; partial blocks at the box edge are kept, NaN-aware); the slope of a block is the magnitude of the
    gradient of that surface by central differences over 24 m (a one-sided difference over 12 m where only one neighbour exists;
    undefined, and so not floor, where neither exists on an axis). Every 1 m cell takes its block's slope.
  - Valley floor: a 1 m domain cell with block slope under 0.10, in a 4-connected patch of such cells that touches a channel cell of
    the lidar's network (the patch holds one or is 4-adjacent to one). Everything else is hillslope. The same floor is used for
    all three networks.
  - Gained channel cells of a network: channel on it, not on the lidar's network. Kept: channel on both. A run is a 4-connected set
    of gained cells (the reading); because D8 channels step diagonally this breaks one channel into several runs, so the same is
    repeated with 8-connected runs as an added check (labelled "added"; not the reading).
  - Bed minus lidar at a channel cell: the stored solved surface (the channel cells are fixed at the channel-profile elevation)
    minus the lidar, in metres; negative = bed below the lidar. Per run: median and maximum.
  - For each clipped hillslope (non-floor) cell: Euclidean distance between cell centres to the nearest gained cell and to the
    nearest kept cell; "its run" is the run of that nearest gained cell.
  - Table classes of a clipped cell: floor; hillslope within 150 m of a gained cell; other hillslope.
  - V-1: inside the study area, (clipped non-floor interior cells) / (all interior cells) on N1 is at most 0.01. Also reported, not
    the reading: the same with non-floor interior cells as the denominator.
  - G-1: at least half of N1's clipped non-floor cells (whole domain) lie within 150 m of a gained cell whose run has a median
    bed-minus-lidar below -10 m (4-connected runs). Also reported: inside the study area, and with 8-connected runs.
  - Top-10 table: runs ranked by the number of clipped non-floor cells whose nearest gained cell is in the run and within 150 m; a
    run is "inside the study area" when at least half of its cells are.
Outputs: <A29 run>/clipcheck/clipcheck.json, tables.md; reports/v2/figures/a29b/fig1_clip_location.png.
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
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a23_common import dump, json_ready, load_domain, load_json, slurm_record  # noqa: E402
from a23_figs import ROAD_GREY, hs_image  # noqa: E402
from a28_common import NSC_SC, unpack  # noqa: E402
from a29_common import NETWORKS, REPO, network_mask, out_path  # noqa: E402

FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a29b")
BLOCK_M = 12
FLOOR_SLOPE = 0.10
NEAR_M = 150.0
DEEP_M = -10.0
V1_MAX = 0.01
G1_MIN = 0.5
KEY = f"{NSC_SC:.6g}"
PLAIN = {"N0": "the lidar's network (control)", "N1": "the model's own first-pass network", "N2": "the second-pass network of the added variant"}
COL = {"floor": (0.12, 0.47, 0.71), "near": (0.84, 0.10, 0.11), "other": (1.0, 0.50, 0.05)}
CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
FULL = np.ones((3, 3), dtype=bool)


def block_slope(Z: np.ndarray, domain: np.ndarray, fr0: int, fc0: int, b: int) -> np.ndarray:
    """The 12 m block-mean slope of every 1 m cell (NaN where undefined)."""
    ny, nx = Z.shape
    top, left = fr0 % b, fc0 % b                      # the box's first row is `top` rows into a full-site block
    bot, right = (-(ny + top)) % b, (-(nx + left)) % b
    Zp = np.pad(np.where(domain, Z, np.nan), ((top, bot), (left, right)), constant_values=np.nan)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        Zb = np.nanmean(Zp.reshape(Zp.shape[0] // b, b, Zp.shape[1] // b, b), axis=(1, 3))

    def grad(a: np.ndarray, axis: int) -> np.ndarray:
        a = np.moveaxis(a, axis, 0)
        g = np.full(a.shape, np.nan)
        up = np.full(a.shape, np.nan)
        dn = np.full(a.shape, np.nan)
        up[1:] = a[:-1]
        dn[:-1] = a[1:]
        both = np.isfinite(up) & np.isfinite(dn)
        g[both] = (dn[both] - up[both]) / (2.0 * b)
        o1 = np.isfinite(dn) & ~np.isfinite(up) & np.isfinite(a)
        g[o1] = (dn[o1] - a[o1]) / b
        o2 = np.isfinite(up) & ~np.isfinite(dn) & np.isfinite(a)
        g[o2] = (a[o2] - up[o2]) / b
        return np.moveaxis(g, 0, axis)

    Sb = np.hypot(grad(Zb, 0), grad(Zb, 1))
    S1 = np.repeat(np.repeat(Sb, b, axis=0), b, axis=1)[top:top + ny, left:left + nx]
    return np.where(domain, S1, np.nan)


def runs_of(gained: np.ndarray, bml: np.ndarray, poly: np.ndarray, structure: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    from scipy.ndimage import label
    lab, n = label(gained, structure=structure)
    idx = lab[gained]
    order = np.argsort(idx, kind="stable")
    vals, inp = bml[gained][order], poly[gained][order]
    cuts = np.searchsorted(idx[order], np.arange(1, n + 2))
    med, mx, size, share = np.zeros(n + 1), np.zeros(n + 1), np.zeros(n + 1, dtype=int), np.zeros(n + 1)
    for k in range(1, n + 1):
        v = vals[cuts[k - 1]:cuts[k]]
        med[k], mx[k], size[k], share[k] = np.median(v), v.max(), v.size, inp[cuts[k - 1]:cuts[k]].mean()
    return lab, {"median": med, "max": mx, "cells": size, "share_in_poly": share}


def main() -> None:
    from scipy.ndimage import binary_dilation, distance_transform_edt, label
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("clipcheck", "x")))
    os.makedirs(FIG_DIR, exist_ok=True)
    dom = load_domain()
    ny, nx = dom["shape"]
    Z, domain, poly = dom["Z"], dom["domain"], dom["poly"] & dom["domain"]
    box = dom["rec"]["box"]
    S12 = block_slope(Z, domain, int(box["full_rows"][0]), int(box["full_cols"][0]), BLOCK_M)
    masks = {k: network_mask(k, dom) for k in NETWORKS}
    low = domain & np.isfinite(S12) & (S12 < FLOOR_SLOPE)
    lab, n_lab = label(low, structure=CROSS)
    touch = np.unique(lab[binary_dilation(masks["N0"], structure=CROSS) & low])
    floor = np.isin(lab, touch[touch > 0]) & low
    pj = load_json(out_path("pilot", "pilot.json"))
    out: dict[str, Any] = {"S_c": NSC_SC, "rules": {"block_m": BLOCK_M, "floor_slope": FLOOR_SLOPE, "near_m": NEAR_M, "deep_m": DEEP_M, "V1_max": V1_MAX, "G1_min": G1_MIN},
                           "geology_map": "no geology map covering Tennessee Valley is in the repo workspace (the only one, GEOLOGY.shp of Addendum 17, is Monterey County); the alluvium check was not made",
                           "domain": {"cells": int(domain.sum()), "cells_in_study_area": int(poly.sum()), "low_slope_cells": int(low.sum()), "low_slope_patches": int(n_lab), "floor_cells": int(floor.sum()),
                                      "floor_share_of_domain": float(floor.sum() / domain.sum()), "floor_cells_in_study_area": int((floor & poly).sum()), "floor_share_of_study_area": float((floor & poly).sum() / poly.sum())},
                           "networks": {}}
    print(f"floor: {int(floor.sum()):,} cells ({floor.sum() / domain.sum():.1%} of the domain; {(floor & poly).sum() / poly.sum():.1%} of the study area), {touch[touch > 0].size} of {n_lab} low-slope patches "
          f"[{time.time() - t0:.0f} s]", flush=True)
    keep_fig: dict[str, Any] = {}
    for net in NETWORKS:
        cz = np.load(out_path("pilot", f"{net}_clip.npz"))
        interior = unpack(cz["interior"], (ny, nx))
        clip = unpack(cz[f"clip_{KEY}"], (ny, nx)) & interior
        assert int(clip.sum()) == pj["networks"][net]["where"]["lowest_converged"]["n_clipped_interior"], net
        Zm = np.load(out_path("pilot", f"{net}_sc{KEY}.npy")).astype(float)
        m = masks[net]
        gained, kept = m & ~masks["N0"], m & masks["N0"]
        bml = Zm - Z
        hill = clip & ~floor
        rec: dict[str, Any] = {"n_interior": int(interior.sum()), "n_interior_in_study_area": int((interior & poly).sum()), "n_interior_floor": int((interior & floor).sum()),
                               "n_interior_floor_in_study_area": int((interior & floor & poly).sum()), "n_gained": int(gained.sum()), "n_kept": int(kept.sum()), "n_lost": int((masks["N0"] & ~m).sum())}
        d_kept = distance_transform_edt(~kept)
        if gained.any():
            d_gain, (ir, ic) = distance_transform_edt(~gained, return_indices=True)
            near = hill & (d_gain <= NEAR_M)
        else:
            d_gain = np.full((ny, nx), np.inf)
            near = np.zeros((ny, nx), dtype=bool)
        other = hill & ~near
        cls = {"floor": clip & floor, "near": near, "other": other}
        rec["classes"] = {}
        for scope, sel in (("domain", np.ones((ny, nx), dtype=bool)), ("study_area", poly)):
            n_int = int((interior & sel).sum())
            n_int_h = int((interior & sel & ~floor).sum())
            q: dict[str, Any] = {"n_interior": n_int, "n_interior_hillslope": n_int_h, "n_clipped": int((clip & sel).sum()), "share_clipped": float((clip & sel).sum() / n_int)}
            for c, g in cls.items():
                q[c] = {"count": int((g & sel).sum()), "share_of_interior": float((g & sel).sum() / n_int), "share_of_clipped": float((g & sel).sum() / max(int((clip & sel).sum()), 1))}
            q["hillslope"] = {"count": int((hill & sel).sum()), "share_of_interior": float((hill & sel).sum() / n_int), "share_of_interior_hillslope": float((hill & sel).sum() / n_int_h)}
            q["floor_share_of_its_interior_cells"] = float((clip & floor & sel).sum() / max(int((interior & floor & sel).sum()), 1))
            rec["classes"][scope] = q
        dh = d_gain[hill]
        dk = d_kept[hill]
        rec["distance"] = {"to_gained_m": {p: float(np.percentile(dh, int(p))) for p in ("25", "50", "75")} if gained.any() else None,
                           "to_kept_m": {p: float(np.percentile(dk, int(p))) for p in ("25", "50", "75")}, "nearer_to_gained_than_kept": int((dh < dk).sum()), "n": int(hill.sum())}
        if gained.any():
            for conn, st in (("4", CROSS), ("8", FULL)):
                rl, rs = runs_of(gained, bml, poly, st)
                run_of_cell = rl[ir, ic]
                med_near = rs["median"][run_of_cell]
                deep = near & (med_near < DEEP_M)
                g1 = {"n_hillslope_clipped": int(hill.sum()), "within_150m_of_any_gained": int(near.sum()), "within_150m_of_deep_run": int(deep.sum()), "share": float(deep.sum() / max(int(hill.sum()), 1)),
                      "in_study_area": {"n_hillslope_clipped": int((hill & poly).sum()), "within_150m_of_deep_run": int((deep & poly).sum()), "share": float((deep & poly).sum() / max(int((hill & poly).sum()), 1))}}
                cnt = np.bincount(run_of_cell[near], minlength=rs["cells"].size)
                cnt_poly = np.bincount(run_of_cell[near & poly], minlength=rs["cells"].size)
                top = np.argsort(-cnt)[:10]
                n_runs = rs["cells"].size - 1
                rec[f"runs_{conn}"] = {"n_runs": n_runs, "n_runs_deep": int((rs["median"][1:] < DEEP_M).sum()), "gained_cells_in_deep_runs": int(rs["cells"][1:][rs["median"][1:] < DEEP_M].sum()),
                                       "bed_minus_lidar_all_gained_cells": {p: float(np.percentile(bml[gained], int(p))) for p in ("5", "25", "50", "75", "95")}, "G1": g1,
                                       "top10": [{"run": int(k), "cells": int(rs["cells"][k]), "bed_minus_lidar_median_m": float(rs["median"][k]), "bed_minus_lidar_max_m": float(rs["max"][k]),
                                                  "share_in_study_area": float(rs["share_in_poly"][k]), "inside_study_area": bool(rs["share_in_poly"][k] >= 0.5), "clipped_within_150m": int(cnt[k]),
                                                  "clipped_within_150m_in_study_area": int(cnt_poly[k]), "row": int(np.nonzero(rl == k)[0].mean()), "col": int(np.nonzero(rl == k)[1].mean())} for k in top if cnt[k] > 0],
                                       "top10_share_of_hillslope_clipped": float(cnt[top].sum() / max(int(hill.sum()), 1))}
                if net == "N1" and conn == "8":
                    keep_fig["top"] = rec["runs_8"]["top10"]
        out["networks"][net] = rec
        if net == "N1":
            keep_fig |= {"cls": cls, "gained": gained, "kept": kept}
        c = rec["classes"]
        print(f"{net}: clipped {c['domain']['share_clipped']:.2%} of interior (study area {c['study_area']['share_clipped']:.2%}); floor / near gained / other hillslope, domain "
              f"{c['domain']['floor']['share_of_interior']:.2%} / {c['domain']['near']['share_of_interior']:.2%} / {c['domain']['other']['share_of_interior']:.2%}, study area "
              f"{c['study_area']['floor']['share_of_interior']:.2%} / {c['study_area']['near']['share_of_interior']:.2%} / {c['study_area']['other']['share_of_interior']:.2%}"
              + (f"; G-1 share {rec['runs_4']['G1']['share']:.2f} (8-connected {rec['runs_8']['G1']['share']:.2f})" if gained.any() else "") + f" [{time.time() - t0:.0f} s]", flush=True)
    n1 = out["networks"]["N1"]
    v1 = n1["classes"]["study_area"]["hillslope"]["share_of_interior"]
    out["readings"] = {"V1": {"value": v1, "max": V1_MAX, "holds": bool(v1 <= V1_MAX), "value_hillslope_denominator": n1["classes"]["study_area"]["hillslope"]["share_of_interior_hillslope"],
                              "control_same_measure": out["networks"]["N0"]["classes"]["study_area"]["hillslope"]["share_of_interior"]},
                       "G1": {"value": n1["runs_4"]["G1"]["share"], "min": G1_MIN, "holds": bool(n1["runs_4"]["G1"]["share"] >= G1_MIN), "value_8_connected": n1["runs_8"]["G1"]["share"],
                              "value_in_study_area": n1["runs_4"]["G1"]["in_study_area"]["share"]}}
    print(f"readings {out['readings']}", flush=True)

    # ------------------------------------------------------------------ tables
    L = ["| network | scope | interior cells | at the limit | valley floor | hillslope within 150 m of a gained channel | other hillslope | hillslope, both | hillslope cells at the limit ÷ interior hillslope cells |",
         "|---|---|---|---|---|---|---|---|---|"]
    for net in NETWORKS:
        for scope, lab_s in (("domain", "whole domain"), ("study_area", "M&D study area")):
            q = out["networks"][net]["classes"][scope]
            L.append(f"| {PLAIN[net]} | {lab_s} | {q['n_interior']:,} | {q['n_clipped']:,} (**{q['share_clipped']:.2%}**) | " + " | ".join(f"{q[c]['count']:,} ({q[c]['share_of_interior']:.2%})" for c in ("floor", "near", "other"))
                     + f" | {q['hillslope']['count']:,} (**{q['hillslope']['share_of_interior']:.2%}**) | {q['hillslope']['share_of_interior_hillslope']:.2%} |")
    L += ["", "TOP10_4", "", "| run | gained cells | bed minus lidar, median (m) | maximum (m) | inside the study area (share of its cells) | clipped hillslope cells within 150 m (in the study area) |", "|---|---|---|---|---|---|"]
    for j, r in enumerate(n1["runs_4"]["top10"], 1):
        L.append(f"| {j} | {r['cells']:,} | {r['bed_minus_lidar_median_m']:+.1f} | {r['bed_minus_lidar_max_m']:+.1f} | {'yes' if r['inside_study_area'] else 'no'} ({r['share_in_study_area']:.0%}) | "
                 f"{r['clipped_within_150m']:,} ({r['clipped_within_150m_in_study_area']:,}) |")
    L += ["", "TOP10_8", "", "| run (letter on Figure 1) | gained cells | bed minus lidar, median (m) | maximum (m) | inside the study area (share of its cells) | clipped hillslope cells within 150 m (in the study area) |",
          "|---|---|---|---|---|---|"]
    for j, r in enumerate(n1["runs_8"]["top10"]):
        L.append(f"| {chr(65 + j)} | {r['cells']:,} | {r['bed_minus_lidar_median_m']:+.1f} | {r['bed_minus_lidar_max_m']:+.1f} | {'yes' if r['inside_study_area'] else 'no'} ({r['share_in_study_area']:.0%}) | "
                 f"{r['clipped_within_150m']:,} ({r['clipped_within_150m_in_study_area']:,}) |")
    open(out_path("clipcheck", "tables.md"), "w").write("\n".join(L) + "\n")

    # ------------------------------------------------------------------ the map (first-pass network)
    cls = keep_fig["cls"]
    fig, ax = plt.subplots(figsize=(13.5, 13.5 * ny / nx + 0.6))
    hs = np.where(domain, hs_image(Z), np.nan)
    ax.imshow(hs, cmap="gray", vmin=0, vmax=1, interpolation="nearest", zorder=1)
    rr, cc = np.nonzero((dom["road_dist"] <= 0.5) & domain)
    ax.scatter(cc, rr, s=0.15, color=ROAD_GREY, marker="s", linewidths=0, zorder=3)
    im = np.zeros((ny, nx, 4))
    for c in ("floor", "near", "other"):
        im[cls[c]] = (*COL[c], 0.9)
    ax.imshow(im, interpolation="nearest", zorder=4)
    for mk, colour in ((keep_fig["kept"], "#08306b"), (keep_fig["gained"], "#00e5ff")):
        rr, cc = np.nonzero(mk)
        ax.scatter(cc, rr, s=0.25, color=colour, marker="s", linewidths=0, zorder=5)
    ax.contour(poly.astype(float), levels=[0.5], colors="k", linewidths=1.6, zorder=6)
    for j, r in enumerate(keep_fig["top"]):
        ax.text(r["col"], r["row"], chr(65 + j), fontsize=11, fontweight="bold", ha="center", va="center", zorder=8, bbox={"facecolor": "w", "alpha": 0.85, "edgecolor": "k", "pad": 1.5, "lw": 0.5})
    ax.set_xlim(0, nx)
    ax.set_ylim(ny, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    x0b, yb = 0.03 * nx, 0.965 * ny
    ax.plot([x0b, x0b + 500], [yb, yb], color="k", lw=4, zorder=9)
    ax.text(x0b + 250, yb - 0.012 * ny, "500 m", ha="center", va="bottom", fontsize=11, zorder=9)
    ax.annotate("N", xy=(0.965 * nx, 0.03 * ny), xytext=(0.965 * nx, 0.10 * ny), ha="center", va="center", fontsize=13, fontweight="bold", arrowprops={"arrowstyle": "-|>", "color": "k", "lw": 2}, zorder=9)
    ax.set_title("On the model's own first-pass network, are the cells at the slope limit on valley floors, beside gained channels, or on other hillslopes?", fontsize=12)
    leg = [Patch(color=COL["floor"], label="at the slope limit: valley floor"), Patch(color=COL["near"], label="at the slope limit: hillslope within 150 m of a gained channel"),
           Patch(color=COL["other"], label="at the slope limit: other hillslope"), Line2D([], [], color="#00e5ff", lw=2, label="gained channel (on the model's network only)"),
           Line2D([], [], color="#08306b", lw=2, label="kept channel (on both networks)"), Line2D([], [], color="k", lw=1.6, label="M&D study area"), Line2D([], [], color=ROAD_GREY, lw=1.5, label="roads (TIGER)"),
           Line2D([], [], marker="s", color="w", markeredgecolor="k", ms=9, ls="none", label="A to J: the ten gained channels with the most such cells (Table 3)")]
    fig.legend(handles=leg, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    q, qs = n1["classes"]["domain"], n1["classes"]["study_area"]
    how = ("The Addendum 23 domain on the 1 m lidar hillshade (light from the upper left, north up); the black line is the M&D study area. Coloured cells are the interior hillslope cells held at the slope limit "
           "by the nonlinear split model solved on its own first-pass network at a critical slope of 0.561. Blue: on a valley floor (12 m slope under 0.10, joined to a channel of the lidar's network). Red: on a "
           "hillslope within 150 m of a gained channel cell (cyan). Orange: on any other hillslope. Dark blue lines are channel cells on both networks. Letters mark the ten gained channels (8-connected runs) with "
           "the most red cells nearest to them.")
    what = (f"Whole domain: {q['n_clipped']:,} cells at the limit ({q['share_clipped']:.2%} of interior cells): valley floor {q['floor']['count']:,} ({q['floor']['share_of_interior']:.2%}), hillslope near a gained "
            f"channel {q['near']['count']:,} ({q['near']['share_of_interior']:.2%}), other hillslope {q['other']['count']:,} ({q['other']['share_of_interior']:.2%}). Inside the study area: {qs['n_clipped']:,} "
            f"({qs['share_clipped']:.2%}): {qs['floor']['count']:,} ({qs['floor']['share_of_interior']:.2%}), {qs['near']['count']:,} ({qs['near']['share_of_interior']:.2%}), {qs['other']['count']:,} "
            f"({qs['other']['share_of_interior']:.2%}).")
    fig.text(0.01, -0.005, f"How to read: {how}\nWhat it shows: {what}", ha="left", va="top", fontsize=9, wrap=True, transform=fig.transFigure)
    path = os.path.join(FIG_DIR, "fig1_clip_location.png")
    for dpi in (170, 130, 100):
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        if os.path.getsize(path) <= 5_000_000:
            break
    plt.close(fig)
    out["caption"] = {"how": how, "what": what}
    dump(json_ready(out), out_path("clipcheck", "clipcheck.json"))
    print(f"figure and json written [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
