#!/usr/bin/env python3
"""Addendum 35: the static figures, from the stored output of a35_compute.py (no routing here; under 2 min on 2 CPUs).

  fig_A1_slope_area.png           one log-log panel: the real landscape's binned medians (black points, grey 25th to 75th band) and
                                  each model's binned medians (one line each, the colours of the scorecard's Figure 7); the head
                                  rule S = (876 / A)^(1/2) as a thin dashed line.
  fig_A2_slope_area_density.png   four panels, one per surface: the 2D density of all cells (log colour scale) with that
                                  surface's binned medians on top; the same axes in all four.
  fig_B1_heads_map.png            four map panels (2 x 2) on the lidar's hillshade: the 67 mapped heads, the surface's heads (filled
                                  within 50 m of flow-path distance of a mapped head, open if not), its network, the study area.
Captions ("What it shows" only) go to <A35 run>/figs/captions.json and under each figure. Table markdown to <A35 run>/figs/table.md.
"""
from __future__ import annotations

import os
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a35_common import COL, FIG_DIR, MARGIN_M, MIN_CELLS, ORDER, SCALE_BAR_M, SHORT, SPLIT_AREA_M2, out_path  # noqa: E402
from a23_common import dump, load_json  # noqa: E402

FIG_A1, FIG_A2, FIG_B1 = "fig_A1_slope_area.png", "fig_A2_slope_area_density.png", "fig_B1_heads_map.png"
FIG_A0 = "fig_A0_lidar_1m_and_2m.png"
HEAD_C = "#111111"
NET_C = "#1f6fd0"
PICK_C = "#ff7f0e"


def save(fig, name: str, what: str, y: float, dpi: int = 200) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.text(0.01, y, f"What it shows: {what}", ha="left", va="top", fontsize=8.5, wrap=True, transform=fig.transFigure)
    fig.savefig(os.path.join(FIG_DIR, name), dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def xy(bins: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (np.array([b["area_mid_m2"] for b in bins]), np.array([b["median"] for b in bins]), np.array([b["q25"] for b in bins]), np.array([b["q75"] for b in bins]))


def split_runs(bins: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Runs of consecutive bins, so a line is not drawn across a dropped bin."""
    runs: list[list[dict[str, Any]]] = []
    for b in bins:
        if runs and b["bin"] == runs[-1][-1]["bin"] + 1:
            runs[-1].append(b)
        else:
            runs.append([b])
    return runs


def figure_a1(sa: dict[str, Any], C: float) -> str:
    u = sa["versions"][sa["used"]]
    per = u["per_surface"]
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10.5, "legend.fontsize": 9.5})
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    a, m, lo, hi = xy(per["LID"]["bins"])
    for run in split_runs(per["LID"]["bins"]):
        ra, _rm, rlo, rhi = xy(run)
        if len(run) > 1:
            ax.fill_between(ra, rlo, rhi, color="0.8", lw=0, zorder=1)
        else:
            ax.plot([ra[0], ra[0]], [rlo[0], rhi[0]], color="0.8", lw=4, solid_capstyle="butt", zorder=1)
    ax.plot(a, m, ls="none", marker="o", ms=4.5, color="k", zorder=5, label="Real landscape (median; band: 25th to 75th percentile)")
    for k in ORDER[1:]:
        first = True
        for run in split_runs(per[k]["bins"]):
            ra, rm, _l, _h = xy(run)
            ax.plot(ra, rm, color=COL[k], lw=2.0, marker="o" if len(run) == 1 else None, ms=3, zorder=4, label=SHORT[k] if first else None)
            first = False
    amax = max(per[k]["area_max_m2"] for k in ORDER)
    ymin = min(min(b["q25"] if k == "LID" else b["median"] for b in per[k]["bins"]) for k in ORDER)
    ymax = max(max(b["q75"] if k == "LID" else b["median"] for b in per[k]["bins"]) for k in ORDER)
    xs = np.geomspace(1.0, amax * 1.5, 200)
    ax.plot(xs, np.sqrt(C / xs), color="0.25", lw=0.9, ls="--", zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.7, amax * 1.5)
    ax.set_ylim(ymin / 1.6, ymax * 1.6)
    # the "head rule" label where the dashed line is inside the axes (position chosen after looking at the render; presentation only)
    xl = 10 ** 5.2
    ax.text(xl, np.sqrt(C / xl) * 0.78, "head rule", rotation=-27, ha="center", va="top", fontsize=9, color="0.25")
    ax.set_xlabel("drainage area (m²)")
    ax.set_ylabel("slope (m/m)")
    ax.grid(color="0.92", zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower left", frameon=False)
    ax.set_title("Does each model's slope–area relation look like the real landscape's,\nfrom the hillslopes to the trunk valleys?", pad=10)
    t = u["table"]
    surf = "the 1 m surfaces" if sa["used"] == "1m" else "the surfaces smoothed at 2 m"
    what = (f"Median slope in bins of drainage area inside the study area, on {surf}. Below 10⁴ m² the nonlinear split model's medians differ from the real landscape's by a median factor of "
            f"{10 ** t['NL71']['below']['median_abs_dlog10']:.2f}, the linear split model's by {10 ** t['LS71']['below']['median_abs_dlog10']:.2f} and the AD model's by {10 ** t['AD']['below']['median_abs_dlog10']:.1f}; "
            f"above 10⁴ m² the factors are {10 ** t['NL71']['above']['median_abs_dlog10']:.2f}, {10 ** t['LS71']['above']['median_abs_dlog10']:.2f} and {10 ** t['AD']['above']['median_abs_dlog10']:.1f}.")
    fig.tight_layout()
    save(fig, FIG_A1, what, -0.005)
    return what


def figure_a0(sa: dict[str, Any]) -> str:
    """The directive's check: the lidar's binned medians at 1 m and on the surface smoothed at 2 m (drawn when the 1 m check fails)."""
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10.5, "legend.fontsize": 9.5})
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    for ver, mk, lab in (("1m", {"marker": "o", "mfc": "w", "mec": "0.35", "color": "0.35"}, "1 m lidar as stored"), ("2m", {"marker": "o", "mfc": "k", "mec": "k", "color": "k"}, "lidar smoothed at 2 m")):
        a, m, _lo, _hi = xy(sa["versions"][ver]["per_surface"]["LID"]["bins"])
        ax.plot(a, m, lw=1.0, ms=4.5, label=lab, **mk)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("drainage area (m²)")
    ax.set_ylabel("median slope (m/m)")
    ax.grid(color="0.92", zorder=0)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.legend(loc="lower left", frameon=False)
    ax.set_title("Does the real landscape's slope rise with area on the hillslopes,\nat 1 m and after smoothing at 2 m?", pad=10)
    c1, c2 = sa["versions"]["1m"]["lidar_check"], sa["versions"]["2m"]["lidar_check"]
    what = (f"At 1 m the real landscape's largest binned median slope ({c1['peak_median']:.2f}) is in the lowest-area bin, so the hillslope branch does not rise. Smoothed at 2 m the median rises from "
            f"{c2['lowest_bin_median']:.2f} in the lowest-area bin to {c2['peak_median']:.2f} near {c2['peak_area_mid_m2']:,.0f} m² and then falls.")
    fig.tight_layout()
    save(fig, FIG_A0, what, -0.005)
    return what


def figure_a2(sa: dict[str, Any], H: Any) -> str:
    from matplotlib.colors import LogNorm
    ver = sa["used"]
    per = sa["versions"][ver]["per_surface"]
    ea, es = H["edges_log10_area"], H["edges_log10_slope"]
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 10})
    fig, axs = plt.subplots(2, 2, figsize=(9.6, 7.6), sharex=True, sharey=True)
    vmax = max(int(H[f"{ver}_{k}"].max()) for k in ORDER)
    amax = max(per[k]["area_max_m2"] for k in ORDER)
    # the slope range that holds 99.98 % of every surface's cells (the rest are off the panels; counted in the report)
    lo_i, hi_i = len(es) - 1, 0
    for k in ORDER:
        c = H[f"{ver}_{k}"].sum(axis=0).cumsum()
        lo_i = min(lo_i, int(np.searchsorted(c, 1e-4 * c[-1])))
        hi_i = max(hi_i, int(np.searchsorted(c, (1 - 1e-4) * c[-1])) + 1)
    ylim = (10 ** es[max(lo_i, 0)], 10 ** es[min(hi_i, len(es) - 1)])
    pm = None
    for ax, k in zip(axs.ravel(), ORDER, strict=True):
        Hk = H[f"{ver}_{k}"].astype(float)
        pm = ax.pcolormesh(10 ** ea, 10 ** es, np.where(Hk > 0, Hk, np.nan).T, norm=LogNorm(1, vmax), cmap="viridis", rasterized=True, zorder=1)
        a, m, _lo, _hi = xy(per[k]["bins"])
        ax.plot(a, m, ls="none", marker="o", ms=3.6, mfc="w", mec="k", mew=0.8, zorder=4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.7, amax * 1.5)
        ax.set_ylim(*ylim)
        ax.set_title(f"{SHORT[k]} ({per[k]['n_cells']:,} cells)")
    for ax in axs[1]:
        ax.set_xlabel("drainage area (m²)")
    for ax in axs[:, 0]:
        ax.set_ylabel("slope (m/m)")
    fig.suptitle("How are the cells of each surface spread in slope and area?", y=0.985, fontsize=12)
    fig.tight_layout(rect=(0, 0, 0.93, 0.97))
    cax = fig.add_axes((0.94, 0.25, 0.014, 0.5))
    cb = fig.colorbar(pm, cax=cax)
    cb.set_label("cells per bin")
    surf = "the 1 m surface" if ver == "1m" else "the surface smoothed at 2 m"
    what = (f"Every cell of the study area with a positive slope on {surf}, counted in bins of 0.1 decade of area and 0.05 decade of slope; the white points are the medians "
            f"of the area bins with at least {MIN_CELLS} cells, the values drawn in the slope–area figure.")
    save(fig, FIG_A2, what, 0.0, dpi=170)
    return what


def figure_b1(hd: dict[str, Any], Z: Any) -> str:
    from a24_common import hillshade, load_box, load_json as _lj, xy_to_index  # noqa: F401
    from a24_common import out_path as a24_out
    dom = load_box()
    ny, nx = dom["shape"]
    poly = dom["poly"] & dom["domain"]
    rr, cc = np.nonzero(poly)
    m = int(MARGIN_M)
    r0, r1, c0, c1 = max(rr.min() - m, 0), min(rr.max() + 1 + m, ny), max(cc.min() - m, 0), min(cc.max() + 1 + m, nx)
    hs = hillshade(dom["Z"], 1.0)[r0:r1, c0:c1]
    ge = load_json(a24_out("georef", "georef.json"))
    pxy = np.array(ge["polygon_vertices_xy"])
    pr, pc = dom["y1"] - pxy[:, 1], pxy[:, 0] - dom["x0"]          # continuous row and column coordinates of the study-area outline
    mapped = Z["mapped"]
    mr, mc = mapped // nx + 0.5, mapped % nx + 0.5
    h, w = r1 - r0, c1 - c0
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10})
    fw = 11.0
    fig, axs = plt.subplots(2, 2, figsize=(fw, fw * h / w + 2.1))
    for i, (ax, k) in enumerate(zip(axs.ravel(), ORDER, strict=True)):
        s = hd["surfaces"][k]
        ax.imshow(hs, cmap="gray", vmin=0.0, vmax=1.0, extent=(c0, c1, r1, r0), interpolation="bilinear", alpha=0.75, zorder=0)
        mask = np.unpackbits(Z[f"{k}_mask_bits"])[: ny * nx].reshape(ny, nx).astype(bool)[r0:r1, c0:c1]
        rgba = np.zeros(mask.shape + (4,))
        rgba[mask] = matplotlib.colors.to_rgba(NET_C)
        ax.imshow(rgba, extent=(c0, c1, r1, r0), interpolation="nearest", zorder=2)
        nr, nc = np.nonzero(mask)
        ax.scatter(nc + c0 + 0.5, nr + r0 + 0.5, s=0.35, marker="s", color=NET_C, linewidths=0, zorder=2, rasterized=True)
        ax.plot(np.append(pc, pc[0]), np.append(pr, pr[0]), color="k", lw=1.0, ls=(0, (5, 3)), zorder=3)
        ax.scatter(mc, mr, marker="^", s=34, color=PICK_C, edgecolors="k", linewidths=0.5, zorder=5)
        heads, within = Z[f"{k}_heads"], Z[f"{k}_within"]
        hr, hc = heads // nx + 0.5, heads % nx + 0.5
        ax.scatter(hc[~within], hr[~within], marker="o", s=15, facecolors="none", edgecolors=HEAD_C, linewidths=0.9, zorder=6)
        ax.scatter(hc[within], hr[within], marker="o", s=17, color=HEAD_C, edgecolors="w", linewidths=0.4, zorder=7)
        ax.set_xlim(c0, c1)
        ax.set_ylim(r1, r0)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        q = s["rates"]["50"]
        ax.set_title(f"{SHORT[k]}: heads {s['n_heads']}, hit {q['hit_rate']:.2f}, accuracy {q['accuracy']:.2f}")
        if i == 0:
            bx, by = c0 + 0.04 * w, r1 - 0.05 * h
            ax.add_patch(plt.Rectangle((bx - 0.012 * w, by - 0.075 * h), SCALE_BAR_M + 0.024 * w, 0.105 * h, facecolor="w", edgecolor="none", alpha=0.85, zorder=8))
            ax.plot([bx, bx + SCALE_BAR_M], [by, by], color="k", lw=3, solid_capstyle="butt", zorder=9)
            ax.text(bx + SCALE_BAR_M / 2, by - 0.018 * h, f"{SCALE_BAR_M:.0f} m", ha="center", va="bottom", fontsize=9, zorder=9)
            ax.annotate("N", xy=(c1 - 0.05 * w, r0 + 0.04 * h), xytext=(c1 - 0.05 * w, r0 + 0.2 * h), ha="center", va="center", fontsize=10, fontweight="bold", zorder=9,
                        arrowprops={"arrowstyle": "-|>", "color": "k", "lw": 1.6}, bbox={"boxstyle": "round,pad=0.15", "fc": "w", "ec": "none", "alpha": 0.85})
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="^", ls="none", ms=7, mfc=PICK_C, mec="k", mew=0.5, label="mapped head"),
               Line2D([], [], marker="o", ls="none", ms=5.5, mfc=HEAD_C, mec="w", mew=0.4, label="the surface's head, within 50 m of a mapped head"),
               Line2D([], [], marker="o", ls="none", ms=5.5, mfc="none", mec=HEAD_C, mew=0.9, label="the surface's head, not within 50 m"),
               Line2D([], [], color=NET_C, lw=1.5, label="the surface's channel network"), Line2D([], [], color="k", lw=1.0, ls=(0, (5, 3)), label="study area")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.012))
    fig.suptitle("Where does each model put its channel heads, against the mapped heads?", y=0.995, fontsize=12.5)
    fig.tight_layout(rect=(0, 0.035, 1, 0.985), h_pad=2.2, w_pad=0.6)
    S = hd["surfaces"]

    def part(k: str) -> str:
        q = S[k]["rates"]["50"]
        return f"{S[k]['n_heads']} heads, {q['mapped_hit']} mapped heads hit"
    what = (f"Each surface's channel heads and network by the area × slope² rule applied to the surface itself, on the lidar's shaded relief. Within 50 m along the flow paths: "
            f"real landscape {part('LID')} of 67; AD model {part('AD')}; linear split model {part('LS71')}; nonlinear split model {part('NL71')}.")
    save(fig, FIG_B1, what, 0.0, dpi=220)
    return what


def table_md(sa: dict[str, Any]) -> str:
    md = []
    for ver in ("1m", "2m"):
        t = sa["versions"][ver]["table"]
        md += [f"TABLE {ver}{' (used)' if ver == sa['used'] else ''}", "", "| model | bins below 10⁴ m²: median of the absolute difference of log10 median slope (as a factor) | bins shared | bins at or above 10⁴ m² (as a factor) | bins shared | "
               "bins where the model's median is above the lidar's |", "|---|---|---|---|---|---|"]
        for k in ORDER[1:]:
            r = t[k]
            md.append(f"| {SHORT[k]} | {r['below']['median_abs_dlog10']:.3f} ({10 ** r['below']['median_abs_dlog10']:.2f} ×) | {r['below']['n_bins']} | {r['above']['median_abs_dlog10']:.3f} "
                      f"({10 ** r['above']['median_abs_dlog10']:.2f} ×) | {r['above']['n_bins']} | {r['n_bins_model_above_lidar']} of {r['n_shared_bins']} |")
        md.append("")
        md += [f"BINS {ver}", "", "| log10 area, lower edge | " + " | ".join(f"{SHORT[k]}: cells, 25th, median, 75th" for k in ORDER) + " |", "|---|" + "---|" * len(ORDER)]
        per = sa["versions"][ver]["per_surface"]
        allb = sorted({b["bin"] for k in ORDER for b in per[k]["bins"]})
        byk = {k: {b["bin"]: b for b in per[k]["bins"]} for k in ORDER}
        for kb in allb:
            cells = []
            for k in ORDER:
                b = byk[k].get(kb)
                cells.append("" if b is None else f"{b['n']:,}; {b['q25']:.3f}, {b['median']:.3f}, {b['q75']:.3f}")
            md.append(f"| {kb * 0.1:.1f} | " + " | ".join(cells) + " |")
        md.append("")
    return "\n".join(md) + "\n"


def main() -> None:
    which = sys.argv[1:] or ["A1", "A2", "B1"]
    sa = load_json(out_path("sa", "sa.json"))
    hd = load_json(out_path("heads", "heads.json"))
    assert abs(SPLIT_AREA_M2 - 1e4) < 1e-9
    cap_path = out_path("figs", "captions.json")
    caps = load_json(cap_path) if os.path.exists(cap_path) else {}
    if "A1" in which and sa["used"] == "2m":
        caps[FIG_A0] = figure_a0(sa)
    if "A1" in which:
        caps[FIG_A1] = figure_a1(sa, hd["C_star"])
    if "A2" in which:
        caps[FIG_A2] = figure_a2(sa, np.load(out_path("sa", "hist.npz")))
    if "B1" in which:
        caps[FIG_B1] = figure_b1(hd, np.load(out_path("heads", "heads.npz")))
    dump(caps, cap_path)
    open(out_path("figs", "table.md"), "w").write(table_md(sa))
    for k, v in caps.items():
        print(k, "|", v, flush=True)
    print(table_md(sa), flush=True)


if __name__ == "__main__":
    main()
