#!/usr/bin/env python3
"""Addendum 24 figures 1-5 (directive section 5): plain words, titles as questions, numbers in the captions, maps on the 1 m
lidar hillshade lit from the north-west with roads, scale bar and north arrow; captions in two parts to <run>/post/captions.json.
usage: a24_figs.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a23_figs import MAPPED_COLOUR, ROAD_GREY, hs_image, map_decor  # noqa: E402
from a24_common import (  # noqa: E402
    BLOCK_M,
    FIG_DIR,
    FLOW_AREA_M2,
    HA_SHARE_FOUND_MIN,
    HA_SHARE_REAL_MIN,
    T_PRIMARY_M,
    dump,
    load_box,
    load_json,
    out_path,
)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8, "figure.titlesize": 12})
CAPTIONS: dict[str, dict[str, str]] = {}


def save(fig, name: str, how: str, what: str) -> str:
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.text(0.01, -0.01, f"How to read: {how}\nWhat it shows: {what}", ha="left", va="top", fontsize=8.5, wrap=True, transform=fig.transFigure)
    path = os.path.join(FIG_DIR, name)
    for sc in (1.0, 0.8, 0.6, 0.45):
        fig.savefig(path, dpi=int(160 * sc), bbox_inches="tight", facecolor="white")
        if os.path.getsize(path) <= 5_000_000:
            break
    plt.close(fig)
    CAPTIONS[name] = {"how": how, "what": what}
    return path


def flow_segments(npz, a_min: float) -> list[list[tuple[float, float]]]:
    A, recv = npz["base_A"], npz["base_recv"]
    nb_r, nb_c = A.shape
    ok = np.isfinite(A) & (A >= a_min)
    R, C = np.nonzero(ok)
    segs = []
    for r, c in zip(R.tolist(), C.tolist(), strict=True):
        k = recv[r * nb_c + c]
        if k < 0:
            continue
        rr, cc = k // nb_c, k % nb_c
        segs.append([(c * BLOCK_M + BLOCK_M // 2, r * BLOCK_M + BLOCK_M // 2), (cc * BLOCK_M + BLOCK_M // 2, rr * BLOCK_M + BLOCK_M // 2)])
    return segs


def fig1(dom: dict[str, Any], pa: dict[str, Any], npz) -> None:
    from matplotlib.collections import LineCollection
    fig, ax = plt.subplots(figsize=(13, 9))
    ax.imshow(hs_image(dom["Z"]), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    map_decor(ax, dom)
    segs = flow_segments(npz, FLOW_AREA_M2)
    ax.add_collection(LineCollection(segs, colors="#1f78b4", linewidths=0.9, zorder=5))
    picks = pa["per_pick"]
    px = np.array([q["col"] for q in picks])
    py = np.array([q["row"] for q in picks])
    wrong = np.array([q["wrong_hollow"] for q in picks])
    ax.scatter(px, py, marker="^", s=42, c=MAPPED_COLOUR, edgecolors="k", linewidths=0.4, zorder=7, label="mapped heads (Steve's picks)")
    if wrong.any():
        ax.scatter(px[wrong], py[wrong], marker="o", s=260, facecolors="none", edgecolors="#d7191c", linewidths=1.8, zorder=8)
        for q in np.array(picks)[wrong]:
            ax.annotate(str(q["pick_id"]), (q["col"], q["row"]), xytext=(10, 10), textcoords="offset points", color="#d7191c", fontsize=8, fontweight="bold")
    leg = [Line2D([], [], color="#1f78b4", lw=1.2, label=f"12 m flow lines carrying at least {FLOW_AREA_M2:,.0f} m²"),
           Line2D([], [], marker="^", color=MAPPED_COLOUR, markeredgecolor="k", ls="none", ms=8, label="mapped heads (Steve's picks)"),
           Line2D([], [], marker="o", markerfacecolor="none", markeredgecolor="#d7191c", markeredgewidth=1.8, ls="none", ms=13, label="wrong-hollow pick (its 12 m flow line is not its hollow)"),
           Line2D([], [], color=ROAD_GREY, lw=1, label="roads (TIGER)"), Line2D([], [], color="k", ls="--", label="M&D study area"), Line2D([], [], color="#1f78b4", lw=1.1, label="domain")]
    ax.legend(handles=leg, loc="lower left", bbox_to_anchor=(0.0, -0.08), ncol=3, frameon=True)
    ax.set_title("Where do the mapped heads sit relative to the 12 m flow lines? (1 m lidar hillshade of the domain, lit from the north-west)")
    ins = ax.inset_axes([0.62, 0.69, 0.27, 0.25])
    lat = np.array(pa["lateral"]["2000"]["dist_m"])
    ins.hist(lat, bins=np.arange(0, 45, 3), color="#1f78b4", edgecolor="white")
    ins.axvline(np.median(lat), color="k", ls="--", lw=1)
    ins.set_xlabel("distance from the pick to the nearest 12 m flow-line cell (m)", fontsize=7)
    ins.set_ylabel("picks", fontsize=7)
    ins.tick_params(labelsize=7)
    ins.set_title("lateral offset of the 64 picks", fontsize=8)
    ins.patch.set_alpha(0.9)
    l2 = pa["lateral"]["2000"]
    wh = pa["wrong_hollow"]
    save(fig, "fig1_picks_vs_flow_lines.png",
         f"Hillshade of the 1 m lidar on the domain. Blue lines are the 12 m D8 flow lines of the base case carrying at least {FLOW_AREA_M2:,.0f} m² of drainage area; orange triangles are the 64 mapped heads; a red ring marks a pick whose 12 m flow line is not its hollow (the 1 m path on the smoothed lidar and the 12 m path from the pick's cell separate by more than 24 m over the first 100 m, or leave the domain at different outlets). Inset: histogram of each pick's distance to the nearest flow-line cell centre (dashed: the median). Scale bar 500 m; north up.",
         f"Lateral offset: median {l2['pct']['50']:.1f} m, 25th to 75th percentile {l2['pct']['25']:.1f} to {l2['pct']['75']:.1f} m, {l2['share_le_12m']:.2f} of the picks within 12 m and {l2['share_le_25m']:.2f} within 25 m of a flow-line cell. Wrong-hollow picks: {wh['n_wrong']} of 64 (picks {wh['ids']}), {wh['n_by_median']} by the 100 m separation and {wh['n_by_outlet']} by the outlet; the median separation of the two paths over the first 100 m is {wh['median_sep_pct']['50']:.1f} m.")


def fig2(pa: dict[str, Any]) -> None:
    t1 = pa["table1"]["stats"]
    ideal = np.array(t1["offset_signed_m"])
    thr = pa["thresholds"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    bins = np.arange(-240, 181, 12)
    for ax, name, plain in zip(axes, ("field", "self"), ("876 m² (the field value)", f"{thr['self']:.0f} m² (the method's own median at the picks)"), strict=True):
        s = pa["signed"]["from_pick_cell"][name]
        v = np.array(s["signed_m"], dtype=float)
        v = v[np.isfinite(v)]
        ax.hist(np.clip(v, bins[0], bins[-1]), bins=bins, color="#1f78b4", edgecolor="white", label="observed: 64 mapped heads on the 12 m base case")
        h, e = np.histogram(ideal, bins=bins)
        h = h * (v.size / ideal.size)
        ax.step(e, np.append(h, h[-1]), where="post", color="#d95f02", lw=1.8, label="Table 1 ideal (63 M&D heads, scaled to 64)")
        ax.axvline(0, color="k", lw=0.8)
        ax.axvline(np.median(v), color="#1f78b4", ls="--", lw=1.2)
        ax.axvspan(-25, 25, color="grey", alpha=0.15, lw=0)
        ymax = max(np.histogram(np.clip(v, bins[0], bins[-1]), bins=bins)[0].max(), h.max()) * 1.6
        ax.annotate("crossing upslope of the mapped head\n(channel starts too high)", xy=(150, ymax * 0.68), xytext=(35, ymax * 0.68), ha="left", va="center", fontsize=8,
                    arrowprops={"arrowstyle": "->", "color": "k"})
        ax.text(-60, ymax * 0.68, "crossing downslope\n(channel starts too low)", ha="right", va="center", fontsize=8)
        ax.set_ylim(0, ymax)
        ax.set_xlabel("signed distance along the hollow from the mapped head to the threshold crossing (m)")
        ax.set_title(f"threshold {plain}")
    axes[0].set_ylabel("number of mapped heads")
    axes[0].legend(loc="upper left", fontsize=7.5)
    fig.suptitle("How far along its hollow is each mapped head from the 12 m method's threshold crossing?")
    fig.tight_layout()
    sf, ss = pa["signed"]["from_pick_cell"]["field"], pa["signed"]["from_pick_cell"]["self"]
    save(fig, "fig2_signed_distance.png",
         "For each mapped head, the 12 m method's channel would start where the upstream maximum of area × slope² first reaches the threshold along the head's own hollow. The bars count heads by the signed distance from the head to that crossing (positive: crossing upslope of the head; negative: downslope). The orange line is the scatter the M&D (1989) Table 1 heads imply if every head sat on one threshold (constant slope, area growing as length squared), scaled to 64 heads. The grey band is ±25 m, the matching tolerance; the dashed line is the observed median. Left: the field threshold of 876 m²; right: the method's own median at the picks.",
         f"At 876 m² the crossing is downslope of the mapped head for {sf['sign_test']['n_negative']} of {sf['sign_test']['n_nonzero']} heads (median {sf['signed_pct']['50']:.0f} m, 25th to 75th {sf['signed_pct']['25']:.0f} to {sf['signed_pct']['75']:.0f} m); {sf['share_within']['25']:.2f} lie within 25 m against the ideal's {t1['offset_share_le_25m']:.2f}; median |distance| {sf['abs_median_m']:.0f} m against the ideal's {t1['offset_abs_median_m']:.0f} m. At {thr['self']:.0f} m²: median {ss['signed_pct']['50']:.0f} m, {ss['share_within']['25']:.2f} within 25 m, median |distance| {ss['abs_median_m']:.0f} m; {ss['sign_test']['n_negative']} of {ss['sign_test']['n_nonzero']} downslope.")


def fig3(pa: dict[str, Any]) -> None:
    thr = pa["thresholds"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, name, plain in zip(axes, ("field", "self"), ("876 m²", f"{thr['self']:.0f} m²"), strict=True):
        s = pa["signed"]["from_pick_cell"][name]
        obs = np.array(s["signed_m"], dtype=float)
        pred = np.array(s["predicted_signed_m"], dtype=float)
        ok = np.isfinite(obs) & np.isfinite(pred)
        lim = (min(np.nanmin(pred[ok]), np.nanmin(obs[ok])) - 15, max(np.nanmax(pred[ok]), np.nanmax(obs[ok])) + 15)
        ax.plot(lim, lim, color="k", lw=0.9, label="one-to-one line")
        ax.axhline(0, color="grey", lw=0.6)
        ax.axvline(0, color="grey", lw=0.6)
        ax.scatter(pred[ok], obs[ok], s=28, c="#1f78b4", edgecolors="k", linewidths=0.4, label="one mapped head")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_xlabel("predicted from the head's own statistic: L − L √(threshold ÷ T) (m)")
        ax.set_ylabel("observed signed distance to the crossing along the hollow (m)")
        ax.set_title(f"threshold {plain}")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Does a mapped head's own area × slope² predict where the 12 m method misses it?")
    fig.tight_layout()
    sf, ss = pa["signed"]["from_pick_cell"]["field"], pa["signed"]["from_pick_cell"]["self"]
    met = load_json(out_path("post", "metrics.json"))
    cf, cs = met["signed_vs_ideal"]["field"], met["signed_vs_ideal"]["self"]
    save(fig, "fig3_predicted_vs_observed.png",
         "Each point is a mapped head. Horizontal: the signed distance the head's own statistic predicts, taking the head's distance to the divide L and its area × slope² T on the 12 m lattice, with area growing as length squared (positive when T is above the threshold, so the crossing should lie upslope). Vertical: the signed distance actually found along the hollow. Points on the black line are predicted exactly; points below it have their crossing farther downslope than predicted.",
         f"Spearman rank correlation {sf['spearman_pred_obs']['rho']:.2f} (n {sf['spearman_pred_obs']['n']}) at 876 m² and {ss['spearman_pred_obs']['rho']:.2f} at {thr['self']:.0f} m². The observed distance is below the prediction by a median of {-cf['obs_minus_pred_median_m']:.0f} m at 876 m² and {-cs['obs_minus_pred_median_m']:.0f} m at {thr['self']:.0f} m²: the statistic's scatter orders the misses, and a downslope offset of the crossing is added to every head.")


def fig4(dom: dict[str, Any], ge: dict[str, Any], gz) -> None:
    from matplotlib.collections import LineCollection
    pl = np.load(out_path("georef", "md_channels_polylines_rc.npy"))
    tr = ge["translation"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 11), gridspec_kw={"height_ratios": [3, 1]})
    # the map window: the polygon's bounding box
    pr, pc = np.nonzero(dom["poly"])
    r0, r1, c0, c1 = pr.min() - 40, pr.max() + 40, pc.min() - 40, pc.max() + 40
    hs = hs_image(dom["Z"])
    ar, ac = gz["axis_rows"], gz["axis_cols"]
    breaks = np.nonzero(~np.isfinite(pl[:, 0]))[0]
    pieces = np.split(pl, breaks)
    for ax, shift, title in ((axes[0, 0], (0.0, 0.0), "before: the map as registered in Addendum 15"), (axes[0, 1], (tr["dx_east_m"], tr["dy_north_m"]), f"after the fitted translation ({tr['dx_east_m']:+.1f} m east, {tr['dy_north_m']:+.1f} m north)")):
        ax.imshow(hs, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.plot(ac, ar, ",", color="#1f78b4", ms=1, zorder=4)
        segs = [np.stack([p[np.isfinite(p[:, 0]), 1] + shift[0], p[np.isfinite(p[:, 0]), 0] - shift[1]], axis=1) for p in pieces if np.isfinite(p[:, 0]).sum() >= 2]
        ax.add_collection(LineCollection(segs, colors="#d7191c", linewidths=0.7, zorder=5))
        ax.contour(dom["poly"].astype(float), levels=[0.5], colors="k", linewidths=1.0, linestyles="--", zorder=6)
        rc = dom["road_dist"] <= 0.5
        rr, cc = np.nonzero(rc)
        ax.plot(cc, rr, ",", color=ROAD_GREY, ms=1, zorder=4)
        ax.set_xlim(c0, c1)
        ax.set_ylim(r1, r0)
        ax.set_xticks([])
        ax.set_yticks([])
        x0s, y0s = c0 + (c1 - c0) * 0.04, r1 - (r1 - r0) * 0.04
        ax.plot([x0s, x0s + 500], [y0s, y0s], color="k", lw=3, solid_capstyle="butt", zorder=8)
        ax.plot([x0s, x0s + 500], [y0s, y0s], color="w", lw=1, solid_capstyle="butt", zorder=9)
        ax.text(x0s + 250, y0s - (r1 - r0) * 0.012, "500 m", ha="center", va="bottom", fontsize=8, bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1}, zorder=9)
        xa, ya = c1 - (c1 - c0) * 0.05, r0 + (r1 - r0) * 0.13
        ax.annotate("", xy=(xa, ya - (r1 - r0) * 0.08), xytext=(xa, ya), arrowprops={"arrowstyle": "-|>", "color": "k", "lw": 1.5}, zorder=9)
        ax.text(xa, ya - (r1 - r0) * 0.09, "N", ha="center", va="bottom", fontsize=9, fontweight="bold", bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1}, zorder=9)
        ax.set_title(title)
    leg = [Line2D([], [], color="#d7191c", lw=1.2, label="M&D (1989) traced channels (registered map)"), Line2D([], [], color="#1f78b4", lw=1.2, label="lidar valley axes (contour curvature at 5 m smoothing, thinned)"),
           Line2D([], [], color="k", ls="--", label="M&D study area"), Line2D([], [], color=ROAD_GREY, lw=1, label="roads (TIGER)")]
    axes[0, 0].legend(handles=leg, loc="lower left", bbox_to_anchor=(0.0, -0.1), ncol=2, frameon=True)
    bins = np.arange(0, 160, 5)
    for ax, d, title in ((axes[1, 0], gz["ch_d_before"], "before"), (axes[1, 1], gz["ch_d_after"], "after the translation")):
        ax.hist(np.clip(d, 0, bins[-1]), bins=bins, color="#d7191c", edgecolor="white")
        ax.axvline(np.median(d), color="k", ls="--", lw=1)
        ax.set_xlabel("distance from a traced-channel sample to the nearest lidar valley-axis cell (m)")
        ax.set_ylabel("samples (every 2 m)")
        ax.set_title(f"residuals {title}: median {np.median(d):.1f} m")
    fig.suptitle("Is the M&D (1989) map registered on the lidar? The traced channels against the lidar's valley axes, before and after the fitted shift")
    fig.tight_layout()
    bt = tr["bootstrap_trees"]
    ch = ge["channels"]
    save(fig, "fig4_georeference.png",
         "Top: the 1 m lidar hillshade of the study area with the lidar's valley axes (blue: cells where the contour curvature of the 5 m smoothed surface exceeds the Addendum 23 threshold, thinned to one cell) and the channels traced from the M&D (1989) map as registered in Addendum 15 (red), before (left) and after (right) the translation that minimises the median distance between them. Bottom: histograms of the distance from each 2 m sample of the traced channels to the nearest axis cell (dashed: the median). The traced layer carries every spur of the thinned scan, so part of the far tail is not channel. Scale bar 500 m; north up.",
         f"Fitted translation {tr['dx_east_m']:+.1f} m east, {tr['dy_north_m']:+.1f} m north ({tr['magnitude_m']:.1f} m; bootstrap over {bt['n_units']} channel trees, 95 %: east {bt['dx_ci95'][0]:+.1f} to {bt['dx_ci95'][1]:+.1f} m, north {bt['dy_ci95'][0]:+.1f} to {bt['dy_ci95'][1]:+.1f} m). The median distance moves from {ch['distance_before_pct']['50']:.1f} to {tr['median_m']:.1f} m; the share of samples within 10 m from {ch['share_le_10m_before']:.2f} to {tr['share_le_10m_after']:.2f}. The shift is smaller than the Addendum 15 control-point RMS of {ge['control_points']['rms_m']:.1f} m and is not visible at this scale.")


def fig5(va: dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 7))
    ax.add_patch(plt.Rectangle((HA_SHARE_REAL_MIN, HA_SHARE_FOUND_MIN), 1 - HA_SHARE_REAL_MIN, 1 - HA_SHARE_FOUND_MIN, color="#1b9e77", alpha=0.15, lw=0))
    ax.text(HA_SHARE_REAL_MIN + 0.01, 0.985, f"Addendum 23 acceptance box: found ≥ {HA_SHARE_FOUND_MIN}, real ≥ {HA_SHARE_REAL_MIN} (both test halves)", fontsize=8, va="top")
    markers = {6: "o", 9: "s", 12: "^", 18: "D"}
    for q in va["table"]:
        mk = markers[q["b"]]
        if q["routing"] == "d8":
            ax.scatter(q["pooled_real"], q["pooled_found"], marker=mk, s=70, c="#1f78b4", edgecolors="k", linewidths=0.5, zorder=5)
        else:
            ax.scatter(q["pooled_real"], q["pooled_found"], marker=mk, s=70, facecolors="none", edgecolors="#1f78b4", linewidths=1.3, zorder=5)
    base = next(q for q in va["table"] if q["key"] == va["base_key"])
    ax.scatter(base["pooled_real"], base["pooled_found"], marker="^", s=240, facecolors="none", edgecolors="#d95f02", linewidths=2, zorder=6)
    ax.annotate("base case (12 m, no shift, D8)", (base["pooled_real"], base["pooled_found"]), xytext=(12, -14), textcoords="offset points", fontsize=8, color="#d95f02")
    leg = [Line2D([], [], marker=markers[b], color="k", ls="none", markerfacecolor="w", ms=8, label=f"{b} m blocks") for b in (6, 9, 12, 18)]
    leg += [Line2D([], [], marker="o", color="#1f78b4", markeredgecolor="k", ls="none", ms=8, label="D8 routing (filled)"), Line2D([], [], marker="o", markerfacecolor="none", markeredgecolor="#1f78b4", ls="none", ms=8, label="D-infinity area (open)")]
    ax.legend(handles=leg, loc="lower right", fontsize=8, ncol=2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("share of the finder's heads that are real (paired one-to-one within 25 m), pooled over the two test halves")
    ax.set_ylabel("share of the mapped heads found (paired within 25 m), pooled over the two test halves")
    ax.set_title("Does block size, lattice offset or routing rescue the finder? The 32 variants of the coarse method")
    fig.tight_layout()
    b = va["best_by_pooled_found"]
    sp = va["spread_over_offsets"]
    rng = "; ".join(f"{v['b']} m {'D8' if v['routing'] == 'd8' else 'D∞'} found {v['found_min']:.2f}–{v['found_max']:.2f}" for v in sp.values())
    save(fig, "fig5_variants.png",
         "One marker per variant of the coarse method: block size by marker shape, D8 routing filled and D-infinity area open; each variant's threshold is set on one half of the mapped heads and its heads are tested against the other half, pooled over the two halves at 25 m. The green box is the acceptance region of Addendum 23, which must hold in both halves separately. Up and to the right is better. The orange ring marks the base case.",
         f"No variant is accepted ({va['n_accepted']} of 32; {va['n_accepted_snapped']} with snapped picks). Best pooled share found: {b['key']} ({b['pooled_found']:.2f} found, {b['pooled_real']:.2f} real). Smaller blocks and D-infinity area find more heads only by making many more heads (share real falls); the spread over the four lattice offsets is: {rng}.")


def main() -> None:
    t0 = time.time()
    dom = load_box()
    pa = load_json(out_path("parta", "parta.json"))
    ge = load_json(out_path("georef", "georef.json"))
    va = load_json(out_path("variants", "variants.json"))
    npz = np.load(out_path("parta", "parta.npz"))
    gz = np.load(out_path("georef", "georef.npz"))
    fig1(dom, pa, npz)
    print(f"fig1 [{time.time() - t0:.0f} s]", flush=True)
    fig2(pa)
    fig3(pa)
    print(f"fig2-3 [{time.time() - t0:.0f} s]", flush=True)
    fig4(dom, ge, gz)
    print(f"fig4 [{time.time() - t0:.0f} s]", flush=True)
    fig5(va)
    dump(CAPTIONS, out_path("post", "captions.json"))
    sizes = {k: os.path.getsize(os.path.join(FIG_DIR, k)) for k in CAPTIONS}
    print(f"figures done {json.dumps(sizes)} [{time.time() - t0:.0f} s]", flush=True)
    _ = T_PRIMARY_M


if __name__ == "__main__":
    main()
