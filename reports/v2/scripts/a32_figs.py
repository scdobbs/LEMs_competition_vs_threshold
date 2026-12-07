#!/usr/bin/env python3
"""Addendum 32: the four figures of directive section 4 (titles are questions; captions "How to read" / "What it shows"; numbers in
the captions; the better direction said; maps on the 1 m hillshade lit from the north-west with a scale bar and a north arrow).
Captions to <A32 run>/post/captions.json. usage: a32_figs.py [--only 1 2 ...]
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a23_common import dump, load_json  # noqa: E402
from a28_common import ITER_TOL, unpack  # noqa: E402
from a29_common import TOL_M  # noqa: E402
from a32_common import CONTROL_HILLSLOPE_SHARE, FIG_DIR, L2_MAX_SHARE, RUN_NAME, out_path  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8, "figure.titlesize": 12})
CAPTIONS: dict[str, dict[str, str]] = {}
ORDER = ["AD1", "SCF", "NL1", RUN_NAME]
SHORT = {"OBS": "Real landscape through\nthe same rule", "AD1": "AD model", "SCF": "Linear split model,\nself-consistent, K and D held", "NL1": "Nonlinear split model,\none pass",
         RUN_NAME: "Nonlinear split model,\nself-consistent"}
PANEL = {"heads": "mapped heads alone", "OBS": "real landscape through the same rule", "AD1": "AD model", "SCF": "linear split model,\nself-consistent, K and D held", "NL1": "nonlinear split model, one pass",
         RUN_NAME: "nonlinear split model, self-consistent"}
COL = {"OBS": "#1b9e77", "AD1": "#d95f02", "SCF": "#7570b3", "NL1": "#e7298a", RUN_NAME: "#1f78b4"}
HEAD_C = "#e6550d"
VERDICT_PLAIN = {"converged": "converged", "accepted_flagged": "accepted and flagged"}


def save(fig, name: str, how: str, what: str, fontsize: float = 8.5) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.text(0.01, -0.01, f"How to read: {how}\nWhat it shows: {what}", ha="left", va="top", fontsize=fontsize, wrap=True, transform=fig.transFigure)
    path = os.path.join(FIG_DIR, name)
    for sc in (1.0, 0.8, 0.6, 0.45):
        fig.savefig(path, dpi=int(160 * sc), bbox_inches="tight", facecolor="white")
        if os.path.getsize(path) <= 5_000_000:
            break
    plt.close(fig)
    CAPTIONS[name] = {"how": how, "what": what}


def loop_rec() -> dict:
    return load_json(out_path("loop", f"{RUN_NAME}.json"))


def control() -> dict:
    """The lidar's network without the minimum-area rule (the stored Addendum 29 control solve), inside the study area, by this
    addendum's two shares; written to <run>/post/control.json."""
    path = out_path("post", "control.json")
    if os.path.exists(path):
        return load_json(path)
    from a24_common import load_box
    from a28_common import NSC_SC
    from a29_common import out_path as a29_out
    from a29c_steep_channel import floor_mask
    dom = load_box()
    floor = floor_mask(dom, dom["net_C"])
    cz = np.load(a29_out("pilot", "N0_clip.npz"))
    interior = unpack(cz["interior"], dom["shape"])
    clip = unpack(cz[f"clip_{NSC_SC:.6g}"], dom["shape"]) & interior
    out = {}
    for scope, s in (("study_area", dom["poly"] & dom["domain"]), ("domain", np.ones(dom["shape"], dtype=bool))):
        it, c = interior & s, clip & s
        out[scope] = {"n_interior": int(it.sum()), "n_limit": int(c.sum()), "n_limit_hillslope": int((c & ~floor).sum()), "n_limit_floor": int((c & floor).sum()), "share_all": float(c.sum() / it.sum()),
                      "share_hillslope": float((c & ~floor).sum() / (it & ~floor).sum()), "share_floor": float((c & floor).sum() / (it & floor).sum())}
    out |= {"share_hillslope": out["study_area"]["share_hillslope"], "share_floor": out["study_area"]["share_floor"]}
    dump(out, path)
    return out


def fig1() -> None:
    rec = loop_rec()
    P = rec["passes"]
    k = np.array([q["pass"] for q in P])
    flagged = np.array([q["verdict"] != "converged" for q in P])
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), sharex=True)

    def line(ax, y, colour, label=None, marker="o"):
        y = np.asarray(y, dtype=float)
        ax.plot(k, y, color=colour, lw=1.4, zorder=3, label=label)
        ax.scatter(k[~flagged], y[~flagged], s=30, color=colour, marker=marker, zorder=4)
        ax.scatter(k[flagged], y[flagged], s=34, facecolors="w", edgecolors=colour, linewidths=1.5, marker=marker, zorder=4)

    ax = axes[0, 0]
    line(ax, [q["n_mask"] for q in P], "#1f78b4")
    sp2 = rec.get("stopped_pass")
    if sp2:
        ax.scatter([sp2["pass"]], [sp2["n_mask"]], s=46, color="0.25", marker="x", zorder=4)
    ax.set_ylabel("channel cells in the network")
    ax.set_title("size of the network the model is solved on")
    ax = axes[0, 1]
    ch = np.array([np.nan if q["change"] is None else 100 * q["change"] for q in P])
    line(ax, ch, "#1f78b4")
    if sp2:
        ax.scatter([sp2["pass"]], [100 * sp2["change"]], s=46, color="0.25", marker="x", zorder=4)
    ax.axhline(100 * ITER_TOL, color="k", ls="--", lw=1)
    ax.set_ylabel("network cells changed from the pass before (%)")
    ax.set_title("change of the network (below the dashed line = settled; lower is better)")
    ax.set_ylim(0, None)
    ax = axes[1, 0]
    line(ax, [q["mse_poly"] for q in P], "#1f78b4")
    ax.set_ylabel("misfit inside the M&D study area (m²)")
    ax.set_title("misfit to the lidar (lower is better)")
    ax.set_xlabel("pass (0 = the lidar's network with the minimum-area rule)")
    ax = axes[1, 1]
    hs_ = [100 * q["limit"]["study_area"]["share_hillslope"] for q in P]
    fl_ = [100 * q["limit"]["study_area"]["share_floor"] for q in P]
    line(ax, hs_, "#d7191c", "hillslope cells")
    line(ax, fl_, "#2c7bb6", "valley-floor cells", marker="s")
    ax.axhline(100 * L2_MAX_SHARE, color="#d7191c", ls="--", lw=1)
    ctrl = control()
    assert abs(ctrl["share_hillslope"] - CONTROL_HILLSLOPE_SHARE) < 5e-5, ctrl
    if ctrl:
        ax.axhline(100 * ctrl["share_hillslope"], color="#d7191c", ls=":", lw=1.2)
        ax.axhline(100 * ctrl["share_floor"], color="#2c7bb6", ls=":", lw=1.2)
    ax.set_ylabel("interior cells at the slope limit,\ninside the study area (% of their kind)")
    ax.set_title("cells at the slope limit (lower is better)")
    ax.set_xlabel("pass (0 = the lidar's network with the minimum-area rule)")
    ax.set_ylim(0, None)
    ax.legend(loc="best")
    for ax in axes.ravel():
        ax.grid(color="0.93", zorder=0)
        ax.set_xticks(k if not sp2 else np.append(k, sp2["pass"]))
    fig.suptitle("Does the nonlinear model's own network settle?", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    st = rec["status"]
    st_plain = {"settled": f"The run settled at pass {P[-1]['pass']}", "cycle": f"The run entered a cycle of period {rec.get('cycle_length')} at pass {P[-1]['pass']}",
                "max_passes": f"The run did not settle or cycle within {rec['max_passes']} passes",
                "solve_failed_after_retry": f"The run stopped at pass {sp2['pass'] if sp2 else P[-1]['pass'] + 1}, whose solve and its one retry both failed the acceptance rule; the last solved pass is pass {P[-1]['pass']}"
                }.get(st, f"The run stopped after pass {P[-1]['pass']} ({st})")
    last = P[-1]
    sp = next(q for q in P if q["pass"] == rec["scored_pass"])
    how = ("Each panel shows one quantity for every pass of the self-consistent run of the nonlinear split model. In a pass the model finds its channel heads on its own current surface, removes channel cells with a "
           "drainage area under the minimum of 693 m², and is solved again on that network. Pass 0 is the lidar's network with the same minimum-area rule. Filled markers are solves that converged; open markers are solves "
           "accepted with a flag (not converged, but with a relative residual of at most 1e-5 and a mass-balance error of at most 1e-4). Top right: the dashed line is the 0.5 % line under which the network counts as "
           "settled. A grey cross is the network of the pass at which the run stopped, found and counted but with no accepted solve (top panels only). Bottom right: red is hillslope cells and blue is valley-floor cells; the red dashed line is the 1 % pass mark for hillslope cells"
           + ("; the dotted lines are the control (the lidar's network without the minimum-area rule)." if ctrl else "."))
    what = (f"{st_plain}; the scored pass is pass {rec['scored_pass']}. Channel cells: {P[0]['n_mask']:,} at pass 0, {last['n_mask']:,} at the last solved pass" + (f", {sp2['n_mask']:,} on the network of the stopped pass ({100 * sp2['change']:.2f} % changed)" if sp2 else "") + f" (solved range {min(q['n_mask'] for q in P):,} to {max(q['n_mask'] for q in P):,}). "
            f"Share changed at the last solved pass: {100 * last['change']:.2f} %" + (f" (smallest {np.nanmin(ch):.2f} %)" if len(P) > 2 else "") + f". Misfit: {P[0]['mse_poly']:.1f} m² at pass 0, {sp['mse_poly']:.1f} m² at the scored pass "
            f"(range {min(q['mse_poly'] for q in P):.1f} to {max(q['mse_poly'] for q in P):.1f}). At the scored pass, inside the study area, {100 * sp['limit']['study_area']['share_hillslope']:.2f} % of interior hillslope cells and "
            f"{100 * sp['limit']['study_area']['share_floor']:.2f} % of interior valley-floor cells ({sp['limit']['study_area']['n_limit_floor']:,} cells) are at the slope limit"
            + (f"; the control has {100 * ctrl['share_hillslope']:.2f} % and {100 * ctrl['share_floor']:.2f} %" if ctrl else f"; the control has {100 * CONTROL_HILLSLOPE_SHARE:.2f} % of hillslope cells")
            + f". {int(flagged.sum())} of {len(P)} solves were accepted with a flag.")
    save(fig, "fig1_does_the_network_settle.png", how, what)


def fig2() -> None:
    sc = load_json(out_path("score", "score.json"))
    df = pd.read_parquet(out_path("score", "per_hollow.parquet"))
    rng = np.random.default_rng(32)
    piv = {m: g.set_index("pick_id").delta_m for m, g in df.groupby("model")}
    fig, ax = plt.subplots(figsize=(12.5, 0.75 * len(ORDER) + 2.0))
    y = np.arange(len(ORDER))[::-1].astype(float)
    lim = 300.0
    ax.axvspan(-TOL_M, TOL_M, color="#cfe8cf", zorder=0)
    ax.axvline(0, color="k", lw=0.8, zorder=1)
    for yi, k in zip(y, ORDER, strict=True):
        v = np.asarray(piv[k], dtype=float)
        v = v[np.isfinite(v)]
        colour = COL[RUN_NAME] if k == RUN_NAME else "#4d4d4d"
        ax.scatter(np.clip(v, -lim + 4, lim - 4), yi + 0.08 + rng.uniform(-0.13, 0.13, v.size), s=14, color=colour, alpha=0.75, edgecolors="k", linewidths=0.25, zorder=3)
        ax.plot([np.percentile(v, 25), np.percentile(v, 75)], [yi - 0.19] * 2, color=colour, lw=3.2, zorder=4, solid_capstyle="butt")
        ax.plot([np.median(v)] * 2, [yi - 0.26, yi - 0.12], color="k", lw=2, zorder=5)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT[k] for k in ORDER])
    ax.set_ylim(-0.6, len(ORDER) - 0.5)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("Δ = the model's channel start minus the real landscape's start in the same hollow (m)\n← the model starts lower          the model starts higher →   (the green band, within 10 m, is best)")
    ax.grid(axis="x", color="0.92", zorder=0)
    ax.legend(handles=[Line2D([], [], marker="o", color="#4d4d4d", ls="none", ms=6, label="rows from stored output (Addendum 29)"), Line2D([], [], marker="o", color=COL[RUN_NAME], ls="none", ms=6, label="the new row (this addendum)"),
                       Patch(color="#cfe8cf", label="within 10 m of the real landscape's start")], loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.22))
    ax.set_title("Where does each model start relative to the real landscape in the same hollow?")
    fig.tight_layout()
    md = sc["models"]
    rows = "; ".join(f"{sc['plain'][k]}: median {md[k]['delta']['median']:+.0f} m (middle half {md[k]['delta']['q25']:+.0f} to {md[k]['delta']['q75']:+.0f}), {md[k]['delta']['bands']['10']['within']} of {md[k]['delta']['n']} within 10 m, "
                     f"{md[k]['delta']['bands']['10']['above']} higher, {md[k]['delta']['bands']['10']['below']} lower" for k in ORDER)
    save(fig, "fig2_delta_vs_real_landscape.png",
         "One row per model, one dot per hollow: how far the model's channel start is from the start that the same rule finds on the real lidar in the same hollow, so that the rule's own error cancels. "
         "Positive (right) means the model starts higher up the hollow. The thick bar under each row of dots is the middle half and the black tick the median; the green band is within 10 m, which is best. "
         f"Every start uses the field threshold of 876 m² on both surfaces. The axis is linear; values beyond ±{lim:.0f} m are drawn at its edge. A start is measured as a flow length above the head line when the "
         "channel reaches up into the hollow and as a distance down the path otherwise, so Δ mixes the two where one start is above the line and the other below. The blue row is the nonlinear split model on the network "
         "of its scored pass, with the minimum-area rule.",
         f"{rows}. Hollows where either has no channel within 300 m are left out (the counts say how many remain).")


def fig3() -> None:
    from a23_figs import ROAD_GREY, hs_image
    from a24_common import load_box
    from a29c_steep_channel import floor_mask
    rec = loop_rec()
    k = rec["scored_pass"]
    dom = load_box()
    ny, nx = dom["shape"]
    domain, poly = dom["domain"], dom["poly"] & dom["domain"]
    n0 = dom["net_C"]
    floor = floor_mask(dom, n0)
    zm, zr, zc = np.load(out_path("loop", f"{RUN_NAME}_masks.npz")), np.load(out_path("loop", f"{RUN_NAME}_raw_masks.npz")), np.load(out_path("loop", f"{RUN_NAME}_clip.npz"))
    mask, raw = unpack(zm[f"it{k}"], (ny, nx)), unpack(zr[f"it{k}"], (ny, nx))
    clip = unpack(zc[f"clip_it{k}"], (ny, nx)) & unpack(zc[f"interior_it{k}"], (ny, nx))
    cut = raw & ~mask
    fig, ax = plt.subplots(figsize=(13.5, 13.5 * ny / nx + 0.6))
    ax.imshow(np.where(domain, hs_image(dom["Z"]), np.nan), cmap="gray", vmin=0, vmax=1, interpolation="nearest", zorder=1)
    rr, cc = np.nonzero((dom["road_dist"] <= 0.5) & domain)
    ax.scatter(cc, rr, s=0.15, color=ROAD_GREY, marker="s", linewidths=0, zorder=3)
    im = np.zeros((ny, nx, 4))
    im[clip & floor] = (0.12, 0.47, 0.71, 0.9)
    im[clip & ~floor] = (0.84, 0.10, 0.11, 0.9)
    ax.imshow(im, interpolation="nearest", zorder=4)
    for mk, colour, size, z in ((mask & n0, "#08306b", 0.25, 5), (mask & ~n0, "#00e5ff", 0.25, 5), (cut, "#ffe600", 1.6, 7)):
        rr, cc = np.nonzero(mk)
        ax.scatter(cc, rr, s=size, color=colour, marker="s", linewidths=0, zorder=z)
    ax.contour(poly.astype(float), levels=[0.5], colors="k", linewidths=1.6, zorder=6)
    ax.set_xlim(0, nx)
    ax.set_ylim(ny, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    x0b, yb = 0.03 * nx, 0.965 * ny
    ax.plot([x0b, x0b + 500], [yb, yb], color="k", lw=4, zorder=9)
    ax.text(x0b + 250, yb - 0.012 * ny, "500 m", ha="center", va="bottom", fontsize=11, zorder=9)
    ax.annotate("N", xy=(0.965 * nx, 0.03 * ny), xytext=(0.965 * nx, 0.10 * ny), ha="center", va="center", fontsize=13, fontweight="bold", arrowprops={"arrowstyle": "-|>", "color": "k", "lw": 2}, zorder=9)
    ax.set_title("Where are the self-consistent nonlinear model's channels and its cells at the slope limit?", fontsize=12)
    leg = [Patch(color=(0.84, 0.10, 0.11), label="at the slope limit: hillslope"), Patch(color=(0.12, 0.47, 0.71), label="at the slope limit: valley floor"),
           Line2D([], [], color="#08306b", lw=2, label="kept channel cells (also on the lidar's network)"), Line2D([], [], color="#00e5ff", lw=2, label="gained channel cells (not on the lidar's network)"),
           Line2D([], [], color="#ffe600", lw=3, label="removed by the minimum-area rule (hillslope in the solve)"), Line2D([], [], color="k", lw=1.6, label="M&D study area"), Line2D([], [], color=ROAD_GREY, lw=1.5, label="roads (TIGER)")]
    fig.legend(handles=leg, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    q = next(p for p in rec["passes"] if p["pass"] == k)
    ls, ld = q["limit"]["study_area"], q["limit"]["domain"]
    how = ("The Addendum 23 domain on the 1 m lidar hillshade (light from the upper left, north up); the black line is the M&D study area. The channel network is the one the nonlinear split model was solved on at its scored "
           f"pass (pass {k}): found by the head rule on the model's own previous surface, traced down the lidar's flow paths, less the cells with a drainage area under 693 m² (yellow, hillslope in the solve). Dark blue: "
           "channel cells also on the lidar's network. Cyan: channel cells the model gained. Red: interior hillslope cells held at the slope limit. Blue: the same on a valley floor (12 m slope under 0.10, joined to a "
           "channel of the lidar's network). Fewer red cells is better. Compare with Figure 1 of the 1840 report (the trimmed first-pass network).")
    what = (f"Network: {q['n_mask']:,} channel cells, {q['n_kept']:,} kept and {q['n_gained']:,} gained; {q['n_lost']:,} cells of the lidar's network are not in it; {q['n_removed_min_area']:,} cells removed by the minimum-area rule "
            f"({q['n_removed_min_area_study_area']:,} inside the study area). The solve {VERDICT_PLAIN.get(q['verdict'], q['verdict'])}. Cells at the limit inside the study area: {ls['n_limit']:,} ({ls['share_all']:.2%} of interior cells), "
            f"of them {ls['n_limit_hillslope']:,} hillslope ({ls['share_hillslope']:.2%} of interior hillslope cells) and {ls['n_limit_floor']:,} valley floor ({ls['share_floor']:.2%} of interior floor cells). Whole domain: "
            f"{ld['n_limit']:,} ({ld['share_all']:.2%}), of them {ld['n_limit_hillslope']:,} hillslope ({ld['share_hillslope']:.2%}) and {ld['n_limit_floor']:,} valley floor ({ld['share_floor']:.2%}).")
    fig.text(0.01, -0.005, f"How to read: {how}\nWhat it shows: {what}", ha="left", va="top", fontsize=9, wrap=True, transform=fig.transFigure)
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, "fig3_channels_and_limit_cells.png")
    for dpi in (170, 130, 100):
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        if os.path.getsize(path) <= 5_000_000:
            break
    plt.close(fig)
    CAPTIONS["fig3_channels_and_limit_cells.png"] = {"how": how, "what": what}


def fig4() -> None:
    from a27_common import table1
    pts = pd.read_parquet(out_path("score", "points.parquet"))
    bands = load_json(out_path("score", "bands.json"))
    lo1, hi1 = bands["table1_band"]
    lo2, hi2 = bands["centred_band"]
    t1 = table1()
    rows = ["heads", "OBS", "AD1", "SCF", "NL1", RUN_NAME]
    s_flat = 0.005
    okS = pts.S[pts.S >= s_flat]
    x_lo = min(0.03, float(min(okS.min(), t1["tan"].min())) * 0.8)
    x_hi = max(1.2, float(max(okS.max(), t1["tan"].max())) * 1.2)
    y_lo = min(100.0, float(np.nanmin(pts.A)) * 0.8)
    y_hi = max(float(np.nanmax(pts.A)), float(t1["A"].max())) * 1.5
    xs = np.geomspace(x_lo, x_hi, 100)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10.2), sharex=True, sharey=True)
    hq = pts[pts.row == "heads"]
    edge_note = []
    for ax, code in zip(axes.ravel(), rows, strict=True):
        ax.fill_between(xs, lo1 / xs ** 2, hi1 / xs ** 2, color="0.85", zorder=1, lw=0)
        for c_ in (lo1, hi1):
            ax.plot(xs, c_ / xs ** 2, color="0.35", lw=1.1, zorder=2)
        ax.scatter(t1["tan"], t1["A"], s=14, color="0.45", edgecolors="none", zorder=3)
        hx = np.where(hq.S >= s_flat, hq.S, x_lo * 1.08)
        ax.scatter(hx, hq.A, s=34, facecolors="none", edgecolors=HEAD_C, linewidths=1.2, zorder=4)
        if code != "heads":
            q = pts[(pts.row == code) & pts.has_start]
            z = q.S < s_flat
            ax.scatter(q.S[~z], q.A[~z], s=22, color=COL[code], edgecolors="k", linewidths=0.4, zorder=5)
            if z.any():
                ax.scatter(np.full(int(z.sum()), x_lo * 1.08), q.A[z], s=26, marker="<", color=COL[code], edgecolors="k", linewidths=0.4, zorder=5, clip_on=False)
                edge_note.append(f"{PANEL[code].replace(chr(10), ' ')} {int(z.sum())}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.grid(color="0.93", zorder=0)
        ax.set_title(PANEL[code] + (" (new)" if code == RUN_NAME else ""))
    for ax in axes[1, :]:
        ax.set_xlabel("local slope (m/m; logarithmic axis)")
    for ax in axes[:, 0]:
        ax.set_ylabel("drainage area (m²; logarithmic axis)")
    leg = [Line2D([], [], marker="o", color="0.45", ls="none", ms=5, label="M&D (1989) Table 1, 63 field heads"), Line2D([], [], color="0.35", lw=1.1, label="M&D's band: constant area × slope² at Table 1's 5th and 95th percentiles"),
           Line2D([], [], marker="o", markerfacecolor="none", markeredgecolor=HEAD_C, markeredgewidth=1.2, ls="none", ms=7, label="the 67 mapped heads, on our lidar measurement"),
           Line2D([], [], marker="o", color="0.3", markeredgecolor="k", ls="none", ms=6, label="the panel's model: its channel start in each of the 67 hollows (filled, coloured)")]
    fig.suptitle("Do the nonlinear model's heads fall where the field heads do?", y=0.995)
    fig.tight_layout(rect=(0, 0.06, 1, 0.98))
    fig.legend(handles=leg, loc="lower center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 0.0))
    R = bands["rows"]
    how = ("Each panel plots drainage area (up) against local slope (across) at channel heads, as M&D's (1992) Fig. 4 does; both axes are logarithmic. The same background is in every panel: grey dots are the 63 field heads of "
           "M&D's (1989) Table 1; the grey band between the two lines is the range they define (lines of constant area × slope² through Table 1's 5th and 95th percentiles); orange open circles are the 67 mapped heads read on "
           "the 12 m lidar blocks. Filled coloured dots are the panel's own channel starts, one per hollow, read the same way on the lidar. Our lidar measurement reads lower than M&D's field measurement at the same heads "
           f"(median area × slope² {bands['median_heads']:,.0f} against {bands['median_table1']:,.0f} m²), so the orange circles show where a correct head plots on our measurement. A model whose dots fall among the orange "
           "circles starts its channels where the field heads are, which is better; dots below and to the left of them are starts with too little area for their slope (too far upslope). The last panel is the new model, "
           "on the network of its scored pass; the other panels are Addendum 31's, unchanged."
           + (f" Starts on a flat of the filled surface (slope under 0.005) are drawn as triangles at the left edge ({'; '.join(edge_note)})." if edge_note else ""))
    what = (f"Inside M&D's Table 1 band ({lo1:,.0f} to {hi1:,.0f} m²): " + "; ".join(f"{PANEL[c].replace(chr(10), ' ')} {R[c]['table1']['inside']} of 67 ({R[c]['table1']['below']} below, {R[c]['table1']['above']} above)" for c in rows)
            + f". Inside the band of the same width centred on the mapped heads' median ({lo2:,.0f} to {hi2:,.0f} m²): "
            + "; ".join(f"{PANEL[c].replace(chr(10), ' ')} {R[c]['centred']['inside']} ({R[c]['centred']['below']} below, {R[c]['centred']['above']} above)" for c in rows) + ".")
    save(fig, "fig4_area_slope.png", how, what)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", type=int, nargs="*", default=[1, 2, 3, 4])
    a = p.parse_args()
    figs = {1: fig1, 2: fig2, 3: fig3, 4: fig4}
    cap_path = out_path("post", "captions.json")
    if os.path.exists(cap_path):
        CAPTIONS.update(load_json(cap_path))
    for i in a.only:
        figs[i]()
        print(f"figure {i} done", flush=True)
    dump(CAPTIONS, cap_path)


if __name__ == "__main__":
    main()
