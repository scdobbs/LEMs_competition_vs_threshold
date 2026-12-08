#!/usr/bin/env python3
"""Addendum 34 follow-up (K and D recovery): the one figure and the one table, from <A34B run>/measures.json (a34b_measure.py).
Title a question; captions "How to read" / "What it shows"; numbers in the caption, not on the plot; the better direction said.
Writes reports/v2/figures/a34b/fig1_K_D_recovery.png and <A34B run>/post/{captions.json, table.md}.
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a23_common import dump, load_json  # noqa: E402
from a34_common import D2_TARGETS, REPO  # noqa: E402
from a34b_measure import run_dir  # noqa: E402

FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a34b")
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8.5, "figure.titlesize": 12})
NL_C, LS_C, AD_C, FIELD_A, FIELD_B = "#b2182b", "#2166ac", "#d95f02", "#1b7837", "#762a83"
# panel 3 shows surfaces whose two ratios to the lidar are inside these; the rest are named in the caption
P3_X_RANGE, P3_Y_RANGE = (0.2, 8.0), (0.0, 3.0)


def sig(x: float, n: int = 3) -> str:
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.{n}g}"


def main() -> None:
    M = load_json(os.path.join(run_dir(), "measures.json"))
    per = M["per_surface"]
    lid = per["lidar"]
    cm = M["crest_match"]
    lad = sorted((q for q in per.values() if q.get("ladder")), key=lambda q: q["D"])
    ad = sorted((q for k, q in per.items() if q["model"] == "AD" and q.get("K_fitted")), key=lambda q: q["dx"])
    ls, lsf, adf, nl26, nlk = per.get("LS_fit"), per.get("LS_field"), per.get("AD_field"), per.get("NL_a26"), per.get("NL_Kcheck")

    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(16.5, 5.0))

    # ---- panel 1: K / K0
    cats: list[tuple[str, dict, str, str]] = []
    if ls:
        cats.append(("linear\nsplit\n(1 m)", ls, LS_C, "s"))
    if nlk:
        cats.append(("nonlinear\nsplit\n(1 m)", nlk, NL_C, "^"))
    for q in ad:
        cats.append((f"AD\n\n({q['dx']} m)", q, AD_C, "D"))
    xs = np.arange(len(cats))
    ia = [i for i, c in enumerate(cats) if c[1]["model"] == "AD"]
    ax.plot(ia, [cats[i][1]["K_over_K0"] for i in ia], color=AD_C, lw=1.6, zorder=3)
    for i, (_lab, q, c, mk) in enumerate(cats):
        ax.plot(i, q["K_over_K0"], marker=mk, color=c, ms=8, ls="none", mec="w", mew=1.0, zorder=4)
    ax.axhline(1.0, color="k", lw=1.2, zorder=2)
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10])
    ax.set_yticklabels(["0.5", "1", "2", "5", "10"])
    ax.set_ylim(0.5, 12)
    ax.set_xticks(xs)
    ax.set_xticklabels([c[0] for c in cats])
    ax.set_xlim(-0.6, len(cats) - 0.4)
    ax.set_xlabel("model (grid spacing of the fit)")
    ax.set_ylabel("fitted K ÷ K₀ (logarithmic axis); closer to 1 is better")
    ax.set_title("K: fitted against the channel-profile value")
    ax.grid(color="0.92", zorder=0)

    # ---- panel 2: crest ratio against D
    D = np.array([q["D"] for q in lad])
    r = np.array([q["crest_ratio"] for q in lad])
    bx.plot(D, r, "o-", color=NL_C, lw=1.8, ms=6, zorder=5)
    bx.axhline(1.0, color="k", lw=1.2, zorder=2)
    bx.axvline(D2_TARGETS["a"], color=FIELD_A, lw=1.4, zorder=1)
    bx.axvline(D2_TARGETS["b"], color=FIELD_B, lw=1.4, zorder=1)
    if "D_crest" in cm:
        bx.axvline(cm["D_crest"], color=NL_C, lw=1.4, ls="--", zorder=3)
    if ls:
        bx.plot(ls["D"], ls["crest_ratio"], marker="s", color=LS_C, ms=8, ls="none", mec="w", mew=1.0, zorder=6)
    for q in ad:
        bx.plot(q["D"], q["crest_ratio"], marker="D", color=AD_C, ms=7, ls="none", mec="w", mew=1.0, zorder=6)
        bx.annotate(f"{q['dx']} m", (q["D"], q["crest_ratio"]), xytext={1: (7, -2), 2: (7, -2), 4: (-4, 8), 8: (4, -13)}.get(q["dx"], (6, 2)), textcoords="offset points", fontsize=7.5, color="0.2")
    bx.set_xscale("log")
    bx.set_yscale("log")
    allr = [*r.tolist(), *(q["crest_ratio"] for q in ad), *([ls["crest_ratio"]] if ls else [])]
    lo, hi = min(min(allr), 1.0), max(max(allr), 1.0)
    bx.set_ylim(lo / 1.25, hi * 1.25)
    yt = [t for t in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if lo / 1.25 <= t <= hi * 1.25]
    bx.set_yticks(yt)
    bx.set_yticklabels([f"{t:g}" for t in yt])
    bx.minorticks_off()
    xt = [0.001, 0.002, 0.005, 0.01, 0.02]
    bx.set_xticks(xt)
    bx.set_xticklabels([f"{t:g}" for t in xt])
    bx.set_xlabel("D of the surface (m²/yr, logarithmic axis)")
    bx.set_ylabel("crest curvature on the model's own crests ÷ the lidar's\n(logarithmic axis); closer to 1 is better")
    bx.set_title("D: do the model's crests match the lidar's?")
    bx.grid(color="0.92", zorder=0)

    # ---- panel 3: gradient against crest curvature
    cl, gl = lid["crest_curvature"], lid["gradient"]
    cx.add_patch(Rectangle((lid["crest_ci68"][0], lid["gradient_p16"]), lid["crest_ci68"][1] - lid["crest_ci68"][0], lid["gradient_p84"] - lid["gradient_p16"],
                           facecolor="0.85", edgecolor="k", lw=0.9, zorder=1))
    cx.plot(cl, gl, marker="*", color="k", ms=15, ls="none", zorder=7)
    shown: list[str] = []
    off: list[str] = []

    def put(q: dict | None, c: str, mk: str, filled: bool = True, ms: float = 7.5) -> None:
        if q is None:
            return
        if not (P3_X_RANGE[0] <= q["crest_ratio"] <= P3_X_RANGE[1] and P3_Y_RANGE[0] <= q["gradient_ratio"] <= P3_Y_RANGE[1]):
            off.append(f"{q['plain']} (crests {sig(q['crest_ratio'])} ×, gradient {sig(q['gradient_ratio'])} × the lidar's)")
            return
        cx.plot(q["crest_curvature"], q["gradient"], marker=mk, color=c, mfc=c if filled else "w", ms=ms, ls="none", mec="w" if filled else c, mew=1.0 if filled else 1.5, zorder=5)
        shown.append(q["plain"])

    cx.plot([q["crest_curvature"] for q in lad], [q["gradient"] for q in lad], color=NL_C, lw=1.2, zorder=3)
    for q in lad:
        put(q, NL_C, "o", ms=6)
    put(nl26, NL_C, "o", filled=False)
    put(nlk, NL_C, "^")
    put(ls, LS_C, "s")
    put(lsf, LS_C, "s", filled=False)
    cx.plot([q["crest_curvature"] for q in ad], [q["gradient"] for q in ad], color=AD_C, lw=1.2, zorder=3)
    for q in ad:
        put(q, AD_C, "D")
    put(adf, AD_C, "D", filled=False)
    cx.set_xscale("log")
    xt3 = [0.003, 0.005, 0.01, 0.02, 0.05]
    cx.set_xticks(xt3)
    cx.set_xticklabels([f"{t:g}" for t in xt3])
    cx.minorticks_off()
    cx.set_xlabel("crest curvature on the surface's own crests (1/m, logarithmic axis)")
    cx.set_ylabel("hillslope gradient on the surface's own hillslopes (median)")
    cx.set_title("crests and slopes together; inside the box is better")
    cx.grid(color="0.92", zorder=0)

    leg = [Line2D([], [], marker="*", color="k", ms=12, ls="none", label="real landscape (lidar); grey box: its 68 % intervals"),
           Line2D([], [], marker="o", color=NL_C, ms=6, lw=1.6, label="nonlinear split model, D stepped (K₀ held, S_c by the 1 % rule)"),
           Line2D([], [], marker="o", color=NL_C, mfc="w", ms=7, ls="none", mew=1.5, label="nonlinear split model, the Addendum 26 fit (D 0.0025)"),
           Line2D([], [], marker="^", color=NL_C, ms=7, ls="none", label="nonlinear split model, K fitted (D 0.003)"),
           Line2D([], [], marker="s", color=LS_C, ms=7, ls="none", label="linear split model, K and D fitted"),
           Line2D([], [], marker="s", color=LS_C, mfc="w", ms=7, ls="none", mew=1.5, label="linear split model, Heimsath's D, nothing fitted"),
           Line2D([], [], marker="D", color=AD_C, ms=6.5, lw=1.6, label="AD model, K and D fitted, grids of 1, 2, 4 and 8 m"),
           Line2D([], [], marker="D", color=AD_C, mfc="w", ms=6.5, ls="none", mew=1.5, label="AD model, Heimsath's D, nothing fitted"),
           Line2D([], [], color="k", lw=1.2, label="left and middle: 1, the value to recover"),
           Line2D([], [], color=FIELD_A, lw=1.4, label="middle: Heimsath's D, 0.0025 m²/yr"),
           Line2D([], [], color=FIELD_B, lw=1.4, label="middle: Heimsath's D scaled to the channel rate, 0.0046 m²/yr"),
           Line2D([], [], color=NL_C, lw=1.4, ls="--", label="middle: the D at which the nonlinear model's crests match the lidar's")]
    leg = [h for h in leg if not (("Heimsath's D, nothing fitted" in h.get_label()) and not any(h.get_label().startswith(s.split(",")[0].lower()) and "Heimsath" in s for s in shown))]
    fig.legend(handles=leg, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04), frameon=False)
    fig.suptitle("Does each model recover the field K and D?", y=1.0)
    fig.tight_layout(rect=(0, 0.17, 1, 0.98))

    # ---- captions
    kq = "; ".join(f"{q['plain']}: {sig(q['K_over_K0'])}" + (f" ({sig(q['K_over_K0_this_grid'])} against the K₀ of its own grid)" if q.get("K_over_K0_this_grid") else "") for _l, q, _c, _m in cats)
    if "D_crest" in cm:
        c0 = cm["crossings"][0]
        dc = (f"The ratio crosses 1 between D = {c0['between'][0]:g} ({c0['ratios'][0]:.2f}) and {c0['between'][1]:g} ({c0['ratios'][1]:.2f}): the crests match at D = {cm['D_crest']:.4f} m²/yr, "
              f"which is D/U = {cm['D_crest_over_U_m']:.0f} m at 65 m/Myr and D = {cm['D_at_35']:.4f} m²/yr at 35 m/Myr."
              + (f" It crosses 1 {len(cm['crossings'])} times on the ladder; this is the first." if len(cm["crossings"]) > 1 else ""))
    else:
        dc = f"The ratio never reaches 1 on the ladder; the closest is {cm['closest']['ratio']:.2f} at D = {cm['closest']['D']:g}."
    what = (f"Left, fitted K ÷ K₀: {kq}. Middle, crest ratio of the nonlinear model by D: " + ", ".join(f"{q['D']:g}: {q['crest_ratio']:.2f}" for q in lad) + ". " + dc
            + (f" Linear split model fitted (D {sig(ls['D'])}): {sig(ls['crest_ratio'])}." if ls else "") + " AD model fitted: "
            + ", ".join(f"{q['dx']} m (D {sig(q['D'])}): {sig(q['crest_ratio'])}" for q in ad)
            + f". Right: the lidar's crest curvature is {cl:.5f} 1/m (68 % {lid['crest_ci68'][0]:.5f} to {lid['crest_ci68'][1]:.5f}) and its median hillslope gradient {gl:.3f} "
            f"(68 % of cells between {lid['gradient_p16']:.3f} and {lid['gradient_p84']:.3f}). Every surface's two values are in the report's table."
            + (" Not drawn on the right because they fall outside its axes: " + "; ".join(off) + "." if off else ""))
    how = ("Every measure is taken on the surface's own crests and its own hillslopes, not at the lidar's crest pixels. Red: the nonlinear split model; blue: the linear split model; orange: the AD model; "
           "filled markers have the parameter fitted or stepped, open markers are single surfaces named in the legend. Left: the fitted channel coefficient K divided by K₀, the value read from the "
           "lidar's channel profiles; the black line is 1 and closer to it is better; the axis is logarithmic; the AD model is shown at each grid spacing it was fitted on, joined by a line. Middle: the "
           "curvature of the model's own ridge crests divided by the lidar's, against the surface's D; both axes are logarithmic; the black line is 1 (the model's crests are as sharp as the real ones), "
           "above it the model's crests are too sharp and below it too round; the red line joins the nonlinear model's surfaces as D is stepped, and the dashed red line is where it crosses 1; green "
           "and purple mark the two values the field D could take; the small labels on the AD points are grid spacings. Right: the median hillslope gradient (up) against the crest curvature (across, "
           "logarithmic) of each surface; the star is the real landscape and the grey box spans its 68 % intervals (across: the uncertainty of the crest median; up: the middle 68 % of hillslope cells); "
           "a surface inside the box has both the real crests and the real slopes.")
    os.makedirs(FIG_DIR, exist_ok=True)
    name = "fig1_K_D_recovery.png"
    fig.text(0.01, -0.05, f"How to read: {how}\nWhat it shows: {what}", ha="left", va="top", fontsize=8.5, wrap=True, transform=fig.transFigure)
    fig.savefig(os.path.join(FIG_DIR, name), dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    os.makedirs(os.path.join(run_dir(), "post"), exist_ok=True)
    dump({name: {"how": how, "what": what}}, os.path.join(run_dir(), "post", "captions.json"))

    # ---- the table
    order = ["lidar", *[k for k, q in per.items() if q["model"] == "AD"], *[k for k, q in per.items() if q["model"] == "linear split"],
             *[k for k, q in per.items() if q["model"] == "nonlinear"], *[k for k, q in per.items() if q["model"] == "control"]]
    rows = ["| surface | K ÷ K₀ | D (m²/yr) | crest curvature, own crests (1/m) | 68 % interval | ÷ the lidar's | hillslope gradient (median) | middle 68 % of cells | ÷ the lidar's | crest cells |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for k in order:
        q = per[k]
        if q["model"] in ("lidar", "control"):
            kk, dd = "", ""
        else:
            kk = f"{sig(q['K_over_K0'])} (fitted)" if q.get("K_fitted") else "1 (held)"
            dd = f"{q['D']:.4g}"
        ci = f"{q['crest_ci68'][0]:.5f} to {q['crest_ci68'][1]:.5f}" if q.get("crest_ci68") else "none (too few crest cells)"
        rows.append(f"| {q['plain']} | {kk} | {dd} | {sig(q['crest_curvature'], 4) if q['crest_curvature'] >= 1 else format(q['crest_curvature'], '.5f')} | {ci} | {sig(q['crest_ratio']) if q['crest_ratio'] >= 100 else format(q['crest_ratio'], '.2f')} | {q['gradient']:.3f} | "
                    f"{q['gradient_p16']:.3f} to {q['gradient_p84']:.3f} | {q['gradient_ratio']:.2f} | {q['n_crest']:,} |")
    open(os.path.join(run_dir(), "post", "table.md"), "w").write("\n".join(rows) + "\n")
    print("\n".join(rows))
    print("figure written; shown on the right:", len(shown), "; off its axes:", off)


if __name__ == "__main__":
    main()
