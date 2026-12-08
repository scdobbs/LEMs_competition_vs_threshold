#!/usr/bin/env python3
"""Addendum 34 scorecard (a34c): the two figures and the table of ratios, from the a34b measures file and <A34C run>/extras.json
(a34c_measure.py). No solve. Titles are questions; captions "How to read" / "What it shows".

Figure 1, the scorecard: one row per model, three ratios per row on one logarithmic axis (K / K0, crest sharpness / the lidar's,
hillslope gradient / the lidar's), each in its own lane of the row with a shaded bar for the field's own range:
  - K: the 95 % interval of the channel-profile steepness k_s (Addendum 23, basin bootstrap), as K0 = U / k_s; U's own uncertainty
    is not in it.
  - crest and gradient: the lidar's 10th to 90th percentile divided by its median (a34c_measure.py).
Markers are hollow where the parameter behind the ratio was held and not fitted: K for the K marker, D for the crest and gradient
markers. A value off the axis is an arrow at the edge with the value beside it.
Figure 2: crest sharpness / the lidar's against D / U for the nonlinear ladder.
Writes reports/v2/figures/a34c/ and <A34C run>/post/{captions.json, table.md}.
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a23_common import RESULTS_ROOT, a23_run_dir, dump, load_json  # noqa: E402
from a34_common import D_FIELD, REPO, U_CHANNEL, U_RIDGE  # noqa: E402
from a34c_measure import A34B_RUN, run_dir  # noqa: E402

FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a34c")
plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5, "legend.fontsize": 9, "figure.titlesize": 12.5})
K_C, CREST_C, GRAD_C = "#2166ac", "#b2182b", "#d95f02"
XLIM = (0.2, 10.0)
K_FALLBACK = (0.8, 1.25)
CAPTIONS: dict[str, dict[str, str]] = {}


def num(x: float) -> str:
    return f"{x:,.0f}" if abs(x) >= 100 else (f"{x:.1f}" if abs(x) >= 10 else f"{x:.2f}")


def save(fig, name: str, how: str, what: str, y: float = -0.02) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.text(0.01, y, f"How to read: {how}\nWhat it shows: {what}", ha="left", va="top", fontsize=8.5, wrap=True, transform=fig.transFigure)
    fig.savefig(os.path.join(FIG_DIR, name), dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    CAPTIONS[name] = {"how": how, "what": what}


def main() -> None:
    M = load_json(os.path.join(RESULTS_ROOT, A34B_RUN, "measures.json"))
    X = load_json(os.path.join(run_dir(), "extras.json"))
    per = M["per_surface"]
    sp = X["lidar_spread"]
    missing: list[str] = []

    # ---- the K band: the channel-profile uncertainty if stored
    meas = load_json(os.path.join(a23_run_dir(), "domain", "domain.json"))["measured"]["ks_1000"]
    if "ks_ci95" in meas:
        ks = meas["ks"]
        k_band = (ks / meas["ks_ci95"][1], ks / meas["ks_ci95"][0])
        k_band68 = (ks / meas["ks_ci68"][1], ks / meas["ks_ci68"][0])
        k_src = "the 95 % interval of the channel-profile steepness k_s (basin bootstrap, Addendum 23)"
    else:
        k_band, k_band68, k_src = K_FALLBACK, None, "0.8 to 1.25 (no stored uncertainty)"
    bands = {"K": k_band, "crest": (sp["crest_cells"]["p10_over_median"], sp["crest_cells"]["p90_over_median"]),
             "gradient": (sp["gradient_cells"]["p10_over_median"], sp["gradient_cells"]["p90_over_median"])}

    # ---- the rows
    spec = [("AD_1m", "AD model, fitted at 1 m", True), ("AD_8m", "AD model, fitted at 8 m", True), ("AD_field", "AD model, Heimsath's D", False),
            ("LS_fit", "Linear split model, fitted", True), ("LS_scaled", "Linear split model, Heimsath's D\nscaled to 65 m/Myr", False),
            ("NL_a26", "Nonlinear split model\n(the Addendum 26 fit)", False), ("NL_D0.0040", "Nonlinear split model", False),
            ("NL_D0.0050", "Nonlinear split model", False)]
    rows = []
    for key, name, d_fitted in spec:
        q = X["LS_scaled"] if key == "LS_scaled" else per.get(key)
        if q is None:
            missing.append(name.replace("\n", " "))
            continue
        rows.append({"key": key, "name": name, "q": q, "D_fitted": d_fitted})
    for r in rows:
        r["full"] = r["name"].replace("\n", " ") + (f", D {r['q']['D']:g}" if r["key"].startswith("NL_") else "")
    n = len(rows)

    fig, ax = plt.subplots(figsize=(11.5, 0.78 * n + 1.6))
    lanes = (("K", "K_over_K0", K_C, "s", 0.26), ("crest", "crest_ratio", CREST_C, "o", 0.0), ("gradient", "gradient_ratio", GRAD_C, "^", -0.26))
    notes: list[str] = []
    for i, r in enumerate(rows):
        y0 = n - 1 - i
        if i % 2 == 0:
            ax.axhspan(y0 - 0.5, y0 + 0.5, color="0.965", zorder=0)
        q = r["q"]
        for lane, field, col, mk, dy in lanes:
            y = y0 + dy
            lo, hi = bands[lane]
            ax.add_patch(Rectangle((max(lo, XLIM[0]), y - 0.1), min(hi, XLIM[1]) - max(lo, XLIM[0]), 0.2, facecolor=col, alpha=0.22, edgecolor="none", zorder=1))
            v = q.get(field)
            if v is None:
                notes.append(f"{r['name']}: no {lane} ratio")
                continue
            fitted = q.get("K_fitted", False) if lane == "K" else r["D_fitted"]
            if v > XLIM[1] or v < XLIM[0]:
                high = v > XLIM[1]
                xe = XLIM[1] / 1.03 if high else XLIM[0] * 1.03
                ax.annotate("", xy=(xe, y), xytext=(xe / 1.22 if high else xe * 1.22, y), arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.8}, zorder=5)
                ax.text(xe / 1.26 if high else xe * 1.26, y, num(v), ha="right" if high else "left", va="center", fontsize=8.5, color="0.15", zorder=5)
            else:
                ax.plot(v, y, marker=mk, color=col, mfc=col if fitted else "w", mec=col, mew=1.6, ms=8.5, ls="none", zorder=4)
    ax.axvline(1.0, color="k", lw=1.2, zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(*XLIM)
    xt = [0.2, 0.5, 1, 2, 5, 10]
    ax.set_xticks(xt)
    ax.set_xticklabels([f"{t:g}" for t in xt])
    ax.minorticks_off()
    ax.set_ylim(-0.55, n - 0.45)
    ax.set_yticks([n - 1 - i for i in range(n)])
    ax.set_yticklabels([f"{r['name']}\nD {r['q']['D']:.2g} m²/yr, D/U {r['q']['D'] / U_CHANNEL:.0f} m" for r in rows], fontsize=8.8)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("model value ÷ field value (logarithmic axis); 1 is a match")
    ax.grid(axis="x", color="0.88", zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    leg = [Line2D([], [], marker="s", color=K_C, ms=8, ls="none", label="K ÷ K₀ (channel coefficient)"),
           Line2D([], [], marker="o", color=CREST_C, ms=8, ls="none", label="crest sharpness ÷ the lidar's"),
           Line2D([], [], marker="^", color=GRAD_C, ms=8, ls="none", label="hillslope gradient ÷ the lidar's"),
           Line2D([], [], marker="o", color="0.3", mfc="w", mew=1.6, ms=8, ls="none", label="hollow: the parameter was held, not fitted"),
           Patch(facecolor="0.5", alpha=0.3, label="shaded bar: the field's own range for that ratio"),
           Line2D([], [], marker=">", color="0.3", ms=7, lw=1.6, label="arrow: off the axis, value beside it")]
    fig.legend(handles=leg, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.suptitle("Which model gets K, crest shape and slope right at once?", y=0.995)
    fig.tight_layout(rect=(0, 0.1, 1, 0.98))

    wide = [f"{nm} ({lo:.2f} to {hi:.2f})" for nm, (lo, hi) in (("crest sharpness", bands["crest"]), ("hillslope gradient", bands["gradient"]), ("K", bands["K"])) if lo < 0.5 or hi > 2]
    vals = "; ".join(f"{r['full']} (D {r['q']['D']:.2g}, D/U {r['q']['D'] / U_CHANNEL:.0f} m): K {num(r['q']['K_over_K0'])}{'' if r['q'].get('K_fitted') else ' (held)'}, "
                     f"crest {num(r['q']['crest_ratio'])}, gradient {num(r['q']['gradient_ratio'])}" for r in rows)
    inside = [r["full"] for r in rows if all(bands[ln][0] <= r["q"][f] <= bands[ln][1] for ln, f, *_ in lanes)]
    adf = per.get("AD_field")
    how = ("One row per model, labelled with its D and the D/U that implies at 65 m/Myr. Each row has three markers on one logarithmic axis, each the model's value divided by the field's, so 1 (the black "
           "line) is a match and a marker to the right is too high. Blue square: the channel coefficient K over K₀, the value read from the lidar's channel profiles. Red circle: crest sharpness, the "
           "curvature of the model's own ridge crests over the lidar's. Orange triangle: the median hillslope gradient on the model's own hillslopes over the lidar's. A filled marker means the parameter "
           "behind it was fitted (K for the square; D for the circle and the triangle); a hollow marker means it was held at the stated value. The shaded bar behind each marker is the field's own range for "
           f"that ratio: for K, {k_src}; for crest sharpness and gradient, the lidar's 10th to 90th percentile divided by its median, over crest cells and over hillslope cells. A marker inside its bar "
           "is within the real landscape's own variation by that measure. An arrow at the edge is a value off the axis, with the value beside it.")
    what = (f"The field's own ranges: K {bands['K'][0]:.2f} to {bands['K'][1]:.2f}; crest sharpness {bands['crest'][0]:.2f} to {bands['crest'][1]:.2f}; hillslope gradient "
            f"{bands['gradient'][0]:.2f} to {bands['gradient'][1]:.2f}. " + (("Wider than 0.5 to 2, and drawn as measured: " + "; ".join(wide) + ". ") if wide else "None is wider than 0.5 to 2. ")
            + "By row: " + vals + ". " + ("All three markers inside their bars: " + ", ".join(inside) + ". " if inside else "No row has all three markers inside their bars. ")
            + (f"The AD model with Heimsath's D has only {adf['n_crest']} crest cells, so its crest value is not a measurement of a crest. " if adf and adf["n_crest"] < 50 else "")
            + ("Left out because not stored: " + "; ".join(missing) + ". " if missing else "") + ("Missing ratios: " + "; ".join(notes) + "." if notes else "Every row has all three ratios."))
    save(fig, "fig1_scorecard.png", how, what, y=0.0)

    # ---- figure 2
    lad = sorted((q for q in per.values() if q.get("ladder")), key=lambda q: q["D"])
    du = np.array([q["D"] / U_CHANNEL for q in lad])
    rr = np.array([q["crest_ratio"] for q in lad])
    cm = M["crest_match"]
    heim = D_FIELD / U_RIDGE
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(du, rr, "o-", color=CREST_C, lw=1.8, ms=6, zorder=4, label="nonlinear split model, D stepped")
    ax.axhline(1.0, color="k", lw=1.2, zorder=2)
    ax.axvline(heim, color="#1b7837", lw=1.6, zorder=3, label="Heimsath (0.0025 m²/yr at 35 m/Myr)")
    if "D_crest" in cm:
        xc = cm["D_crest_over_U_m"]
        ax.plot(xc, 1.0, marker="X", color="k", ms=11, ls="none", zorder=6, label="where the model's crests match the lidar's")
        ax.annotate(f"D/U = {xc:.0f} m", (xc, 1.0), xytext=(10, 10), textcoords="offset points", ha="left", fontsize=9.5)
    ax.set_yscale("log")
    yt = [0.5, 1, 2, 3]
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{t:g}" for t in yt])
    ax.minorticks_off()
    ax.set_ylim(0.38, 3.3)
    ax.set_xlim(0, 165)
    ax.set_xlabel("D/U of the model (m): D divided by 65 m/Myr")
    ax.set_ylabel("crest sharpness ÷ the lidar's\n(logarithmic axis); 1 is a match")
    ax.set_title("Does the model's D/U match Heimsath's?")
    ax.grid(color="0.92", zorder=0)
    ax.legend(loc="lower left", frameon=True, framealpha=0.95)
    fig.tight_layout()
    cross = (f"The model's crests match the lidar's at D/U = {cm['D_crest_over_U_m']:.0f} m, between the runs at {cm['crossings'][0]['between'][0] / U_CHANNEL:.0f} m (ratio "
             f"{cm['crossings'][0]['ratios'][0]:.2f}) and {cm['crossings'][0]['between'][1] / U_CHANNEL:.0f} m ({cm['crossings'][0]['ratios'][1]:.2f}); Heimsath's value is {heim:.0f} m, so the model's is "
             f"{cm['D_crest_over_U_m'] / heim:.2f} × Heimsath's. ") if "D_crest" in cm else f"The ratio never reaches 1; the closest is {cm['closest']['ratio']:.2f}. "
    save(fig, "fig2_D_over_U.png",
         "Each red point is one run of the nonlinear split model. Across: the run's D divided by the lowering rate it was run at, 65 m/Myr, in metres. Up: the curvature of the model's own ridge crests "
         "divided by the lidar's, on a logarithmic axis; on the black line the model's crests are as sharp as the real ones, above it they are too sharp. The green line is the D/U of Heimsath's field "
         "measurements, 0.0025 m²/yr with ridgetops lowering at 35 m/Myr. The black cross is where the red line meets 1.",
         cross + "Hillslope shape fixes only D/U, not D. "
         f"The same D/U gives D of about {cm.get('D_at_35', float('nan')):.4f} m²/yr if the hillslopes lower at 35 m/Myr and about {cm.get('D_crest', float('nan')):.4f} m²/yr if they lower at 65 m/Myr; "
         "which rate is right is not settled. By run (D/U in m: ratio): " + ", ".join(f"{a:.0f}: {b:.2f}" for a, b in zip(du, rr, strict=True)) + ".", y=-0.01)

    # ---- the table behind figure 1
    t = ["| model | D (m²/yr) | D/U at 65 m/Myr (m) | K ÷ K₀ | crest sharpness ÷ the lidar's | hillslope gradient ÷ the lidar's | inside all three ranges |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        q = r["q"]
        ok = all(bands[ln][0] <= q[f] <= bands[ln][1] for ln, f, *_ in lanes)
        t.append(f"| {r['full']} | {q['D']:.4g}{'' if r['D_fitted'] else ' (held)'} | {q['D'] / U_CHANNEL:.0f} | {num(q['K_over_K0'])}{' (fitted)' if q.get('K_fitted') else ' (held)'} | "
                 f"{num(q['crest_ratio'])} | {num(q['gradient_ratio'])} | {'yes' if ok else 'no'} |")
    t.append(f"| The field's own range | | | {bands['K'][0]:.2f} to {bands['K'][1]:.2f} | {bands['crest'][0]:.2f} to {bands['crest'][1]:.2f} | {bands['gradient'][0]:.2f} to {bands['gradient'][1]:.2f} | |")
    os.makedirs(os.path.join(run_dir(), "post"), exist_ok=True)
    open(os.path.join(run_dir(), "post", "table.md"), "w").write("\n".join(t) + "\n")
    dump(CAPTIONS, os.path.join(run_dir(), "post", "captions.json"))
    dump({"bands": bands, "k_band68": k_band68, "missing": missing, "notes": notes}, os.path.join(run_dir(), "post", "bands.json"))
    print("\n".join(t))
    print("bands", bands, "K 68 %", k_band68, "missing", missing, "notes", notes)


if __name__ == "__main__":
    main()
