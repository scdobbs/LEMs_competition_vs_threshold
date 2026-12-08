#!/usr/bin/env python3
"""Addendum 34: the three figures of directive section 3 (titles are questions; captions "How to read" / "What it shows"; numbers in
the captions; the better direction said; the map on the 1 m hillshade lit from the north-west with a scale bar and a north arrow).
Captions to <A34 run>/post/captions.json. usage: a34_figs.py [--only 1 2 3]
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a23_common import dump, load_json  # noqa: E402
from a34_common import (  # noqa: E402
    D2_TARGETS,
    D_FIELD,
    FIG_DIR,
    N_PROFILES,
    SHARE_RULE,
    T1_MIN_RMS,
    U_CHANNEL,
    linear_steady_1d,
    out_path,
)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8, "figure.titlesize": 12})
CAPTIONS: dict[str, dict[str, str]] = {}
NL_C, TL_C, LIN_C, SHAPE_C = "#b2182b", "#2166ac", "0.35", "#67a9cf"


def save(fig, name: str, how: str, what: str, fontsize: float = 8.5, dpi: int = 160) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.text(0.01, -0.01, f"How to read: {how}\nWhat it shows: {what}", ha="left", va="top", fontsize=fontsize, wrap=True, transform=fig.transFigure)
    path = os.path.join(FIG_DIR, name)
    for sc in (1.0, 0.8, 0.6, 0.45):
        fig.savefig(path, dpi=int(dpi * sc), bbox_inches="tight", facecolor="white")
        if os.path.getsize(path) <= 5_000_000:
            break
    plt.close(fig)
    CAPTIONS[name] = {"how": how, "what": what}


def fig1() -> None:
    sm = load_json(out_path("parta", "summary.json"))
    per = list(sm["per_D"].values())
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    ax, bx, cx = axes
    d1 = [(q["D"], q["sc_1pct"]["mse_poly"], q["sc_1pct"]["S_c"]) for q in per if "sc_1pct" in q]
    db = [(q["D"], q["sc_best"]["mse_poly"], q["sc_best"]["S_c"], q["sc_best"]["share_hill_sa"]) for q in per if "sc_best" in q]
    none1 = [q["D"] for q in per if "sc_1pct" not in q]
    if d1:
        D1, m1, s1 = (np.array(v) for v in zip(*d1, strict=True))
        ax.plot(D1, m1, "o-", color=NL_C, lw=1.8, ms=6, label="at S_c,1% (the lowest S_c with at most 1 % of hillslope cells at the slope limit)", zorder=4)
        bx.plot(D1, s1, "o-", color=NL_C, lw=1.8, ms=6, label="S_c,1%", zorder=4)
        p1 = sm["profile_1pct"]
        ax.axhline(p1["within_limit"], color=NL_C, lw=0.9, ls=":", zorder=2)
    if db:
        Db, mb, sb, shb = (np.array(v) for v in zip(*db, strict=True))
        ax.plot(Db, mb, "s--", color="0.3", lw=1.2, ms=5, mfc="w", label="at S_c,best (the lowest misfit on the ladder, whatever the share at the limit)", zorder=3)
        bx.plot(Db, sb, "s--", color="0.3", lw=1.2, ms=5, mfc="w", label="S_c,best", zorder=3)
        cx.plot(Db, 100 * shb, "s--", color="0.3", lw=1.2, ms=5, mfc="w", zorder=3)
        cx.axhline(100 * SHARE_RULE, color=NL_C, lw=0.9, ls=":")
    for a in axes:
        a.set_xscale("log")
        a.axvline(D2_TARGETS["a"], color="#1b7837", lw=1.4, zorder=1)
        a.axvline(D2_TARGETS["b"], color="#762a83", lw=1.4, zorder=1)
        a.set_xticks([0.001, 0.002, 0.003, 0.005, 0.01])
        a.set_xticklabels(["0.001", "0.002", "0.003", "0.005", "0.01"])
        a.set_xlabel("D held in the fit (m²/yr, logarithmic axis)")
        a.grid(color="0.92", zorder=0)
    ax.set_ylabel("misfit: mean squared elevation error inside the M&D study area (m²)\nlower is better")
    ax.set_title("misfit against D")
    bx.set_ylabel("fitted critical slope S_c")
    bx.set_title("fitted S_c against D")
    cx.set_ylabel("hillslope cells at the slope limit at S_c,best (%)\n(study area, valley floor excluded)")
    cx.set_title("share at the slope limit at S_c,best")
    leg = [Line2D([], [], color="#1b7837", lw=1.4, label="Heimsath's D, 0.0025 m²/yr"), Line2D([], [], color="#762a83", lw=1.4, label="Heimsath's D scaled to the channel rate, 0.0025 × 65 / 35 = 0.0046 m²/yr"),
           Line2D([], [], color=NL_C, lw=0.9, ls=":", label="left: 1.05 × the lowest misfit at S_c,1%; right: the 1 % rule")]
    h, lab = ax.get_legend_handles_labels()
    fig.legend(handles=h + leg, loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, -0.02), frameon=False)
    fig.suptitle("Do the elevations pick out a D?", y=1.0)
    fig.tight_layout(rect=(0, 0.13, 1, 0.98))
    what = ""
    if d1:
        p1 = sm["profile_1pct"]
        what += (f"At S_c,1% the misfit is lowest at D = {p1['best_D']:g} m²/yr ({p1['best_mse_poly']:.1f} m², S_c {p1['best_S_c']:g}); the ladder values of D within 5 % of that are {p1['range_D'][0]:g} to {p1['range_D'][1]:g} "
                 f"(a factor of {p1['range_factor']:.2f}" + ("; the range reaches the end of the ladder" if p1["range_open_low"] or p1["range_open_high"] else "") + "). Misfit at S_c,1% by D: "
                 + ", ".join(f"{d:g}: {m:.1f} (S_c {s:g})" for d, m, s in d1) + ". ")
    if none1:
        what += "No converged solve with at most 1 % at the limit at D = " + ", ".join(f"{d:g}" for d in none1) + ". "
    if db:
        pb = sm["profile_best"]
        what += (f"At S_c,best the misfit is lowest at D = {pb['best_D']:g} ({pb['best_mse_poly']:.1f} m²). By D, S_c,best and its share at the limit: " + ", ".join(f"{d:g}: {m:.1f} m² (S_c {s:g}, {100 * sh:.2f} %)" for d, m, s, sh in db) + ".")
    save(fig, "fig1_misfit_against_D.png",
         "Each point is one value of D at which the nonlinear split model was solved on the lidar's channel network, with U = 65 m/Myr and K = K₀ held and the critical slope S_c stepped down a ladder from 1.00 to 0.45. "
         "The D axis is logarithmic in all three panels. Left: the misfit of the model's elevations; lower is better. Filled red circles use S_c,1%, the fitting rule of the original fit; open squares use the S_c with the "
         "lowest misfit on the ladder. A D is picked out if the red curve has a clear minimum: the dotted red line is 5 % above its lowest point, and the values of D under that line are the ones the elevations cannot tell "
         "apart. The green and purple lines mark the two values the field D could take. Middle: the S_c that goes with each point. Right: for the open squares, the share of hillslope cells at the slope limit; the dotted "
         "line is the 1 % rule.", what)


def fig2() -> None:
    sim = load_json(out_path("partb", "sim.json"))
    z = np.load(out_path("partb", "sim.npz"))
    L = sim["L_median_m"]
    q = sim["per_L"]["1"]
    x, t, Z = z["x_1"], z["t_1"], z["z_1"].astype(float)
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(16.0, 4.9))
    times = [100e3, 500e3, 2e6]
    cols = ["#9ecae1", "#4292c6", "#08519c"]
    for a, norm in ((ax, True), (bx, False)):
        nl = z["NL_field_1"]
        a.plot(x / L if norm else x, nl / nl[0] if norm else nl, color=NL_C, lw=2.6, label="nonlinear steady state (D 0.0025 m²/yr, S_c 0.561, 65 m/Myr)", zorder=6)
        if "NL_best_1" in z.files:
            nb = z["NL_best_1"]
            fb = sim["forms"]["NL_best"]
            a.plot(x / L if norm else x, nb / nb[0] if norm else nb, color=NL_C, lw=1.6, ls="--", label=f"nonlinear steady state (Part A's best D {fb['D']:g}, S_c {fb['S_c']:g})", zorder=6)
        a.plot(x / L if norm else x, Z[0] / Z[0, 0] if norm else Z[0], color=LIN_C, lw=2.0, ls=":", label="linear steady state at 35 m/Myr (the transient's start)", zorder=5)
        for tt, c in zip(times, cols, strict=True):
            j = int(np.argmin(np.abs(t - tt)))
            a.plot(x / L if norm else x, Z[j] / Z[j, 0] if norm else Z[j], color=c, lw=1.5, label=f"transient linear, {t[j] / 1e3:,.0f} kyr after the rise to 65 m/Myr", zorder=4)
        l65 = linear_steady_1d(L, D_FIELD, U_CHANNEL)[1]
        a.plot(x / L if norm else x, l65 / l65[0] if norm else l65, color="k", lw=1.2, ls="--", label="linear steady state at 65 m/Myr (the transient's end)", zorder=5)
        a.grid(color="0.92", zorder=0)
        a.set_xlabel("distance from the divide / hillslope length" if norm else "distance from the divide (m)")
    ax.set_ylabel("height above the channel / relief")
    ax.set_title(f"shape: each profile divided by its own relief (L = {L:.0f} m)")
    bx.set_ylabel("height above the channel (m)")
    bx.set_title(f"the same profiles in metres (L = {L:.0f} m)")
    hh, ll = ax.get_legend_handles_labels()
    lcol = {"0.5": "#fdae6b", "1": "#e6550d", "2": "#7f2704"}
    for fac, v in sim["per_L"].items():
        tt = np.array(v["transient"]["t_yr"])
        rms = np.array(v["forms"]["NL_field"]["rms_by_time"])
        cx.plot(np.maximum(tt, 2.5e3) / 1e6, 100 * rms, color=lcol[fac], lw=2.0, label=f"L = {v['L_m']:.0f} m ({fac} × the median)")
    cx.axhline(100 * T1_MIN_RMS, color="k", lw=1.2, ls=":")
    cx.set_xscale("log")
    cx.set_ylim(0, None)
    cx.set_xlabel("time since the rise in channel lowering (Myr, logarithmic axis;\nthe start is drawn at 0.0025)")
    cx.set_ylabel("RMS difference between the transient linear profile and the\nnonlinear steady profile (% of relief); lower is more alike")
    cx.set_title("how far apart the two shapes are, through time")
    cx.grid(color="0.92", zorder=0)
    cx.legend(loc="lower right", fontsize=8, bbox_to_anchor=(1.0, 0.16))
    fig.suptitle("Does a transient linear hillslope look like a nonlinear steady one?", y=1.0)
    fig.tight_layout(rect=(0, 0.12, 1, 0.98))
    fig.legend(handles=hh, labels=ll, loc="lower left", ncol=3, fontsize=8.5, bbox_to_anchor=(0.03, 0.0), frameon=False)
    f1 = q["forms"]["NL_field"]
    tr = q["transient"]
    j1 = int(np.argmin(np.abs(np.array(tr["t_yr"]) - 500e3)))
    what = (f"At the median hillslope length of {L:.0f} m the transient linear profile is never closer to the nonlinear steady profile than {100 * f1['best_rms']:.1f} % of relief (at {f1['best_t_yr'] / 1e3:,.0f} kyr), against the "
            f"2 % line; at 0.5 × and 2 × that length the closest approaches are {100 * sim['per_L']['0.5']['forms']['NL_field']['best_rms']:.1f} % and {100 * sim['per_L']['2']['forms']['NL_field']['best_rms']:.1f} %. "
            f"Relief at {L:.0f} m: nonlinear steady {f1['relief_m']:.0f} m; linear steady {q['linear_35']['relief_m']:.0f} m at 35 m/Myr and {q['linear_65']['relief_m']:.0f} m at 65 m/Myr; the transient reaches within 1 % of its new "
            f"steady state after {q['t_steady_yr'] / 1e6:.1f} Myr. Mean slope of the lower half: nonlinear {f1['lower_half_slope']:.2f}; transient {tr['lower_half_slope'][0]:.2f} at the start, {tr['lower_half_slope'][j1]:.2f} at 500 kyr, "
            f"{tr['lower_half_slope'][-1]:.2f} at the end. Crest curvature × D: nonlinear {f1['crest_curvature_times_D_m_per_Myr']:.0f} m/Myr; transient {tr['crest_curvature_times_D_m_per_Myr'][0]:.0f} at the start, "
            f"{tr['crest_curvature_times_D_m_per_Myr'][j1]:.0f} at 500 kyr, {tr['crest_curvature_times_D_m_per_Myr'][-1]:.0f} m/Myr at the end (for linear transport this equals the crest's lowering rate)."
            + (f" With Part A's best D the closest approach at {L:.0f} m is {100 * q['forms']['NL_best']['best_rms']:.1f} %." if "NL_best" in q["forms"] else ""))
    save(fig, "fig2_transient_linear_vs_nonlinear_steady.png",
         "A one-dimensional hillslope from a divide (left end) to a channel (right end). Red: the steady profile under nonlinear transport. Dotted grey: the steady profile under linear transport at the ridgetop rate, 35 m/Myr, "
         "which is where the transient starts. Blue, light to dark: the linear hillslope 100, 500 and 2,000 kyr after the channel's lowering rate rises to 65 m/Myr. Dashed black: where the transient ends. Left: every profile "
         "divided by its own relief, so that only shape is compared; the two linear steady profiles are the same parabola here and lie on top of each other. Middle: the same profiles in metres. Right: the RMS difference "
         "between the transient and the red profile in the left panel's units, against time, for three hillslope lengths; the time axis is logarithmic; lower means the two shapes are more alike, and the dotted line is the "
         "2 % level of reading T-1.", what)


def fig3() -> None:
    from a23_common import load_domain
    from a23_figs import hs_image
    fit = load_json(out_path("partb", "fit.json"))
    dom = load_domain()
    ny, nx = dom["shape"]
    poly = dom["poly"] & dom["domain"]
    P = np.load(out_path("partb", "profiles.npz"))
    hs = np.where(dom["domain"], hs_image(dom["Z"]), np.nan)
    rr_, cc_ = np.nonzero(poly)
    pad = 40
    r0, r1, c0, c1 = max(rr_.min() - pad, 0), min(rr_.max() + pad, ny), max(cc_.min() - pad, 0), min(cc_.max() + pad, nx)
    H, W = r1 - r0, c1 - c0
    fig = plt.figure(figsize=(17.0, 9.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45 * W / H, 1.0], wspace=0.08)
    ax, bx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    ax.imshow(hs[r0:r1, c0:c1], cmap="gray", vmin=0, vmax=1, interpolation="nearest", extent=(0, W, H, 0), zorder=1)
    ax.contour(np.arange(W) + 0.5, np.arange(H) + 0.5, poly[r0:r1, c0:c1].astype(float), levels=[0.5], colors="k", linewidths=1.3, zorder=3)
    net = np.ma.masked_where(~dom["net_C"][r0:r1, c0:c1], np.ones((H, W)))
    ax.imshow(net, cmap="winter", vmin=0, vmax=1.6, interpolation="nearest", extent=(0, W, H, 0), zorder=2, alpha=0.9)
    rows = fit["rows"]
    sa = P["start_all"]
    ax.scatter(sa % nx - c0 + 0.5, sa // nx - r0 + 0.5, s=3, color="#ffd92f", edgecolors="none", zorder=4)
    for j in range(N_PROFILES):
        c = P[f"cells_{j}"]
        pr, pc = np.divmod(c, nx)
        ax.plot(pc - c0 + 0.5, pr - r0 + 0.5, color="w", lw=3.4, zorder=5, solid_capstyle="round")
        ax.plot(pc - c0 + 0.5, pr - r0 + 0.5, color="#e6550d", lw=1.8, zorder=6, solid_capstyle="round")
        k = min(6, c.size - 1)
        ox, oy = (pc[0] - pc[k]), (pr[0] - pr[k])
        nrm = max(float(np.hypot(ox, oy)), 1.0)
        ax.text(pc[0] - c0 + 0.5 + 14 * ox / nrm, pr[0] - r0 + 0.5 + 14 * oy / nrm, str(j + 1), ha="center", va="center", fontsize=7.5, fontweight="bold", color="k", zorder=7,
                bbox={"facecolor": "w", "edgecolor": "none", "alpha": 0.8, "pad": 0.6})
    bar = 200
    ax.plot([25, 25 + bar], [H - 22, H - 22], color="k", lw=4, zorder=9)
    ax.text(25 + bar / 2, H - 32, f"{bar} m", ha="center", va="bottom", fontsize=10, zorder=9, bbox={"facecolor": "w", "edgecolor": "none", "alpha": 0.7, "pad": 1})
    ax.annotate("N", xy=(0.05 * W, 0.03 * H), xytext=(0.05 * W, 0.13 * H), ha="center", va="center", fontsize=13, fontweight="bold", arrowprops={"arrowstyle": "-|>", "color": "k", "lw": 2.5, "mutation_scale": 22}, zorder=9)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("the 30 ridge-to-channel profiles")
    y = np.arange(N_PROFILES)[::-1]
    nl = 100 * np.array([q["nl_rms_share"] for q in rows])
    tl = 100 * np.array([q["tl_rms_share"] for q in rows])
    sh = 100 * np.array([q["shape_rms_share"] for q in rows])
    for yi, a, b in zip(y, nl, tl, strict=True):
        bx.plot([a, b], [yi, yi], color="0.8", lw=1, zorder=1)
    bx.scatter(nl, y, s=42, color=NL_C, edgecolors="k", linewidths=0.4, zorder=4, label="nonlinear steady form (D / U and S_c free)")
    bx.scatter(tl, y, s=42, color=TL_C, marker="s", edgecolors="k", linewidths=0.4, zorder=4, label="transient linear form (time since the rate change free;\nD 0.0025 m²/yr, 35 then 65 m/Myr)")
    bx.scatter(sh, y, s=34, facecolors="w", marker="s", edgecolors=TL_C, linewidths=1.3, zorder=3, label="added: transient linear form with its relief free as well\n(shape only)")
    bx.set_xscale("log")
    bx.set_yticks(y)
    bx.set_yticklabels([f"{j + 1}  ({rows[j]['L_m']:.0f} m)" for j in range(N_PROFILES)], fontsize=8)
    bx.set_ylim(-0.8, N_PROFILES - 0.2)
    bx.set_xlabel("RMS difference between the fitted form and the lidar profile (% of the profile's relief,\nlogarithmic axis); lower is a better fit")
    bx.grid(axis="x", color="0.9", zorder=0)
    bx.legend(loc="lower center", bbox_to_anchor=(0.45, 1.01), fontsize=8.5, frameon=False)
    fig.suptitle("Which form do Tennessee Valley hillslopes follow?", x=0.36, y=0.93)
    m = fit["medians"]
    t2 = fit["T_2"]
    save(fig, "fig3_lidar_profiles_two_forms.png",
         "Left: the 1 m lidar hillshade (light from the upper left, north up) with the 30 profiles (orange, numbered at the ridge end), each following the lidar's steepest descent from a ridge-crest cell to the first cell "
         "of the lidar's channel network (blue). Yellow dots are the ridge-crest cells of every profile that passed the rules, from which the 30 were drawn at random; the black line is the edge of the M&D study area. Right: "
         "one row per profile (its number and length), with the RMS difference between the lidar profile and each fitted form as a share of the profile's relief, on a logarithmic axis; further left is a better fit. Red circles: the steady nonlinear form "
         "with two free numbers. Blue squares: the transient linear form of the directive, with one free number (the time since the rate change) and D and both rates fixed. Open squares, added: the same transient form with "
         "its relief also free, so that only its shape is tested and both forms have two free numbers.",
         f"The nonlinear steady form fits better on {t2['n_nonlinear_better']} of {N_PROFILES} profiles and the transient linear form on {t2['n_transient_better']}. Median RMS: nonlinear {m['nl_rms_m']:.2f} m "
         f"({100 * m['nl_rms_share']:.1f} % of relief); transient linear {m['tl_rms_m']:.0f} m ({100 * m['tl_rms_share']:.0f} %), every fit at time zero ({fit['n_t_zero']} of {N_PROFILES}), because a linear hillslope with "
         f"D = 0.0025 m²/yr has far more relief than the lidar's at these lengths (median length {m['L_m']:.0f} m, median relief {m['relief_m']:.0f} m). With the transient's relief free: nonlinear better on "
         f"{t2['added_relief_free']['n_nonlinear_better']}, transient on {t2['added_relief_free']['n_transient_better']}; median RMS of the relief-free transient {m['shape_rms_m']:.2f} m ({100 * m['shape_rms_share']:.1f} %). "
         f"Median fitted nonlinear values: S_c {m['nl_S_c']:.2f}, D / U {m['nl_D_over_U_m2']:.0f} m (D = {m['nl_D_at_65']:.4f} m²/yr at 65 m/Myr).", fontsize=9, dpi=150)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*", type=int, default=[1, 2, 3])
    a = p.parse_args()
    cap_path = out_path("post", "captions.json")
    if os.path.exists(cap_path):
        CAPTIONS.update(load_json(cap_path))
    for k, fn in ((1, fig1), (2, fig2), (3, fig3)):
        if k in a.only:
            fn()
            print(f"figure {k} written", flush=True)
    dump(CAPTIONS, cap_path)


if __name__ == "__main__":
    main()
