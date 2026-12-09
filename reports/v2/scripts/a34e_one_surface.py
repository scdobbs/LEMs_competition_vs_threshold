#!/usr/bin/env python3
"""Scorecard follow-up a34c-11: the hillslope test and the channel-head test on one set of surfaces, all at K0 and Heimsath's
D/U of 71 m. Stored surfaces only; no solve; 2 CPUs.

Surfaces:
  LID   the real landscape (lidar);
  AD    the AD model at K0 and D/U 71 m (Addendum 25 AD_f35_25; not the fitted AD);
  LS71  the linear split model on its own network, pass 20 of the a34c-10 loop (not settled);
  NL71  the nonlinear split model on its own network, pass 5 of the a34c-10 loop, S_c 0.50 (not settled).

Measures, the same on every surface:
  1. Hilltop curvature and hillslope gradient / the lidar's, by the scorecard's methods: the median 11 m curvature on the surface's
     own crests inside the study area with its segment-bootstrap 68 % interval (a25_common.own_crest_set), and the median 2 m
     gradient over the scorecard's hillslope cells with the 150 m block-bootstrap 68 % interval (a34c_boot's rule, same seed and
     draws; the stored lidar interval is reproduced first). A surface with fewer than 50 crest cells has no curvature value.
     Check column only: the same median gradient with the surface's own channel cells, and the cells next to them, left out of the
     hillslope cells (the split models: the network the scored pass was solved on; AD: the network the head rule traces on it).
  2. Channel heads under the area x slope2 rule at 876.3 m2 (12 m grid), scored as in the a33b test against the 67 mapped heads:
     hit rate, accuracy and F = 2 x hit x accuracy / (hit + accuracy) at 50 m (25 and 100 m in the table), the all-heads misfit and
     the median pair distance. The split models' heads are those of the network the scored pass was solved on, as in a34c-10 and
     Addendum 33 (linear: the rule's seeds on the surface of the pass before; nonlinear: the network's upper ends after the
     minimum-area rule). The heads the rule finds on the scored surface itself are given as check rows. Paste a34c-12 swapped
     the two: the table's main rows and Figure 7 now use the rule applied to each surface itself, like for like with the lidar and
     AD, and the solved-network heads are the check rows (the first Figure 7 is kept as fig7_heads_one_surface_solved_network.png). AD's heads are the rule's on
     its surface (a34c_heads row ADF_AS, stored distances); its all-heads misfit is computed here for the first time.

Writes <A34C run>/du71/one_surface/{table.json, table.md, captions.json, window.npz} and
reports/v2/figures/a34c/{fig6_scorecard_one_surface.png, fig7_heads_one_surface.png}. No earlier figure is written.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("A33_RUN", "20261207T181354Z_a33_ttv_ad_heads_all_heads")
import a34_common  # noqa: E402,F401  (sets the earlier run-id defaults)
from a23_common import RESULTS_ROOT, dump, json_ready, load_json, slurm_record  # noqa: E402
from a33_common import out_path as a33_out  # noqa: E402
from a33b_hitrate import N_MAPPED, rates  # noqa: E402
from a34c_boot import BIN, BLOCK_M, G_MAX, N_BOOT, SEED  # noqa: E402
from a34c_heads import fscore  # noqa: E402
from a34c_measure import A34B_RUN, run_dir  # noqa: E402
from a34d_loops import out_path  # noqa: E402

FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures", "a34c")
FIG_A, FIG_B = "fig6_scorecard_one_surface.png", "fig7_heads_one_surface.png"
MIN_CREST = 50
WINDOW = (580, 520, 400)      # as a34c_figs: first row, first column on the 1 m domain lattice, side in m
Z_CAP = 0.6
ORDER = ("LID", "AD", "LS71", "NL71")
NAMES = {"LID": "Real landscape (lidar)", "AD": "AD model, K₀ and D/U 71 m (Addendum 25 surface)", "LS71": "Linear split model, own network, pass 20 (loop not settled)",
         "NL71": "Nonlinear split model, own network, pass 5, S_c 0.50 (loop not settled)"}
# paste a34c-12: the main head rows are like for like, the rule applied to each surface itself (the split models' "_next" head sets);
# the heads of the network the scored pass was solved on are the check rows
HEADS = {"LID": "LID", "AD": "AD", "LS71": "LS71_next", "NL71": "NL71_next"}
CHECK = {"LS71": "Check: linear split, heads of the network pass 20 was solved on", "NL71": "Check: nonlinear split, heads of the network pass 5 was solved on"}
COL = {"LID": "0.35", "AD": "#08306b", "LS71": "#b2182b", "NL71": "#e6550d"}
MARK = {"LID": "*", "AD": "o", "LS71": "s", "NL71": "D"}
SHORT = {"LID": "Real landscape", "AD": "AD", "LS71": "Linear split", "NL71": "Nonlinear split"}


def od(*parts: str) -> str:
    return out_path("one_surface", *parts)


def compute() -> None:
    from a24_common import load_box
    from a25_common import gradient_sigma
    from a25_common import out_path as a25_out
    from a27_heads import mask_from_surface
    from a28_common import B_STAR, c_star, unpack
    from a33_common import pair_misfit
    from a34b_measure import hillslope_set
    from scipy.ndimage import binary_dilation
    t0 = time.time()
    slurm_record(os.path.dirname(od("x")))
    print("ESTIMATE a34e_one_surface: gradients of four surfaces, two block bootstraps, one head-rule pass on the AD surface and two figures: about 5 min on 2 CPUs.", flush=True)
    dom = load_box()
    hs = hillslope_set(dom)
    S = load_json(out_path("score", "table.json"))
    X = load_json(os.path.join(run_dir(), "extras.json"))
    Bt = load_json(os.path.join(run_dir(), "boot.json"))
    lid = load_json(os.path.join(RESULTS_ROOT, A34B_RUN, "measures.json"))["per_surface"]["lidar"]
    assert (Bt["block_m"], Bt["n_boot"], Bt["seed"]) == (BLOCK_M, N_BOOT, SEED)

    # ---- the block bootstrap of the median gradient (a34c_boot's rule and draws)
    rr, cc = np.nonzero(hs)
    bid = (rr // BLOCK_M) * (dom["shape"][1] // BLOCK_M + 1) + cc // BLOCK_M
    ub, inv = np.unique(bid, return_inverse=True)
    nb = ub.size
    assert nb == Bt["n_blocks"], (nb, Bt["n_blocks"])
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, nb, size=(N_BOOT, nb))
    W = np.zeros((N_BOOT, nb), dtype=np.float32)
    for i in range(N_BOOT):
        W[i] = np.bincount(draws[i], minlength=nb)
    nbins = int(round(G_MAX / BIN)) + 1

    def boot(g: np.ndarray) -> list[float]:
        ok = np.isfinite(g)
        b = np.minimum((g[ok] / BIN).astype(np.int64), nbins - 1)
        H = np.zeros((nb, nbins), dtype=np.float32)
        np.add.at(H, (inv[ok], b), 1.0)
        meds = np.empty(N_BOOT)
        for i0 in range(0, N_BOOT, 250):
            cum = np.cumsum(W[i0:i0 + 250] @ H, axis=1, dtype=np.float64)
            half = 0.5 * cum[:, -1]
            j = (cum < half[:, None]).sum(axis=1)
            below = np.where(j > 0, cum[np.arange(cum.shape[0]), np.maximum(j - 1, 0)], 0.0)
            inbin = cum[np.arange(cum.shape[0]), j] - below
            meds[i0:i0 + 250] = (j + (half - below) / inbin) * BIN
        return [float(np.percentile(meds, p)) for p in (16, 84)]

    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)

    def bits(name: str, k: int) -> np.ndarray:
        return unpack(np.load(out_path(f"{name}_masks.npz"))[f"it{k}"], dom["shape"])

    kl, kn = int(S["rows"]["LS71"]["scored_pass"]), int(S["rows"]["NL71"]["scored_pass"])
    assert (kl, kn) == (20, 5), (kl, kn)
    Zs = {"LID": dom["Z"], "AD": np.load(a25_out("fits", "AD_field_surfaces.npz"))["AD_f35_25"].astype(float),
          "LS71": np.load(out_path(f"LS71_it{kl}.npy")).astype(float), "NL71": np.load(out_path(f"NL71_it{kn}.npy")).astype(float)}
    ad_net = mask_from_surface(Zs["AD"], dom, B_STAR, c_star())
    own = {"LID": dom["net_C"], "AD": ad_net["mask"], "LS71": bits("LS71", kl), "NL71": bits("NL71", kn)}
    stored = {"LID": {"crest_curvature": lid["crest_curvature"], "crest_ci68": lid["crest_ci68"], "n_crest": lid["n_crest"], "gradient": lid["gradient"]},
              "AD": {q: X["AD_scaled"][q] for q in ("crest_curvature", "crest_ci68", "n_crest", "gradient")},
              "LS71": {q: S["rows"]["LS71"]["shape"][q] for q in ("crest_curvature", "crest_ci68", "n_crest", "gradient")},
              "NL71": {q: S["rows"]["NL71"]["shape"][q] for q in ("crest_curvature", "crest_ci68", "n_crest", "gradient")}}
    rows: dict[str, Any] = {}
    for k in ORDER:
        G = gradient_sigma(Zs[k])
        g = G[rr, cc]
        med = float(np.median(g[np.isfinite(g)]))
        st = stored[k]
        assert abs(med / st["gradient"] - 1) < 1e-9, (k, med, st["gradient"])
        ci = boot(g)
        if k in ("LID", "AD"):      # the stored a34c_boot intervals are reproduced
            ref = Bt["per_surface"]["lidar" if k == "LID" else "AD_scaled"]["ci68"]
            assert max(abs(ci[0] - ref[0]), abs(ci[1] - ref[1])) < 1e-9, (k, ci, ref)
        keep = hs & ~binary_dilation(own[k], structure=cross)
        gx = G[keep]
        gx = gx[np.isfinite(gx)]
        few = st["n_crest"] < MIN_CREST
        rows[k] = {"name": NAMES[k], "n_crest": st["n_crest"], "few_crests": few,
                   "crest_ratio": None if few else st["crest_curvature"] / lid["crest_curvature"], "crest_ratio_few": (st["crest_curvature"] / lid["crest_curvature"]) if (few and st["crest_curvature"]) else None,
                   "crest_ci68_ratio": None if (few or not st["crest_ci68"]) else [v / lid["crest_curvature"] for v in st["crest_ci68"]],
                   "gradient_ratio": med / lid["gradient"], "gradient_ci68_ratio": [v / lid["gradient"] for v in ci],
                   "gradient_ratio_own_channels_excluded": float(np.median(gx)) / lid["gradient"], "n_hillslope_cells": int(hs.sum()), "n_hillslope_cells_own_channels_excluded": int(keep.sum()),
                   "n_own_channel_cells": int(own[k].sum())}
        print(k, rows[k], f"[{time.time() - t0:.0f} s]", flush=True)

    # ---- heads
    old = load_json(a33_out("hitrate", "table.json"))["rows"]["OBS"]
    Dm = np.load(a33_out("heads", "dist_OBS.npy")).astype(float)
    assert rates(Dm) == old["rates"]
    a = pair_misfit(Dm, old["source"])
    assert abs(a["rms_m"] - old["rms_m"]) < 0.01
    rows["LID"] |= {"n_heads": int(Dm.shape[0]), "rates": old["rates"], "rms_m": a["rms_m"], "median_m": a["median_m"], "pairs_from": old["source"], "n_no_partner": a["n_no_partner"]}
    H = load_json(os.path.join(run_dir(), "heads", "table.json"))["rows"]["ADF_AS"]
    Dm = np.load(os.path.join(run_dir(), "heads", "dist_ADF_AS.npy")).astype(float)
    q = rates(Dm)
    assert Dm.shape[0] == H["n_heads"] == int(np.sum((dom["poly"] & dom["domain"])[ad_net["seed_rows"], ad_net["seed_cols"]])), (Dm.shape, H["n_heads"])
    assert all(q[x]["hit_rate"] == H["rates"][x]["hit_rate"] and q[x]["accuracy"] == H["rates"][x]["accuracy"] for x in q)
    src = "model" if Dm.shape[0] >= N_MAPPED else "mapped"
    a = pair_misfit(Dm, src)
    rows["AD"] |= {"n_heads": int(Dm.shape[0]), "rates": q, "rms_m": a["rms_m"], "median_m": a["median_m"], "pairs_from": src, "n_no_partner": a["n_no_partner"]}
    for k in ("LS71", "NL71", "LS71_next", "NL71_next"):
        r = S["rows"][k]
        rows.setdefault(k, {"name": k})
        rows[k] |= {"n_heads": r["n_heads"], "rates": r["rates"], "rms_m": r["rms_m"], "median_m": r["median_m"], "pairs_from": r["source"], "n_no_partner": r["n_no_partner"], "n_channel_cells": r["n_channel_cells"]}
    for r in rows.values():
        for v in r["rates"].values():
            v["F"] = fscore(v["hit_rate"], v["accuracy"])
    for k in ORDER[1:] + ("LS71_next", "NL71_next"):
        print(k, "heads", rows[k]["n_heads"], rows[k]["rates"]["50"], "misfit", rows[k]["rms_m"], rows[k]["median_m"], flush=True)

    # ---- the window of the two own-network surfaces, for the oblique views
    T = np.load(os.path.join(run_dir(), "tiles", "surfaces_bbox.npz"))
    r0, c0, n = WINDOW
    wr, wc = r0 - int(T["box"][0]), c0 - int(T["box"][2])
    assert np.array_equal(T["lidar"][wr:wr + n, wc:wc + n], dom["Z"][r0:r0 + n, c0:c0 + n].astype(np.float32)), "the stored tiles and this lattice do not agree"
    assert np.array_equal(T["AD_scaled"][wr:wr + n, wc:wc + n], Zs["AD"][r0:r0 + n, c0:c0 + n].astype(np.float32))
    np.savez_compressed(od("window.npz"), **{k: Zs[k][r0:r0 + n, c0:c0 + n].astype(np.float32) for k in ORDER})
    dump(json_ready({"rows": rows, "min_crest": MIN_CREST, "lidar": {"crest_curvature": lid["crest_curvature"], "gradient": lid["gradient"]}, "block_m": BLOCK_M, "n_boot": N_BOOT}), od("table.json"))
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


def times(v: float) -> str:
    return f"{v:.1f}×" if v >= 1.95 else f"{v:.2f}×"


def table() -> dict[str, Any]:
    rows = load_json(od("table.json"))["rows"]

    def iv(ci: list[float] | None) -> str:
        return f" ({ci[0]:.2f} to {ci[1]:.2f})" if ci else ""

    md = ["TABLE one surface", "", "| surface | hilltop curvature ÷ lidar (68 %) | hillslope gradient ÷ lidar (68 %) | check: gradient ÷ lidar, own channel cells left out | heads made (inside the study area) | hit rate at 50 m (of 67) | "
          "accuracy at 50 m | F at 50 m | hit, accuracy, F at 25 m | hit, accuracy, F at 100 m | all-heads misfit (m) | median pair distance (m) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, main in [(k, True) for k in ORDER] + [(k, False) for k in CHECK]:
        r = rows[k]
        h = rows[HEADS[k]] if main else r
        q = h["rates"]
        if not main:
            shape = " | | "
        else:
            crest = f"too few crests to measure ({r['n_crest']} cells)" if r["few_crests"] else f"{r['crest_ratio']:.2f}{iv(r['crest_ci68_ratio'])}"
            shape = f"{crest} | {r['gradient_ratio']:.2f}{iv(r['gradient_ci68_ratio'])} | {r['gradient_ratio_own_channels_excluded']:.2f} "
        md.append(f"| {r['name'] if main else CHECK[k]} | {shape}| {h['n_heads']:,} | {q['50']['hit_rate']:.2f} ({q['50']['mapped_hit']}) | {q['50']['accuracy']:.2f} ({q['50']['heads_within']:,}) | {q['50']['F']:.2f} | "
                  + " | ".join(f"{q[x]['hit_rate']:.2f}, {q[x]['accuracy']:.2f}, {q[x]['F']:.2f}" for x in ("25", "100")) + f" | {h['rms_m']:.0f} | {h['median_m']:.0f} |")
    open(od("table.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    return rows


def save(fig, name: str, what: str, y: float) -> None:
    assert name in (FIG_A, FIG_B)
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.text(0.01, y, f"What it shows: {what}", ha="left", va="top", fontsize=8.5, wrap=True, transform=fig.transFigure)
    fig.savefig(os.path.join(FIG_DIR, name), dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure_a(rows: dict[str, Any]) -> str:
    """Figure 1's layout (a34c_figs.landscape_card with the oblique views), drawn from the four surfaces of this script."""
    from matplotlib.colors import LightSource, Normalize
    Wd = np.load(od("window.npz"))
    n = WINDOW[2]
    K_C = "#2166ac"
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5, "legend.fontsize": 9, "figure.titlesize": 12.5})
    card = [("Real landscape\n(lidar)", "", "LID"), ("AD", "", "AD"), ("Linear split", "own network, pass 20\n(loop not settled)", "LS71"), ("Nonlinear split", "own network, pass 5\n(loop not settled)", "NL71")]
    nr = len(card)
    fig = plt.figure(figsize=(8.4, 1.92 * nr + 0.9))
    gs = fig.add_gridspec(nr, 4, width_ratios=(0.95, 1.2, 1.1, 1.1), left=0.01, right=0.975, top=1 - 0.95 / (1.92 * nr + 0.9), bottom=0.62 / (1.92 * nr + 0.9), hspace=0.07, wspace=0.34)
    for i, (lab, sub, key) in enumerate(card):
        r = rows[key]
        axl = fig.add_subplot(gs[i, 0])
        axl.axis("off")
        axl.text(0.97, 0.56 if sub else 0.5, lab, ha="right", va="bottom" if sub else "center", fontsize=9.5, transform=axl.transAxes)
        if sub:
            axl.text(0.97, 0.5, sub, ha="right", va="top", fontsize=8.5, color="0.3", transform=axl.transAxes)
        # the oblique view: coloured by the panel's own elevation range, sun from the northwest, seen from the south-east
        X, Y = np.meshgrid(np.arange(n) + 0.5, n - (np.arange(n) + 0.5))
        Z = Wd[key].astype(float)
        zlo, zhi = float(np.nanmin(Z)), float(np.nanmax(Z))
        rel = (zhi - zlo) / n
        zr = min(rel, Z_CAP)
        norm = Normalize(zlo, zhi)
        rgb = LightSource(315, 45).shade(Z, cmap=plt.get_cmap("terrain"), norm=norm, vert_exag=zr / rel, dx=1.0, dy=1.0, blend_mode="soft")
        ax = fig.add_subplot(gs[i, 1], projection="3d", computed_zorder=False)
        sf = ax.plot_surface(X[::2, ::2], Y[::2, ::2], Z[::2, ::2], facecolors=rgb[::2, ::2][:-1, :-1], rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
        ax.set_xlim(0, n)
        ax.set_ylim(0, n)
        ax.set_zlim(zlo, zhi)
        sf.set_clip_on(False)
        ax.set_box_aspect((1, 1, zr), zoom=1.22 if zr < 0.5 else 0.98)
        ax.view_init(elev=32, azim=-55)
        ax.set_axis_off()
        if i == 0:
            ax.plot([40, 90], [-18, -18], [float(Z[-1, 65])] * 2, color="k", lw=3, solid_capstyle="butt", zorder=10, clip_on=False)
            ax.text(40, -40, float(Z[-1, 65]), "50 m", ha="right", va="top", fontsize=8, zorder=10, clip_on=False)
            fig.text(sum(gs[0, 1].get_position(fig).intervalx) / 2, gs[0, 1].get_position(fig).y1 + 0.3 / (1.92 * nr + 0.9), "Oblique view, coloured by elevation", ha="center", va="bottom", fontsize=10.5)
        pos = ax.get_position()
        cax = fig.add_axes((pos.x1 + 0.004, pos.y0 + 0.25 * pos.height, 0.009, 0.45 * pos.height))
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="terrain"), cax=cax)
        cb.set_ticks([zlo, zhi])
        cb.set_ticklabels([f"{zlo:,.0f}", f"{zhi:,.0f} m"])
        cb.ax.tick_params(labelsize=7, length=2)
        cb.outline.set_linewidth(0.5)
        if rel > Z_CAP:
            fig.text(pos.x0 + 0.5 * pos.width, pos.y0 - 0.005 * pos.height, f"height compressed {rel / zr:.1f}× to fit", ha="center", va="bottom", fontsize=7.5, color="0.15")
        for j, (v, ttl) in enumerate(((r["crest_ratio"], "Hilltop curvature,\n∇²z at crests"), (r["gradient_ratio"], "Hillslope gradient,\n|∇z|"))):
            ax = fig.add_subplot(gs[i, 2 + j])
            if v is None:
                ax.text(1.12, 0, "too few ridge crests\nto measure", ha="left", va="center", fontsize=9, color="0.15")
            else:
                assert 0.5 <= v <= 10.0, v
                ax.plot(v, 0, marker="o", color=K_C, ms=10, ls="none", zorder=4)
                if i > 0:
                    left = v < 1 or v > 5
                    ax.annotate(times(v), (v, 0), xytext=(-9, 0) if left else (9, 0), textcoords="offset points", ha="right" if left else "left", va="center", fontsize=9.5, color="0.15")
            ax.axvline(1.0, color="k", lw=1.2, zorder=2)
            ax.set_xscale("log")
            ax.set_xlim(0.5, 10.0)
            ax.set_ylim(-1, 1)
            ax.set_xticks([0.5, 1, 2, 5, 10])
            ax.set_xticklabels(["0.5", "1", "2", "5", "10"] if i == nr - 1 else [])
            ax.minorticks_off()
            ax.set_yticks([])
            ax.grid(axis="x", color="0.9", zorder=0)
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
            if i < nr - 1:
                ax.spines["bottom"].set_visible(False)
                ax.tick_params(axis="x", length=0)
            else:
                ax.set_xlabel("model ÷ lidar")
            if i == 0:
                ax.set_title(ttl, fontsize=10.5, pad=20)
                ax.text(1.0, 1.04, "matches the real landscape", ha="center", va="bottom", fontsize=8.5)
    fig.suptitle("With the field's K and D and its own channel network, which model looks like the real landscape?", y=0.997)
    ad, ls, nl = rows["AD"], rows["LS71"], rows["NL71"]
    assert ad["few_crests"] and not ls["few_crests"] and not nl["few_crests"]
    what = (f"At K₀ and D/U 71 m, the nonlinear split model on its own channel network has {times(nl['crest_ratio'])} the lidar's hilltop curvature and {times(nl['gradient_ratio'])} its hillslope gradient; "
            f"the linear split model on its own network has {times(ls['crest_ratio'])} and {times(ls['gradient_ratio'])}. The AD model has too few ridge crests to measure and {times(ad['gradient_ratio'])} the gradient. "
            "Neither split model's network had settled.")
    save(fig, FIG_A, what, 0.012)
    return what


def figure_b(rows: dict[str, Any]) -> str:
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10})
    fig, ax = plt.subplots(figsize=(6.4, 6.2))
    # label offsets in points, placed after looking at the render; presentation only
    off = {"LID": (0, 14, "center", "bottom"), "AD": (11, 0, "left", "center"), "LS71": (0, -12, "center", "top"), "NL71": (0, 12, "center", "bottom")}
    for k in ORDER:
        q = rows[HEADS[k]]["rates"]["50"]
        ax.scatter(q["hit_rate"], q["accuracy"], marker=MARK[k], s=300 if MARK[k] == "*" else 130, color=COL[k], edgecolors="k", linewidths=0.8, zorder=4)
        dx, dy, ha, va = off[k]
        ax.annotate(f"{SHORT[k]}\nF {q['F']:.2f}, {rows[HEADS[k]]['n_heads']} heads", (q["hit_rate"], q["accuracy"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=9.5, color="0.1", zorder=5)
    ax.set_xlim(0, 0.6)
    ax.set_ylim(0, 0.6)
    ax.set_aspect("equal")
    ax.grid(color="0.92", zorder=0)
    ax.set_xlabel("hit rate: share of the 67 mapped heads with one of\nthe surface's heads within 50 m (further right is better)")
    ax.set_ylabel("accuracy: share of the surface's heads that are\nwithin 50 m of a mapped head (higher is better)")
    ax.set_title("Which model puts its channel heads where the mapped heads are?", pad=12)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    def r50(k: str) -> dict:
        return rows[HEADS[k]]["rates"]["50"]
    what = (f"With every surface scored the same way (the area × slope² rule applied to the surface itself, K₀ and D/U 71 m), F at 50 m is {r50('LID')['F']:.2f} for the real landscape, {r50('NL71')['F']:.2f} for the nonlinear split model, "
            f"{r50('LS71')['F']:.2f} for the linear split model and {r50('AD')['F']:.2f} for the AD model. The split models' networks had not settled.")
    fig.tight_layout()
    save(fig, FIG_B, what, -0.01)
    return what


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fig-only", action="store_true")
    p.add_argument("--fig-b-only", action="store_true", help="the table and Figure 7 only, from the stored table.json")
    a = p.parse_args()
    if not (a.fig_only or a.fig_b_only):
        compute()
    rows = table()
    caps = ({} if a.fig_b_only else {FIG_A: figure_a(rows)}) | {FIG_B: figure_b(rows)}
    if a.fig_b_only:
        caps = load_json(od("captions.json")) | caps
    dump(caps, od("captions.json"))
    for k, v in caps.items():
        print(k, "|", v, flush=True)


if __name__ == "__main__":
    main()
