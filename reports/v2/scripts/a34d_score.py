#!/usr/bin/env python3
"""Scorecard follow-up a34c-10: channel heads, hilltop curvature and hillslope gradient of the two split-model surfaces solved on
their own networks at K0 and D/U 71 m (a34d_loops.py: LS71 linear, NL71 nonlinear), and the head figure. No solve; 2 CPUs.

Head scoring is the a33b test's, unchanged (a33b_hitrate.rates and a33_common.pair_misfit on Addendum 33's flow-path distance to
the 67 mapped heads; heads inside the M&D study area; the area x slope2 rule at 876.3 m2 on the 12 m grid). As in Addendum 33:
  - a surface's heads are the heads of the network its scored pass was solved on: for the linear loop the rule's seeds on the
    surface of the pass before (asserted to reproduce the stored network); for the nonlinear loop, whose seeds under the minimum
    area are removed, the upper ends of the network after the minimum-area rule;
  - the all-heads misfit pairs from the larger set (the model's heads when the two are equal in number).
Added, table only: the heads the rule finds on the scored surface itself (the network the next pass would have been solved on;
for NL71 after the minimum-area rule). For a loop that has settled the two sets are the same to within 0.5 % of network cells.
Curvature and gradient are measured exactly as the scorecard's (a34c_measure): the median 11 m curvature on the surface's own
crests inside the study area and the median 2 m gradient over the scorecard's hillslope cells, each divided by the lidar's.
The figure is a33b's with the two new points added and the earlier split-model points in a lighter shade; it is written to
reports/v2/figures/a34c/fig4_heads_DU71.png (the a33b figure is not touched).
Writes <A34C run>/du71/score/{table.json, table.md, caption.json, dist_<row>.npy}.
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
from a23_common import RESULTS_ROOT, ROAD_BUFFER_HILLTOP_M, dump, json_ready, load_json, slurm_record  # noqa: E402
from a33_common import out_path as a33_out  # noqa: E402
from a33b_hitrate import COL, MARK, N_MAPPED, rates  # noqa: E402
from a34c_measure import A34B_RUN  # noqa: E402
from a34d_loops import D_71, SC_71, out_path  # noqa: E402

FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures", "a34c", "fig4_heads_DU71.png")
NAMES = {"LS71": "Linear split model on its own network, K₀ and D/U 71 m", "NL71": "Nonlinear split model on its own network (minimum-area rule), K₀ and D/U 71 m, S_c 0.50",
         "LS71_next": "Linear split model, K₀ and D/U 71 m: heads the rule finds on the scored surface", "NL71_next": "Nonlinear split model, K₀ and D/U 71 m: heads the rule finds on the scored surface (minimum-area rule)"}


def compute() -> None:
    from a24_common import load_box
    from a25_common import gradient_sigma, own_crest_set
    from a25_common import out_path as a25_out
    from a27_heads import mask_from_surface
    from a28_common import B_STAR, c_star, unpack
    from a29_hollow import load_a28_field
    from a32_common import apply_min_area
    from a33_common import FlowDistance, channel_tops, pair_misfit
    from a34b_measure import hillslope_set
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("score", "x")))
    print("ESTIMATE a34d_score: two surfaces, about 1 min each for crests and gradient, the head rule twice each and the flow-path distances: about 5 min on 2 CPUs.", flush=True)
    dom = load_box()
    nx = dom["shape"][1]
    C = c_star()
    poly = dom["poly"] & dom["domain"]
    f, _fz = load_a28_field()
    mapped = f.head_cell_row.to_numpy(dtype=np.int64) * nx + f.head_cell_col.to_numpy(dtype=np.int64)
    assert mapped.size == N_MAPPED
    fd = FlowDistance(dom, mapped)
    road = dom["road_dist"] <= ROAD_BUFFER_HILLTOP_M
    hs = hillslope_set(dom)
    lid = load_json(os.path.join(RESULTS_ROOT, A34B_RUN, "measures.json"))["per_surface"]["lidar"]

    def bits(name: str, k: int) -> np.ndarray:
        return unpack(np.load(out_path(f"{name}_masks.npz"))[f"it{k}"], dom["shape"])

    def head_row(seeds: np.ndarray, mask: np.ndarray, code: str) -> dict[str, Any]:
        s = np.asarray(seeds, dtype=np.int64)
        s_in = s[poly.ravel()[s]]
        Dm = fd.matrix(s_in).astype(np.float32).astype(float)
        np.save(out_path("score", f"dist_{code}.npy"), Dm.astype(np.float32))
        src = "model" if s_in.size >= mapped.size else "mapped"
        a = pair_misfit(Dm, src)
        return {"name": NAMES[code], "n_heads": int(s_in.size), "n_heads_all": int(s.size), "n_channel_cells": int(mask.sum()), "rates": rates(Dm), "rms_m": a["rms_m"], "median_m": a["median_m"], "source": src,
                "n_pairs": a["n_pairs"], "n_no_partner": a["n_no_partner"]}

    def shape_row(Z: np.ndarray) -> dict[str, Any]:
        o = own_crest_set(Z, road, dom["poly"])
        g = gradient_sigma(Z)[hs]
        g = g[np.isfinite(g)]
        return {"crest_curvature": o["C_median"], "crest_ci68": o["ci68"], "n_crest": o["n_in_poly"], "n_segments": o["n_segments"], "gradient": float(np.median(g)),
                "crest_ratio": (o["C_median"] / lid["crest_curvature"]) if o["C_median"] else None, "gradient_ratio": float(np.median(g)) / lid["gradient"]}

    rows: dict[str, Any] = {}
    loops: dict[str, Any] = {}
    # ---- the linear loop
    rec = load_json(out_path("LS71.json"))
    k = int(rec["used_iteration"])
    Zk = np.load(out_path(f"LS71_it{k}.npy")).astype(float)
    Zprev = np.load(out_path(f"LS71_it{k - 1}.npy")).astype(float) if k > 1 else np.load(a25_out("fits", "split_field_surfaces.npz"))["SP_f35_25"].astype(float)
    net = bits("LS71", k)
    prev = mask_from_surface(Zprev, dom, B_STAR, C)
    assert np.array_equal(prev["mask"], net), "the linear loop's scored network is not reproduced from the surface of the pass before"
    rows["LS71"] = head_row(prev["seed_rows"] * nx + prev["seed_cols"], net, "LS71") | {"shape": shape_row(Zk), "scored_pass": k, "status": rec["status"], "mse_poly": rec["iterations"][k - 1]["mse_poly"]}
    nxt = mask_from_surface(Zk, dom, B_STAR, C)
    rows["LS71_next"] = head_row(nxt["seed_rows"] * nx + nxt["seed_cols"], nxt["mask"], "LS71_next") | {"share_changed_from_scored_network": float((nxt["mask"] ^ net).sum() / net.sum())}
    loops["LS71"] = {q: rec.get(q) for q in ("status", "used_iteration", "n_iterations", "cycle_length", "K", "D", "U", "start")} | {
        "passes": [{q: it.get(q) for q in ("iteration", "n_heads", "n_mask", "change", "mse_poly", "wall_s")} for it in rec["iterations"]]}
    print("LS71", rows["LS71"], flush=True)
    # ---- the nonlinear loop
    rec = load_json(out_path("NL71.json"))
    k = int(rec["scored_pass"])
    Zk = np.load(out_path(f"NL71_it{k}.npy")).astype(float)
    net = bits("NL71", k)
    pk = rec["passes"][k]
    assert pk["pass"] == k
    rows["NL71"] = head_row(channel_tops(net, dom), net, "NL71") | {"shape": shape_row(Zk), "scored_pass": k, "status": rec["status"], "mse_poly": pk["mse_poly"], "verdict": pk["verdict"],
                                                                     "limit_study_area": pk["limit"]["study_area"]}
    raw = mask_from_surface(Zk, dom, B_STAR, C)
    nm, _cut = apply_min_area(raw["mask"], dom, float(rec["A_min_m2"]))
    rows["NL71_next"] = head_row(channel_tops(nm, dom), nm, "NL71_next") | {"share_changed_from_scored_network": float((nm ^ net).sum() / net.sum()), "n_heads_rule": raw["n_heads"]}
    cum = [float(p["core_h_used"]) for p in rec["passes"]]
    loops["NL71"] = {q: rec.get(q) for q in ("status", "scored_pass", "n_passes", "cycle_length", "K", "D", "U", "S_c", "A_min_m2", "retry_ladder", "core_h_solves", "flagged")} | {
        "passes": [{q: p.get(q) for q in ("pass", "n_heads_rule", "n_tops", "n_raw", "n_removed_min_area", "n_mask", "change", "verdict", "attempt", "n_newton", "mse_poly")}
                   | {"core_h": c - (cum[i - 1] if i else 0.0), "n_solves": len(p["solves"]), "share_hillslope_limit": p["limit"]["study_area"]["share_hillslope"], "share_floor_limit": p["limit"]["study_area"]["share_floor"]}
                   for i, (p, c) in enumerate(zip(rec["passes"], cum, strict=True))],
        "stopped_pass": None if "stopped_pass" not in rec else {q: rec["stopped_pass"].get(q) for q in ("pass", "n_heads_rule", "n_mask", "change", "stop")} | {
            "solves": [{q: s_.get(q) for q in ("key", "verdict", "n_iter", "rel_residual", "wall_s")} for s_ in rec["stopped_pass"]["solves"]]}}
    print("NL71", rows["NL71"], flush=True)
    # ---- a surface accepted under the mass-balance tolerance (the a34c-10 addendum): where the imbalance sits
    imb_path = out_path(f"NL71_imb_it{k}.npy")
    if pk["verdict"] == "accepted_mass_flagged":
        from a29c_steep_channel import floor_mask
        from a32_common import CONTROL_HILLSLOPE_SHARE
        G = np.load(imb_path).astype(float)
        hill = np.isfinite(G)
        v = np.abs(G[hill])
        thr = float(np.percentile(v, 99.0))
        top = hill & (np.abs(G) >= thr)
        cells = np.flatnonzero(top)
        own = channel_tops(net, dom)
        own = own[poly.ravel()[own]]
        fd_own = FlowDistance(dom, own)
        rng = np.random.default_rng(20261208)
        ctrl = rng.choice(np.flatnonzero(hill), size=cells.size, replace=False)

        def near(cs: np.ndarray) -> dict[str, int]:
            a_ = np.array([fd.to_targets(int(c)).min() <= 50.0 for c in cs.tolist()])
            b_ = np.array([fd_own.to_targets(int(c)).min() <= 50.0 for c in cs.tolist()])
            return {"n": int(cs.size), "within_50m_of_a_mapped_head": int(a_.sum()), "within_50m_of_an_own_head": int(b_.sum()), "within_50m_of_either": int((a_ | b_).sum())}
        zc = np.load(out_path("NL71_clip.npz"))
        clip_k, int_k = unpack(zc[f"clip_it{k}"], dom["shape"]), unpack(zc[f"interior_it{k}"], dom["shape"])
        floor = floor_mask(dom, dom["net_C"])
        rows["NL71"]["imbalance"] = {
            "mass_balance_error": pk["flux_rel_error"], "rel_residual": pk["rel_residual"], "n_hillslope_cells": int(hill.sum()), "sum_over_cells_over_n": float(-G[hill].mean()),
            "threshold_abs_imbalance_over_U": thr, "median_abs_imbalance_over_U": float(np.median(v)), "max_abs_imbalance_over_U": float(v.max()),
            "top1pct": near(cells) | {"share_of_summed_abs_imbalance": float(v[v >= thr].sum() / v.sum()), "net_sum_over_n": float(-G[top].sum() / hill.sum()), "in_study_area": int((top & poly).sum()),
                                      "on_valley_floor": int((top & floor).sum()), "at_slope_limit": int((top & clip_k).sum()), "next_to_a_channel_cell": int((top & ~int_k).sum())},
            "random_1pct_of_hillslope_cells": near(ctrl) | {"in_study_area": int(poly.ravel()[ctrl].sum()), "on_valley_floor": int(floor.ravel()[ctrl].sum()), "at_slope_limit": int(clip_k.ravel()[ctrl].sum()),
                                                            "next_to_a_channel_cell": int((~int_k).ravel()[ctrl].sum())},
            "n_own_heads": int(own.size), "share_hillslope_at_limit_study_area": pk["limit"]["study_area"]["share_hillslope"], "control_share_hillslope_at_limit": CONTROL_HILLSLOPE_SHARE}
        print("NL71 imbalance", rows["NL71"]["imbalance"], flush=True)
    dump(json_ready({"D": D_71, "S_c": SC_71, "rows": rows, "loops": loops, "lidar": {"crest_curvature": lid["crest_curvature"], "gradient": lid["gradient"]}}), out_path("score", "table.json"))
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


# labels of the earlier points (a33b); the linear one was run at the Addendum 23 fit, not at Heimsath's D
OLD = {"SCF": "Linear split, own network,\nfitted K and D (D/U 304 m)", "NL1": "Nonlinear split, one pass,\nD/U 38 m", "NLS": "Nonlinear split, one pass,\nminimum area, D/U 38 m"}
NEW = {"LS71": "Linear split model,\nown network, D/U 71 m", "NL71": "Nonlinear split model,\nown network, D/U 71 m"}
BASE = {"OBS": "Real landscape,\narea × slope² rule", "AD1": "AD model,\nshare-of-uplift rule", "ADR": "AD model,\nincision-to-diffusion rule", "ADAS": "AD model,\narea × slope² rule"}
NCOL = {"LS71": "#b2182b", "NL71": "#e6550d"}
NMARK = {"LS71": "s", "NL71": "D"}
LIGHT = {"SCF": "#e8b4ba", "NL1": "#f9d3bf", "NLS": "#f9d3bf"}


def table_and_figure(pos: dict[str, tuple[float, float]]) -> None:
    T = load_json(out_path("score", "table.json"))
    old = load_json(a33_out("hitrate", "table.json"))["rows"]
    rows = {k: old[k] for k in ("OBS", "AD1", "ADR", "ADAS", "SCF", "NL1", "NLS")} | {k: T["rows"][k] for k in ("LS71", "NL71", "LS71_next", "NL71_next")}

    def line(k: str) -> str:
        r, q = rows[k], rows[k]["rates"]
        return (f"| {r['name']} | {r['n_heads']:,} | " + " | ".join(f"{'**' if x == '50' else ''}{q[x]['hit_rate']:.2f}{'**' if x == '50' else ''} ({q[x]['mapped_hit']})" for x in ("25", "50", "100")) + " | "
                + " | ".join(f"{'**' if x == '50' else ''}{q[x]['accuracy']:.2f}{'**' if x == '50' else ''} ({q[x]['heads_within']:,})" for x in ("25", "50", "100")) + f" | {r['rms_m']:.0f} | {r['median_m']:.0f} |")
    md = ["TABLE heads", "", "| surface and rule | heads inside the study area | hit rate at 25 m (mapped heads hit, of 67) | hit rate at 50 m | hit rate at 100 m | accuracy at 25 m (its heads near a mapped head) | "
          "accuracy at 50 m | accuracy at 100 m | all-heads misfit, root of H (m) | median pair distance (m) |", "|---|---|---|---|---|---|---|---|---|---|"]
    md += [line(k) for k in ("OBS", "LS71", "NL71", "SCF", "NL1", "NLS", "AD1", "ADR", "ADAS", "LS71_next", "NL71_next")]
    md += ["", "TABLE shape", "", "| surface | network | crest cells (segments) | hilltop curvature ÷ lidar | hillslope gradient ÷ lidar |", "|---|---|---|---|---|"]
    for k in ("LS71", "NL71"):
        s = T["rows"][k]["shape"]
        md.append(f"| {NAMES[k]} | its own, pass {T['rows'][k]['scored_pass']} | {s['n_crest']:,} ({s['n_segments']}) | {s['crest_ratio']:.2f} | {s['gradient_ratio']:.2f} |")
    open(out_path("score", "table.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14.5, 6.8), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.6})
    lab = BASE | OLD | NEW
    col = dict(COL) | LIGHT | NCOL
    mark = dict(MARK) | NMARK
    order = ["OBS", "AD1", "ADR", "ADAS", "SCF", "NL1", "NLS", "LS71", "NL71"]
    for k in order:
        q = rows[k]["rates"]
        light = k in OLD
        ax.plot([q[x]["hit_rate"] for x in ("25", "50", "100")], [q[x]["accuracy"] for x in ("25", "50", "100")], color=col[k], lw=1.2 if light else 1.8, alpha=0.9, zorder=2 if light else 3)
        ax.scatter(q["50"]["hit_rate"], q["50"]["accuracy"], marker=mark[k], s=260 if mark[k] == "*" else (70 if light else 130), color=col[k], edgecolors="0.55" if light else "k", linewidths=0.8, zorder=4 if light else 6, clip_on=False)
        ax.annotate(lab[k], (q["50"]["hit_rate"], q["50"]["accuracy"]), xytext=pos[k], textcoords="data", fontsize=8 if light else 9, ha="left", va="center", color="0.45" if light else "k", zorder=7,
                    fontweight="bold" if k in NEW else "normal", arrowprops={"arrowstyle": "-", "color": "0.6" if light else "0.3", "lw": 0.7, "shrinkB": 6})
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(color="0.92", zorder=0)
    ax.set_xlabel("hit rate: share of the 67 mapped heads with one of\nthe surface's heads within 50 m (further right is better)", fontsize=9)
    ax.set_ylabel("accuracy: share of the surface's heads that are\nwithin 50 m of a mapped head (higher is better)", fontsize=9)
    ax.set_title("heads found, and heads that are not spurious\n(the top-right corner is best; lines join 25, 50 and 100 m)")
    bars = ["OBS", "LS71", "NL71", "SCF", "NL1", "NLS", "AD1", "ADR", "ADAS"]
    y = np.arange(len(bars))[::-1]
    bx.barh(y, [rows[k]["rms_m"] for k in bars], color=[col[k] for k in bars], edgecolor=["0.55" if k in OLD else "k" for k in bars], linewidth=0.5, height=0.65, zorder=3)
    bx.scatter([rows[k]["median_m"] for k in bars], y, marker="D", s=34, color="w", edgecolors="k", linewidths=1.2, zorder=5, label="median pair distance")
    bx.axvline(rows["OBS"]["rms_m"], color="k", ls="--", lw=1.2, zorder=4, label="the real landscape's bar (reference)")
    bx.set_yticks(y)
    bx.set_yticklabels([lab[k] for k in bars])
    for t, k in zip(bx.get_yticklabels(), bars, strict=True):
        t.set_color("0.45" if k in OLD else "k")
        t.set_fontweight("bold" if k in NEW else "normal")
    bx.set_xlabel("all-heads misfit: root of the mean squared flow-path distance of the pairs (m)\n(lower is better)")
    bx.set_title("distance between the surface's heads\nand the mapped heads, every head counted")
    bx.grid(axis="x", color="0.92", zorder=0)
    bx.set_xlim(0, 400)
    bx.legend(loc="upper right", fontsize=9)
    fig.suptitle("Do the split models still put their channel heads where the field heads are at the field's K and D/U of 71 m?", y=1.0, fontsize=13)

    def r50(k: str) -> dict:
        return rows[k]["rates"]["50"]
    what = (f"At K₀ and D/U 71 m, each on its own channel network, the linear split model finds {r50('LS71')['hit_rate']:.2f} of the 67 mapped heads within 50 m with {r50('LS71')['accuracy']:.2f} of its "
            f"{rows['LS71']['n_heads']} heads near one, and the nonlinear split model {r50('NL71')['hit_rate']:.2f} with {r50('NL71')['accuracy']:.2f} of its {rows['NL71']['n_heads']} "
            f"(real landscape under the same rule: {r50('OBS')['hit_rate']:.2f} and {r50('OBS')['accuracy']:.2f}); their all-heads misfits are {rows['LS71']['rms_m']:.0f} m and {rows['NL71']['rms_m']:.0f} m "
            f"against the real landscape's {rows['OBS']['rms_m']:.0f} m. "
            f"The lighter points are the earlier split-model runs (linear at its fitted K and D, D/U 304 m; nonlinear at D/U 38 m), and the AD model and the real landscape are as before.")
    fig.text(0.01, -0.02, f"What it shows: {what}", ha="left", va="top", fontsize=9, wrap=True, transform=fig.transFigure)
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    assert "a33b" not in FIG
    fig.savefig(FIG, dpi=160, bbox_inches="tight", facecolor="white")
    dump({"what": what}, out_path("score", "caption.json"))
    print(what, flush=True)


# label positions (data coordinates) of the left panel, placed by hand after looking at the render; presentation only
POS = {"OBS": (0.70, 0.50), "AD1": (0.70, 0.12), "ADR": (0.50, 0.04), "ADAS": (0.03, 0.47), "SCF": (0.45, 0.72), "NL1": (0.03, 0.63), "NLS": (0.03, 0.76), "LS71": (0.62, 0.22), "NL71": (0.03, 0.90)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fig-only", action="store_true")
    a = p.parse_args()
    if not a.fig_only:
        compute()
    table_and_figure(POS)


if __name__ == "__main__":
    main()
