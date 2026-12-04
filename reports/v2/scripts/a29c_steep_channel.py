#!/usr/bin/env python3
"""Addendum 29c (second quick check on the Addendum 29 nonlinear pilot, Tennessee Valley): are the interior hillslope cells at the
slope limit beside channel cells whose stream-power bed slope is steeper than the critical slope? Stored output only: no solve, no
package change. Reads the Addendum 29 run (pilot/ surfaces and clipped cells at S_c 0.561321) and the Addendum 23 domain (lidar,
1 m D8 area and directions, the rasterised M&D study-area polygon; the barred `channels` and `channel_heads` layers are not read).

Rules, fixed here before any result of this check was computed (every one is listed in the report):
  - Interior hillslope cell, clipped cell, study area, valley floor: exactly a29b_clip_location.py's (the floor is recomputed with
    its function and constants and its cell count is asserted). "Hillslope" below means an interior cell that is not valley floor.
  - A: the Addendum 23 1 m lidar D8 drainage area (dom["A"], m2), the area the model's channel profile uses.
  - S0 = k_s A^-m with k_s = U / K0 (4.859, asserted) and m = 0.33. A channel cell is "steep" when S0 > 0.561321 (the reading).
  - Realised bed slope: (stored solved surface at the cell minus at its lidar D8 receiver) / the step length (1 m or sqrt 2 m);
    undefined where the cell has no receiver in the grid. "Steep (realised)" when it exceeds 0.561321; a cell with an undefined
    realised slope is not steep (realised). Reported beside the reading, not the reading.
  - Nearest channel cell of a hillslope cell: Euclidean between cell centres on the 1 m grid, over that network's channel cells
    (scipy's distance transform; ties as it returns them).
  - Scopes: inside the M&D study area (primary) and the whole domain; a hillslope cell is in a scope by its own position, whatever
    the position of its nearest channel cell. Channel-cell counts in a scope are by the channel cell's position.
  - S-1: on the first-pass network (N1) inside the study area, share_clipped = the share of clipped hillslope cells whose nearest
    channel cell is steep is at least 0.5, and share_clipped / share_all >= 2, where share_all is the same share over all interior
    hillslope cells (clipped or not).
  - S-2 (descriptive): per network and scope, the number and share of steep channel cells, gained / kept (gained = on the network,
    not on the lidar's; kept = on both; on the lidar's network every cell is "kept"). Runs are 8-connected sets of gained cells and
    of kept cells; a run's upper end is its cell with the smallest A; the median of that A over runs is reported, with the number
    of runs and the number whose upper end is steep. A run is in the study area when its upper-end cell is.
  - Figure: N1, study area; histograms of S0 at the nearest channel cell for clipped and for unclipped hillslope cells, each as a
    share of its own group, on 40 logarithmic bins from the smallest to the largest S0 present.
Outputs: <A29 run>/steepcheck/steepcheck.json, tables.md; reports/v2/figures/a29c/fig1_steep_channel.png.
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
from a21_common import receiver_flat  # noqa: E402
from a23_common import M, dump, json_ready, load_domain, load_json, slurm_record  # noqa: E402
from a26_common import run_parameters  # noqa: E402
from a28_common import NSC_SC, unpack  # noqa: E402
from a29_common import NETWORKS, REPO, network_mask, out_path  # noqa: E402
from a29b_clip_location import BLOCK_M, CROSS, FLOOR_SLOPE, FULL, PLAIN, block_slope  # noqa: E402

FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a29c")
KEY = f"{NSC_SC:.6g}"
S1_MIN_SHARE = 0.5
S1_MIN_ENRICHMENT = 2.0
FLOOR_CELLS_A29B = 138244
SCOPES = (("study_area", "M&D study area"), ("domain", "whole domain"))


def floor_mask(dom: dict[str, Any], n0: np.ndarray) -> np.ndarray:
    from scipy.ndimage import binary_dilation, label
    box = dom["rec"]["box"]
    S12 = block_slope(dom["Z"], dom["domain"], int(box["full_rows"][0]), int(box["full_cols"][0]), BLOCK_M)
    low = dom["domain"] & np.isfinite(S12) & (S12 < FLOOR_SLOPE)
    lab, _n = label(low, structure=CROSS)
    touch = np.unique(lab[binary_dilation(n0, structure=CROSS) & low])
    floor = np.isin(lab, touch[touch > 0]) & low
    assert int(floor.sum()) == FLOOR_CELLS_A29B, int(floor.sum())
    return floor


def run_heads(cells: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flat indices of the upper-end cell (smallest A) of every 8-connected run of `cells`, and the run sizes."""
    from scipy.ndimage import label
    lab, n = label(cells, structure=FULL)
    flat = np.flatnonzero(cells)
    idx = lab.ravel()[flat]
    order = np.lexsort((A.ravel()[flat], idx))
    first = np.searchsorted(idx[order], np.arange(1, n + 1))
    return flat[order][first], np.bincount(idx, minlength=n + 1)[1:]


def main() -> None:
    from scipy.ndimage import distance_transform_edt
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("steepcheck", "x")))
    os.makedirs(FIG_DIR, exist_ok=True)
    dom = load_domain()
    ny, nx = dom["shape"]
    poly, A = dom["poly"] & dom["domain"], dom["A"]
    ks = float(run_parameters(dom, "A1")["ks"])
    assert abs(ks - 4.859) < 5e-4, ks
    masks = {k: network_mask(k, dom) for k in NETWORKS}
    floor = floor_mask(dom, masks["N0"])
    recv = receiver_flat(dom["FD"])
    rr, cc = np.divmod(np.arange(ny * nx), nx)
    ok = recv >= 0
    step = np.full(ny * nx, np.nan)
    step[ok] = np.hypot(rr[ok] - recv[ok] // nx, cc[ok] - recv[ok] % nx)
    with np.errstate(divide="ignore", invalid="ignore"):
        S0 = ks * np.where(np.isfinite(A) & (A > 0), A, np.nan) ** (-M)
    a_crit = (ks / NSC_SC) ** (1.0 / M)
    pj = load_json(out_path("pilot", "pilot.json"))
    out: dict[str, Any] = {"S_c": NSC_SC, "k_s": ks, "m": M, "A_where_S0_equals_Sc_m2": a_crit, "rules": {"S1_min_share": S1_MIN_SHARE, "S1_min_enrichment": S1_MIN_ENRICHMENT}, "networks": {}}
    print(f"k_s {ks:.4f}; S0 = S_c at A = {a_crit:.0f} m2; floor {int(floor.sum()):,} cells [{time.time() - t0:.0f} s]", flush=True)
    fig_data: dict[str, np.ndarray] = {}
    for net in NETWORKS:
        cz = np.load(out_path("pilot", f"{net}_clip.npz"))
        interior = unpack(cz["interior"], (ny, nx))
        clip = unpack(cz[f"clip_{KEY}"], (ny, nx)) & interior
        assert int(clip.sum()) == pj["networks"][net]["where"]["lowest_converged"]["n_clipped_interior"], net
        Zm = np.load(out_path("pilot", f"{net}_sc{KEY}.npy")).astype(float).ravel()
        m = masks[net]
        assert np.isfinite(S0[m]).all(), net
        real = np.full(ny * nx, np.nan)
        real[ok] = (Zm[ok] - Zm[recv[ok]]) / step[ok]
        real = real.reshape(ny, nx)
        steep = m & (S0 > NSC_SC)
        steep_r = m & np.isfinite(real) & (real > NSC_SC)
        gained, kept = m & ~masks["N0"], m & masks["N0"]
        _d, (ir, ic) = distance_transform_edt(~m, return_indices=True)
        near_steep, near_steep_r, near_S0, near_gained = steep[ir, ic], steep_r[ir, ic], S0[ir, ic], gained[ir, ic]
        hill = interior & ~floor
        rec: dict[str, Any] = {"S1": {}, "S2": {}}
        ch = m.ravel()
        rel = np.abs(real.ravel()[ch] / S0.ravel()[ch] - 1.0)
        rec["realised_vs_S0"] = {"n_channel": int(ch.sum()), "n_realised_defined": int(np.isfinite(rel).sum()), "median_abs_rel_difference": float(np.nanmedian(rel)),
                                 "share_within_5pct": float(np.nanmean(rel <= 0.05)), "steep_by_both": int((steep & steep_r).sum()), "steep_by_S0_only": int((steep & ~steep_r).sum()),
                                 "steep_by_realised_only": int((steep_r & ~steep).sum())}
        for scope, _lab in SCOPES:
            sel = poly if scope == "study_area" else np.ones((ny, nx), dtype=bool)
            h, c = hill & sel, hill & clip & sel
            q: dict[str, Any] = {"n_hillslope": int(h.sum()), "n_clipped": int(c.sum()), "clipped_share_of_hillslope": float(c.sum() / h.sum())}
            for lab, flag in (("S0", near_steep), ("realised", near_steep_r)):
                sa, sc = float(flag[h].mean()), float(flag[c].mean()) if c.any() else float("nan")
                n_st, n_ns = int((h & flag).sum()), int((h & ~flag).sum())
                q[lab] = {"share_all": sa, "share_clipped": sc, "n_clipped_steep": int((c & flag).sum()), "enrichment": sc / sa if sa > 0 else None,
                          "clipped_share_where_nearest_steep": float((c & flag).sum() / max(n_st, 1)), "clipped_share_where_nearest_not_steep": float((c & ~flag).sum() / max(n_ns, 1)),
                          "n_hillslope_nearest_steep": n_st}
            q["nearest_is_gained"] = {"share_all": float(near_gained[h].mean()), "share_clipped": float(near_gained[c].mean()) if c.any() else None,
                                      "clipped_steep_and_gained": int((c & near_steep & near_gained).sum()), "clipped_steep_and_kept": int((c & near_steep & ~near_gained).sum()),
                                      "clipped_not_steep_and_gained": int((c & ~near_steep & near_gained).sum()), "clipped_not_steep_and_kept": int((c & ~near_steep & ~near_gained).sum())}
            q["S0_at_nearest"] = {g: {p: float(np.percentile(near_S0[sel_g], int(p))) for p in ("25", "50", "75")} for g, sel_g in (("clipped", c), ("unclipped", h & ~clip))}
            rec["S1"][scope] = q
            s2: dict[str, Any] = {}
            for kind, cells in (("all", m), ("gained", gained), ("kept", kept)):
                cs = cells & sel
                e: dict[str, Any] = {"n": int(cs.sum()), "n_steep": int((cs & steep).sum()), "share_steep": float((cs & steep).sum() / cs.sum()) if cs.any() else None,
                                     "n_steep_realised": int((cs & steep_r).sum()), "share_steep_realised": float((cs & steep_r).sum() / cs.sum()) if cs.any() else None}
                if kind != "all" and cells.any():
                    heads, _sizes = run_heads(cells, A)
                    heads = heads[sel.ravel()[heads]]
                    ah = A.ravel()[heads]
                    e |= {"n_runs": int(heads.size), "upper_end_A_median_m2": float(np.median(ah)) if ah.size else None,
                          "upper_end_A_q25_m2": float(np.percentile(ah, 25)) if ah.size else None, "upper_end_A_q75_m2": float(np.percentile(ah, 75)) if ah.size else None,
                          "n_runs_upper_end_steep": int((ah < a_crit).sum())}
                s2[kind] = e
            rec["S2"][scope] = s2
            if net == "N1" and scope == "study_area":
                fig_data = {"clipped": near_S0[c], "unclipped": near_S0[h & ~clip]}
        out["networks"][net] = rec
        q = rec["S1"]["study_area"]
        print(f"{net} study area: hillslope {q['n_hillslope']:,}, clipped {q['n_clipped']:,}; nearest channel steep: all {q['S0']['share_all']:.3f}, clipped {q['S0']['share_clipped']:.3f}, enrichment "
              f"{q['S0']['enrichment']:.2f} (realised: {q['realised']['share_all']:.3f}, {q['realised']['share_clipped']:.3f}); steep channel cells {rec['S2']['study_area']['all']['n_steep']:,} of "
              f"{rec['S2']['study_area']['all']['n']:,} [{time.time() - t0:.0f} s]", flush=True)
    q = out["networks"]["N1"]["S1"]["study_area"]["S0"]
    out["readings"] = {"S1": {"share_clipped": q["share_clipped"], "share_all": q["share_all"], "enrichment": q["enrichment"], "min_share": S1_MIN_SHARE, "min_enrichment": S1_MIN_ENRICHMENT,
                              "holds": bool(q["share_clipped"] >= S1_MIN_SHARE and q["enrichment"] >= S1_MIN_ENRICHMENT),
                              "realised": {k: out["networks"]["N1"]["S1"]["study_area"]["realised"][k] for k in ("share_clipped", "share_all", "enrichment")},
                              "whole_domain": {k: out["networks"]["N1"]["S1"]["domain"]["S0"][k] for k in ("share_clipped", "share_all", "enrichment")}}}
    print(f"readings {out['readings']}", flush=True)

    # ------------------------------------------------------------------ tables
    L = ["| network | scope | interior hillslope cells | of them at the limit | nearest channel cell steep: all hillslope cells | nearest channel cell steep: cells at the limit | enrichment | at the limit, where the nearest "
         "channel cell is steep | at the limit, where it is not | realised-slope version: all / at the limit / enrichment |", "|---|---|---|---|---|---|---|---|---|---|"]
    for net in NETWORKS:
        for scope, lab in SCOPES:
            q = out["networks"][net]["S1"][scope]
            s, r = q["S0"], q["realised"]
            L.append(f"| {PLAIN[net]} | {lab} | {q['n_hillslope']:,} | {q['n_clipped']:,} ({q['clipped_share_of_hillslope']:.2%}) | {s['share_all']:.1%} | {s['n_clipped_steep']:,} (**{s['share_clipped']:.1%}**) | "
                     f"**{s['enrichment']:.2f}** | {s['clipped_share_where_nearest_steep']:.2%} | {s['clipped_share_where_nearest_not_steep']:.2%} | {r['share_all']:.1%} / {r['share_clipped']:.1%} / {r['enrichment']:.2f} |")
    L += ["", "TABLE_S2", "", "| network | scope | channel cells | steep (S0 above S_c) | steep by the realised slope | gained cells: steep | kept cells: steep | gained runs: number, median A at the upper end (middle half), "
          "upper end steep | kept runs: number, median A at the upper end (middle half), upper end steep |", "|---|---|---|---|---|---|---|---|---|"]

    def runs(e: dict[str, Any]) -> str:
        if not e.get("n_runs"):
            return "–"
        return f"{e['n_runs']}; {e['upper_end_A_median_m2']:,.0f} m² ({e['upper_end_A_q25_m2']:,.0f} to {e['upper_end_A_q75_m2']:,.0f}); {e['n_runs_upper_end_steep']}"

    def st(e: dict[str, Any]) -> str:
        return "–" if not e["n"] else f"{e['n_steep']:,} of {e['n']:,} ({e['share_steep']:.1%})"

    for net in NETWORKS:
        for scope, lab in SCOPES:
            s2 = out["networks"][net]["S2"][scope]
            a = s2["all"]
            L.append(f"| {PLAIN[net]} | {lab} | {a['n']:,} | {a['n_steep']:,} ({a['share_steep']:.1%}) | {a['n_steep_realised']:,} ({a['share_steep_realised']:.1%}) | {st(s2['gained'])} | {st(s2['kept'])} | "
                     f"{runs(s2['gained'])} | {runs(s2['kept'])} |")
    open(out_path("steepcheck", "tables.md"), "w").write("\n".join(L) + "\n")

    # ------------------------------------------------------------------ figure
    c, u = fig_data["clipped"], fig_data["unclipped"]
    lo, hi = float(min(c.min(), u.min())), float(max(c.max(), u.max()))
    bins = np.logspace(np.log10(lo), np.log10(hi), 41)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for v, colour, lab in ((u, "0.45", f"hillslope cells not at the limit ({u.size:,})"), (c, "#d7191c", f"hillslope cells at the limit ({c.size:,})")):
        hgt, _ = np.histogram(v, bins=bins)
        ax.stairs(100.0 * hgt / v.size, bins, color=colour, lw=2.0, label=lab, fill=True, alpha=0.30)
        ax.stairs(100.0 * hgt / v.size, bins, color=colour, lw=2.0)
    ax.axvline(NSC_SC, color="k", ls="--", lw=1.4, label="the critical slope, 0.561")
    ax.set_xscale("log")
    ax.set_xlabel("stream-power bed slope S0 of the nearest channel cell (log axis; steeper to the right)")
    ax.set_ylabel("share of the group in each bin (%)")
    ax.set_title("Are the hillslope cells at the slope limit beside channel cells steeper than the critical slope?", fontsize=11)
    ax.grid(color="0.92", zorder=0)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    q1 = out["networks"]["N1"]["S1"]["study_area"]
    how = ("The model's own first-pass network, inside the M&D study area, critical slope 0.561. Every interior hillslope cell (valley floor left out) is placed by the stream-power bed slope S0 = 4.859 A^-0.33 of its "
           "nearest channel cell. Red: the cells at the slope limit. Grey: the cells not at it. Each curve is a share of its own group, in 40 bins of equal width on the logarithmic horizontal axis; the vertical axis is "
           "linear. Right of the dashed line the nearest channel cell is steeper than the critical slope (drainage area under about 700 m²).")
    what = (f"Nearest channel cell steeper than the critical slope: {q1['S0']['share_clipped']:.1%} of the {q1['n_clipped']:,} cells at the limit and {q1['S0']['share_all']:.1%} of all {q1['n_hillslope']:,} interior "
            f"hillslope cells (enrichment {q1['S0']['enrichment']:.2f}). Median S0 at the nearest channel cell: {q1['S0_at_nearest']['clipped']['50']:.2f} for cells at the limit (middle half "
            f"{q1['S0_at_nearest']['clipped']['25']:.2f} to {q1['S0_at_nearest']['clipped']['75']:.2f}), {q1['S0_at_nearest']['unclipped']['50']:.2f} for the others ({q1['S0_at_nearest']['unclipped']['25']:.2f} to "
            f"{q1['S0_at_nearest']['unclipped']['75']:.2f}).")
    fig.text(0.01, -0.01, f"How to read: {how}\nWhat it shows: {what}", ha="left", va="top", fontsize=8.5, wrap=True, transform=fig.transFigure)
    fig.savefig(os.path.join(FIG_DIR, "fig1_steep_channel.png"), dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    out["caption"] = {"how": how, "what": what}
    dump(json_ready(out), out_path("steepcheck", "steepcheck.json"))
    print(f"figure and json written [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
