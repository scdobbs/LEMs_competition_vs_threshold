#!/usr/bin/env python3
"""Addendum 29d (third quick check on the Addendum 29 nonlinear pilot, Tennessee Valley): if the model's own first-pass network
loses its channel cells that are steeper than the critical slope, does the share of hillslope cells at the slope limit fall to
about the control's? One new solve (a retry allowed); no package change.

  --stage solve     the trimmed network, the receiver check, the solve (and the one retry); 1 CPU
  --stage report    the comparison table, the map, the readings; no solve

Rules, fixed here before any result of this check was computed (every one is listed in the report):
  - A_min = (k_s / S_c)^(1/m) with k_s = U / K0 (4.859), S_c = 0.561321, m = 0.33; asserted within 1 m2 of 693.
  - Trimmed network = the first-pass network (N1, 22,427 cells) less its gained cells (on N1, not on the lidar's network) whose
    Addendum 23 1 m lidar D8 area A is below A_min. Kept cells are not touched.
  - Receiver check: every remaining channel cell's lidar D8 receiver is a remaining channel cell, an outlet cell, a cell outside the
    domain, or absent (the cell drains off the grid). If any cell fails, the stage records it and stops before the solve.
  - Solve: a29_pilot.evaluate unchanged (the nonlinear split model, flux form, tangent clip, U = 65 m/Myr, D = 0.0025 m2/yr,
    K = K0, the Addendum 23 domain options), S_c = 0.561321, Newton cap an argument (60). Start: the stored first-pass solve at
    S_c 0.561321, every cell at its stored elevation (the trimmed cells start at their former bed elevation and are hillslope
    unknowns). "Converged" is the Newton stopping test, as in the pilot. If it does not converge: one retry, the same solve started
    from the stored first-pass solve at S_c 0.58. Nothing else.
  - Interior cell, clipped cell: the pilot's (returned by evaluate). Valley floor, study area: a29b's. Steep nearest channel cell,
    its share and enrichment: a29c's, on the network of each row (for the trimmed network the steep cells are, by construction,
    only kept cells with A < A_min, if any).
  - Shares, per scope (whole domain; inside the M&D study area): cells at the limit / interior cells ("all"); non-floor cells at
    the limit / interior cells ("hillslope", the a29b V-1 measure); non-floor cells at the limit / non-floor interior cells.
  - T-1: the trimmed solve converges (the first solve or the retry) and, inside the study area, cells at the limit / interior
    cells is at most 0.010.
  - T-2 (descriptive): cells trimmed (whole domain, study area), and the change in the shares inside and outside the study area.
  - Added, descriptive: the interior hillslope cells whose nearest channel cell on the untrimmed network was steep ("formerly beside
    a steep cell"), and the others: the share of each at the limit before and after the trim.
Outputs: <A29 run>/trim/ (N1T_rows.parquet, N1T_sc0.561321.npy, N1T_clip.npz, trim.json, tables.md);
reports/v2/figures/a29d/fig1_trimmed_solve.png.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a21_common import receiver_flat  # noqa: E402
from a23_common import M, dump, json_ready, slurm_record  # noqa: E402
from a24_common import load_box  # noqa: E402
from a26_common import run_parameters  # noqa: E402
from a28_common import NSC_SC, unpack  # noqa: E402
from a29_common import NEWTON_CAP, REPO, S_PER_NEWTON_ITER, network_mask, out_path, stamp  # noqa: E402

FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a29d")
KEY = f"{NSC_SC:.6g}"
RETRY_KEY = "0.58"
A_MIN_EXPECT = 693.0
T1_MAX = 0.010
TAG = "N1T"
PLAIN = {"N0": "the lidar's network (control)", "N1": "the model's own first-pass network, untrimmed", "N1T": "the first-pass network, trimmed"}
SCOPES = (("study_area", "M&D study area"), ("outside", "outside the study area"), ("domain", "whole domain"))


def a_min(dom: dict[str, Any]) -> tuple[float, float]:
    ks = float(run_parameters(dom, "A1")["ks"])
    assert abs(ks - 4.859) < 5e-4, ks
    am = (ks / NSC_SC) ** (1.0 / M)
    assert abs(am - A_MIN_EXPECT) < 1.0, am
    return am, ks


def trimmed_network(dom: dict[str, Any]) -> dict[str, Any]:
    am, ks = a_min(dom)
    n0, n1 = network_mask("N0", dom), network_mask("N1", dom)
    gained = n1 & ~n0
    cut = gained & (dom["A"] < am)
    mask = n1 & ~cut
    assert not (n0 & n1 & ~mask).any()
    ny, nx = dom["shape"]
    recv = receiver_flat(dom["FD"])
    cells = np.flatnonzero(mask)
    r = recv[cells]
    has = r >= 0
    ok = ~has
    rr = r[has]
    ok[has] = mask.ravel()[rr] | dom["outlets"].ravel()[rr] | ~dom["domain"].ravel()[rr]
    return {"mask": mask, "cut": cut, "gained": gained, "n0": n0, "n1": n1, "A_min": am, "ks": ks, "n_cut": int(cut.sum()), "n_cut_in_study_area": int((cut & dom["poly"]).sum()), "n_mask": int(mask.sum()),
            "receiver_fail": cells[~ok], "n_receiver_absent": int((~has).sum())}


def stage_solve(cap: int) -> None:
    from a26_common import domain_nonlinear_model, keep_masks, to_grid_filled
    from a29_pilot import evaluate
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("trim", "x")))
    est = (60 + 30 * S_PER_NEWTON_ITER + 25 * S_PER_NEWTON_ITER) / 3600.0
    print(f"ESTIMATE: one solve on 1 CPU at ~{S_PER_NEWTON_ITER:.0f} s per Newton iteration (Addendum 29). The start is the first-pass solve with about 1,300 channel cells freed, not a neighbouring S_c, so about 25 "
          f"iterations (0.5 h) are expected, not the 7 to 9 of the pilot's warm starts. If the first solve fails on the line search (the pilot's failures took 10 to 52 iterations) there is one retry. Estimate "
          f"for the job, a first solve failing after 30 iterations and a retry of 25: {est:.1f} h = core-h. Worst case, both to the cap of {cap}: {2 * cap * S_PER_NEWTON_ITER / 3600:.1f} h. Resumable.", flush=True)
    dom = load_box()
    prm = run_parameters(dom, "A1")
    tn = trimmed_network(dom)
    print(f"A_min {tn['A_min']:.1f} m2 (k_s {tn['ks']:.4f}); trimmed {tn['n_cut']:,} gained cells ({tn['n_cut_in_study_area']:,} inside the study area); network {tn['n_mask']:,} cells; receiver check: "
          f"{tn['receiver_fail'].size} cells fail, {tn['n_receiver_absent']} drain off the grid [{time.time() - t0:.0f} s]", flush=True)
    np.savez_compressed(out_path("trim", "network.npz"), mask=np.packbits(tn["mask"]), cut=np.flatnonzero(tn["cut"]).astype(np.int32), receiver_fail=tn["receiver_fail"].astype(np.int32))
    if tn["receiver_fail"].size:
        print("STOP: the trim leaves channel cells whose receiver is not a channel, outlet or boundary cell; no solve", flush=True)
        return
    f = domain_nonlinear_model(dom, prm["U"], prm["K0"])
    gd = f.grid_data
    keep = keep_masks(gd, dom)
    rows_path, clip_path = out_path("trim", f"{TAG}_rows.parquet"), out_path("trim", f"{TAG}_clip.npz")
    rows: list[dict[str, Any]] = pd.read_parquet(rows_path).to_dict("records") if os.path.exists(rows_path) else []
    clips: dict[str, np.ndarray] = dict(np.load(clip_path)) if os.path.exists(clip_path) else {}
    for attempt, start_key in ((1, KEY), (2, RETRY_KEY)):
        done = [r for r in rows if r["attempt"] == attempt]
        if done:
            row = done[0]
        else:
            z_init = np.load(out_path("pilot", f"N1_sc{start_key}.npy")).astype(float)[gd["rev_j"], gd["rev_i"]]
            r0, Z, g_clip, g_int = evaluate(f, dom, prm["D"], NSC_SC, tn["mask"], keep, z_init, prm["U"], cap)
            Zg, holes = to_grid_filled(dom, Z)
            row = r0 | {"network": TAG, "attempt": attempt, "start": f"the stored first-pass solve at S_c {start_key}", "surface_holes": holes, "time": stamp(), "job": os.environ.get("SLURM_JOB_ID")}
            rows.append(row)
            if row["converged"]:
                np.save(out_path("trim", f"{TAG}_sc{KEY}.npy"), Zg.astype(np.float32))
            clips[f"clip_attempt{attempt}"] = np.packbits(g_clip)
            clips["interior"] = np.packbits(g_int)
            np.savez_compressed(clip_path, **clips)
            pd.DataFrame(rows).to_parquet(rows_path, index=False)
            print(f"attempt {attempt} (from {row['start']}): Newton {'converged' if row['converged'] else 'NOT converged'} ({row['stop_reason']}) in {row['n_iter']} it, {row['wall_s']:.0f} s; interior clipped "
                  f"{row['frac_clipped_interior']:.4%}; mse_poly {row['mse_poly']:.2f}; mass {row['flux_rel_error']:+.1e} [{time.time() - t0:.0f} s]", flush=True)
        if row["converged"]:
            break
    print(f"done: {'converged' if rows[-1]['converged'] else 'no converged solve'} after {len(rows)} attempt(s) [{time.time() - t0:.0f} s]", flush=True)


def stage_report() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from a23_figs import ROAD_GREY, hs_image
    from a29c_steep_channel import floor_mask
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from scipy.ndimage import distance_transform_edt
    t0 = time.time()
    os.makedirs(FIG_DIR, exist_ok=True)
    dom = load_box()
    ny, nx = dom["shape"]
    domain, poly, A = dom["domain"], dom["poly"] & dom["domain"], dom["A"]
    tn = trimmed_network(dom)
    assert not tn["receiver_fail"].size
    floor = floor_mask(dom, tn["n0"])
    with np.errstate(divide="ignore", invalid="ignore"):
        S0 = tn["ks"] * np.where(np.isfinite(A) & (A > 0), A, np.nan) ** (-M)
    sel = {"study_area": poly, "outside": domain & ~poly, "domain": np.ones((ny, nx), dtype=bool)}
    trows = pd.read_parquet(out_path("trim", f"{TAG}_rows.parquet")).sort_values("attempt").to_dict("records")
    final = trows[-1]
    tz = np.load(out_path("trim", f"{TAG}_clip.npz"))
    src: dict[str, dict[str, Any]] = {}
    for net in ("N0", "N1"):
        cz = np.load(out_path("pilot", f"{net}_clip.npz"))
        r = pd.read_parquet(out_path("pilot", f"{net}_rows.parquet"))
        src[net] = {"mask": tn["n0"] if net == "N0" else tn["n1"], "interior": unpack(cz["interior"], (ny, nx)), "clip": unpack(cz[f"clip_{KEY}"], (ny, nx)), "row": r[r.key == KEY].iloc[0].to_dict()}
    src[TAG] = {"mask": tn["mask"], "interior": unpack(tz["interior"], (ny, nx)), "clip": unpack(tz[f"clip_attempt{final['attempt']}"], (ny, nx)), "row": final}
    _d, (ir, ic) = distance_transform_edt(~tn["n1"], return_indices=True)
    formerly = (tn["n1"] & (S0 > NSC_SC))[ir, ic]
    out: dict[str, Any] = {"S_c": NSC_SC, "A_min_m2": tn["A_min"], "n_trimmed": tn["n_cut"], "n_trimmed_in_study_area": tn["n_cut_in_study_area"], "n_network_trimmed": tn["n_mask"],
                           "attempts": [{k: r[k] for k in ("attempt", "start", "converged", "n_iter", "stop_reason", "flux_rel_error", "mse_poly", "mse_all", "frac_clipped_interior", "wall_s")} for r in trows], "rows": {}}
    for net, q in src.items():
        interior, clip, m = q["interior"], q["clip"] & q["interior"], q["mask"]
        steep = m & (S0 > NSC_SC)
        _d, (jr, jc) = distance_transform_edt(~m, return_indices=True)
        near_steep = steep[jr, jc]
        row = q["row"]
        rec: dict[str, Any] = {"n_channel": int(m.sum()), "n_steep_channel": int(steep.sum()), "converged": bool(row["converged"]), "n_iter": int(row["n_iter"]), "stop_reason": row["stop_reason"],
                               "flux_rel_error": float(row["flux_rel_error"]), "mse_poly": float(row["mse_poly"]), "scopes": {}}
        for scope, s in sel.items():
            it, c = interior & s, clip & s
            h, ch = it & ~floor, c & ~floor
            sa = float(near_steep[h].mean())
            sc = float(near_steep[ch].mean()) if ch.any() else None
            e: dict[str, Any] = {"n_interior": int(it.sum()), "n_clipped": int(c.sum()), "share_all": float(c.sum() / it.sum()), "n_clipped_floor": int((c & floor).sum()), "n_clipped_hillslope": int(ch.sum()),
                                 "share_hillslope_of_interior": float(ch.sum() / it.sum()), "share_hillslope_of_hillslope": float(ch.sum() / h.sum()), "steep_share_all_hillslope": sa, "steep_share_clipped": sc,
                                 "steep_enrichment": (sc / sa) if (sc is not None and sa > 0) else None}
            for lab, g in (("formerly_beside_steep", formerly), ("not_formerly_beside_steep", ~formerly)):
                e[lab] = {"n_hillslope": int((h & g).sum()), "n_clipped": int((ch & g).sum()), "share_clipped": float((ch & g).sum() / max(int((h & g).sum()), 1))}
            rec["scopes"][scope] = e
        out["rows"][net] = rec
    t = out["rows"][TAG]
    v = t["scopes"]["study_area"]["share_all"]
    out["readings"] = {"T1": {"converged": t["converged"], "value": v, "max": T1_MAX, "holds": bool(t["converged"] and v <= T1_MAX), "control": out["rows"]["N0"]["scopes"]["study_area"]["share_all"],
                              "untrimmed": out["rows"]["N1"]["scopes"]["study_area"]["share_all"]}}
    print(f"readings {out['readings']} [{time.time() - t0:.0f} s]", flush=True)

    L = ["| network | channel cells (steep) | Newton | iterations | mass-balance error | misfit inside the study area (m²) |", "|---|---|---|---|---|---|"]
    for net in ("N0", "N1", TAG):
        r = out["rows"][net]
        L.append(f"| {PLAIN[net]} | {r['n_channel']:,} ({r['n_steep_channel']:,}) | {'converged' if r['converged'] else 'not converged'} ({r['stop_reason']}) | {r['n_iter']} | {r['flux_rel_error']:+.1e} | {r['mse_poly']:.1f} |")
    L += ["", "TABLE_2", "", "| network | scope | interior cells | at the limit, all | of them valley floor | hillslope cells at the limit ÷ interior cells | ÷ interior hillslope cells | nearest channel cell steep: all hillslope / "
          "at the limit / enrichment |", "|---|---|---|---|---|---|---|---|"]
    for net in ("N0", "N1", TAG):
        for scope, lab in SCOPES:
            e = out["rows"][net]["scopes"][scope]
            st = "none steep" if out["rows"][net]["n_steep_channel"] == 0 else (f"{e['steep_share_all_hillslope']:.1%} / " + ("–" if e["steep_share_clipped"] is None else f"{e['steep_share_clipped']:.1%}") + " / "
                                                                                + ("–" if e["steep_enrichment"] is None else f"{e['steep_enrichment']:.2f}"))
            L.append(f"| {PLAIN[net]} | {lab} | {e['n_interior']:,} | {e['n_clipped']:,} (**{e['share_all']:.2%}**) | {e['n_clipped_floor']:,} | {e['n_clipped_hillslope']:,} ({e['share_hillslope_of_interior']:.2%}) | "
                     f"{e['share_hillslope_of_hillslope']:.2%} | {st} |")
    L += ["", "TABLE_3", "", "| network | scope | hillslope cells formerly beside a steep cell: at the limit | the other hillslope cells: at the limit |", "|---|---|---|---|"]
    for net in ("N1", TAG):
        for scope, lab in SCOPES:
            e = out["rows"][net]["scopes"][scope]
            a, b = e["formerly_beside_steep"], e["not_formerly_beside_steep"]
            L.append(f"| {PLAIN[net]} | {lab} | {a['n_clipped']:,} of {a['n_hillslope']:,} ({a['share_clipped']:.2%}) | {b['n_clipped']:,} of {b['n_hillslope']:,} ({b['share_clipped']:.2%}) |")
    open(out_path("trim", "tables.md"), "w").write("\n".join(L) + "\n")

    # ------------------------------------------------------------------ the map (trimmed solve)
    q = src[TAG]
    clip = q["clip"] & q["interior"]
    fig, ax = plt.subplots(figsize=(13.5, 13.5 * ny / nx + 0.6))
    ax.imshow(np.where(domain, hs_image(dom["Z"]), np.nan), cmap="gray", vmin=0, vmax=1, interpolation="nearest", zorder=1)
    rr, cc = np.nonzero((dom["road_dist"] <= 0.5) & domain)
    ax.scatter(cc, rr, s=0.15, color=ROAD_GREY, marker="s", linewidths=0, zorder=3)
    im = np.zeros((ny, nx, 4))
    im[clip & floor] = (0.12, 0.47, 0.71, 0.9)
    im[clip & ~floor] = (0.84, 0.10, 0.11, 0.9)
    ax.imshow(im, interpolation="nearest", zorder=4)
    for mk, colour, size, z in ((tn["mask"] & tn["n0"], "#08306b", 0.25, 5), (tn["mask"] & ~tn["n0"], "#00e5ff", 0.25, 5), (tn["cut"], "#ffe600", 1.6, 7)):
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
    ax.set_title("With the steep channel tips removed from the model's own first-pass network, where are the cells at the slope limit?", fontsize=12)
    leg = [Patch(color=(0.84, 0.10, 0.11), label="at the slope limit: hillslope"), Patch(color=(0.12, 0.47, 0.71), label="at the slope limit: valley floor"),
           Line2D([], [], color="#ffe600", lw=3, label="trimmed channel cells (bed steeper than the critical slope)"), Line2D([], [], color="#00e5ff", lw=2, label="gained channel cells that remain"),
           Line2D([], [], color="#08306b", lw=2, label="kept channel cells (also on the lidar's network)"), Line2D([], [], color="k", lw=1.6, label="M&D study area"), Line2D([], [], color=ROAD_GREY, lw=1.5, label="roads (TIGER)")]
    fig.legend(handles=leg, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    ed, es, eu = t["scopes"]["domain"], t["scopes"]["study_area"], out["rows"]["N1"]["scopes"]
    how = ("The Addendum 23 domain on the 1 m lidar hillshade (light from the upper left, north up); the black line is the M&D study area. The nonlinear split model is solved at a critical slope of 0.561 on its own "
           "first-pass network with the gained channel cells of drainage area under 693 m² removed (yellow); those cells are hillslope in this solve. Red: interior hillslope cells held at the slope limit. Blue: the "
           "same on a valley floor (12 m slope under 0.10, joined to a channel of the lidar's network). Cyan: gained channel cells that remain. Dark blue: channel cells also on the lidar's network. Compare with "
           "Figure 1 of the 1605 report, which shows the untrimmed solve.")
    what = (f"{tn['n_cut']:,} channel cells trimmed ({tn['n_cut_in_study_area']:,} inside the study area). The solve {'converged' if t['converged'] else 'did not converge'} in {t['n_iter']} iterations. Cells at the "
            f"limit, whole domain: {ed['n_clipped']:,} ({ed['share_all']:.2%} of interior cells; untrimmed {eu['domain']['share_all']:.2%}), of them {ed['n_clipped_floor']:,} on valley floor. Inside the study area: "
            f"{es['n_clipped']:,} ({es['share_all']:.2%}; untrimmed {eu['study_area']['share_all']:.2%}), of them {es['n_clipped_floor']:,} on valley floor.")
    fig.text(0.01, -0.005, f"How to read: {how}\nWhat it shows: {what}", ha="left", va="top", fontsize=9, wrap=True, transform=fig.transFigure)
    path = os.path.join(FIG_DIR, "fig1_trimmed_solve.png")
    for dpi in (170, 130, 100):
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        if os.path.getsize(path) <= 5_000_000:
            break
    plt.close(fig)
    out["caption"] = {"how": how, "what": what}
    dump(json_ready(out), out_path("trim", "trim.json"))
    print(f"tables, figure and json written [{time.time() - t0:.0f} s]", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["solve", "report"])
    p.add_argument("--newton-max-iter", type=int, default=NEWTON_CAP)
    a = p.parse_args()
    if a.stage == "solve":
        stage_solve(a.newton_max_iter)
    else:
        stage_report()


if __name__ == "__main__":
    main()
