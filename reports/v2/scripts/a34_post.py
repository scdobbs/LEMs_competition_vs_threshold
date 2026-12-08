#!/usr/bin/env python3
"""Addendum 34, Part A after the ladders (directive section 1, "Report").

  --stage profile   the check at D = 0.0025; S_c,1% and S_c,best at each D; the misfit profile, the best D, the range within 5 %
                    of the minimum, D / U and the D it implies at 35 m/Myr; readings D-1 and D-2. Writes parta/summary.json.
  --stage crest     at the best D and its S_c,1%: the 11 m crest curvature on the model's own crests against the lidar's on its own
                    crests (the Addendum 27 part A, panel A3 method; the lidar's value must reproduce that record). Also at the
                    D = 0.0025 surface of this addendum, which must reproduce Addendum 27's 1.7 x. Writes parta/crest.json.
  --stage kcheck    at the best D and its S_c,1%: K / K0 stepped from 1.0 by 0.05 each way, each solve from the previous converged
                    surface carried to the new channel elevations (Addendum 27's carried start), while the misfit falls (at least
                    one step each way, at most to 0.70 and 1.40); the fitted K / K0 is the vertex of the parabola through the three
                    lowest-misfit converged points. Resumable; counts toward the Part A guard. Writes kcheck/K_rows.parquet,
                    parta/kcheck.json.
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
from a23_common import ROAD_BUFFER_HILLTOP_M, dump, json_ready, load_domain, load_json, slurm_record  # noqa: E402
from a34_common import (  # noqa: E402
    CHECK_MISFIT,
    CHECK_SC,
    CHECK_SHARE,
    D1_MAX_FACTOR,
    D2_FACTOR,
    D2_TARGETS,
    D_FIELD,
    D_LADDER,
    GUARD_CORE_H,
    NEWTON_CAP,
    SC_LADDER,
    SHARE_RULE,
    U_CHANNEL,
    U_RIDGE,
    WITHIN,
    d_tag,
    out_path,
    sc_key,
    stamp,
)

K_STEP = 0.05
K_RANGE = (0.70, 1.40)
A27_OWN_CREST_LIDAR = 0.013784936030657852
A27_A1_RATIO = 1.7263231128756518


def ladder_rows() -> pd.DataFrame:
    fr = []
    for D in D_LADDER:
        p = out_path("ladder", f"{d_tag(D)}_rows.parquet")
        if os.path.exists(p):
            fr.append(pd.read_parquet(p).assign(D_ladder=D))
    return pd.concat(fr, ignore_index=True) if fr else pd.DataFrame()


def stage_profile(t0: float) -> None:
    df = ladder_rows()
    out: dict[str, Any] = {"per_D": {}, "core_h": float(df.wall_s.sum() / 3600.0), "n_solves": int(len(df)), "n_converged": int(df.converged.sum())}
    # the check
    ck = df[(df.kind == "check")]
    if len(ck):
        c = ck.iloc[0]
        ok = bool(c.converged and round(float(c.share_a26_rule) * 100, 2) == round(CHECK_SHARE * 100, 2) and abs(float(c.mse_poly) - CHECK_MISFIT) < 0.05)
        lad25 = df[(df.kind == "ladder") & (np.abs(df.D_ladder - D_FIELD) < 1e-12) & df.converged]
        a26_on_ladder = lad25[lad25.share_a26_rule <= SHARE_RULE]
        out["check"] = {"S_c": CHECK_SC, "converged": bool(c.converged), "share_a26_rule": float(c.share_a26_rule), "share_hill_sa": float(c.share_hill_sa), "mse_poly": float(c.mse_poly),
                        "expected_share": CHECK_SHARE, "expected_misfit": CHECK_MISFIT, "passes": ok,
                        "a26_rule_on_this_ladder_S_c": float(a26_on_ladder.S_c.min()) if len(a26_on_ladder) else None}
        print(f"CHECK: S_c {CHECK_SC:.6f} at D {D_FIELD}: Addendum 26's rule {c.share_a26_rule:.4%}, misfit {c.mse_poly:.2f}, converged {bool(c.converged)} -> {'passes' if ok else 'FAILS'}", flush=True)
    else:
        out["check"] = {"passes": None, "note": "the check solve has not run"}
    lad = df[df.kind == "ladder"]
    for D in D_LADDER:
        g = lad[np.abs(lad.D_ladder - D) < 1e-12].sort_values("S_c", ascending=False)
        q: dict[str, Any] = {"D": D, "n_solves": int(len(g)), "n_converged": int(g.converged.sum()), "complete": bool(len(g) == len(SC_LADDER)), "core_h": float(g.wall_s.sum() / 3600.0)}
        conv = g[g.converged]
        ok1 = conv[conv.share_hill_sa <= SHARE_RULE]
        if len(ok1):
            r = ok1.loc[ok1.S_c.idxmin()]
            below = g[g.S_c < r.S_c]
            q["sc_1pct"] = {"S_c": float(r.S_c), "mse_poly": float(r.mse_poly), "share_hill_sa": float(r.share_hill_sa), "share_a26_rule": float(r.share_a26_rule), "mse_all": float(r.mse_all),
                            "resolved": bool((below.converged & (below.share_hill_sa > SHARE_RULE)).any()), "n_not_converged_below": int((~below.converged).sum()), "at_ladder_bottom": bool(abs(r.S_c - min(SC_LADDER)) < 1e-12)}
        ok26 = conv[conv.share_a26_rule <= SHARE_RULE]
        if len(ok26):
            r = ok26.loc[ok26.S_c.idxmin()]
            q["sc_1pct_a26_rule"] = {"S_c": float(r.S_c), "mse_poly": float(r.mse_poly), "share_a26_rule": float(r.share_a26_rule), "share_hill_sa": float(r.share_hill_sa)}
        if len(conv):
            r = conv.loc[conv.mse_poly.idxmin()]
            q["sc_best"] = {"S_c": float(r.S_c), "mse_poly": float(r.mse_poly), "share_hill_sa": float(r.share_hill_sa), "share_a26_rule": float(r.share_a26_rule),
                            "at_lowest_converged": bool(abs(r.S_c - conv.S_c.min()) < 1e-12), "at_ladder_bottom": bool(abs(r.S_c - min(SC_LADDER)) < 1e-12)}
        out["per_D"][d_tag(D)] = q

    def profile(key: str) -> dict[str, Any]:
        pts = [(q["D"], q[key]["mse_poly"], q[key]["S_c"]) for q in out["per_D"].values() if key in q]
        if not pts:
            return {"note": "no D has an entry"}
        Ds, ms, scs = (np.array(v) for v in zip(*pts, strict=True))
        j = int(np.argmin(ms))
        lim = WITHIN * ms[j]
        lo = j
        while lo > 0 and ms[lo - 1] <= lim:
            lo -= 1
        hi = j
        while hi < Ds.size - 1 and ms[hi + 1] <= lim:
            hi += 1
        return {"D": Ds.tolist(), "mse_poly": ms.tolist(), "S_c": scs.tolist(), "best_D": float(Ds[j]), "best_mse_poly": float(ms[j]), "best_S_c": float(scs[j]), "within_limit": float(lim),
                "range_D": [float(Ds[lo]), float(Ds[hi])], "range_factor": float(Ds[hi] / Ds[lo]), "range_open_low": bool(lo == 0), "range_open_high": bool(hi == Ds.size - 1),
                "best_at_edge": bool(j in (0, Ds.size - 1)), "n_D": int(Ds.size), "all_within": [float(d) for d, m in zip(Ds, ms, strict=True) if m <= lim]}

    out["profile_1pct"] = p1 = profile("sc_1pct")
    out["profile_best"] = profile("sc_best")
    out["profile_1pct_a26_rule"] = profile("sc_1pct_a26_rule")
    if "best_D" in p1:
        bd = p1["best_D"]
        out["best"] = {"D": bd, "S_c_1pct": p1["best_S_c"], "mse_poly": p1["best_mse_poly"], "D_over_U_m2": bd / U_CHANNEL, "D_at_35": bd * U_RIDGE / U_CHANNEL,
                       "surface": out_path("ladder", f"{d_tag(bd)}_sc{sc_key(p1['best_S_c'])}.npy")}
        complete = all(q["complete"] for q in out["per_D"].values())
        out["D_1"] = {"rule": f"the D whose misfit at S_c,1% is within 5 % of the minimum span at most a factor of {D1_MAX_FACTOR:g}", "range_D": p1["range_D"], "factor": p1["range_factor"],
                      "open_low": p1["range_open_low"], "open_high": p1["range_open_high"], "holds": bool(p1["range_factor"] <= D1_MAX_FACTOR),
                      "ladders_complete": complete}
        out["D_2"] = {k: {"target": v, "ratio": bd / v, "holds": bool(1 / D2_FACTOR <= bd / v <= D2_FACTOR)} for k, v in D2_TARGETS.items()}
        print(f"best D {bd:g} (S_c,1% {p1['best_S_c']:g}, misfit {p1['best_mse_poly']:.1f}); within 5 %: {p1['range_D']} (factor {p1['range_factor']:.2f}; open low {p1['range_open_low']}, high {p1['range_open_high']}); "
              f"D-1 {'holds' if out['D_1']['holds'] else 'fails'}; D-2 (a) {out['D_2']['a']['holds']} (b) {out['D_2']['b']['holds']}; D/U {bd / U_CHANNEL:.1f} m2 -> D at 35 m/Myr {bd * U_RIDGE / U_CHANNEL:.5f}", flush=True)
    dump(json_ready(out), out_path("parta", "summary.json"))
    show = lad[["D_ladder", "S_c", "converged", "stop_reason", "n_iter", "wall_s", "flux_rel_error", "mse_poly", "share_hill_sa", "share_a26_rule"]]
    with pd.option_context("display.width", 250, "display.max_rows", 400):
        print(show.to_string(), flush=True)
    print(f"Part A: {len(df)} solves, {out['core_h']:.1f} core-h [{time.time() - t0:.0f} s]", flush=True)


def stage_crest(t0: float) -> None:
    from a25_common import own_crest_set
    sm = load_json(out_path("parta", "summary.json"))
    dom = load_domain()
    road = dom["road_dist"] <= ROAD_BUFFER_HILLTOP_M
    surf: dict[str, dict[str, Any]] = {"obs": {"Z": dom["Z"], "plain": "Real landscape (lidar)"}}
    b = sm["best"]
    surf["best"] = {"Z": np.load(b["surface"]).astype(float), "plain": f"Nonlinear split model at the best D {b['D']:g}, S_c {b['S_c_1pct']:g}", "D": b["D"], "S_c": b["S_c_1pct"]}
    q25 = sm["per_D"][d_tag(D_FIELD)]
    if "sc_1pct" in q25 and abs(b["D"] - D_FIELD) > 1e-12:
        s25 = q25["sc_1pct"]["S_c"]
        surf["field"] = {"Z": np.load(out_path("ladder", f"{d_tag(D_FIELD)}_sc{sc_key(s25)}.npy")).astype(float), "plain": f"Nonlinear split model at D 0.0025, S_c {s25:g}", "D": D_FIELD, "S_c": s25}
    ck = out_path("ladder", f"{d_tag(D_FIELD)}_sc{sc_key(CHECK_SC)}.npy")
    if os.path.exists(ck):
        surf["check"] = {"Z": np.load(ck).astype(float), "plain": "Nonlinear split model at D 0.0025, S_c 0.561321 (the Addendum 26 fit, solved again here)", "D": D_FIELD, "S_c": CHECK_SC}
    rec: dict[str, Any] = {"per_surface": {}}
    for k, v in surf.items():
        t1 = time.perf_counter()
        own = own_crest_set(v["Z"], road, dom["poly"])
        own.pop("mask")
        rec["per_surface"][k] = {"plain": v["plain"], "D": v.get("D"), "S_c": v.get("S_c"), "own_crest_curvature": own["C_median"], "ci68": own["ci68"], "n": own["n_in_poly"], "n_segments": own["n_segments"],
                                 "U_over_D": (U_CHANNEL / v["D"]) if v.get("D") else None}
        print(f"{k}: own crests ({own['n_in_poly']} px) 11 m curvature {own['C_median']:.5f} [{time.perf_counter() - t1:.0f} s]", flush=True)
    lid = rec["per_surface"]["obs"]["own_crest_curvature"]
    assert abs(lid / A27_OWN_CREST_LIDAR - 1) < 1e-9, (lid, A27_OWN_CREST_LIDAR)
    for q in rec["per_surface"].values():
        q["ratio_to_lidar"] = q["own_crest_curvature"] / lid
        q["over_U_over_D"] = (q["own_crest_curvature"] / q["U_over_D"]) if q["U_over_D"] else None
    if "check" in rec["per_surface"]:
        rec["a27_reproduced"] = {"ratio": rec["per_surface"]["check"]["ratio_to_lidar"], "a27": A27_A1_RATIO, "ok": bool(abs(rec["per_surface"]["check"]["ratio_to_lidar"] / A27_A1_RATIO - 1) < 0.01)}
    dump(json_ready(rec), out_path("parta", "crest.json"))
    print(f"crest: best D ratio to the lidar {rec['per_surface']['best']['ratio_to_lidar']:.2f}; Addendum 27 reproduced: {rec.get('a27_reproduced')} [{time.time() - t0:.0f} s]", flush=True)


def stage_kcheck(cap: int, t0: float) -> None:
    from a23_common import M
    from a24_common import load_box
    from a26_common import domain_nonlinear_model, keep_masks, run_parameters, to_grid_filled
    from a29_pilot import evaluate
    from a34_ladder import part_a_core_h

    from lemcvt.models.common import precompute_channel_network, solve_hillslope_diffusion
    sm = load_json(out_path("parta", "summary.json"))
    b = sm["best"]
    D, S_c = float(b["D"]), float(b["S_c_1pct"])
    print(f"ESTIMATE kcheck: K / K0 from 1.0 by {K_STEP} each way while the misfit falls; Addendum 27's carried K chain took 710 to 820 s per solve; 4 to 8 solves expected = 0.9 to 1.8 h on 1 CPU. Part A so far "
          f"{part_a_core_h():.1f} core-h of {GUARD_CORE_H:.0f}.", flush=True)
    dom = load_box()
    prm = run_parameters(dom, "A1")
    mask = dom["net_C"].copy()
    rows_path = out_path("kcheck", "K_rows.parquet")
    rows: list[dict[str, Any]] = pd.read_parquet(rows_path).to_dict("records") if os.path.exists(rows_path) else []

    def surf_path(k: float) -> str:
        return b["surface"] if abs(k - 1.0) < 1e-9 else out_path("kcheck", f"K{k:.3f}.npy")

    def solve(k: float, k_from: float) -> dict[str, Any] | None:
        done = [r for r in rows if abs(r["K_over_K0"] - k) < 1e-9]
        if done:
            return done[0]
        used = part_a_core_h()
        if used > GUARD_CORE_H:
            print(f"GUARD: {used:.1f} core-h used by Part A; stopping before K / K0 {k:g}", flush=True)
            return None
        f = domain_nonlinear_model(dom, prm["U"], prm["K0"] * k)
        gd = f.grid_data
        n = gd["n"]
        z_prev = np.load(surf_path(k_from)).astype(float)[gd["rev_j"], gd["rev_i"]]
        zc_all, _ds, k_out, bc_inds, _bc = precompute_channel_network(gd, M, prm["U"], prm["K0"] * k)
        cm = mask[gd["rev_j"], gd["rev_i"]].copy()
        cm[k_out] = True
        fixed = cm.copy()
        fixed[bc_inds] = True
        hmask = ~fixed
        hs = np.nonzero(hmask)[0]
        h2r = np.full(n, -1, dtype=int)
        h2r[hs] = np.arange(hs.size)
        g = np.zeros(n)
        g[cm] = zc_all[cm] - z_prev[cm]
        h = solve_hillslope_diffusion(gd, hs, h2r, hmask, 1.0, g, cm, bc_inds, np.zeros(n), 0.0)
        z0 = z_prev.copy()
        z0[hs] += h[hs]
        r0, Z, _gc, _gi = evaluate(f, dom, D, S_c, mask, keep_masks(gd, dom), z0, prm["U"], cap)
        Zg, holes = to_grid_filled(dom, Z)
        row = r0 | {"K_over_K0": float(k), "K": prm["K0"] * k, "from_K_over_K0": float(k_from), "max_abs_change_at_channel_m": float(np.abs(g).max()), "surface_holes": holes, "time": stamp(), "job": os.environ.get("SLURM_JOB_ID")}
        if row["converged"]:
            np.save(surf_path(k), Zg.astype(np.float32))
        rows.append(row)
        pd.DataFrame(rows).to_parquet(rows_path, index=False)
        print(f"K / K0 {k:g} (from {k_from:g}, carried): Newton {'converged' if row['converged'] else 'NOT converged'} ({row['stop_reason']}) in {row['n_iter']} it, {row['wall_s']:.0f} s; misfit {row['mse_poly']:.2f}; "
              f"mass {row['flux_rel_error']:+.1e} [{time.time() - t0:.0f} s]", flush=True)
        return row

    base = b["mse_poly"]
    pts: dict[float, float] = {1.0: base}
    stopped = None
    for sign in (-1.0, 1.0):
        prev_k, prev_m = 1.0, base
        while True:
            k = round(prev_k + sign * K_STEP, 10)
            if not (K_RANGE[0] - 1e-9 <= k <= K_RANGE[1] + 1e-9):
                break
            row = solve(k, prev_k)
            if row is None:
                stopped = "guard"
                break
            if not row["converged"]:
                stopped = f"not converged at K / K0 {k:g}"
                break
            pts[k] = float(row["mse_poly"])
            if row["mse_poly"] > prev_m:
                break
            prev_k, prev_m = k, float(row["mse_poly"])
        if stopped == "guard":
            break
    ks = np.array(sorted(pts))
    ms = np.array([pts[k] for k in ks])
    j = int(np.argmin(ms))
    rec: dict[str, Any] = {"D": D, "S_c": S_c, "points": {f"{k:g}": float(m) for k, m in zip(ks, ms, strict=True)}, "lowest_point": float(ks[j]), "stopped": stopped, "rows": rows,
                           "core_h": float(sum(r["wall_s"] for r in rows) / 3600.0)}
    if 0 < j < ks.size - 1:
        p = np.polyfit(ks[j - 1: j + 2], ms[j - 1: j + 2], 2)
        v = float(-p[1] / (2 * p[0]))
        rec["K_over_K0"] = v
        rec["mse_at_vertex"] = float(np.polyval(p, v))
        rec["within_10pct_of_K0"] = bool(0.9 <= v <= 1.1)
    else:
        rec["K_over_K0"] = None
        rec["note"] = "the lowest point is at the end of the points solved; no bracket"
    dump(json_ready(rec), out_path("parta", "kcheck.json"))
    print(f"K check at D {D:g}, S_c {S_c:g}: points {rec['points']}; fitted K / K0 {rec['K_over_K0']}; stopped {stopped} [{time.time() - t0:.0f} s]", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["profile", "crest", "kcheck"])
    p.add_argument("--newton-max-iter", type=int, default=NEWTON_CAP)
    a = p.parse_args()
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("parta", "x")))
    if a.stage == "profile":
        stage_profile(t0)
    elif a.stage == "crest":
        stage_crest(t0)
    else:
        stage_kcheck(a.newton_max_iter, t0)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
