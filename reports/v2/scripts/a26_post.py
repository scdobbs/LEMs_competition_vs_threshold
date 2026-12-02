#!/usr/bin/env python3
"""Addendum 26 post-processing: the readings N-1 to N-3, G-1, G-2 (directive section 6), the planner's expectations held or not, and the
report tables. Inputs <run>/nl/*, erstar/erstar.json, measures/measures_{A,B}.json, fits/dx*_{AD,split}.json, grids/dx*/grid.json.
Outputs <run>/post/metrics.json, rules.json, tables.md. usage: a26_post.py
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a26_common import (  # noqa: E402
    ALL_SPACINGS,
    G1_FACTOR,
    G2_RANGE,
    N1_FACTOR,
    N2_FACTOR,
    N2_LOW_SC,
    N3_CREST_RANGE,
    N3_SLOPE_RANGE,
    RUNS,
    SC_LINEAR,
    SC_RUNS,
    a23_path,
    dump,
    fixed_values,
    json_ready,
    load_domain,
    load_json,
    out_path,
    references,
    run_parameters,
)


def fmt(x: Any, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:.{nd}f}"


def ci(c: dict[str, Any] | None, nd: int = 4) -> str:
    if not c or c.get("median") is None:
        return "–"
    return f"{c['median']:.{nd}f} ({c['ci68'][0]:.{nd}f}–{c['ci68'][1]:.{nd}f})" if c.get("ci68") else f"{c['median']:.{nd}f}"


def within(x: float | None, rng: tuple[float, float]) -> bool:
    return bool(x is not None and np.isfinite(x) and rng[0] <= x <= rng[1])


def maybe(path: str) -> dict[str, Any] | None:
    return load_json(path) if os.path.exists(path) else None


def main() -> None:
    t0 = time.time()
    dom = load_domain()
    fv = fixed_values(dom)
    ref = references()
    best_split, best_ad = ref["best_split"], ref["best_AD"]
    plane = ref["baseline"]["plane"]["mse"]
    summ = maybe(out_path("nl", "summary.json")) or {"runs": {}}
    ers = maybe(out_path("erstar", "erstar.json"))
    MA = maybe(out_path("measures", "measures_A.json"))
    MB = maybe(out_path("measures", "measures_B.json"))
    sc_e = ers["primary"]["S_c_fit"]["S_c"] if ers else None
    L: list[str] = []
    rules: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {"fixed": fv, "best": {"split": best_split, "AD": best_ad, "plane": plane}, "S_c_erstar": sc_e}

    # ------------------------------------------------------------------ fixed values and the runs
    L += ["## Fixed values and the Part A runs (directive 2.3)", "", "| quantity | value | source |", "| --- | --- | --- |",
          "| U | 65 m/Myr (primary); 35 (A3) | Heimsath et al. 1999 |", "| field D | 0.0025 m²/yr (A1, A3, A4, A5); 0.0032 (A2) | 50 cm²/yr × 0.5; × 1.4 / 2.2 |",
          f"| k_s (domain, m = 0.33) | {fv['ks']:.3f} | Addendum 23 |", f"| K₀ = U / k_s | {fv['K0']['65']:.3e} at U = 65; {fv['K0']['35']:.3e} at U = 35 | |",
          f"| channel set | the 876 m² area × slope² rule, {dom['net_C'].sum():,} cells (Addendum 23 12 m-seeded network) | Addendum 21–23 |",
          "| hillslope law | flux form ∇·(D ∇z / (1 − (|∇z|/S_c)²)) = −U, Newton, tangent clip (N15) | Roering et al. 1999; Addendum 9 N11 |",
          f"| references | linear split best fit {best_split:.1f} m²; AD best fit {best_ad:.1f}; plane {plane:.1f} | Addendum 23, 25 |",
          f"| E*–R* S_c (section 2.2) | {fmt(sc_e, 3)} | this addendum |", ""]
    L += ["| run | U (m/Myr) | D (m²/yr) | K | fitted |", "| --- | --- | --- | --- | --- |"]
    for k in RUNS:
        q = RUNS[k]
        L.append(f"| {q['plain'].split(':')[0]} | {q['U'] * 1e6:.0f} | {q['D']:.4f} | {'K₀' if q['K'] == 'K0' else 'fitted'} | {q['fitted']} |")
    L.append("")

    # ------------------------------------------------------------------ E*-R*
    if ers:
        L += ["## E*–R* on the lidar (directive 2.2)", "", "| network traced to | pixels used | L_H median (m) | R median (m) | 2 S̄ / (C_ht L_H), median (68 %); 1 = linear | S̄ / (C_ht L_H) literal | S_c (68 %) | E* median at the fit |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for name, lab in (("mapped", "the mapped-head network (primary)"), ("net_C_876", "the 876 m² network"), ("A_ge_1e3", "A ≥ 10³ m²"), ("A_ge_1e4", "A ≥ 10⁴ m²")):
            q = ers["networks"][name]
            L.append(f"| {lab} | {q['n_used']} of {q['n_pixels']} | {q['L_H_median_m']:.0f} | {q['R_median_m']:.1f} | {ci(q['ratio_normalised'], 3)} | {q['ratio_literal']['median']:.3f} | "
                     f"{ci(q['S_c_fit'] | {'median': q['S_c_fit']['S_c'], 'ci68': q['S_c_fit'].get('S_c_ci68')}, 3)}{' (at bound)' if q['S_c_fit'].get('at_bound') else ''} | {q['E_star_median_at_fit']:.1f} |")
        L += ["", f"Curve verification: published form against the integrated 1-D profile, max relative difference {ers['curve_verification']['max_rel_diff']:.1e} (tolerance 1e-6); "
              f"linear limit R*/E* → {ers['curve_verification']['linear_limit_R_over_E']:.4f} (= 1/4 at these definitions, not 1/2 as Addendum 8 wrote; the normalised ratio reads 1 on a linear hillslope).", ""]
        metrics["erstar"] = {k: {kk: vv for kk, vv in v.items() if kk != "bins"} for k, v in ers["networks"].items()}

    # ------------------------------------------------------------------ Part A: runs, N-1, N-2
    L += ["## Part A runs (directive 2.4): the best converged point of each run", "",
          "| run | fitted | best S_c | ÷ E*–R* S_c | K ÷ K₀ | misfit in polygon (m²) | ÷ linear split best (416.0) | ÷ AD best (611.6) | whole domain (m²) | outcome | clipped all / interior | evaluations (converged / no steady / not converged) | N-1 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    part_a: dict[str, Any] = {}
    for run in SC_RUNS + ["A4"]:
        rec = summ["runs"].get(run, {})
        b = rec.get("best")
        c = rec.get("counts") or {}
        if run == "A4" and rec.get("counts") and not rec.get("K_fitted"):
            sr = rec.get("stop_rule_post") or {}
            L.append(f"| A4 | {RUNS[run]['fitted']} | – | – | not fitted | – | – | – | – | **stopped by the stop rule**: {sr.get('not_converged', c.get('not_converged', 0))} of {rec['n_evaluations']} evaluations not converged "
                     f"({100 * rec['frac_not_converged']:.0f} %; Newton met its test on {rec.get('n_newton_converged')}); {rec.get('n_converged_K_not_K0', 0)} converged at K ≠ K₀ | – | {c.get('converged', 0)} / {c.get('no_steady_solution', 0)} / {c.get('not_converged', 0)} | – |")
            part_a[run] = {"best": None, "counts": c, "stopped": sr, "n_newton_converged": rec.get("n_newton_converged")}
            continue
        if not b:
            L.append(f"| {run} | {RUNS[run]['fitted']} | – | – | – | – | – | – | – | {rec.get('status', 'no converged evaluation')} | – | {c.get('converged', 0)} / {c.get('no_steady_solution', 0)} / {c.get('not_converged', 0)} | – |")
            part_a[run] = {"best": None, "counts": c}
            continue
        n1 = bool(b["mse_poly"] <= N1_FACTOR * best_split and b["outcome"] == "converged")
        part_a[run] = {"best": b, "ratio_split": b["mse_poly"] / best_split, "ratio_AD": b["mse_poly"] / best_ad, "N1": n1, "counts": c, "S_c_over_erstar": (b["S_c"] / sc_e) if sc_e else None}
        L.append(f"| {run} | {RUNS[run]['fitted']} | {b['S_c']:.3f} | {fmt(part_a[run]['S_c_over_erstar'])} | {b.get('K_over_K0', 1.0):.3f} | {b['mse_poly']:.1f} | {b['mse_poly'] / best_split:.2f} | {b['mse_poly'] / best_ad:.2f} | "
                 f"{b['mse_all']:.1f} | {b['outcome']} | {b['frac_clipped_all']:.4f} / {b['frac_clipped_interior']:.4f} | {c.get('converged', 0)} / {c.get('no_steady_solution', 0)} / {c.get('not_converged', 0)} | "
                 f"{'holds' if n1 else 'fails'}{' (primary)' if run == 'A1' else ''} |")
    a5 = summ["runs"].get("A1", {}).get("A5")
    if a5:
        L.append(f"| A5 (A1 at the E*–R* S_c) | none | {a5['S_c']:.3f} | 1.00 | 1.000 | {a5['mse_poly']:.1f} | {a5['mse_poly'] / best_split:.2f} | {a5['mse_poly'] / best_ad:.2f} | {a5['mse_all']:.1f} | {a5['outcome']} | "
                 f"{a5['frac_clipped_all']:.4f} / {a5['frac_clipped_interior']:.4f} | – | – |")
        part_a["A5"] = {"row": a5, "ratio_split": a5["mse_poly"] / best_split if a5["outcome"] == "converged" else None}
    L.append("")
    a1 = part_a.get("A1", {})
    b1 = a1.get("best")
    rules.append({"reading": "N-1, the split model works at the field D with nonlinear hillslopes", "rule": f"A1 (U = 65, D = 0.0025, K = K₀, S_c fitted) misfit ≤ {N1_FACTOR} × the linear split best fit ({N1_FACTOR * best_split:.0f} m²), converged",
                  "value": (f"{b1['mse_poly']:.1f} m², {a1['ratio_split']:.2f} × ({b1['outcome']}, S_c {b1['S_c']:.3f}); A2 {fmt(part_a.get('A2', {}).get('ratio_split'))} ×, A3 {fmt(part_a.get('A3', {}).get('ratio_split'))} ×, A5 " + (f"{part_a['A5']['ratio_split']:.2f} ×" if part_a.get('A5', {}).get('ratio_split') else (f"{part_a['A5']['row']['outcome'].replace('_', ' ')} at S_c {part_a['A5']['row']['S_c']:.3f}" if 'A5' in part_a else 'not evaluated')) if b1 else "no converged A1 evaluation"),
                  "result": "holds" if (b1 and a1["N1"]) else "fails"})
    if b1 and sc_e:
        r = b1["S_c"] / sc_e
        n2 = bool(1 / N2_FACTOR <= r <= N2_FACTOR)
        rules.append({"reading": "N-2, a plausible S_c", "rule": f"the A1 S_c within a factor {N2_FACTOR} of the E*–R* S_c ({sc_e:.3f}: {sc_e / N2_FACTOR:.3f}–{sc_e * N2_FACTOR:.3f})",
                      "value": f"A1 S_c {b1['S_c']:.3f}, {r:.2f} × the E*–R* value" + (f"; below {N2_LOW_SC}" if b1["S_c"] < N2_LOW_SC else ""), "result": "holds" if n2 else "fails"})
        metrics["N2"] = {"S_c_A1": b1["S_c"], "S_c_erstar": sc_e, "ratio": r, "holds": n2, "below_0.8": bool(b1["S_c"] < N2_LOW_SC)}
    else:
        rules.append({"reading": "N-2, a plausible S_c", "rule": f"the A1 S_c within a factor {N2_FACTOR} of the E*–R* S_c", "value": "no converged A1 evaluation" if not b1 else "no E*–R* value", "result": "fails"})
    metrics["part_A"] = part_a

    # ------------------------------------------------------------------ the solver record and the profiles
    L += ["## The solver on the domain: every evaluation", "",
          "| run | K ÷ K₀ | S_c | kind | outcome (a10 rule) | outcome (a9 rule) | Newton iterations | stop | clipped all / interior | max |∇z| / S_c | misfit in polygon (m²) | whole domain (m²) | mass check (relative) | wall (min) |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    prof: dict[str, Any] = {}
    for run in SC_RUNS + ["A4"]:
        p = out_path("nl", f"{run}_rows.parquet")
        if not os.path.exists(p):
            continue
        df = pd.read_parquet(p).sort_values(["K_over_K0", "S_c"], ascending=[True, False])
        prof[run] = df.to_dict("records")
        for _, r in df.iterrows():
            sc = "∞ (linear)" if r.S_c >= SC_LINEAR else f"{r.S_c:.4f}"
            L.append(f"| {run} | {r.K_over_K0:.3f} | {sc} | {r.kind} | {r.outcome} | {r.outcome_a9} | {int(r.n_iter)} | {r.stop_reason} | {r.frac_clipped_all:.4f} / {r.frac_clipped_interior:.4f} | "
                     f"{fmt(r.max_slope_ratio, 3)} | {r.mse_poly:.1f} | {r.mse_all:.1f} | {r.flux_rel_error:+.1e} | {r.wall_s / 60:.1f} |")
    L.append("")
    metrics["profiles"] = prof
    chk = {run: summ["runs"].get(run, {}).get("linear_check") for run in SC_RUNS}
    metrics["linear_check"] = chk
    metrics["solver"] = {run: {k: v for k, v in summ["runs"].get(run, {}).items() if k in ("counts", "counts_a9", "frac_not_converged", "wall_s_total", "max_mass_rel_error", "stop_rule", "floor", "n_evaluations")} for run in SC_RUNS + ["A4"]}

    # ------------------------------------------------------------------ crests and slopes on the Part A surfaces; N-3
    if MA:
        lid = MA["lidar"]
        L += [f"## Crests and slopes on the Part A surfaces (inside the polygon; {MA['crest_set']['n_in_poly']:,} lidar crest pixels, {MA['hillslope_cells']['n']:,} hillslope cells)", "",
              "| surface | S_c | crest curvature (a), m⁻¹ (68 %) | ÷ lidar | ÷ U/D | median hillslope gradient (16–84 %) | ÷ lidar | hillslope residual, mean (m) | N-3 (crests 0.67–1.5 and slopes 0.8–1.25) |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        L.append(f"| Real landscape (lidar) | – | {ci(lid['curv_a'])} | 1.00 | – | {lid['steepness']['median']:.3f} ({lid['steepness']['p16']:.3f}–{lid['steepness']['p84']:.3f}) | 1.00 | +0.0 | – |")
        n3: dict[str, Any] = {}
        for k, q in MA["per_surface"].items():
            hc, hs = within(q["ratio_a"], N3_CREST_RANGE), within(q["ratio_steep"], N3_SLOPE_RANGE)
            steady = q.get("outcome") == "converged" or k == "A1_linear"
            n3[k] = {"crest_ratio": q["ratio_a"], "slope_ratio": q["ratio_steep"], "crests": hc, "slopes": hs, "holds": bool(hc and hs and (q.get("outcome") == "converged" or k == "A1_linear")), "plain": q["plain"]}
            L.append(f"| {q['plain']} | {'∞' if q['S_c'] >= SC_LINEAR else format(q['S_c'], '.3f')} | {ci(q['curv_a'])} | {q['ratio_a']:.2f} | {q['measured_over_U_over_D']:.2f} | {q['steepness']['median']:.3f} ({q['steepness']['p16']:.3f}–{q['steepness']['p84']:.3f}) | "
                     f"{q['ratio_steep']:.2f} | {q['hillslope_residual']['mean']:+.1f} | {('holds' if (hc and hs) else ('crests only' if hc else ('slopes only' if hs else 'fails'))) if steady else 'fails: no steady solution (the last iterate measured)'} |")
            if k != "A1_linear":
                rules.append({"reading": f"N-3, crests and slopes: {k}", "rule": f"crest curvature (a) within {N3_CREST_RANGE[0]}–{N3_CREST_RANGE[1]} × the lidar's ({lid['curv_a']['median']:.4f}) and median gradient within {N3_SLOPE_RANGE[0]}–{N3_SLOPE_RANGE[1]} × ({lid['steepness']['median']:.3f})",
                              "value": f"crests {q['ratio_a']:.2f} ×, slopes {q['ratio_steep']:.2f} ×" + ("" if steady else " on the last iterate; no steady solution"), "result": "holds" if (hc and hs and steady) else "fails"})
        L.append("")
        metrics["N3"] = n3
        metrics["measures_A"] = {k: {kk: vv for kk, vv in q.items() if kk != "relation"} for k, q in MA["per_surface"].items()}

    # ------------------------------------------------------------------ Part B
    g: dict[str, Any] = {}
    dom1 = dom["rec"]
    for b in ALL_SPACINGS:
        if b == 1:
            fx = load_json(a23_path("fits", "fixed.json"))["models"]["PF_C"]
            ad = load_json(a23_path("fits", "AD.json"))
            gr = {"domain": dom1["domain"], "measured": {"ks": {"ks": dom1["measured"]["ks"], "K0": dom1["measured"]["K0"]}}, "overlap_with_1m_domain": {"share_of_this_domain_inside_1m_domain": 1.0, "jaccard": 1.0},
                  "networks": {"net_C": {"n_channel": int(dom["net_C"].sum()), "n_seeds_in_domain": dom1["networks"]["net_C"]["n_12m_head_cells_touching_domain"]}}}
            g[b] = {"dx": 1, "grid": gr, "AD": {"K": ad["optimum_poly"]["K"], "D": ad["optimum_poly"]["D"], "r": ad["optimum_poly"]["r"], "mse_poly": ad["optimum_poly"]["mse"], "K_over_K0": ad["K_over_K0_poly"],
                                                 "n_evaluations": ad["n_evaluations"], "s_per_evaluation": ad["s_per_evaluation"]},
                    "split": {"K": fx["K"], "D": fx["D"], "K_over_K0": fx["K_over_K0"], "D_over_D_relief": fx["D"] / dom1["measured"]["D_relief"], "mse_poly": fx["mse_poly"], "where": fx["where"]}}
        else:
            gp, ap, sp = out_path("grids", f"dx{b}", "grid.json"), out_path("fits", f"dx{b}_AD.json"), out_path("fits", f"dx{b}_split.json")
            if not os.path.exists(gp):
                continue
            gr = load_json(gp)
            q: dict[str, Any] = {"dx": b, "grid": gr}
            if os.path.exists(ap):
                ad = load_json(ap)
                q["AD"] = {"K": ad["optimum_poly"]["K"], "D": ad["optimum_poly"]["D"], "r": ad["optimum_poly"]["r"], "mse_poly": ad["optimum_poly"]["mse"], "K_over_K0": ad["K_over_K0_poly"],
                           "K_over_K0_this_grid": ad.get("K_over_K0_this_grid_poly"), "n_evaluations": ad["n_evaluations"], "s_per_evaluation": ad["s_per_evaluation"], "where": ad["optimum_poly"]["where"], "D_at_bound": ad["D_at_bound_poly"]}
            if os.path.exists(sp):
                s_ = load_json(sp)
                q["split"] = s_["fit"] | {"nothing_fitted_mse": s_["nothing_fitted"]["mse_poly"], "K_fixed": s_["K_fixed_poly"]}
            g[b] = q
    if g:
        L += ["## Part B: the grids and the fits against spacing (directive 3.3; misfit inside the polygon on each grid's own cells)", "",
              "| spacing (m) | domain cells | area (km²) | share inside the 1 m domain | 876 m² network cells (seeds) | k_s re-measured (K₀ on this grid ÷ 1 m K₀) | AD K ÷ K₀ | AD D (m²/yr) | AD r = K/D | AD misfit (m²) | split K ÷ K₀ | split D (m²/yr) | split D ÷ relief D | split misfit (m²) |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for b, q in g.items():
            gr, ad, sp_ = q["grid"], q.get("AD"), q.get("split")
            ks = gr["measured"]["ks"]
            k0r = (ks["K0"] / dom1["measured"]["K0"]) if ks.get("K0") else None
            L.append(f"| {b} | {gr['domain']['n_cells']:,} | {gr['domain']['area_km2']:.3f} | {gr['overlap_with_1m_domain']['share_of_this_domain_inside_1m_domain']:.3f} | {gr['networks']['net_C']['n_channel']:,} ({gr['networks']['net_C']['n_seeds_in_domain']}) | "
                     f"{fmt(ks.get('ks'), 3)} ({fmt(k0r)}) | {fmt(ad and ad['K_over_K0'])} | {fmt(ad and ad['D'], 5)} | {fmt(ad and ad['r'], 4)} | {fmt(ad and ad['mse_poly'], 1)} | "
                     f"{fmt(sp_ and sp_['K_over_K0'], 3)} | {fmt(sp_ and sp_['D'], 4)} | {fmt(sp_ and sp_['D_over_D_relief'])} | {fmt(sp_ and sp_['mse_poly'], 1)} |")
        L.append("")
        if MB:
            L += ["Measures on the AD surface of each grid:", "", "| spacing (m) | AD crest curvature at the lidar's crest pixels (resampled to 1 m), m⁻¹ (68 %) | ÷ lidar | lidar on this grid, resampled, ÷ 1 m lidar | AD channel steepness ÷ lidar's (10⁴ m² network) | AD channel-cell load at A ≥ 10⁴ m², median (m/yr) | ÷ U | on the 876 m² network ÷ U | on hillslope cells ÷ U |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
            for b_, q in MB["per_spacing"].items():
                lr = q.get("lidar_resampled_curv_a", {}).get("ratio_to_1m_lidar")
                L.append(f"| {b_} | {ci(q['curv_a'])} | {q['ratio_a']:.2f} | {fmt(lr)} | {fmt(q['ks']['ratio_mod_over_obs'])} | {q['load_1e4']['median_m_yr']:.3e} | {q['load_1e4']['median_over_U']:.2f} | {q['load_net_C']['median_over_U']:.2f} | {q['load_hillslope']['median_over_U']:.2f} |")
            L.append("")
            metrics["measures_B"] = MB["per_spacing"]
        metrics["part_B"] = g
        # G-1, G-2
        if 8 in g and g[8].get("AD"):
            r18 = g[8]["AD"]["K_over_K0"] / g[1]["AD"]["K_over_K0"]
            g1 = bool(r18 > G1_FACTOR or r18 < 1 / G1_FACTOR)
            vals = ", ".join(f"{b} m {q['AD']['K_over_K0']:.2f}" for b, q in g.items() if q.get("AD"))
            rules.append({"reading": "G-1, AD depends on grid spacing", "rule": f"the AD fitted K ÷ K₀ changes by more than a factor {G1_FACTOR} between 1 and 8 m", "value": f"K ÷ K₀: {vals}; 8 m ÷ 1 m = {r18:.2f}", "result": "holds" if g1 else "fails"})
            metrics["G1"] = {"ratio_8m_over_1m": r18, "holds": g1}
        sp1 = g[1]["split"]
        ok2, parts = True, []
        for b in (2, 4, 8):
            if b not in g or not g[b].get("split"):
                ok2 = False
                parts.append(f"{b} m missing")
                continue
            s_ = g[b]["split"]
            rk, rd = s_["K_over_K0"] / sp1["K_over_K0"], s_["D"] / sp1["D"]
            h = within(rk, G2_RANGE) and within(rd, G2_RANGE)
            ok2 &= bool(h)
            parts.append(f"{b} m: K ÷ K₀ {rk:.2f} ×, D {rd:.2f} × the 1 m values{'' if h else ' (outside)'}")
        rules.append({"reading": "G-2, the split model does not", "rule": f"the split model's fitted K ÷ K₀ and D each within {G2_RANGE[0]}–{G2_RANGE[1]} × their 1 m values at 2, 4 and 8 m", "value": "; ".join(parts), "result": "holds" if ok2 else "fails"})
        metrics["G2"] = {"holds": ok2, "detail": parts}

    # ------------------------------------------------------------------ the planner's expectations
    exp: list[dict[str, Any]] = []

    def add(name: str, expected: str, value: str, held: bool | None) -> None:
        exp.append({"expectation": name, "expected": expected, "value": value, "held": held})

    if ers:
        rn = ers["primary"]["ratio_normalised"]
        add("E*–R*: the lidar's median S̄ / (C_ht L_H) well below 1 (crests 4.3 × the flanks)", "normalised ratio median < 0.67 with the 68 % interval below 1 (the Addendum 8 rule)",
            f"{rn['median']:.3f} (68 % {rn['ci68'][0]:.3f}–{rn['ci68'][1]:.3f})", bool(rn["median"] < 0.67 and rn.get("ci68") and rn["ci68"][1] < 1.0))
    lin_mse = ref["split_field_runs"]["SP_f65_25"]["mse_poly"]
    if b1:
        add("A1: misfit falls well below the linear field-value run (16,150 m²)", "best A1 misfit < 0.5 × 16,150", f"{b1['mse_poly']:.1f} m², {b1['mse_poly'] / lin_mse:.3f} ×", bool(b1["mse_poly"] < 0.5 * lin_mse))
        if MA and "A1" in MA["per_surface"]:
            qa = MA["per_surface"]["A1"]
            add("A1: crests stay about 1.9 × the lidar's at U = 65 (crest curvature set by U/D)", "crest ratio (a) within 1.9 ± 25 % (1.4–2.4)", f"{qa['ratio_a']:.2f} × ({qa['measured_over_U_over_D']:.2f} × U/D)", within(qa["ratio_a"], (1.4, 2.4)))
        add("S_c below the commonly quoted 1.25, possibly well below", "A1 S_c < 1.25", f"{b1['S_c']:.3f}", bool(b1["S_c"] < 1.25))
    b3 = part_a.get("A3", {}).get("best")
    if b3 and b1:
        q3 = MA["per_surface"].get("A3") if MA else None
        add("A3 (U = 35): crests close to the lidar's; misfit no worse than A1", "crest ratio within 0.67–1.5 and A3 best misfit ≤ A1 best",
            f"crests {fmt(q3 and q3['ratio_a'])} ×; misfit {b3['mse_poly']:.1f} against A1 {b1['mse_poly']:.1f}", bool(q3 and within(q3["ratio_a"], N3_CREST_RANGE) and b3["mse_poly"] <= b1["mse_poly"]))
    if g and all(b in g and g[b].get("AD") for b in ALL_SPACINGS):
        ks_ = [g[b]["AD"]["K_over_K0"] for b in ALL_SPACINGS]
        add("AD: fitted K ÷ K₀ falls as spacing grows", "K ÷ K₀ decreasing from 1 to 2 to 4 to 8 m", ", ".join(f"{b} m {v:.2f}" for b, v in zip(ALL_SPACINGS, ks_, strict=True)), bool(all(ks_[i + 1] < ks_[i] for i in range(3))))
    if "G2" in metrics:
        add("Split model: K ÷ K₀ and D nearly unchanged with spacing", "G-2 holds", "; ".join(metrics["G2"]["detail"]), metrics["G2"]["holds"])
    L += ["## The planner's expectations (directive section 6), held or not", "", "| expectation | as operationalised | value | held |", "| --- | --- | --- | --- |"]
    for e in exp:
        L.append(f"| {e['expectation']} | {e['expected']} | {e['value']} | {'–' if e['held'] is None else ('held' if e['held'] else 'not held')} |")
    L.append("")
    metrics["expectations"] = exp

    # ------------------------------------------------------------------ rules table
    L += ["## Rules and verdicts", "", "| reading | rule | value | result |", "| --- | --- | --- | --- |"]
    for r in rules:
        L.append(f"| {r['reading']} | {r['rule']} | {r['value']} | **{r['result']}** |")
    L.append("")
    metrics["wall_s"] = time.time() - t0
    _ = run_parameters
    with open(out_path("post", "tables.md"), "w") as f:
        f.write("\n".join(L))
    dump(json_ready(metrics), out_path("post", "metrics.json"))
    dump(json_ready({"rules": rules, "expectations": exp}), out_path("post", "rules.json"))
    print("\n".join(L))
    print(f"post: done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
