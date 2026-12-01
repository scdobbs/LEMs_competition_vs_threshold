#!/usr/bin/env python3
"""Addendum 25 post-processing: the readings D-1, D-2, D-3 (directive section 6), the planner's expectations held or not, and the
report tables. Inputs <run>/fits/*, <run>/measures/measures_{A,B}.json. Outputs <run>/post/metrics.json, rules.json, tables.md.
usage: a25_post.py
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a25_common import (  # noqa: E402
    A23_SURFACES,
    D1_FACTOR,
    D2_RANGE,
    D3_RANGE,
    FIELD_KEYS,
    FIELD_RUNS,
    FITTED25,
    K_BAND,
    PLAIN25,
    a23_fits,
    dump,
    json_ready,
    load_json,
    out_path,
)

WHAT25: dict[str, str] = {"obs": "The observed 1 m surface on the domain, run through the same measures as the models",
                          "AD": "Co-located advection–diffusion, K and D fitted (Addendum 23)",
                          "PF_C": "Stream power where area × slope² ≥ 876 m², diffusion elsewhere; K and D fitted (Addendum 23)",
                          "PF_A": "Stream power where drainage area ≥ 6,120 m², diffusion elsewhere; K and D fitted (Addendum 23)",
                          "F2_relief": "M&D area × slope² rule, K = the domain K₀, D = the domain relief D (Addendum 23)",
                          "SJ_C": "As the first split model with the threshold chosen by the fit (823 m²); K and D fitted (Addendum 23)"}
for _q in FIELD_RUNS:
    WHAT25[_q["key"]] = (f"{'Co-located advection–diffusion' if _q['model'] == 'AD' else 'M&D area × slope² rule (876 m²)'}, nothing fitted: K = K₀ = U / k_s at U = {_q['U'] * 1e6:.0f} m/Myr, "
                         f"D = {_q['D']:.4f} m²/yr (this addendum)")


def fmt(x: Any, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:.{nd}f}"


def sci(x: Any) -> str:
    return "–" if x is None else f"{x:.3e}"


def ci(c: dict[str, Any], nd: int = 4) -> str:
    return f"{c['median']:.{nd}f} ({c['ci68'][0]:.{nd}f}–{c['ci68'][1]:.{nd}f})" if c.get("ci68") else f"{c['median']:.{nd}f}"


def within(x: float | None, rng: tuple[float, float]) -> bool:
    return bool(x is not None and np.isfinite(x) and rng[0] <= x <= rng[1])


def main() -> None:
    t0 = time.time()
    ref = a23_fits()
    SF, AF = load_json(out_path("fits", "split_field.json")), load_json(out_path("fits", "AD_field.json"))
    SP, AP = pd.read_parquet(out_path("fits", "split_profile.parquet")), pd.read_parquet(out_path("fits", "AD_profile_D.parquet"))
    AK0 = pd.read_parquet(out_path("fits", "AD_K0fixed.parquet"))
    MA = load_json(out_path("measures", "measures_A.json"))
    MB_p = out_path("measures", "measures_B.json")
    MB = load_json(MB_p) if os.path.exists(MB_p) else MA
    per = MB["per_surface"]
    fv = SF["fixed"]
    best = {"AD": ref["AD"]["mse_poly"], "split": ref["PF_C"]["mse_poly"]}
    L: list[str] = []
    rules: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {"fixed": fv, "best": best}

    # ------------------------------------------------------------------ fixed values and surfaces
    L += ["## Fixed values (directive 2.1)", "", "| quantity | value | source |", "| --- | --- | --- |",
          f"| U (primary) | {fv['U_primary'] * 1e6:.0f} m/Myr | Heimsath et al. 1999, sub-basin 1 stream sediment |",
          f"| U (sensitivity) | {fv['U_sens'] * 1e6:.0f} m/Myr | mean of the nine soil-mantled samples (median 27) |",
          f"| k_s (domain, m = 0.33, A ≥ 10³ m²) | {fv['ks']:.3f} | Addendum 23 |",
          f"| K₀ = U / k_s | {fv['K0']['65']:.3e} at U = 65; {fv['K0']['35']:.3e} at U = 35 | |",
          f"| field D (primary) | {fv['D_field']:.4f} m²/yr | 50 cm²/yr × 0.5 |", f"| field D (sensitivity) | {fv['D_field_sens']:.4f} m²/yr | 50 cm²/yr × 1.4 / 2.2 |",
          f"| crest D | {fv['D_crest']:.4f} m²/yr | U ÷ the lidar crest curvature {fv['C_crest_domain']:.4f} m⁻¹ (domain set; inside the polygon {fv['C_crest_poly']:.4f}) |",
          f"| relief D | {fv['D_relief']:.4f} m²/yr | Addendum 23 |", f"| m | {fv['m']} | as before |", f"| split rule | area × slope² ≥ {fv['threshold_C_m2']:.0f} m² (full-site 12 m lattice) | Addendum 21 |",
          f"| best fits (Addendum 23, misfit inside the polygon) | AD {best['AD']:.1f} m²; split, M&D area × slope² rule {best['split']:.1f} m² | the D-1 references |", ""]
    L += ["## The surfaces", "", "| plain name | what it is | fitted | U (m/Myr) | K (m^0.34/yr) | K ÷ K₀(U) | D (m²/yr) |", "| --- | --- | --- | --- | --- | --- | --- |"]
    prm = {k: {"U": v["U"], "K": v["K"], "D": v["D"]} for k, v in ref.items()}
    for k, v in list(SF["runs"].items()) + list(AF["runs"].items()):
        prm[k] = {"U": v["U"], "K": v["K0"], "D": v["D"]}
    for k in A23_SURFACES + FIELD_KEYS:
        if k == "obs":
            L.append(f"| **{PLAIN25[k]}** | {WHAT25[k]} | none | – | – | – | – |")
            continue
        p = prm[k]
        L.append(f"| **{PLAIN25[k]}** | {WHAT25[k]} | {FITTED25[k]} | {p['U'] * 1e6:.0f} | {p['K']:.3e} | {p['K'] / (p['U'] / fv['ks']):.2f} | {p['D']:.4f} |")
    L.append("")

    # ------------------------------------------------------------------ baseline
    B = MA["baseline"]
    L += ["## Misfit baseline (directive 2.5; misfit inside the polygon, m²)", "", "| surface | misfit (m²) | ÷ AD best fit (611.6) | ÷ split best fit (416.0) |", "| --- | --- | --- | --- |"]
    for key in ("plane", "mean", "smooth50", "smooth25", "smooth100", "smooth50_domain_only"):
        q = B["rows"][key]
        L.append(f"| {q['plain']} | {q['mse']:.1f} | {q['ratio_to_AD_best']:.2f} | {q['ratio_to_split_best']:.2f} |")
    L += [f"| AD model, fitted (Addendum 23) | {best['AD']:.1f} | 1 | {best['AD'] / best['split']:.2f} |", f"| Split model, M&D area × slope² rule, fitted (Addendum 23) | {best['split']:.1f} | {best['split'] / best['AD']:.2f} | 1 |",
          f"| Split model, threshold fitted (Addendum 23) | {ref['SJ_C']['mse_poly']:.1f} | {ref['SJ_C']['mse_poly'] / best['AD']:.2f} | {ref['SJ_C']['mse_poly'] / best['split']:.2f} |", ""]
    metrics["baseline"] = B

    # ------------------------------------------------------------------ field-value runs and D-1
    L += ["## The field-value runs (directive 2.2) and reading D-1", "", "| run | U (m/Myr) | D (m²/yr) | U/D (m⁻¹) | misfit (m²) | ÷ own best fit | ÷ AD best | ÷ split best | whole-domain misfit | D-1 (≤ 1.5 × own best) |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    d1: dict[str, Any] = {}
    for q in FIELD_RUNS:
        v = (SF if q["model"] == "split" else AF)["runs"][q["key"]]
        own = v["ratio_own_best"]
        hold = own <= D1_FACTOR
        d1[q["key"]] = {"mse_poly": v["mse_poly"], "ratio_own_best": own, "holds": hold, "primary": q["primary"], "model": q["model"]}
        L.append(f"| {PLAIN25[q['key']]} | {q['U'] * 1e6:.0f} | {q['D']:.4f} | {v['U_over_D']:.4f} | {v['mse_poly']:.1f} | {own:.2f} | {v['mse_poly'] / best['AD']:.2f} | {v['mse_poly'] / best['split']:.2f} | {v['mse_all']:.1f} | "
                 f"{'holds' if hold else 'fails'}{' (primary)' if q['primary'] else ''} |")
    L.append("")
    L += ["Added rows (not readings): the same D with K re-fitted (points of the profiles below) and K = K₀ with D re-fitted.", "",
          "| model | what is fixed | D (m²/yr) | K ÷ K₀ | misfit (m²) | ÷ own best fit |", "| --- | --- | --- | --- | --- | --- |"]
    extra: dict[str, Any] = {}
    for name, Dval in (("field D (Heimsath et al. 1999)", fv["D_field"]), ("field D, measured densities", fv["D_field_sens"])):
        s = SP[np.isclose(SP.D, Dval)].iloc[0]
        a_ = AP[np.isclose(AP.D, Dval)].iloc[0]
        extra[name] = {"split": {"K_over_K0": float(s.K_over_K0_poly), "mse": float(s.mse_poly)}, "AD": {"K_over_K0": float(a_.K_over_K0_poly), "mse": float(a_.mse_poly)}}
        L.append(f"| Split model, M&D rule | D = {name}, K re-fitted | {Dval:.4f} | {s.K_over_K0_poly:.2f} | {s.mse_poly:.1f} | {s.mse_poly / best['split']:.2f} |")
        L.append(f"| AD model | D = {name}, K re-fitted | {Dval:.4f} | {a_.K_over_K0_poly:.2f} | {a_.mse_poly:.1f} | {a_.mse_poly / best['AD']:.2f} |")
    js = int(np.argmin(SP.mse_K0_poly.to_numpy()))
    jk = int(np.argmin(AK0.mse_poly.to_numpy()))
    extra["K0_fixed"] = {"split": {"D": float(SP.D[js]), "mse": float(SP.mse_K0_poly[js])}, "AD": {"D": float(AK0.D[jk]), "mse": float(AK0.mse_poly[jk]), "r": float(AK0.r[jk])}}
    L.append(f"| Split model, M&D rule | K = K₀, D re-fitted (on the 44-value grid) | {SP.D[js]:.4f} | 1 | {SP.mse_K0_poly[js]:.1f} | {SP.mse_K0_poly[js] / best['split']:.2f} |")
    L.append(f"| AD model | K = K₀, D re-fitted (along the r grid) | {AK0.D[jk]:.4f} | 1 | {AK0.mse_poly[jk]:.1f} | {AK0.mse_poly[jk] / best['AD']:.2f} |")
    L.append("")
    metrics["field_runs"] = {"split": SF["runs"], "AD": AF["runs"], "D1": d1, "extra": extra}
    for mdl in ("AD", "split"):
        prim = next(q for q in FIELD_RUNS if q["model"] == mdl and q["primary"])
        others = ", ".join(f"{d1[q['key']]['ratio_own_best']:.2f}" for q in FIELD_RUNS if q["model"] == mdl and not q["primary"])
        rules.append({"reading": f"D-1, {mdl} model consistent with the field D", "rule": f"field-value run (U = 65, D = 0.0025) misfit ≤ {D1_FACTOR} × the model's own best fit ({best[mdl]:.1f} m²)",
                      "value": f"{d1[prim['key']]['mse_poly']:.1f} m², {d1[prim['key']]['ratio_own_best']:.2f} × (other three runs {others} ×)",
                      "result": "holds" if d1[prim["key"]]["holds"] else "fails"})

    # ------------------------------------------------------------------ profiles
    L += ["## Misfit and K against D, both models (K re-fitted at each D; U = 65 m/Myr; misfit inside the polygon)", "",
          "| D (m²/yr) | named | split misfit (m²) | split K ÷ K₀ | split K at box edge | AD misfit (m²) | AD K ÷ K₀ | AD best point kind | AD grid-only misfit |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for (_, s), (_, a_) in zip(SP.iterrows(), AP.iterrows(), strict=True):
        assert abs(s.D - a_.D) < 1e-12
        L.append(f"| {s.D:.5f} | {s.named} | {s.mse_poly:.1f} | {s.K_over_K0_poly:.3f} | {s.where_poly} | {a_.mse_poly:.1f} | {a_.K_over_K0_poly:.3f} | {a_.kind_poly} | {a_.mse_gridonly_poly:.1f} |")
    L.append("")
    jsp, jap = int(np.argmin(SP.mse_poly.to_numpy())), int(np.argmin(AP.mse_poly.to_numpy()))
    metrics["profiles"] = {"split_min": SP.iloc[jsp].to_dict(), "AD_min": AP.iloc[jap].to_dict(),
                           "split_K_in_band_D_range": [float(SP.D[(SP.K_over_K0_poly >= K_BAND[0]) & (SP.K_over_K0_poly <= K_BAND[1])].min()), float(SP.D[(SP.K_over_K0_poly >= K_BAND[0]) & (SP.K_over_K0_poly <= K_BAND[1])].max())] if ((SP.K_over_K0_poly >= K_BAND[0]) & (SP.K_over_K0_poly <= K_BAND[1])).any() else None,
                           "AD_K_in_band_D_range": [float(AP.D[(AP.K_over_K0_poly >= K_BAND[0]) & (AP.K_over_K0_poly <= K_BAND[1])].min()), float(AP.D[(AP.K_over_K0_poly >= K_BAND[0]) & (AP.K_over_K0_poly <= K_BAND[1])].max())] if ((AP.K_over_K0_poly >= K_BAND[0]) & (AP.K_over_K0_poly <= K_BAND[1])).any() else None,
                           "split_within_1p5_best_D_range": [float(SP.D[SP.mse_poly <= D1_FACTOR * best["split"]].min()), float(SP.D[SP.mse_poly <= D1_FACTOR * best["split"]].max())],
                           "AD_within_1p5_best_D_range": [float(AP.D[AP.mse_poly <= D1_FACTOR * best["AD"]].min()), float(AP.D[AP.mse_poly <= D1_FACTOR * best["AD"]].max())]}

    # ------------------------------------------------------------------ crests and steepness; D-2, D-3; U/D check
    lid = MB["lidar"]
    L += [f"## Crest sharpness and hillslope steepness on every surface (inside the polygon; {MB['crest_set']['n_in_poly']:,} lidar crest pixels in {MB['crest_set']['n_segments_in_poly']} segments; "
          f"{MB['hillslope_cells']['n']:,} hillslope cells)", "",
          "| surface | crest curvature (a), 11 m quadratic, m⁻¹ (68 %) | ÷ lidar | D-2 (0.67–1.5) | (b) Heimsath 5 m Laplacian, m⁻¹ (68 %) | ÷ lidar | (a) on own crests, m⁻¹ (n) | ÷ lidar | median hillslope gradient (16–84 %) | ÷ lidar | D-3 (0.8–1.25) | hillslope residual, model − lidar, mean (m) |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    d2: dict[str, Any] = {}
    d3: dict[str, Any] = {}
    for k in MB["surfaces"]:
        q = per[k]
        h2, h3 = within(q["ratio_a"], D2_RANGE), within(q["ratio_steep"], D3_RANGE)
        d2[k], d3[k] = {"ratio": q["ratio_a"], "holds": h2, "ratio_b": q["ratio_b"]}, {"ratio": q["ratio_steep"], "holds": h3}
        own = q["own_crest"]
        L.append(f"| {PLAIN25[k]} | {ci(q['curv_a'])} | {q['ratio_a']:.2f} | {'–' if k == 'obs' else ('holds' if h2 else 'fails')} | {ci(q['curv_b'])} | {q['ratio_b']:.2f} | "
                 f"{fmt(own['C_median'], 4)} ({own['n_in_poly']}) | {fmt(q['ratio_own'])} | {q['steepness']['median']:.3f} ({q['steepness']['p16']:.3f}–{q['steepness']['p84']:.3f}) | {q['ratio_steep']:.2f} | "
                 f"{'–' if k == 'obs' else ('holds' if h3 else 'fails')} | {q['hillslope_residual']['mean']:+.1f} |")
    L.append("")
    L += ["Sensitivity: (a) restricted to crest pixels whose 11 m window holds no cell outside the domain.", "", "| surface | (a) full-window pixels, m⁻¹ (68 %) | n dropped | ÷ lidar |", "| --- | --- | --- | --- |"]
    fw_lid = per["obs"]["curv_a_full_window"]["median"]
    for k in MB["surfaces"]:
        q = per[k]["curv_a_full_window"]
        L.append(f"| {PLAIN25[k]} | {ci(q)} | {q['n_dropped']} | {q['median'] / fw_lid:.2f} |")
    L.append("")
    L += ["## The U/D check (every linear run: the crest curvature it should have, U/D, against the measured (a))", "",
          "| surface | U/D (m⁻¹) | measured (a) (m⁻¹) | U/D ÷ measured | AD: median K A^m S on the crests (m/yr) | AD: (U − K A^m S)/D (m⁻¹) | ÷ measured |", "| --- | --- | --- | --- | --- | --- | --- |"]
    udc: dict[str, Any] = {}
    for k in MB["surfaces"]:
        q = per[k]
        if "U_over_D" not in q:
            continue
        inc = q.get("ad_incision_on_crests")
        udc[k] = {"U_over_D": q["U_over_D"], "measured_a": q["curv_a"]["median"], "ratio": q["U_over_D_over_measured_a"], "ad_incision": inc, "expected_AD": q.get("expected_crest_curvature_AD"),
                  "expected_AD_over_measured": q.get("expected_AD_over_measured_a")}
        L.append(f"| {PLAIN25[k]} | {q['U_over_D']:.4f} | {q['curv_a']['median']:.4f} | {q['U_over_D_over_measured_a']:.2f} | {sci(inc['median_KAmS']) if inc else '–'} | "
                 f"{fmt(q.get('expected_crest_curvature_AD'), 4)} | {fmt(q.get('expected_AD_over_measured_a'))} |")
    L.append("")
    metrics["measures"] = {"lidar": lid, "D2": d2, "D3": d3, "UD_check": udc, "per_surface": per, "crest_set": MB["crest_set"], "hillslope_cells": MB["hillslope_cells"]}
    for k in MB["surfaces"]:
        if k == "obs":
            continue
        rules.append({"reading": f"D-2, crests: {PLAIN25[k]}", "rule": f"crest curvature (a) within {D2_RANGE[0]}–{D2_RANGE[1]} × the lidar's ({lid['a']:.4f} m⁻¹)", "value": f"{per[k]['curv_a']['median']:.4f} m⁻¹, {d2[k]['ratio']:.2f} × (method b {d2[k]['ratio_b']:.2f} ×)",
                      "result": "holds" if d2[k]["holds"] else "fails"})
    for k in MB["surfaces"]:
        if k == "obs":
            continue
        rules.append({"reading": f"D-3, hillslopes: {PLAIN25[k]}", "rule": f"median hillslope gradient within {D3_RANGE[0]}–{D3_RANGE[1]} × the lidar's ({lid['steep']:.3f})", "value": f"{per[k]['steepness']['median']:.3f}, {d3[k]['ratio']:.2f} ×",
                      "result": "holds" if d3[k]["holds"] else "fails"})

    # ------------------------------------------------------------------ the planner's expectations
    exp: list[dict[str, Any]] = []

    def add(name: str, expected: str, value: str, held: bool | None) -> None:
        exp.append({"expectation": name, "expected": expected, "value": value, "held": held})

    q = per["PF_C"]
    add("Fitted split model: steepness near the lidar's", "D-3 holds (0.8–1.25 ×)", f"{q['ratio_steep']:.2f} ×", d3["PF_C"]["holds"])
    add("Fitted split model: crests about 0.2–0.3 × the lidar's (U/D = 0.0033 m⁻¹)", "ratio (a) within 0.2–0.3", f"{q['ratio_a']:.2f} × (U/D {q['U_over_D']:.4f} m⁻¹)", within(q["ratio_a"], (0.2, 0.3)))
    q = per["AD"]
    add("Fitted AD model: crests sharper than the lidar's, by up to 5 × (U/D = 0.071 m⁻¹, less where incision acts)", "ratio (a) between 1 and 5", f"{q['ratio_a']:.2f} × (U/D {q['U_over_D']:.4f}; expected with incision {q['expected_crest_curvature_AD']:.4f} m⁻¹)",
        bool(1.0 < q["ratio_a"] <= 5.0))
    if "SP_f65_25" in per:
        q = per["SP_f65_25"]
        add("Split model at field values (U = 65): crests about 1.8 × the lidar's (U/D = 0.026 m⁻¹)", "ratio (a) within 1.8 ± 25 % (1.35–2.25)", f"{q['ratio_a']:.2f} ×", within(q["ratio_a"], (1.35, 2.25)))
        add("Split model at field values (U = 65): hillslopes too steep and too high", "steepness ratio > 1.25 and mean hillslope residual > 0", f"steepness {q['ratio_steep']:.2f} ×; residual {q['hillslope_residual']['mean']:+.1f} m",
            bool(q["ratio_steep"] > D3_RANGE[1] and q["hillslope_residual"]["mean"] > 0))
        add("Split model at field values (U = 65): misfit well above 1.5 × its best fit", "D-1 fails", f"{d1['SP_f65_25']['ratio_own_best']:.2f} × own best", not d1["SP_f65_25"]["holds"])
    if "SP_f35_25" in per:
        q = per["SP_f35_25"]
        add("Split model at U = 35, D = 0.0025: crests close to the lidar's (U/D = 0.014 m⁻¹)", "D-2 holds", f"{q['ratio_a']:.2f} ×", d2["SP_f35_25"]["holds"])
        add("Split model at U = 35, D = 0.0025: hillslope relief stays too high", "mean hillslope residual > 0 (and steepness ratio > 1.25)", f"residual {q['hillslope_residual']['mean']:+.1f} m; steepness {q['ratio_steep']:.2f} ×", bool(q["hillslope_residual"]["mean"] > 0))
    if "AD_f65_25" in per:
        q = per["AD_f65_25"]
        add("AD model at field values: no expectation written", "–", f"crests {q['ratio_a']:.2f} ×, steepness {q['ratio_steep']:.2f} ×, misfit {d1['AD_f65_25']['ratio_own_best']:.2f} × own best", None)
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
    with open(out_path("post", "tables.md"), "w") as f:
        f.write("\n".join(L))
    dump(json_ready(metrics), out_path("post", "metrics.json"))
    dump(json_ready({"rules": rules, "expectations": exp}), out_path("post", "rules.json"))
    print("\n".join(L))
    print(f"post: done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
