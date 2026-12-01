#!/usr/bin/env python3
"""Addendum 24 post-processing: the readings (S-1, R-1, G-1, H-A), the loss budget, the derived comparisons (observed against
predicted signed distance; the signed distance at a third, cell-consistent threshold added as a labelled sensitivity) and
the machine-generated tables for the report. Outputs <run>/post/metrics.json and <run>/post/tables.md.
usage: a24_post.py
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a24_common import (  # noqa: E402
    BASE_KEY,
    G1_SHIFT_M,
    HA_SHARE_FOUND_MIN,
    HA_SHARE_REAL_MIN,
    R1_SNAP_GAIN,
    R1_WRONG_SHARE,
    S1_MEDIAN_FACTOR,
    S1_SHARE_MARGIN,
    SIGNED_BANDS_M,
    T_PRIMARY_M,
    TOLERANCES_M,
    criterion_sets,
    dump,
    json_ready,
    load_box,
    load_json,
    match_summary,
    out_path,
    pct_dict,
    sign_test,
    slurm_record,
)


def fmt(v, nd=2, none="–"):
    if v is None:
        return none
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, float):
        if not np.isfinite(v):
            return none
        if nd == 0:
            return f"{v:,.0f}"
        return f"{v:.{nd}f}"
    return str(v)


def md_table(header: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out) + "\n"


def cell_consistent_sensitivity(pa: dict[str, Any], Z: np.ndarray) -> dict[str, Any]:
    """A third threshold, not in the directive: the median over the 64 picks of the upstream maximum M at the pick's own 12 m
    cell (the quantity the finder compares along the path), with the signed distances and the whole-domain matching at it."""
    npz = np.load(out_path("parta", "parta.npz"))
    M, Mdon, inside = npz["base_M"], npz["base_Mdon"], npz["base_inside"]
    ids = npz["pick_ids"]
    RC = np.array(pa["signed"]["pick_cell_RC"])
    M_cell = M[RC[:, 0], RC[:, 1]]
    T_cell = np.array([q["T12_cell"] for q in pa["per_pick"]])
    C_cell = float(np.nanmedian(M_cell))
    signed = []
    for i in ids:
        cells = npz[f"prof_{i}_cells"]
        dist = npz[f"prof_{i}_dist"]
        ip = int(npz[f"prof_{i}_ipick"][0])
        Mp = M[cells[:, 0], cells[:, 1]]
        idx = np.nonzero(np.isfinite(Mp) & (Mp >= C_cell))[0]
        signed.append(float(dist[ip] - dist[idx[0]]) if idx.size else np.nan)
    s = np.array(signed)
    ok = np.isfinite(s)
    _ch, hd = criterion_sets(M, Mdon, C_cell)
    hr, hc = np.nonzero(hd & inside)
    heads = np.stack([hr * 12 + 6, hc * 12 + 6], axis=1).astype(float)
    mapped = np.array([[q["row"], q["col"]] for q in pa["per_pick"]], dtype=float)
    mt = {f"{t:g}": {k: v for k, v in match_summary(mapped, heads, t).items() if k != "pairs"} for t in TOLERANCES_M}
    return {"C_cell_median_M_at_pick_cell": C_cell, "median_T_at_pick_cell": float(np.nanmedian(T_cell)), "signed_pct": pct_dict(s[ok]), "abs_median_m": float(np.median(np.abs(s[ok]))), "n_no_crossing": int((~ok).sum()),
            "share_within": {f"{w:g}": float(np.mean(np.where(ok, np.abs(s), np.inf) <= w)) for w in SIGNED_BANDS_M}, "sign_test": sign_test(s[ok]), "n_heads": int(heads.shape[0]), "matching": mt, "signed_m": s.tolist(),
            "note": "added sensitivity, not in the directive: the threshold is the median of the upstream maximum at the picks' own 12 m cells, the quantity the finder compares along the path"}


def main() -> None:
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("post", "metrics.json")))
    pa = load_json(out_path("parta", "parta.json"))
    ge = load_json(out_path("georef", "georef.json"))
    va = load_json(out_path("variants", "variants.json"))
    dom = load_box()
    thr = pa["thresholds"]
    TP = f"{T_PRIMARY_M:g}"
    met: dict[str, Any] = {"thresholds": thr}

    # ---------------------------------------------------------------- observed against predicted; spread against the ideal
    t1 = pa["table1"]["stats"]
    ideal_signed = np.array(t1["offset_signed_m"])
    cmp: dict[str, Any] = {"ideal": {"signed_pct": pct_dict(ideal_signed), "abs_median_m": t1["offset_abs_median_m"], "share_within_25m": t1["offset_share_le_25m"], "share_within_12m": t1["offset_share_le_12m"], "iqr_width_m": float(np.percentile(ideal_signed, 75) - np.percentile(ideal_signed, 25))}}
    for name in ("field", "self"):
        s = pa["signed"]["from_pick_cell"][name]
        obs = np.array(s["signed_m"], dtype=float)
        pred = np.array(s["predicted_signed_m"], dtype=float)
        ok = np.isfinite(obs) & np.isfinite(pred)
        diff = obs[ok] - pred[ok]
        cmp[name] = {"C": s["C"], "iqr_width_m": float(s["signed_pct"]["75"] - s["signed_pct"]["25"]), "iqr_width_over_ideal": float((s["signed_pct"]["75"] - s["signed_pct"]["25"]) / cmp["ideal"]["iqr_width_m"]),
                     "abs_median_over_ideal": float(s["abs_median_m"] / t1["offset_abs_median_m"]), "obs_minus_pred_median_m": float(np.median(diff)), "obs_minus_pred_pct": pct_dict(diff),
                     "share_pred_positive": float(np.mean(pred[ok] > 0)), "share_obs_positive": float(np.mean(obs[ok] > 0)), "spearman": s["spearman_pred_obs"], "sign_test": s["sign_test"],
                     "share_obs_within_25m_when_pred_within_25m": float(np.mean(np.abs(obs[ok & (np.abs(pred) <= 25)]) <= 25)) if np.any(ok & (np.abs(pred) <= 25)) else None,
                     "n_pred_within_25m": int(np.sum(ok & (np.abs(pred) <= 25)))}
    met["signed_vs_ideal"] = cmp
    met["cell_consistent"] = cell_consistent_sensitivity(pa, dom["Z"])
    print(f"cell-consistent threshold {met['cell_consistent']['C_cell_median_M_at_pick_cell']:.0f}: signed median {met['cell_consistent']['signed_pct']['50']:.1f}, heads {met['cell_consistent']['n_heads']}, matched at 25 m {met['cell_consistent']['matching'][TP]['n_matched']} [{time.time() - t0:.0f} s]", flush=True)

    # ---------------------------------------------------------------- readings
    s1 = pa["readings"]["S_1"]
    r1 = pa["readings"]["R_1"]
    g1 = ge["reading_G_1"]
    ha = {"n_accepted": va["n_accepted"], "n_accepted_snapped": va["n_accepted_snapped"], "best": va["best_by_pooled_found"], "best_min_half": va["best_by_min_found_over_halves"], "holds": va["n_accepted"] > 0}
    met["readings"] = {"S_1": s1, "R_1": r1, "G_1": g1, "H_A": ha}
    met["loss_budget"] = pa["loss_budget"]
    met["variants_table"] = va["table"]
    met["variants_spread"] = va["spread_over_offsets"]
    met["wall_s"] = time.time() - t0
    dump(json_ready(met), out_path("post", "metrics.json"))

    # ---------------------------------------------------------------- tables.md
    L: list[str] = []
    L.append("### Readings (directive section 7)\n")
    L.append(md_table(["reading", "rule", "value", "result"], [
        ["S-1, scatter explains most of the misses", f"share of picks with their own crossing within 25 m ≤ ideal 0.57 + {S1_SHARE_MARGIN}; median |signed distance| ≤ {S1_MEDIAN_FACTOR} × 22 m", f"{s1['share_within_25m']:.2f} (ok: {s1['share_ok']}); {s1['abs_median_m']:.1f} m (ok: {s1['median_ok']})", "holds" if s1["holds"] else "fails"],
        ["R-1, routing or pick placement is a material cause", f"wrong-hollow share ≥ {R1_WRONG_SHARE}, or snapping raises share found at 25 m by ≥ {R1_SNAP_GAIN}", f"wrong-hollow {r1['wrong_share']:.3f}; snap gain {r1['snap_gain_found_25m']['field']:+.3f} (876) / {r1['snap_gain_found_25m']['self']:+.3f} (self)", "holds" if r1["holds"] else "fails"],
        ["G-1, the registration is materially off", f"fitted translation ≥ {G1_SHIFT_M:.0f} m and its 95 % interval excludes zero", f"|t| {g1['magnitude_m']:.1f} m; dx 95 % {g1['dx_ci95'][0]:.1f} to {g1['dx_ci95'][1]:.1f}, dy {g1['dy_ci95'][0]:.1f} to {g1['dy_ci95'][1]:.1f}", "holds" if g1["holds"] else "fails"],
        ["H-A, a usable finder exists", f"a variant with both test halves share found ≥ {HA_SHARE_FOUND_MIN} and share real ≥ {HA_SHARE_REAL_MIN} at 25 m", f"{ha['n_accepted']} of 32 accepted ({ha['n_accepted_snapped']} with snapped picks); best by pooled found: {ha['best']['key']} ({ha['best']['pooled_found']:.2f} / {ha['best']['pooled_real']:.2f})", "holds" if ha["holds"] else "fails"],
    ]))
    lb = pa["loss_budget"]
    L.append("\n### The loss budget at 876 m² on the base case (share of the 64 mapped heads)\n")
    L.append(md_table(["step", "share", "count", "what is lost between this step and the next"], [
        ["1. the Table 1 ideal within 25 m", f"{lb['1_table1_ideal_within_25m']:.2f} (recomputed {lb['1_table1_ideal_within_25m_here']:.2f})", "–", "natural scatter of the head statistic, as the 12 m grid places the crossing"],
        ["2. the pick's own hollow crossing within 25 m", f"{lb['2_own_crossing_within_25m']:.2f}", f"{lb['n_within25']} of {lb['n']}", "picks whose 12 m flow line is not their hollow (wrong-hollow)"],
        ["3. the same after removing wrong-hollow picks", f"{lb['3_after_removing_wrong_hollow']:.2f}", f"{lb['n_within25_not_wrong']} of {lb['n']}", "competition from extra heads in the one-to-one pairing"],
        ["4. the one-to-one share found (Addendum 23)", f"{lb['4_one_to_one_share_found']:.2f}", f"{lb['n_matched']} of {lb['n']}", "–"],
    ]))
    L.append("\n### M&D Table 1: area × tan²(slope) at the 63 heads, and the idealised along-hollow offset\n")
    L.append(md_table(["quantity", "planner", "here"], [[k, fmt(v["planner"], 2), fmt(v["here"], 2)] for k, v in pa["table1"]["reproduction"].items()]))
    L.append(f"\nPercentiles of T (m²): 5th {t1['T_pct']['5']:,.0f}, 25th {t1['T_pct']['25']:,.0f}, 50th {t1['T_pct']['50']:,.0f}, 75th {t1['T_pct']['75']:,.0f}, 95th {t1['T_pct']['95']:,.0f}; range {t1['T_min']:,.0f}–{t1['T_max']:,.0f}. "
             f"Share within a factor 1.25 / 1.5 / 2 of the median: {t1['share_within_factor']['1.25']:.2f} / {t1['share_within_factor']['1.5']:.2f} / {t1['share_within_factor']['2']:.2f}. "
             f"|offset|: median {t1['offset_abs_median_m']:.1f} m, mean {t1['offset_abs_mean_m']:.1f} m, ≤ 12 m {t1['offset_share_le_12m']:.2f}, ≤ 25 m {t1['offset_share_le_25m']:.2f}, ≤ 50 m {t1['offset_share_le_50m']:.2f}. "
             f"Rows differing from the Addendum 16 transcription: {pa['table1']['rows_differing_from_a16_transcription'] or 'none'}; OCR check against the scan: rows whose (area, length) are not on one text line {pa['table1']['ocr_check'].get('rows_area_length_not_on_one_text_line')}, slope not in the text {pa['table1']['ocr_check'].get('rows_slope_not_in_text')}.\n")
    rc = pa["reconciliation"]
    L.append("\n### The two pick medians: lattice × pick-statistic window × pick count (median area × slope² at the picks, m²)\n")
    rows = []
    for lat in ("full_site", "box"):
        for win, wplain in (("a21", "T at the largest-area cell of the 3 × 3 block (Addendum 21)"), ("cross", "largest T over the cell and its 4 edge neighbours (what the Addendum 23 code did)"), ("block3", "largest T over the 3 × 3 block"), ("cell", "T at the pick's own cell")):
            r64 = rc["medians"][f"{lat}|{win}|64"]
            r61 = rc["medians"][f"{lat}|{win}|61_on_tiles"]
            rows.append(["full-site (origin 529495 / 4198505)" if lat == "full_site" else "domain box (origin 539160 / 4191578; shifted 5 cells east, 3 cells south of the full-site lattice)", wplain, f"{r64['median_T']:,.0f} ({r64['n_finite']})", f"{r61['median_T']:,.0f} ({r61['n_finite']})"])
    L.append(md_table(["12 m lattice", "pick statistic", "64 picks (n finite)", "61 picks on tiles"], rows))
    pp = rc["per_pick"]
    L.append(f"\nAddendum 21's 876 m² is the full-site lattice with the Addendum 21 rule on 64 picks ({rc['reproduced']['a21']:.1f} here); Addendum 23's 627 m² is the box lattice with the 5-cell cross on 64 picks ({rc['reproduced']['a23']:.1f} here). "
             f"Per pick, the cross picks a different cell than the Addendum 21 rule for {pp['box_cross_cell_differs_from_a21_cell']} of 64 picks on the box lattice ({pp['full_cross_cell_differs_from_a21_cell']} on the full-site lattice). "
             f"Median per-pick ratios: box cross ÷ full-site Addendum 21 rule {pp['median_ratio_box_cross_over_full_a21']:.3f}; box Addendum 21 rule ÷ full-site Addendum 21 rule {pp['median_ratio_box_a21_over_full_a21']:.3f}; box cross ÷ box Addendum 21 rule {pp['median_ratio_box_cross_over_box_a21']:.3f}.\n")
    lat = pa["lateral"]
    L.append("\n### Where the picks sit relative to the 12 m flow lines (base case)\n")
    L.append(md_table(["flow lines carrying at least", "lateral offset 5th / 25th / 50th / 75th / 95th (m)", "share ≤ 6 m", "share ≤ 12 m", "share ≤ 25 m"],
                      [[f"{int(k):,} m²", " / ".join(f"{v['pct'][q]:.1f}" for q in ("5", "25", "50", "75", "95")), f"{v['share_le_6m']:.2f}", f"{v['share_le_12m']:.2f}", f"{v['share_le_25m']:.2f}"] for k, v in lat.items()]))
    wh = pa["wrong_hollow"]
    L.append(f"\nWrong-hollow picks: {wh['n_wrong']} of 64 (share {wh['share']:.3f}): {wh['n_by_median']} by the 100 m median separation (> 24 m), {wh['n_by_outlet']} by a different outlet (end cells > 24 m apart); picks {wh['ids']}. "
             f"Median separation of the two paths over the first 100 m: 5th / 25th / 50th / 75th / 95th {wh['median_sep_pct']['5']:.1f} / {wh['median_sep_pct']['25']:.1f} / {wh['median_sep_pct']['50']:.1f} / {wh['median_sep_pct']['75']:.1f} / {wh['median_sep_pct']['95']:.1f} m. "
             f"{wh['path_1m_end_within_24m_of_a_fixed_outlet']} of the 64 1 m paths and {wh['coarse_path_end_within_24m_of_a_fixed_outlet']} of the 64 coarse paths end within 24 m of one of the four fixed outlets.\n")
    L.append(f"\nSnapping: {pa['snap']['n_moved']} of 64 picks moved to a flow-line cell (median move {np.median(np.array(pa['snap']['move_m'])[np.array(pa['snap']['moved'])]):.1f} m).\n")
    L.append("\n### One-to-one matching, picks as mapped and snapped (base case; matched of 64 / heads)\n")
    rows = []
    for name, plain in (("field", "876 m² (field)"), ("self", f"{thr['self']:.0f} m² (self-consistent)")):
        m = pa["matching"][name]
        rows.append([plain, m["n_heads"]] + [f"{m['unsnapped'][f'{t:g}']['n_matched']} / {m['snapped'][f'{t:g}']['n_matched']}" for t in TOLERANCES_M] + [f"{m['snap_gain_found_25m']:+.3f}"])
    L.append(md_table(["threshold", "heads"] + [f"{t:g} m (as mapped / snapped)" for t in TOLERANCES_M] + ["snap gain in share found at 25 m"], rows))
    L.append("\n### Signed distance along each hollow from the mapped head to the threshold crossing (positive: crossing upslope of the mapped head)\n")
    rows = []
    for src, plain in (("from_pick_cell", "from the pick's cell"), ("from_snapped_cell", "from the snapped cell")):
        for name, tplain in (("field", "876 m²"), ("self", f"{thr['self']:.0f} m²")):
            s = pa["signed"][src][name]
            rows.append([plain, tplain, f"{s['signed_pct']['50']:.1f}", f"{s['signed_pct']['25']:.1f} to {s['signed_pct']['75']:.1f}", f"{s['signed_mean_m']:.1f}", f"{s['abs_median_m']:.1f}"] + [f"{s['share_within'][f'{w:g}']:.2f}" for w in SIGNED_BANDS_M] +
                        [f"{s['n_no_crossing']}", f"{s['sign_test']['n_positive']} / {s['sign_test']['n_negative']} (p {s['sign_test']['p_two_sided']:.1e})", f"{s['spearman_pred_obs']['rho']:.2f} (p {s['spearman_pred_obs']['p']:.1e})" if s["spearman_pred_obs"] else "–"])
    cc = met["cell_consistent"]
    rows.append(["from the pick's cell", f"{cc['C_cell_median_M_at_pick_cell']:.0f} m² (added: median M at the pick cells)", f"{cc['signed_pct']['50']:.1f}", f"{cc['signed_pct']['25']:.1f} to {cc['signed_pct']['75']:.1f}", "–", f"{cc['abs_median_m']:.1f}"] + [f"{cc['share_within'][f'{w:g}']:.2f}" for w in SIGNED_BANDS_M] +
                [f"{cc['n_no_crossing']}", f"{cc['sign_test']['n_positive']} / {cc['sign_test']['n_negative']} (p {cc['sign_test']['p_two_sided']:.1e})", "–"])
    L.append(md_table(["profile start", "threshold", "median (m)", "25th to 75th", "mean", "median |signed|", "share within 12 m", "within 25 m", "within 50 m", "no crossing", "sign test + / − (p)", "Spearman predicted vs observed"], rows))
    L.append(f"\nThe Table 1 ideal (signed): median {cmp['ideal']['signed_pct']['50']:.1f} m, 25th to 75th {cmp['ideal']['signed_pct']['25']:.1f} to {cmp['ideal']['signed_pct']['75']:.1f} (width {cmp['ideal']['iqr_width_m']:.1f} m), median |offset| {cmp['ideal']['abs_median_m']:.1f} m, within 25 m {cmp['ideal']['share_within_25m']:.2f}. "
             f"Observed at 876 m²: IQR width {cmp['field']['iqr_width_m']:.1f} m ({cmp['field']['iqr_width_over_ideal']:.2f} × the ideal), median |signed| {cmp['field']['abs_median_over_ideal']:.2f} × the ideal, observed − predicted median {cmp['field']['obs_minus_pred_median_m']:.1f} m; "
             f"at the self-consistent threshold: IQR width {cmp['self']['iqr_width_m']:.1f} m ({cmp['self']['iqr_width_over_ideal']:.2f} ×), median |signed| {cmp['self']['abs_median_over_ideal']:.2f} ×, observed − predicted median {cmp['self']['obs_minus_pred_median_m']:.1f} m. "
             f"Share of picks predicted positive (statistic above the threshold): {cmp['field']['share_pred_positive']:.2f} at 876, {cmp['self']['share_pred_positive']:.2f} at self; observed positive {cmp['field']['share_obs_positive']:.2f} and {cmp['self']['share_obs_positive']:.2f}. "
             f"Cell-consistent threshold (added sensitivity): {cc['n_heads']} heads in the domain and polygon, matched one-to-one at 25 m {cc['matching'][TP]['n_matched']} of 64 ({cc['matching'][TP]['n_extra']} extra).\n")
    g = ge
    L.append("\n### The georeference\n")
    L.append(f"Addendum 15 control: {g['control_points']['n']} points ({g['control_points']['transform']}), RMS {g['control_points']['rms_m']:.1f} m, maximum {g['control_points']['max_m']:.1f} m.\n\n"
             f"Valley axes: contour curvature of the lidar smoothed at σ = 5 m above {g['valley_axes']['threshold_here']:.4f} m⁻¹ (Addendum 23: {g['valley_axes']['threshold_a23']:.4f}); {g['valley_axes']['n_valley_cells']:,} valley cells (share {g['valley_axes']['share_domain']:.4f} of the domain), thinned to {g['valley_axes']['n_axis_cells']:,} axis cells. "
             f"Traced channels inside the polygon: {g['channels']['n_pieces']:,} pieces, {g['channels']['length_in_polygon_m']:,.0f} m, {g['channels']['n_samples']:,} samples every {g['channels']['sample_step_m']:g} m, {g['channels']['n_trees']} trees.\n")
    tr = g["translation"]
    L.append(md_table(["quantity", "before", "after the translation"], [
        ["distance to the nearest axis cell, 5th / 25th / 50th / 75th / 95th (m)", " / ".join(f"{g['channels']['distance_before_pct'][q]:.1f}" for q in ("5", "25", "50", "75", "95")), " / ".join(f"{tr['distance_after_pct'][q]:.1f}" for q in ("5", "25", "50", "75", "95"))],
        ["share within 5 m / 10 m", f"{g['channels']['share_le_5m_before']:.2f} / {g['channels']['share_le_10m_before']:.2f}", f"{tr['share_le_5m_after']:.2f} / {tr['share_le_10m_after']:.2f}"]]))
    bt, bp = tr["bootstrap_trees"], tr["bootstrap_pieces_sensitivity"]
    sim = g["similarity"]
    L.append(f"\nFitted translation: dx {tr['dx_east_m']:+.1f} m east, dy {tr['dy_north_m']:+.1f} m north (|t| {tr['magnitude_m']:.1f} m), median distance {g['channels']['distance_before_pct']['50']:.1f} → {tr['median_m']:.1f} m. "
             f"Bootstrap over the {bt['n_units']} trees ({bt['n_boot']} draws): dx 95 % {bt['dx_ci95'][0]:+.1f} to {bt['dx_ci95'][1]:+.1f} m, dy {bt['dy_ci95'][0]:+.1f} to {bt['dy_ci95'][1]:+.1f} m, |t| {bt['mag_ci95'][0]:.1f} to {bt['mag_ci95'][1]:.1f} m; "
             f"over the {bp['n_units']:,} pieces ({bp['n_boot']} draws, sensitivity): dx {bp['dx_ci95'][0]:+.1f} to {bp['dx_ci95'][1]:+.1f}, dy {bp['dy_ci95'][0]:+.1f} to {bp['dy_ci95'][1]:+.1f} m. "
             f"Similarity transform: dx {sim['dx_east_m']:+.1f}, dy {sim['dy_north_m']:+.1f} m, rotation {sim['rotation_deg_ccw']:+.3f}°, scale {sim['scale']:.4f}, median distance {sim['median_m']:.1f} m.\n")
    ph = g["picks_vs_md_heads"]
    L.append(f"\nPicks against M&D's traced heads ({ph['n_md_heads']} digitised upstream ends; {ph['n_md_heads_not_continuation']} without the continuation flag): distance to the nearest head 5th / 25th / 50th / 75th / 95th "
             f"{' / '.join(fmt(ph['dist_all_pct'][q], 1) for q in ('5', '25', '50', '75', '95'))} m (to the 61: median {ph['dist_61_pct']['50']:.1f} m); share ≤ 10 / 25 / 50 m {ph['share_le_10m']:.2f} / {ph['share_le_25m']:.2f} / {ph['share_le_50m']:.2f}; "
             f"median vector pick − head (east, north) {ph['median_vector_pick_minus_head_east_north_m'][0]:+.1f}, {ph['median_vector_pick_minus_head_east_north_m'][1]:+.1f} m; {ph['n_md_heads_with_a_pick_within_25m']} of the {ph['n_md_heads']} M&D heads have a pick within 25 m.\n")
    sh = g["shifted_matching"]["thresholds"]
    L.append("\n### Matching with every pick shifted by the fitted translation (sensitivity only; matched of 64)\n")
    L.append(md_table(["threshold", "heads"] + [f"{t:g} m (as mapped / shifted)" for t in TOLERANCES_M],
                      [[plain, sh[name]["n_heads"]] + [f"{sh[name]['unshifted'][f'{t:g}']['n_matched']} / {sh[name]['shifted'][f'{t:g}']['n_matched']}" for t in TOLERANCES_M] for name, plain in (("field", "876 m²"), ("self", f"{thr['self']:.0f} m²"))]))
    L.append("\n### Block size, lattice offset and routing: the 32 variants (two-half test at 25 m; threshold = the calibration half's median)\n")
    rows = []
    for q in va["table"]:
        rows.append([q["key"], q["b"], q["offset_cells"], "D8" if q["routing"] == "d8" else "D∞", f"{q['C_self']:,.0f}", f"{q['found_TTV13']:.2f} / {q['real_TTV13']:.2f}", f"{q['found_TTV2']:.2f} / {q['real_TTV2']:.2f}", f"{q['pooled_found']:.2f} / {q['pooled_real']:.2f}",
                     f"{q['snapped_found_TTV13']:.2f} / {q['snapped_found_TTV2']:.2f}", fmt(q["abs_signed_median_m"], 1), q["n_no_crossing"], "yes" if q["accepted"] else "no"])
    L.append(md_table(["code", "block (m)", "lattice shift (m)", "routing", "median at the 64 picks (m²)", "set on TTV2 → tested on TTV1 + TTV3: found / real", "set on TTV1 + TTV3 → tested on TTV2: found / real", "pooled found / real", "snapped picks: found (TTV1 + TTV3 / TTV2)", "median |signed distance| (m)", "no crossing", "accepted"], rows))
    L.append("\n### Spread over the four lattice offsets, per block size and routing (pooled shares at 25 m)\n")
    L.append(md_table(["block (m)", "routing", "share found min–max", "share real min–max", "median |signed distance| min–max (m)"],
                      [[v["b"], "D8" if v["routing"] == "d8" else "D∞", f"{v['found_min']:.2f}–{v['found_max']:.2f}", f"{v['real_min']:.2f}–{v['real_max']:.2f}", f"{fmt(v['abs_signed_min'], 1)}–{fmt(v['abs_signed_max'], 1)}"] for v in va["spread_over_offsets"].values()]))
    b = va["best_by_pooled_found"]
    bm = va["best_by_min_found_over_halves"]
    L.append(f"\nBest variant by pooled share found: {b['key']} ({b['pooled_found']:.2f} found, {b['pooled_real']:.2f} real); by the weaker half's share found: {bm['key']} ({min(bm['found_TTV13'], bm['found_TTV2']):.2f}, pooled real {bm['pooled_real']:.2f}). Accepted: {va['n_accepted']} of 32 ({va['n_accepted_snapped']} with snapped picks). Base case: {BASE_KEY}.\n")
    L.append("\n### Per-pick table (base case)\n")
    hdr = ["pick", "tile", "T (12 m, cross)", "T (1 m, mfd / s3 / s6)", "lateral 2,000 m² (m)", "wrong-hollow", "snapped (move m)", "signed 876 (m)", "signed self (m)", "predicted 876 (m)", "L to divide (m)", "matched at 876 (dist m)", "matched at self"]
    rows = []
    for q in pa["per_pick"]:
        rows.append([q["pick_id"], q["tile"] or "none", f"{q['T12_cross']:,.0f}", f"{q['T1m_mfd']:.0f} / {q['T1m_d8s3']:.0f} / {q['T1m_d8s6']:.0f}", f"{q['lateral_2000_m']:.1f}", "yes" if q["wrong_hollow"] else "no", f"{'yes' if q['snapped'] else 'no'} ({q['snap_move_m']:.1f})",
                     fmt(q["signed_field_m"], 0), fmt(q["signed_self_m"], 0), fmt(q["predicted_field_m"], 0), f"{q['L_divide_m']:.0f}", (f"yes ({q['match_field_dist_m']:.1f})" if q["matched_field"] else "no"), "yes" if q["matched_self"] else "no"])
    L.append(md_table(hdr, rows))
    with open(out_path("post", "tables.md"), "w") as f:
        f.write("\n".join(L))
    print(f"post done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
