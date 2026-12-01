#!/usr/bin/env python3
"""Addendum 24, Part A items 1, 2, 4, 5 (decisions 2.1-2.4) on the base case: the Table 1 scatter and idealised offset, the
876 / 627 m2 reconciliation, lateral offsets, wrong-hollow picks, snapping, hollow profiles and signed distances, the loss
budget and the readings S-1 and R-1. Outputs <run>/parta/parta.json, parta.npz (the base-case arrays and per-pick paths).
usage: a24_parta.py
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a21_common import pick_cells  # noqa: E402
from a24_common import (  # noqa: E402
    BASE_KEY,
    BLOCK_M,
    FLOW_AREA_M2,
    FLOW_AREA_SENS_M2,
    FULL_ORIGIN,
    PLANNER_IDEAL,
    PLANNER_TABLE1,
    R1_SNAP_GAIN,
    R1_WRONG_SHARE,
    S1_MEDIAN_FACTOR,
    S1_SHARE_MARGIN,
    SIGNED_BANDS_M,
    T_PRIMARY_M,
    THRESHOLD_FIELD,
    TOLERANCES_M,
    a16_table1_rows,
    a21_path,
    a23_out_path,
    crossing,
    dump,
    half_masks,
    heads_xy,
    hollow_profile,
    json_ready,
    lateral_offsets,
    load_box,
    match_summary,
    out_path,
    pct_dict,
    pick_cell,
    pick_statistic,
    predicted_signed,
    sign_test,
    slurm_record,
    smoothed_1m_routing,
    snap_picks,
    table1_ocr_check,
    table1_stats,
    two_half_test,
    variant_products,
    wrong_hollow,
)


def full_lattice_product() -> dict[str, Any]:
    """The Addendum 21 full-site 12 m lattice as a product-like record (origin 529495 / 4198505)."""
    from a21_common import max_area_donor
    from a23_common import receiver_flat
    g = np.load(a21_path("grid12", "grid12_arrays.npz"))
    A, S, FD, Zf = g["A"].astype(float), g["S1"].astype(float), g["FD"], g["Zf"].astype(float)
    T = np.where(np.isfinite(A) & np.isfinite(S), A * np.where(S > 0, S, 0.0) ** 2, np.nan)
    valid = np.isfinite(A)
    return {"b": BLOCK_M, "off": 0, "routing": "d8", "shape": A.shape, "Zf": Zf, "FD": FD, "A": A, "A_d8": A, "S": S, "T": T, "M": g["M_a2"], "Mdon": g["Mdon_a2"], "valid": valid,
            "inside": valid, "domain_centre": valid, "recv": receiver_flat(FD), "best_donor": max_area_donor(A, FD)}


def signed_block(prod: dict[str, Any], R: np.ndarray, C: np.ndarray, thresholds: dict[str, float], T_pick: np.ndarray) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    profiles = [hollow_profile(prod, int(r), int(c)) for r, c in zip(R.tolist(), C.tolist(), strict=True)]
    out: dict[str, Any] = {}
    for name, Cthr in thresholds.items():
        cr = [crossing(p, Cthr) for p in profiles]
        s = np.array([q["signed_m"] if q["found"] else np.nan for q in cr])
        L = np.array([q["L_pick_m"] for q in cr])
        pred = np.array([predicted_signed(float(Lp), Cthr, float(tp)) if predicted_signed(float(Lp), Cthr, float(tp)) is not None else np.nan for Lp, tp in zip(L, T_pick, strict=True)])
        ok = np.isfinite(s)
        a = np.abs(s[ok])
        s_inf = np.where(ok, np.abs(s), np.inf)
        from scipy.stats import spearmanr
        both = ok & np.isfinite(pred)
        rho = spearmanr(pred[both], s[both]) if both.sum() >= 3 else None
        out[name] = {"C": Cthr, "n_crossing": int(ok.sum()), "n_no_crossing": int((~ok).sum()), "signed_m": s.tolist(), "L_pick_m": L.tolist(), "predicted_signed_m": pred.tolist(),
                     "signed_pct": pct_dict(s[ok]), "signed_mean_m": float(s[ok].mean()) if ok.any() else None, "abs_median_m": float(np.median(a)) if a.size else None,
                     "abs_median_m_no_crossing_as_inf": float(np.median(s_inf)), "abs_mean_m": float(a.mean()) if a.size else None,
                     "share_within": {f"{w:g}": float(np.mean(s_inf <= w)) for w in SIGNED_BANDS_M},
                     "share_within_of_crossing": {f"{w:g}": float(np.mean(a <= w)) if a.size else None for w in SIGNED_BANDS_M},
                     "sign_test": sign_test(s[ok]), "spearman_pred_obs": {"rho": float(rho.statistic), "p": float(rho.pvalue), "n": int(both.sum())} if rho is not None else None,
                     "i_cross": [q["i_cross"] for q in cr]}
    return out, profiles


def main() -> None:
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("parta", "parta.json")))
    dom = load_box()
    halves = half_masks(dom)
    pk = dom["picks"]
    ids, prow, pcol = pk["id"], pk["row"].astype(int), pk["col"].astype(int)
    on_tile = pk["tile"] != ""
    Z, domain, poly = dom["Z"], dom["domain"], dom["poly"]
    rec: dict[str, Any] = {"n_picks": int(ids.size), "n_picks_on_tiles": int(on_tile.sum()), "thresholds": {}}
    print(f"box {Z.shape}, picks {ids.size} ({on_tile.sum()} on tiles) [{time.time() - t0:.0f} s]", flush=True)

    # ------------------------------------------------------------------ 2.1 Table 1
    t1 = table1_stats(PLANNER_TABLE1)
    a16 = a16_table1_rows()
    diff_rows = [i + 1 for i, (p, q) in enumerate(zip(PLANNER_TABLE1, a16, strict=True)) if abs(p[0] - q[0]) > 1e-9 or p[1] != q[1] or p[2] != q[2]]
    ocr = table1_ocr_check(PLANNER_TABLE1)
    t1_repro = {k: {"planner": PLANNER_IDEAL[k], "here": v} for k, v in (("median_T_m2", t1["median_T"]), ("q25_m2", t1["T_pct"]["25"]), ("q75_m2", t1["T_pct"]["75"]),
                                                                        ("share_within_1.5", t1["share_within_factor"]["1.5"]), ("offset_median_m", t1["offset_abs_median_m"]),
                                                                        ("offset_share_12m", t1["offset_share_le_12m"]), ("offset_share_25m", t1["offset_share_le_25m"]))}
    rec["table1"] = {"stats": t1, "rows_differing_from_a16_transcription": diff_rows, "n_a16_rows": len(a16), "ocr_check": ocr, "reproduction": t1_repro,
                     "assumption": "constant slope near the head; A proportional to L^2 (M&D eq. 11a fitted across hollows) applied to a single hollow"}
    print(f"Table 1: median T {t1['median_T']:.0f}, IQR {t1['T_pct']['25']:.0f}-{t1['T_pct']['75']:.0f}, within 1.5x {t1['share_within_factor']['1.5']:.2f}; offset median {t1['offset_abs_median_m']:.1f} m, "
          f"<=12 {t1['offset_share_le_12m']:.2f}, <=25 {t1['offset_share_le_25m']:.2f}; rows differing from a16: {diff_rows}; OCR {ocr} [{time.time() - t0:.0f} s]", flush=True)

    # ------------------------------------------------------------------ the base case and its check against Addendum 23
    base = variant_products(Z, domain, poly, BLOCK_M, 0, "d8")
    S23 = dom["a23_surfaces12"]
    chk = {"M_equal": bool(np.allclose(np.nan_to_num(base["M"], nan=-1), np.nan_to_num(S23["obs_M_a2"], nan=-1), rtol=1e-6, atol=1e-6)),
           "A_equal": bool(np.allclose(np.nan_to_num(base["A"], nan=-1), np.nan_to_num(S23["obs_A12"].astype(float), nan=-1), rtol=1e-6, atol=1e-3)),
           "FD_equal": bool(np.array_equal(base["FD"], S23["obs_FD12"])), "inside_equal": bool(np.array_equal(base["inside"], S23["inside12_centre_in_domain_and_polygon"])),
           "shape": list(base["shape"])}
    print(f"base case against surfaces12: {chk} [{time.time() - t0:.0f} s]", flush=True)
    assert chk["M_equal"] and chk["FD_equal"] and chk["inside_equal"], chk
    mapped_xy = np.stack([prow, pcol], axis=1).astype(float)
    stat = pick_statistic(base, prow, pcol, "cross")
    C_self = float(np.nanmedian(stat["T"]))
    thresholds = {"field": float(THRESHOLD_FIELD), "self": C_self}
    rec["thresholds"] = {"field": thresholds["field"], "self": C_self, "field_label": "876 m² (Addendum 21 field value, full-site lattice; 876.27 exactly)", "self_label": "the 12 m method's own median at the 64 picks on the box lattice"}
    h876 = heads_xy(base, thresholds["field"])
    m876 = match_summary(mapped_xy, h876["xy"], T_PRIMARY_M)
    rec["a23_check"] = chk | {"heads": m876["n_model"], "matched": m876["n_matched"], "extra": m876["n_extra"], "expected": [86, 18, 68], "pass": [m876["n_model"], m876["n_matched"], m876["n_extra"]] == [86, 18, 68]}
    h876r = heads_xy(base, 876.0)
    m876r = match_summary(mapped_xy, h876r["xy"], T_PRIMARY_M)
    rec["a23_check"]["at_876.0_exactly"] = {"heads": m876r["n_model"], "matched": m876r["n_matched"], "extra": m876r["n_extra"]}
    print(f"Addendum 23 check at C_F: heads {m876['n_model']} matched {m876['n_matched']} extra {m876['n_extra']} (expected 86/18/68); at 876.0: {rec['a23_check']['at_876.0_exactly']} [{time.time() - t0:.0f} s]", flush=True)
    assert rec["a23_check"]["pass"], rec["a23_check"]

    # ------------------------------------------------------------------ 2.2 the two medians
    full = full_lattice_product()
    rf, cf = pick_cells(pk["x"], pk["y"], FULL_ORIGIN[0], FULL_ORIGIN[1], float(BLOCK_M))
    # express the full-lattice picks as "rows/cols" on a 1 m lattice with the full origin so pick_cell gives (rf, cf)
    full_rows = rf * BLOCK_M + BLOCK_M // 2
    full_cols = cf * BLOCK_M + BLOCK_M // 2
    recon: dict[str, Any] = {"lattices": {"full_site": {"origin": list(FULL_ORIGIN), "offset_of_box_origin_cells": [int(FULL_ORIGIN[1] - dom['y1']) % BLOCK_M, int(dom['x0'] - FULL_ORIGIN[0]) % BLOCK_M]},
                                          "box": {"origin": [dom["x0"], dom["y1"]]}}, "medians": {}}
    for lat_name, prod, rr, cc in (("full_site", full, full_rows, full_cols), ("box", base, prow, pcol)):
        for window in ("a21", "cross", "block3", "cell"):
            st = pick_statistic(prod, rr, cc, window)
            for subset, mask in (("64", np.ones(ids.size, bool)), ("61_on_tiles", on_tile)):
                v = st["T"][mask]
                recon["medians"][f"{lat_name}|{window}|{subset}"] = {"lattice": lat_name, "window": window, "picks": subset, "median_T": float(np.nanmedian(v)), "pct": pct_dict(v), "n_finite": int(np.isfinite(v).sum()),
                                                                     "median_A": float(np.nanmedian(st["A"][mask]))}
    # same picks: how often does the cross pick a different cell than the A21 rule, and by how much do the two statistics differ
    sa = pick_statistic(base, prow, pcol, "a21")
    sc = pick_statistic(base, prow, pcol, "cross")
    sf_a = pick_statistic(full, full_rows, full_cols, "a21")
    sf_c = pick_statistic(full, full_rows, full_cols, "cross")
    recon["per_pick"] = {"box_a21_T": sa["T"].tolist(), "box_cross_T": sc["T"].tolist(), "full_a21_T": sf_a["T"].tolist(), "full_cross_T": sf_c["T"].tolist(),
                         "box_cross_cell_differs_from_a21_cell": int(np.sum(np.any(sa["cell"] != sc["cell"], axis=1))), "full_cross_cell_differs_from_a21_cell": int(np.sum(np.any(sf_a["cell"] != sf_c["cell"], axis=1))),
                         "median_ratio_box_cross_over_full_a21": float(np.nanmedian(sc["T"] / sf_a["T"])), "median_ratio_box_a21_over_full_a21": float(np.nanmedian(sa["T"] / sf_a["T"])),
                         "median_ratio_box_cross_over_box_a21": float(np.nanmedian(sc["T"] / sa["T"]))}
    recon["a21_value"] = 876.2715906699304
    recon["a23_value"] = 627.3733096518704
    recon["reproduced"] = {"a21": recon["medians"]["full_site|a21|64"]["median_T"], "a23": recon["medians"]["box|cross|64"]["median_T"]}
    rec["reconciliation"] = recon
    print("reconciliation medians:", {k: round(v["median_T"], 1) for k, v in recon["medians"].items()}, f"[{time.time() - t0:.0f} s]", flush=True)

    # ------------------------------------------------------------------ 2.3 lateral offsets, wrong-hollow, snapping
    lat = {f"{a:g}": lateral_offsets(base, prow.astype(float), pcol.astype(float), a) for a in (FLOW_AREA_M2, FLOW_AREA_SENS_M2)}
    rec["lateral"] = {k: {"dist_m": v["dist_m"].tolist(), "pct": pct_dict(v["dist_m"]), "share_le_6m": float(np.mean(v["dist_m"] <= 6)), "share_le_12m": float(np.mean(v["dist_m"] <= 12)), "share_le_25m": float(np.mean(v["dist_m"] <= 25))}
                      for k, v in lat.items()}
    print(f"lateral offset at 2000 m2: {rec['lateral']['2000']['pct']} [{time.time() - t0:.0f} s]", flush=True)
    fr = smoothed_1m_routing(Z)
    FD1s = fr["FD"]
    print(f"smoothed 1 m routing ready [{time.time() - t0:.0f} s]", flush=True)
    wh = [wrong_hollow(base, FD1s, int(r), int(c)) for r, c in zip(prow.tolist(), pcol.tolist(), strict=True)]
    wrong = np.array([q["wrong"] for q in wh])
    rec["wrong_hollow"] = {"n_wrong": int(wrong.sum()), "share": float(wrong.mean()), "ids": ids[wrong].tolist(), "n_by_median": int(sum(q["wrong_by_median"] for q in wh)),
                           "n_by_outlet": int(sum(q["wrong_by_outlet"] for q in wh)), "median_sep_m": [q["median_sep_m"] for q in wh], "end_sep_m": [q["end_sep_m"] for q in wh],
                           "median_sep_pct": pct_dict([q["median_sep_m"] for q in wh]), "ids_by_median": ids[[q["wrong_by_median"] for q in wh]].tolist(), "ids_by_outlet": ids[[q["wrong_by_outlet"] for q in wh]].tolist(),
                           "path_1m_len_pct": pct_dict([q["path_1m_len_m"] for q in wh])}
    # do the 1 m smoothed paths end at the four fixed outlets? (the edge artefact check)
    orow, ocol = np.nonzero(dom["outlets"])
    ends = np.array([q["end_1m_rc"] for q in wh])
    d_out = np.min(np.hypot(ends[:, 0][:, None] - orow[None, :], ends[:, 1][:, None] - ocol[None, :]), axis=1)
    rec["wrong_hollow"]["path_1m_end_within_24m_of_a_fixed_outlet"] = int(np.sum(d_out <= 24))
    rec["wrong_hollow"]["path_1m_end_dist_to_fixed_outlet_m"] = d_out.tolist()
    cends = np.array([q["end_coarse_rc"] for q in wh])
    d_out12 = np.min(np.hypot(cends[:, 0][:, None] - orow[None, :], cends[:, 1][:, None] - ocol[None, :]), axis=1)
    rec["wrong_hollow"]["coarse_path_end_within_24m_of_a_fixed_outlet"] = int(np.sum(d_out12 <= 24))
    print(f"wrong-hollow: {wrong.sum()} of {ids.size} ({rec['wrong_hollow']['n_by_median']} by the 100 m median, {rec['wrong_hollow']['n_by_outlet']} by the outlet); ids {rec['wrong_hollow']['ids']} [{time.time() - t0:.0f} s]", flush=True)
    snap = snap_picks(base, prow.astype(float), pcol.astype(float))
    snapped_xy = np.stack([snap["row"], snap["col"]], axis=1)
    rec["snap"] = {"n_moved": snap["n_moved"], "moved": snap["moved"].tolist(), "lateral_m": snap["lateral_m"].tolist(), "row": snap["row"].tolist(), "col": snap["col"].tolist(),
                   "move_m": np.hypot(snap["row"] - prow, snap["col"] - pcol).tolist()}
    rec["matching"] = {}
    for name, Cthr in thresholds.items():
        hx = heads_xy(base, Cthr)
        rec["matching"][name] = {"C": Cthr, "n_heads": int(hx["xy"].shape[0]), "unsnapped": {}, "snapped": {}}
        for t in TOLERANCES_M:
            mu = match_summary(mapped_xy, hx["xy"], t)
            ms = match_summary(snapped_xy, hx["xy"], t)
            rec["matching"][name]["unsnapped"][f"{t:g}"] = {k: v for k, v in mu.items() if k != "pairs"} | ({"pairs": mu["pairs"]} if t == T_PRIMARY_M else {})
            rec["matching"][name]["snapped"][f"{t:g}"] = {k: v for k, v in ms.items() if k != "pairs"} | ({"pairs": ms["pairs"]} if t == T_PRIMARY_M else {})
        u, s = rec["matching"][name]["unsnapped"][f"{T_PRIMARY_M:g}"], rec["matching"][name]["snapped"][f"{T_PRIMARY_M:g}"]
        rec["matching"][name]["snap_gain_found_25m"] = s["share_found"] - u["share_found"]
        print(f"matching at {name} ({Cthr:.1f}): {u['n_matched']}/{u['n_mapped']} found, {u['n_extra']} extra; snapped {s['n_matched']} found ({snap['n_moved']} picks moved) [{time.time() - t0:.0f} s]", flush=True)
    # the two-half test of Addendum 23 on the base case (for the section 2.6 table's first row)
    rec["two_half_base"] = two_half_test(base, dom, halves, prow, pcol, stat["T"])

    # ------------------------------------------------------------------ 2.4 signed distances along each hollow
    R0, C0 = pick_cell(base, prow, pcol)
    sgn, profiles = signed_block(base, R0, C0, thresholds, stat["T"])
    Rs, Cs = pick_cell(base, snap["row"].astype(int), snap["col"].astype(int))
    sgn_snapped, profiles_s = signed_block(base, Rs, Cs, thresholds, stat["T"])
    rec["signed"] = {"from_pick_cell": sgn, "from_snapped_cell": sgn_snapped, "T_pick_cross": stat["T"].tolist(), "A_pick_cross": stat["A"].tolist(),
                     "pick_cell_RC": np.stack([R0, C0], axis=1).tolist(), "snapped_cell_RC": np.stack([Rs, Cs], axis=1).tolist()}
    for name in thresholds:
        s = sgn[name]
        print(f"signed distance at {name}: median {s['signed_pct']['50']:.1f} (25-75 {s['signed_pct']['25']:.1f} to {s['signed_pct']['75']:.1f}), mean {s['signed_mean_m']:.1f}, |median| {s['abs_median_m']:.1f}; "
              f"within 12/25/50 m {s['share_within']}; no crossing {s['n_no_crossing']}; sign test {s['sign_test']}; spearman {s['spearman_pred_obs']} [{time.time() - t0:.0f} s]", flush=True)

    # ------------------------------------------------------------------ the loss budget and the readings
    sf = sgn["field"]
    within25 = np.where(np.isfinite(np.array(sf["signed_m"], dtype=float)), np.abs(np.array(sf["signed_m"], dtype=float)) <= 25, False)
    step2 = float(within25.mean())
    step3 = float(np.mean(within25 & ~wrong))
    step4 = rec["matching"]["field"]["unsnapped"][f"{T_PRIMARY_M:g}"]["share_found"]
    rec["loss_budget"] = {"1_table1_ideal_within_25m": PLANNER_IDEAL["offset_share_25m"], "1_table1_ideal_within_25m_here": t1["offset_share_le_25m"], "2_own_crossing_within_25m": step2,
                          "3_after_removing_wrong_hollow": step3, "4_one_to_one_share_found": step4, "n": int(ids.size), "n_within25": int(within25.sum()), "n_within25_not_wrong": int(np.sum(within25 & ~wrong)),
                          "n_matched": rec["matching"]["field"]["unsnapped"][f"{T_PRIMARY_M:g}"]["n_matched"]}
    s1 = {"share_within_25m": step2, "ideal_share": PLANNER_IDEAL["offset_share_25m"], "margin": S1_SHARE_MARGIN, "share_ok": step2 <= PLANNER_IDEAL["offset_share_25m"] + S1_SHARE_MARGIN,
          "abs_median_m": sf["abs_median_m"], "ideal_median_m": PLANNER_IDEAL["offset_median_m"], "factor": S1_MEDIAN_FACTOR, "median_ok": (sf["abs_median_m"] or np.inf) <= S1_MEDIAN_FACTOR * PLANNER_IDEAL["offset_median_m"],
          "abs_median_no_crossing_as_inf_m": sf["abs_median_m_no_crossing_as_inf"]}
    s1["holds"] = bool(s1["share_ok"] and s1["median_ok"])
    gains = {k: rec["matching"][k]["snap_gain_found_25m"] for k in thresholds}
    r1 = {"wrong_share": float(wrong.mean()), "wrong_min": R1_WRONG_SHARE, "wrong_ok": bool(wrong.mean() >= R1_WRONG_SHARE), "snap_gain_found_25m": gains, "gain_min": R1_SNAP_GAIN,
          "snap_ok": bool(any(g >= R1_SNAP_GAIN for g in gains.values()))}
    r1["holds"] = bool(r1["wrong_ok"] or r1["snap_ok"])
    rec["readings"] = {"S_1": s1, "R_1": r1}
    print(f"loss budget: {rec['loss_budget']}; S-1 {s1['holds']} ({s1}); R-1 {r1['holds']} [{time.time() - t0:.0f} s]", flush=True)

    # ------------------------------------------------------------------ per-pick table and arrays
    hz = np.load(a23_out_path("heads", "heads1m.npz"))
    assert np.array_equal(hz["pick_ids"], ids)
    pairs_f = {p[0]: p for p in rec["matching"]["field"]["unsnapped"][f"{T_PRIMARY_M:g}"]["pairs"]}
    pairs_s = {p[0]: p for p in rec["matching"]["self"]["unsnapped"][f"{T_PRIMARY_M:g}"]["pairs"]}
    table = []
    for i in range(ids.size):
        pf, ps = pairs_f.get(i), pairs_s.get(i)
        table.append({"pick_id": int(ids[i]), "x": float(pk["x"][i]), "y": float(pk["y"][i]), "row": int(prow[i]), "col": int(pcol[i]), "tile": str(pk["tile"][i]), "R": int(R0[i]), "C": int(C0[i]),
                      "T12_cross": float(stat["T"][i]), "A12_at_T": float(stat["A"][i]), "T12_a21": float(sa["T"][i]), "T12_cell": float(base["T"][R0[i], C0[i]]), "M12_cell": float(base["M"][R0[i], C0[i]]), "A12_cell": float(base["A"][R0[i], C0[i]]),
                      "T1m_mfd": float(hz["mfd_T_at_picks"][i]), "T1m_d8s3": float(hz["d8s3_T_at_picks"][i]), "T1m_d8s6": float(hz["d8s6_T_at_picks"][i]),
                      "lateral_2000_m": float(lat["2000"]["dist_m"][i]), "lateral_1000_m": float(lat["1000"]["dist_m"][i]), "wrong_hollow": bool(wrong[i]), "median_sep_100m_m": wh[i]["median_sep_m"], "end_sep_m": wh[i]["end_sep_m"],
                      "snapped": bool(snap["moved"][i]), "snap_move_m": float(np.hypot(snap["row"][i] - prow[i], snap["col"][i] - pcol[i])), "snapped_row": float(snap["row"][i]), "snapped_col": float(snap["col"][i]),
                      "signed_field_m": sf["signed_m"][i], "signed_self_m": sgn["self"]["signed_m"][i], "predicted_field_m": sf["predicted_signed_m"][i], "predicted_self_m": sgn["self"]["predicted_signed_m"][i],
                      "L_divide_m": sf["L_pick_m"][i], "matched_field": pf is not None, "match_field_dist_m": pf[2] if pf else None, "match_field_head_rc": [float(h876["xy"][pf[1], 0]), float(h876["xy"][pf[1], 1])] if pf else None,
                      "matched_self": ps is not None, "match_self_dist_m": ps[2] if ps else None})
    rec["per_pick"] = table
    rec["wall_s"] = time.time() - t0
    dump(json_ready(rec), out_path("parta", "parta.json"))
    arrays: dict[str, Any] = {"base_recv": base["recv"].astype(np.int32), "base_T": base["T"].astype(np.float32), "base_M": base["M"].astype(np.float64), "base_Mdon": base["Mdon"].astype(np.float64),
                              "base_A": base["A"].astype(np.float32), "base_S": base["S"].astype(np.float32), "base_FD": base["FD"], "base_inside": base["inside"], "base_valid": base["valid"],
                              "base_Zf": base["Zf"].astype(np.float32), "FD1_smoothed6": FD1s.astype(np.uint8), "pick_ids": ids.astype(np.int32), "snapped_row": snap["row"], "snapped_col": snap["col"]}
    for i, (p, ps_) in enumerate(zip(profiles, profiles_s, strict=True)):
        arrays[f"prof_{ids[i]}_cells"] = np.array(p["cells"], dtype=np.int32)
        arrays[f"prof_{ids[i]}_dist"] = p["dist"].astype(np.float32)
        arrays[f"prof_{ids[i]}_ipick"] = np.array([p["i_pick"]], dtype=np.int32)
        arrays[f"profs_{ids[i]}_cells"] = np.array(ps_["cells"], dtype=np.int32)
        arrays[f"profs_{ids[i]}_dist"] = ps_["dist"].astype(np.float32)
        arrays[f"profs_{ids[i]}_ipick"] = np.array([ps_["i_pick"]], dtype=np.int32)
        arrays[f"wh_{ids[i]}_path1m"] = np.array(wh[i]["path_1m_first100"], dtype=np.float32)
    np.savez_compressed(out_path("parta", "parta.npz"), **arrays)
    print(f"parta done: {BASE_KEY} [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
