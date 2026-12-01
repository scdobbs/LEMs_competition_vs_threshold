#!/usr/bin/env python3
"""Addendum 24, Part B item 1 (decision 2.6): block size (6, 9, 12, 18 m), lattice offset (0, 1/4, 1/2, 3/4 of a block) and
routing (D8, D-infinity area) of the coarse method, 32 variants. For each: the two-half test of Addendum 23 (threshold = the
median of the variant's statistic at the calibration half's picks; heads on the other half's ground; 25 m), with the picks
as mapped and snapped to the variant's flow lines; the signed distance along each pick's hollow at the variant's own median
over the 64 picks; the whole-domain one-to-one matching at that median (for the viewer). Reading H-A per variant. Outputs
<run>/variants/variants.json and one npz per variant (the arrays the viewer embeds).
usage: a24_variants.py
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
    T_PRIMARY_M,
    THRESHOLD_FIELD,
    crossing,
    dump,
    half_masks,
    heads_xy,
    hollow_profile,
    json_ready,
    load_box,
    match_summary,
    out_path,
    pct_dict,
    pick_cell,
    pick_statistic,
    slurm_record,
    snap_picks,
    two_half_test,
    variant_list,
    variant_products,
)


def signed_at(prod: dict[str, Any], R: np.ndarray, C: np.ndarray, Cthr: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    profiles = [hollow_profile(prod, int(r), int(c)) for r, c in zip(R.tolist(), C.tolist(), strict=True)]
    cr = [crossing(p, Cthr) for p in profiles]
    s = np.array([q["signed_m"] if q["found"] else np.nan for q in cr])
    ok = np.isfinite(s)
    a = np.abs(s[ok])
    s_inf = np.where(ok, np.abs(s), np.inf)
    return {"C": Cthr, "n_no_crossing": int((~ok).sum()), "abs_median_m": float(np.median(a)) if a.size else None, "abs_median_m_no_crossing_as_inf": float(np.median(s_inf)),
            "signed_pct": pct_dict(s[ok]), "share_within_25m": float(np.mean(s_inf <= 25)), "share_within_12m": float(np.mean(s_inf <= 12)), "signed_m": s.tolist(),
            "i_cross": [q["i_cross"] for q in cr]}, profiles


def main() -> None:
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("variants", "variants.json")))
    dom = load_box()
    halves = half_masks(dom)
    pk = dom["picks"]
    ids, prow, pcol = pk["id"], pk["row"].astype(int), pk["col"].astype(int)
    Z, domain, poly = dom["Z"], dom["domain"], dom["poly"]
    mapped_xy = np.stack([prow, pcol], axis=1).astype(float)
    variants = variant_list()
    est = {"n_variants": len(variants), "note": "each variant: block mean, fill, D8 (and D-infinity for half), 64 profiles, two matchings; a few seconds to a minute each on one core",
           "estimate_core_h": 0.5}
    print(f"cost estimate before the variant array: {est}", flush=True)
    rec: dict[str, Any] = {"estimate": est, "n_picks": int(ids.size), "variants": {}}
    for v in variants:
        t1 = time.time()
        prod = variant_products(Z, domain, poly, v["b"], v["offset_cells"], v["routing"])
        st = pick_statistic(prod, prow, pcol, "cross")
        C_self = float(np.nanmedian(st["T"]))
        th = two_half_test(prod, dom, halves, prow, pcol, st["T"])
        snap = snap_picks(prod, prow.astype(float), pcol.astype(float))
        th_s = two_half_test(prod, dom, halves, snap["row"].astype(int), snap["col"].astype(int), st["T"])
        R0, C0 = pick_cell(prod, prow, pcol)
        sg, profiles = signed_at(prod, R0, C0, C_self)
        sg_field, _ = signed_at(prod, R0, C0, float(THRESHOLD_FIELD))
        hx = heads_xy(prod, C_self)
        whole = match_summary(mapped_xy, hx["xy"], T_PRIMARY_M)
        whole.pop("pairs")
        hxf = heads_xy(prod, float(THRESHOLD_FIELD))
        whole_f = match_summary(mapped_xy, hxf["xy"], T_PRIMARY_M)
        whole_f.pop("pairs")
        pooled_found = sum(h["n_matched"] for h in th["halves"].values()) / sum(h["n_mapped"] for h in th["halves"].values())
        pooled_real = sum(h["n_matched"] for h in th["halves"].values()) / max(sum(h["n_model"] for h in th["halves"].values()), 1)
        vr = v | {"C_self": C_self, "T_pick_pct": pct_dict(st["T"]), "n_valid_cells": int(prod["valid"].sum()), "shape": list(prod["shape"]), "two_half": th, "two_half_snapped": th_s, "n_snapped": snap["n_moved"],
                  "pooled_found": pooled_found, "pooled_real": pooled_real, "min_found_over_halves": min(h["share_found"] for h in th["halves"].values()),
                  "min_real_over_halves": min(h["share_real"] if h["share_real"] is not None else 0.0 for h in th["halves"].values()),
                  "signed_self": {k: q for k, q in sg.items() if k not in ("signed_m", "i_cross")}, "signed_field": {k: q for k, q in sg_field.items() if k not in ("signed_m", "i_cross")},
                  "whole_domain_self_25m": whole, "whole_domain_field_25m": whole_f, "accepted": th["accepted"], "accepted_snapped": th_s["accepted"], "wall_s": time.time() - t1}
        rec["variants"][v["key"]] = vr
        hh = th["halves"]
        print(f"{v['key']}: C_self {C_self:.0f}; TTV2->TTV13 {hh['TTV2']['share_found']:.2f}/{hh['TTV2']['share_real']:.2f} ({hh['TTV2']['n_model']} heads), TTV13->TTV2 {hh['TTV13']['share_found']:.2f}/{hh['TTV13']['share_real']:.2f} ({hh['TTV13']['n_model']}); "
              f"snapped {th_s['halves']['TTV2']['share_found']:.2f}/{th_s['halves']['TTV13']['share_found']:.2f} found; |signed| median {sg['abs_median_m']}; whole {whole['n_matched']}/{whole['n_model']}; accepted {th['accepted']} [{time.time() - t1:.0f} s]", flush=True)
        arrays: dict[str, Any] = {"recv": prod["recv"].astype(np.int32), "T": prod["T"].astype(np.float32), "M": prod["M"].astype(np.float64), "Mdon": prod["Mdon"].astype(np.float64), "A": prod["A"].astype(np.float32),
                                  "inside": prod["inside"], "valid": prod["valid"], "FD": prod["FD"], "pick_R": R0.astype(np.int32), "pick_C": C0.astype(np.int32), "pick_T": st["T"], "pick_A": st["A"],
                                  "snapped_row": snap["row"], "snapped_col": snap["col"], "snapped_moved": snap["moved"], "signed_self": np.array(sg["signed_m"], dtype=float), "signed_field": np.array(sg_field["signed_m"], dtype=float),
                                  "meta": np.array([v["b"], v["offset_cells"], 1 if v["routing"] == "dinf" else 0], dtype=np.int32)}
        for i, p in enumerate(profiles):
            arrays[f"prof_{ids[i]}_cells"] = np.array(p["cells"], dtype=np.int32)
            arrays[f"prof_{ids[i]}_dist"] = p["dist"].astype(np.float32)
            arrays[f"prof_{ids[i]}_ipick"] = np.array([p["i_pick"]], dtype=np.int32)
        np.savez_compressed(out_path("variants", f"{v['key']}.npz"), **arrays)
    # the summary table and the best variant
    rows = []
    for k, vr in rec["variants"].items():
        rows.append({"key": k, "b": vr["b"], "offset_cells": vr["offset_cells"], "routing": vr["routing"], "C_self": vr["C_self"], "found_TTV13": vr["two_half"]["halves"]["TTV2"]["share_found"], "real_TTV13": vr["two_half"]["halves"]["TTV2"]["share_real"],
                     "found_TTV2": vr["two_half"]["halves"]["TTV13"]["share_found"], "real_TTV2": vr["two_half"]["halves"]["TTV13"]["share_real"], "pooled_found": vr["pooled_found"], "pooled_real": vr["pooled_real"],
                     "snapped_found_TTV13": vr["two_half_snapped"]["halves"]["TTV2"]["share_found"], "snapped_found_TTV2": vr["two_half_snapped"]["halves"]["TTV13"]["share_found"],
                     "abs_signed_median_m": vr["signed_self"]["abs_median_m"], "n_no_crossing": vr["signed_self"]["n_no_crossing"], "accepted": vr["accepted"], "accepted_snapped": vr["accepted_snapped"]})
    best = max(rows, key=lambda q: (q["pooled_found"], q["pooled_real"]))
    best_min = max(rows, key=lambda q: (min(q["found_TTV13"], q["found_TTV2"]), q["pooled_real"]))
    spread = {}
    for b in sorted({q["b"] for q in rows}):
        for routing in ("d8", "dinf"):
            sub = [q for q in rows if q["b"] == b and q["routing"] == routing]
            f = [q["pooled_found"] for q in sub]
            r = [q["pooled_real"] for q in sub]
            s = [q["abs_signed_median_m"] for q in sub if q["abs_signed_median_m"] is not None]
            spread[f"b{b}_{routing}"] = {"b": b, "routing": routing, "found_min": min(f), "found_max": max(f), "found_range": max(f) - min(f), "real_min": min(r), "real_max": max(r),
                                         "abs_signed_min": min(s) if s else None, "abs_signed_max": max(s) if s else None}
    rec["table"] = rows
    rec["best_by_pooled_found"] = best
    rec["best_by_min_found_over_halves"] = best_min
    rec["spread_over_offsets"] = spread
    rec["n_accepted"] = int(sum(q["accepted"] for q in rows))
    rec["n_accepted_snapped"] = int(sum(q["accepted_snapped"] for q in rows))
    rec["base_key"] = BASE_KEY
    rec["wall_s"] = time.time() - t0
    dump(json_ready(rec), out_path("variants", "variants.json"))
    print(f"variants done: best {best['key']} (pooled found {best['pooled_found']:.2f}, real {best['pooled_real']:.2f}); accepted {rec['n_accepted']} [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
