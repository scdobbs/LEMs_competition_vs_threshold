#!/usr/bin/env python3
"""Addendum 41, paste a41-2: Tennessee Valley, do the split models' channel-head results depend on which pass of the network
loop is reported? Post-processing of the stored passes only; no solve; nothing is written into the a34c run directory.

Stored passes (<A34C run>/du71/): nonlinear split NL71_it0 .. it5 (the loop stopped at pass 6: solve failed after the retry and
the tolerance, a34d_nl_loop.py); linear split LS71_it1 .. it20 (20-pass cap, a34d_loops.py), and its start (Addendum 25
SP_f35_25, the same K and D on the lidar's network), which is read here as linear pass 0.

Each pass's surface is measured exactly as the published values were:
  heads        the area x slope2 rule (12 m, 876.3 m2) on the surface, traced down the lidar's 1 m D8; for the nonlinear split
               the network less cells under the minimum area, then its upper ends; heads inside the study area
               (a35_compute.stage_heads; these are a34d_score's "heads the rule finds on the scored surface")
  distance     the longest upslope D8 path on the lidar's 12 m blocks from the head's block (a40c_measure, measure 1)
  hit rate, accuracy at 50 m against the 67 mapped heads (a33b_hitrate.rates on a33_common.FlowDistance); F = 2 h a / (h + a)
  gradient / lidar and crest curvature / lidar (a34d_score.shape_row)
  network      (a) the stored network the pass was solved on, and the share of its cells changed from the pass before (the
               loops' own "change"); (b) the network the rule finds on the pass's surface (the one the heads belong to)
Also measured, not scored and not a pass: the two unaccepted solves of nonlinear pass 6 (NL71_cand_p6_a1, a2).
The published values (nonlinear pass 5: 45 heads, 128 m, F 0.23, gradient 0.96; linear pass 20: 436 heads, 65 m, F 0.21,
gradient 1.51) are checked first; if any is not reproduced the script stops.
Resumable: each pass is kept in <A41B run>/passes/ as soon as it is measured.
Outputs <A41B run>/measure.json, tables.md, arrays.npz.
usage: a41b_measure.py [--estimate]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("A33_RUN", "20261207T181354Z_a33_ttv_ad_heads_all_heads")
from a40c_measure import B, path_lengths, stats  # noqa: E402  (sets the A34C and A35 run-id defaults)
from a40_measure import c36, dump, json_ready, rpath, slurm_record  # noqa: E402

PUBLISHED = {"NL": {"pass": 5, "n_heads": 45, "median_m": 128, "F": 0.23, "gradient": 0.96}, "LS": {"pass": 20, "n_heads": 436, "median_m": 65, "F": 0.21, "gradient": 1.51}}
LIDAR = {"n_heads": 98, "median_m": 147.0, "gradient": 1.0}
AD_MEDIAN_M = 34.0
SPIN_UP = 3                                    # passes 0 to 2 are reported, not scored
BANDS = {"N1": ("n_heads", 36.0, 54.0), "N2": ("median_m", 109.0, 147.0), "N3": ("gradient_ratio", 0.91, 1.01), "N4": ("F", 0.18, 0.28)}
DRIFT_M = 10.0
NAME = {"NL": "Nonlinear split", "LS": "Linear split"}


def outb(*parts: str) -> str:
    from a23_common import RESULTS_ROOT
    rid = os.environ.get("A41B_RUN")
    if not rid:
        raise SystemExit("A41B_RUN is not set")
    assert "a41b" in rid and "a34c" not in rid
    p = os.path.join(RESULTS_ROOT, rid, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", action="store_true")
    if ap.parse_args().estimate:
        print("ESTIMATE a41b: post-processing only, no solve. 29 stored surfaces (6 nonlinear passes, 21 linear, 2 unaccepted nonlinear solves) at about 50 s each "
              "(a34d_score.py took 98 s for two surfaces with two head sets each) plus 2 min of loading: about 27 min on 2 CPUs = 0.9 core-hours; "
              "job limit 50 min (1.7 core-hours); guard 25 core-hours.", flush=True)
        return
    t0 = time.time()
    slurm_record(os.path.dirname(outb("x")))
    from a23_common import RESULTS_ROOT, ROAD_BUFFER_HILLTOP_M, load_json
    from a24_common import load_box
    from a25_common import gradient_sigma, own_crest_set
    from a25_common import out_path as a25_out
    from a27_common import md_products
    from a27_heads import mask_from_surface
    from a28_common import B_STAR, c_star, unpack
    from a29_hollow import load_a28_field
    from a32_common import apply_min_area
    from a33_common import FlowDistance, channel_tops
    from a33b_hitrate import N_MAPPED, rates
    from a34b_measure import hillslope_set
    from a34c_measure import A34B_RUN
    from a34d_loops import out_path as du71
    assert int(B_STAR) == B
    C = c_star()
    dom = load_box()
    ny, nx = dom["shape"]
    domain = dom["domain"]
    poly2 = dom["poly"] & domain
    poly = poly2.ravel()
    nl_rec, ls_rec = load_json(du71("NL71.json")), load_json(du71("LS71.json"))
    am = float(nl_rec["A_min_m2"])
    fv = c36.field_values()
    assert abs(am - (fv["ks"] / 0.50) ** (1.0 / c36.M)) < 1e-6 and abs(nl_rec["S_c"] - 0.50) < 1e-12 and abs(nl_rec["C_star"] - C) < 1e-9 and abs(ls_rec["C_star"] - C) < 1e-9
    assert abs(nl_rec["D"] - ls_rec["D"]) < 1e-15 and abs(nl_rec["K"] - ls_rec["K"]) < 1e-18 and abs(nl_rec["U"] - 6.5e-5) < 1e-15
    f, _fz = load_a28_field()
    mapped = f.head_cell_row.to_numpy(dtype=np.int64) * nx + f.head_cell_col.to_numpy(dtype=np.int64)
    assert mapped.size == N_MAPPED == 67
    fd = FlowDistance(dom, mapped)
    road = dom["road_dist"] <= ROAD_BUFFER_HILLTOP_M
    hs = hillslope_set(dom)
    lid = load_json(os.path.join(RESULTS_ROOT, A34B_RUN, "measures.json"))["per_surface"]["lidar"]
    off = tuple(int(v) for v in load_json(rpath("A35_RUN", "heads", "heads.json"))["off"])
    PL = path_lengths(md_products(np.where(domain, dom["Z"], np.nan)[off[0]:, off[1]:], B))["longest"]
    nyb, nxb = PL.shape
    pub_heads = np.load(rpath("A35_RUN", "a35e", "final.npz"))
    a40c = load_json(rpath("A40C_RUN", "measure.json"))["m1"] if os.environ.get("A40C_RUN") else None
    print(f"loaded: domain {dom['shape']}, C* {C:.2f}, A_min {am:.1f}, block offset {off}, lidar gradient {lid['gradient']:.4f}, crest curvature {lid['crest_curvature']:.5f} [{time.time() - t0:.0f} s]", flush=True)

    def dist_of(cells: np.ndarray) -> np.ndarray:
        R, Cc = (cells // nx - off[0]) // B, (cells % nx - off[1]) // B
        ok = (R >= 0) & (Cc >= 0) & (R < nyb) & (Cc < nxb)
        return np.where(ok, PL[np.clip(R, 0, nyb - 1), np.clip(Cc, 0, nxb - 1)], np.nan)

    def bits(name: str, k: int) -> np.ndarray:
        return unpack(np.load(du71(f"{name}_masks.npz"))[f"it{k}"], dom["shape"])

    def measure(code: str, model: str, Z: np.ndarray) -> dict[str, Any]:
        """One surface, as the published values were measured. Cached in <A41B run>/passes/."""
        jp, npz = outb("passes", f"{code}.json"), outb("passes", f"{code}.npz")
        if os.path.exists(jp) and os.path.exists(npz):
            return load_json(jp)
        t1 = time.time()
        res = mask_from_surface(Z, dom, B_STAR, C)
        if model == "NL":
            mask, _cut = apply_min_area(res["mask"], dom, am)
            tops = channel_tops(mask, dom)
        else:
            mask = res["mask"]
            tops = res["seed_rows"].astype(np.int64) * nx + res["seed_cols"]
        heads = tops[poly[tops]]
        Dm = fd.matrix(heads).astype(np.float32).astype(float) if heads.size else np.zeros((0, N_MAPPED))
        q = rates(Dm)["50"]
        h, a = q["hit_rate"], q["accuracy"]
        d = dist_of(heads)
        o = own_crest_set(Z, road, dom["poly"])
        g = gradient_sigma(Z)[hs]
        g = g[np.isfinite(g)]
        row = {"code": code, "n_heads": int(heads.size), "n_heads_whole_domain": int(tops.size), "n_heads_rule": int(res["n_heads"]), "dist": stats(d), "mapped_hit": q["mapped_hit"], "hit_rate": h,
               "heads_within": q["heads_within"], "accuracy": a, "F": (2 * h * a / (h + a)) if (h + a) > 0 else 0.0, "gradient_ratio": float(np.median(g)) / lid["gradient"],
               "crest_ratio": (o["C_median"] / lid["crest_curvature"]) if o["C_median"] else None, "n_crest": o["n_in_poly"], "found_network_cells": int(mask.sum()),
               "found_network_cells_study_area": int((mask & poly2).sum()), "wall_s": time.time() - t1}
        np.savez_compressed(npz, heads=heads, dist=d, mask_bits=np.packbits(mask.ravel()))
        dump(json_ready(row), jp)
        return row

    def found_mask(code: str) -> np.ndarray:
        return unpack(np.load(outb("passes", f"{code}.npz"))["mask_bits"], dom["shape"])

    # ---- step 0.3: the published values, first
    check: dict[str, Any] = {}
    for model, name, key in (("NL", "NL71", "NL71"), ("LS", "LS71", "LS71")):
        k = PUBLISHED[model]["pass"]
        Z = np.load(du71(f"{name}_it{k}.npy")).astype(float)
        r = measure(f"{model}_{k}", model, Z)
        hd = np.load(outb("passes", f"{model}_{k}.npz"))["heads"]
        p = PUBLISHED[model]
        got = {"n_heads": r["n_heads"], "median_m": r["dist"]["median"], "F": r["F"], "gradient": r["gradient_ratio"]}
        ok = {"n_heads": got["n_heads"] == p["n_heads"], "median_m": round(got["median_m"]) == p["median_m"], "F": round(got["F"], 2) == p["F"], "gradient": round(got["gradient"], 2) == p["gradient"],
              "same_head_cells_as_the_published_set": bool(np.array_equal(np.sort(hd), np.sort(pub_heads[f"{key}_heads"].astype(np.int64))))}
        if a40c is not None:
            ok["median_as_a40c"] = bool(abs(got["median_m"] - a40c[key]["longest_lidar_grid"]["median"]) < 1e-9)
        check[model] = {"published": p, "measured": got, "ok": ok, "reproduced": bool(all(ok.values()))}
        print(f"CHECK {NAME[model]} pass {k}: {got} against {p}: {ok} [{time.time() - t0:.0f} s]", flush=True)
    if not all(c["reproduced"] for c in check.values()):
        dump(json_ready({"check": check, "stopped": "the published values are not reproduced"}), outb("measure.json"))
        raise SystemExit("STOP: the published values are not reproduced")

    # ---- step 1: every stored pass
    out: dict[str, Any] = {"NL": [], "LS": []}
    arr: dict[str, np.ndarray] = {}
    nlp = {int(p["pass"]): p for p in nl_rec["passes"]}
    lsp = {int(p["iteration"]): p for p in ls_rec["iterations"]}
    for model, name, ks in (("NL", "NL71", sorted(nlp)), ("LS", "LS71", [0] + sorted(lsp))):
        prev_found: np.ndarray | None = None
        for k in ks:
            if model == "LS" and k == 0:
                Z = np.load(a25_out("fits", "split_field_surfaces.npz"))["SP_f35_25"].astype(float)
            else:
                assert os.path.exists(du71(f"{name}_it{k}.npy"))
                Z = np.load(du71(f"{name}_it{k}.npy")).astype(float)
            r = dict(measure(f"{model}_{k}", model, Z))
            solved = bits(name, k)
            fm = found_mask(f"{model}_{k}")
            r["pass"] = k
            r["solved_network_cells"] = int(solved.sum())
            if k == ks[0]:
                r["solved_change"] = None
                if model == "LS":
                    assert np.array_equal(solved, dom["net_C"]), "linear pass 0 is not the lidar's network"
            else:
                before = bits(name, k - 1)
                r["solved_change"] = float((solved ^ before).sum() / max(int(before.sum()), 1))
                stored = nlp[k]["change"] if model == "NL" else lsp[k]["change"]
                assert abs(r["solved_change"] - stored) < 1e-12, (model, k, r["solved_change"], stored)
                assert prev_found is not None and np.array_equal(prev_found, solved), f"{model} pass {k}: its network is not the one the rule finds on the surface of the pass before"
            r["found_change_from_solved"] = float((fm ^ solved).sum() / max(int(solved.sum()), 1))
            if model == "NL":
                p = nlp[k]
                assert int(p["n_mask"]) == r["solved_network_cells"]
                r["status"] = "converged" if p["verdict"] == "converged" else ("accepted and flagged" if p["verdict"].startswith("accepted") else p["verdict"])
                r["status_detail"] = f"{'first solve' if p['attempt'] == 1 else 'retry through S_c 0.65, 0.60, 0.55, 0.50 after a failed first solve'}; relative residual {p['rel_residual']:.1e}; mass balance {p['flux_rel_error']:+.1e}"
                r["mse_poly"] = p["mse_poly"]
            elif k == 0:
                r["status"] = "direct solve (Addendum 25, stored)"
                r["mse_poly"] = ls_rec["start"]["mse_poly"]
            else:
                p = lsp[k]
                assert int(p["n_mask"]) == r["solved_network_cells"] and int(p["surface_holes"]) == 0
                r["status"] = "direct solve"
                r["mse_poly"] = p["mse_poly"]
            r["scored"] = bool(k >= SPIN_UP)
            out[model].append(r)
            z = np.load(outb("passes", f"{model}_{k}.npz"))
            arr[f"{model}_{k}_dist"], arr[f"{model}_{k}_heads"] = z["dist"], z["heads"]
            prev_found = fm
            print(f"{NAME[model]} pass {k}: {r['n_heads']} heads, distance {r['dist']['median']:.0f} m ({r['dist']['q25']:.0f} to {r['dist']['q75']:.0f}), hit {r['hit_rate']:.2f}, accuracy {r['accuracy']:.2f}, F {r['F']:.2f}, "
                  f"gradient {r['gradient_ratio']:.2f}, curvature {r['crest_ratio']:.2f}; solved on {r['solved_network_cells']:,} cells"
                  + ("" if r["solved_change"] is None else f" ({r['solved_change']:.1%} changed)") + f"; {r['status']} [{time.time() - t0:.0f} s]", flush=True)
        if model == "NL":
            sp = nl_rec["stopped_pass"]
            assert np.array_equal(prev_found, bits(name, int(sp["pass"]))), "the stopped pass's network is not the one found on the last accepted surface"

    # ---- the unaccepted solves of the stopped nonlinear pass: measured, not scored, not a pass
    sp = nl_rec["stopped_pass"]
    extra: list[dict[str, Any]] = []
    for att in (1, 2):
        cp = du71(f"NL71_cand_p{sp['pass']}_a{att}.npz")
        if not os.path.exists(cp):
            continue
        z = np.load(cp)
        assert str(z["mask_hash"]) == sp["hash"]
        r = dict(measure(f"NLx_{sp['pass']}_a{att}", "NL", z["Z"].astype(float)))
        s = [q for q in sp["solves"] if q["attempt"] == att and abs(float(q["key"]) - 0.5) < 1e-9][-1]
        r |= {"pass": int(sp["pass"]), "attempt": att, "rel_residual": s["rel_residual"], "flux_rel_error": s["flux_rel_error"], "stop_reason": s["stop_reason"], "n_iter": s["n_iter"], "verdict": s["verdict"]}
        extra.append(r)
        print(f"nonlinear pass {sp['pass']}, unaccepted solve {att} (not scored): {r['n_heads']} heads, {r['dist']['median']:.0f} m, F {r['F']:.2f}, gradient {r['gradient_ratio']:.2f}; relative residual {s['rel_residual']:.1e}, mass {s['flux_rel_error']:+.1e}", flush=True)

    # ---- readings
    def val(r: dict[str, Any], q: str) -> float:
        return float(r["dist"]["median"]) if q == "median_m" else float(r[q])

    sc_nl = [r for r in out["NL"] if r["scored"]]
    sc_ls = [r for r in out["LS"] if r["scored"]]
    R: dict[str, Any] = {"scored_nonlinear_passes": [r["pass"] for r in sc_nl], "scored_linear_passes": [r["pass"] for r in sc_ls]}
    for key, (q, lo, hi) in BANDS.items():
        v = [val(r, q) for r in sc_nl]
        R[key] = {"quantity": q, "band": [lo, hi], "values": v, "min": min(v), "max": max(v), "holds": bool(all(lo <= x <= hi for x in v)), "passes_outside": [r["pass"] for r in sc_nl if not lo <= val(r, q) <= hi]}
    med = [val(r, "median_m") for r in sc_nl]
    if len(med) >= 6:
        first, last = float(np.mean(med[:3])), float(np.mean(med[-3:]))
        R["N5"] = {"reading": "holds" if abs(last - first) <= DRIFT_M else "fails", "first_three_mean": first, "last_three_mean": last, "n_scored": len(med)}
    else:
        R["N5"] = {"reading": "UNREADABLE", "n_scored": len(med), "needs": 6, "values": med}
    lmed = [val(r, "median_m") for r in sc_ls]
    R["N6"] = {"holds": bool(min(med) > max(lmed) and min(lmed) > AD_MEDIAN_M), "nonlinear_min": min(med), "nonlinear_max": max(med), "linear_min": min(lmed), "linear_max": max(lmed), "AD": AD_MEDIAN_M,
               "nonlinear_above_every_linear": bool(min(med) > max(lmed)), "every_linear_above_AD": bool(min(lmed) > AD_MEDIAN_M), "linear_passes_at_or_under_AD": [r["pass"] for r in sc_ls if val(r, "median_m") <= AD_MEDIAN_M]}
    fn, fl = [r["F"] for r in sc_nl], [r["F"] for r in sc_ls]
    R["F_ranges"] = {"nonlinear": [min(fn), max(fn)], "linear": [min(fl), max(fl)], "overlap": bool(max(min(fn), min(fl)) <= min(max(fn), max(fl)))}
    R["linear_ranges"] = {q: [min(val(r, q) for r in sc_ls), max(val(r, q) for r in sc_ls)] for q in ("n_heads", "median_m", "gradient_ratio", "F", "crest_ratio", "hit_rate", "accuracy")}
    R["nonlinear_ranges"] = {q: [min(val(r, q) for r in sc_nl), max(val(r, q) for r in sc_nl)] for q in ("n_heads", "median_m", "gradient_ratio", "F", "crest_ratio", "hit_rate", "accuracy")}
    print("READINGS " + str(json_ready(R)), flush=True)

    inventory = {
        "nonlinear": {"stored_surfaces": sorted(nlp), "stored_masks": sorted(int(q[2:]) for q in np.load(du71("NL71_masks.npz")).files), "status": nl_rec["status"], "scored_pass": nl_rec["scored_pass"],
                      "max_passes": nl_rec["max_passes"], "tolerance_applied_to_stop": nl_rec.get("tolerance_applied_to_stop"), "core_h_solves": nl_rec["core_h_solves"],
                      "core_h_accepted_passes": nl_rec["passes"][-1]["core_h_used"],
                      "stopped_pass": {q: sp.get(q) for q in ("pass", "n_mask", "change", "stop", "tolerance_tried", "n_tops", "n_heads_rule")} | {
                          "carry": sp["carry"], "solves": [{q: s.get(q) for q in ("attempt", "key", "verdict", "stop_reason", "n_iter", "rel_residual", "flux_rel_error", "wall_s")} for s in sp["solves"]]},
                      "limits": {"flag_max_rel_residual": nl_rec["flag_max_rel_residual"], "flag_max_mass_error": nl_rec["flag_max_mass_error"], "tolerance_max_mass_error": nl_rec["tolerance_max_mass_error"], "newton_cap": nl_rec["newton_cap"],
                                 "iter_tol": nl_rec["iter_tol"]},
                      "carry_by_pass": {int(p["pass"]): p["carry"] for p in nl_rec["passes"]}},
        "linear": {"stored_surfaces": sorted(lsp), "stored_masks": sorted(int(q[2:]) for q in np.load(du71("LS71_masks.npz")).files), "status": ls_rec["status"], "used_iteration": ls_rec["used_iteration"],
                   "start": ls_rec["start"]}}
    rec = {"fixed": {"U": nl_rec["U"], "K0": nl_rec["K"], "D": nl_rec["D"], "S_c": nl_rec["S_c"], "A_min_m2": am, "C_star": C, "block_m": B, "m": c36.M}, "lidar": LIDAR | {"gradient_abs": lid["gradient"], "crest_curvature": lid["crest_curvature"]},
           "check": check, "inventory": inventory, "passes": out, "unaccepted": extra, "readings": R, "wall_s": time.time() - t0}
    dump(json_ready(rec), outb("measure.json"))
    np.savez_compressed(outb("arrays.npz"), **arr)

    # ---- tables
    def line(r: dict[str, Any], label: str) -> str:
        d = r["dist"]
        ch = "n/a" if r.get("solved_change") is None else f"{100 * r['solved_change']:.1f}"
        return (f"| {label} | {r['n_heads']} | {d['median']:.0f} | {d['q25']:.0f} to {d['q75']:.0f} | {d['p5']:.0f} to {d['p95']:.0f} | {r['hit_rate']:.2f} ({r['mapped_hit']}) | {r['accuracy']:.2f} ({r['heads_within']}) | {r['F']:.2f} | "
                f"{r['gradient_ratio']:.2f} | {r['crest_ratio']:.2f} | {r.get('solved_network_cells', 0):,} | {ch} | {r['found_network_cells']:,} | {r.get('status', 'failed (not accepted)')} |")

    head = ("| Pass | Heads | Median distance (m) | Middle half (m) | 5th to 95th percentile (m) | Hit rate at 50 m (of 67) | Accuracy at 50 m (heads) | F | Gradient ÷ lidar | Crest curvature ÷ lidar | "
            "Channel cells solved on | % changed from the pass before | Channel cells found on its surface | Solve |")
    sep = "|" + "---|" * 14
    md: list[str] = []
    for model in ("NL", "LS"):
        md += [f"**{NAME[model]}, every stored pass.**", "", head, sep]
        for r in out[model]:
            lab = f"{r['pass']}" + (" (spin-up)" if not r["scored"] else "") + (" **reported**" if r["pass"] == PUBLISHED[model]["pass"] else "")
            md.append(line(r, lab))
        if model == "NL":
            for r in extra:
                md.append(line(r | {"solved_network_cells": int(sp["n_mask"]), "solved_change": float(sp["change"])}, f"{r['pass']}, unaccepted solve {r['attempt']} (not a pass, not scored)"))
        md.append("")
    with open(outb("tables.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
