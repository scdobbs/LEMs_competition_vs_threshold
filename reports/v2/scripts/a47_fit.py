#!/usr/bin/env python3
"""Addendum 47, directive 3.3 and 5: the scores of every solved threshold of both cases, the best values, their intervals, the
good-fit ranges and the readings R-1 to R-3 (a47_common's docstring). No mapped head is read; the field numbers of
Montgomery and Dietrich are constants of the directive and enter only in the readings.

  --measure          every accepted surface (this run's, and Addendum 46's for the reused case A thresholds): main score, mean
                     error, relief and hillslope gradient over the lidar's, and the sums of error and squared error in 200 m
                     squares (cached in <run>/fit/measures/<key>.npz)
  --refine-b         after every threshold of case B's ladder is solved or failed: write the thresholds to add around its
                     lowest main score (<run>/fit/refine_B.json, written once per stage: 'top' if the lowest is at 6,500)
  --show             print the tables and readings
  --final            the same to <run>/fit.json, time-stamped and made read-only. Refuses if fit.json exists or a solve is unfinished.
"""
from __future__ import annotations

import argparse
import os
import stat
import time
from typing import Any

import numpy as np

import a47_common as c
from a47_common import dump, json_ready, load_json, out_path

SCORES = ("main", "second")


def lidar_products(G: dict[str, Any], dom1: dict[str, Any], hs: np.ndarray) -> dict[str, Any]:
    from a43_common import gradient_median
    d = float(G["dx"])
    sel = G["poly"] & G["valid"]
    Zl = np.where(G["valid"], G["Z"], np.nan)
    _ny, nx = Zl.shape
    rr, cc = np.nonzero(sel)
    nsx = int(np.ceil(nx * d / c.SQUARE_M))
    sq = (rr * d // c.SQUARE_M).astype(int) * nsx + (cc * d // c.SQUARE_M).astype(int)        # a46_fit.lidar_products' squares
    ids, inv = np.unique(sq, return_inverse=True)
    return {"sel": sel, "Z": Zl, "relief": float(np.nanmax(Zl[sel]) - np.nanmin(Zl[sel])), "gradient": gradient_median(Zl, G, dom1, hs), "sq_inv": inv, "n_sq": int(ids.size), "sq_count": np.bincount(inv, minlength=ids.size)}


def measure_surface(Z: np.ndarray, G: dict[str, Any], L: dict[str, Any], dom1: dict[str, Any], hs: np.ndarray) -> dict[str, Any]:
    from a43_common import gradient_median
    Zm = np.where(G["valid"], Z.astype(float), np.nan)
    sel = L["sel"]
    assert np.isfinite(Zm[sel]).all()
    e = (Zm - L["Z"])[sel]
    mse, me = float(np.mean(e * e)), float(np.mean(e))
    return {"mse": mse, "mean_error": me, "second": mse - me * me, "relief_ratio": float((np.nanmax(Zm[sel]) - np.nanmin(Zm[sel])) / L["relief"]), "gradient_ratio": gradient_median(Zm, G, dom1, hs) / L["gradient"],
            "sse_sq": np.bincount(L["sq_inv"], weights=e * e, minlength=L["n_sq"]), "se_sq": np.bincount(L["sq_inv"], weights=e, minlength=L["n_sq"])}


def do_measure() -> None:
    from a34b_measure import hillslope_set
    t0 = time.time()
    led = c.Ledger("measure")
    G = c.c46.load_grid(1)
    dom1 = G["a23"]
    hs = hillslope_set(dom1)
    L = lidar_products(G, dom1, hs)
    old_sq = np.load(c.p46("fit", "squares_dx1.npz"))["sq_count"]
    assert (old_sq == L["sq_count"]).all(), "the squares differ from Addendum 46's"
    np.savez_compressed(out_path("fit", "squares.npz"), sq_count=L["sq_count"])
    dump({"relief_m": L["relief"], "gradient": L["gradient"], "n_cells": int(L["sel"].sum()), "n_squares": L["n_sq"]}, out_path("fit", "lidar.json"))
    print(f"lidar: relief {L['relief']:.1f} m, hillslope gradient {L['gradient']:.4f}; {L['sel'].sum():,} study-area cells in {L['n_sq']} squares [{time.time() - t0:.0f} s]", flush=True)
    for case in ("A", "B"):
        for thr in c.thresholds_of(case):
            key = c.key_of(case, thr)
            src, dst = c.surface_path(case, thr), out_path("fit", "measures", f"{key}.npz")
            rec = c.solve_record(case, thr)
            if src is None or rec is None or rec["status"] != "done" or os.path.exists(dst):
                continue
            q = measure_surface(np.load(src)["Z"], G, L, dom1, hs)
            if c.is_reused(case, thr):                                # the stored Addendum 46 misfit must come out again
                old = float(np.load(c.p46("fit", "measures", f"{c.key46(thr)}_nl.npz"))["mse"])
                assert abs(old - q["mse"]) <= 1e-9 * old, (key, old, q["mse"])
            np.savez_compressed(dst, **{k: np.asarray(v) for k, v in q.items()})
            print(f"{key}: main {q['mse']:.1f} m2, mean error {q['mean_error']:+.2f} m, second {q['second']:.1f} m2; relief {q['relief_ratio']:.3f}, gradient {q['gradient_ratio']:.3f} x the lidar's [{time.time() - t0:.0f} s]", flush=True)
            led.tick()


def do_steep() -> None:
    """Steve's notes on the interim report, 5: for every accepted surface, the share of hillslope cells steeper than S_c (the
    package's own cell slope, the one its slope clip acts on) and the share of the total squared error, over the study-area
    cells, that those cells carry. Writes fit/measures/<key>_steep.json."""
    from lemcvt.models.partitioned_nonlinear import partitioned_threshold_model_nonlinear
    t0 = time.time()
    led = c.Ledger("steep")
    G = c.c46.load_grid(1)
    g12 = c.c46.grid12()
    sel = G["poly"] & G["valid"]
    Zl = np.where(G["valid"], G["Z"], np.nan)
    for case in ("A", "B"):
        v = c.case_values(case)
        f = partitioned_threshold_model_nonlinear(G["Z"], G["A"], G["FD"], float(G["dx"]), c.c46.M, c.c46.U, v["K0"], outlets=G["fixed"], noflux_outside=True)
        gd = f.grid_data
        for thr in c.thresholds_of(case):
            key = c.key_of(case, thr)
            src, dst = c.surface_path(case, thr), out_path("fit", "measures", f"{key}_steep.json")
            rec = c.solve_record(case, thr)
            if src is None or rec is None or rec["status"] != "done" or os.path.exists(dst):
                continue
            Z = np.load(src)["Z"].astype(float)
            z = Z[gd["rev_j"], gd["rev_i"]]
            net = c.network(G, g12, case, thr)["net"]
            f(0.0, v["D"], v["S_c"], solver="newton", form="flux", z_init=z, channel_mask=net, clip="tangent", newton_max_iter=0)   # the hillslope cells of this network; no Newton step
            hs = f.last_hillslope_indices
            steep = f.compute_slopes(z, hs) > v["S_c"]
            Sg = np.zeros(Z.shape, dtype=bool)
            Sg[gd["rev_j"][hs], gd["rev_i"][hs]] = steep
            Hg = np.zeros(Z.shape, dtype=bool)
            Hg[gd["rev_j"][hs], gd["rev_i"][hs]] = True
            e2 = np.where(sel, (Z - Zl) ** 2, 0.0)
            q = {"key": key, "n_hillslope": int(hs.size), "n_steep": int(steep.sum()), "steep_share_hillslope": float(steep.mean()), "n_hillslope_study_area": int((Hg & sel).sum()), "n_steep_study_area": int((Sg & sel).sum()),
                 "steep_share_hillslope_study_area": float((Sg & sel).sum() / max(int((Hg & sel).sum()), 1)), "steep_share_sq_error": float(e2[Sg & sel].sum() / e2[sel].sum()), "mse_check": float(e2[sel].sum() / sel.sum()), "time": c.stamp()}
            dump(q, dst)
            print(f"{key}: {q['steep_share_hillslope']:.2%} of hillslope cells steeper than S_c; they carry {q['steep_share_sq_error']:.2%} of the squared error [{time.time() - t0:.0f} s]", flush=True)
            led.tick()


def load_case(case: str) -> dict[str, Any]:
    extra = c.extra_thresholds(case)
    rows, M = [], {}
    for thr in c.thresholds_of(case):
        key = c.key_of(case, thr)
        pn = os.path.join(c.run_dir(), "networks", f"{key}.json")
        net = load_json(pn) if os.path.exists(pn) else {}
        rec = c.solve_record(case, thr)
        row: dict[str, Any] = {"threshold": thr, "origin": "Addendum 46" if c.is_reused(case, thr) else extra.get(thr, "directive"), "status": rec["status"] if rec else "not run"}
        row |= {k: net.get(k) for k in ("A_start", "n_starts", "n_channel", "share_removed")}
        if rec:
            fin = rec.get("final") or ([s for s in rec.get("steps", []) if s.get("verdict") != "failed"] or [None])[-1]
            row |= {"route": rec.get("route", "old (Addendum 46)"), "from": rec.get("from"), "flagged": rec.get("flagged"), "n_newton": rec.get("n_newton"), "solve_wall_s": rec.get("solve_wall_s"),
                    "last_accepted_S_c": rec.get("last_accepted_S_c"), "earlier_routes": rec.get("earlier_routes"),
                    "share_at_clip": fin.get("share_at_clip") if fin and rec["status"] == "done" else None, "max_slope_over_Sc": fin.get("max_slope_over_Sc") if fin and rec["status"] == "done" else None}
        mp = os.path.join(c.run_dir(), "fit", "measures", f"{key}.npz")
        if os.path.exists(mp) and row["status"] == "done":
            q = np.load(mp)
            M[thr] = q
            row |= {k: float(q[k]) for k in ("mse", "mean_error", "second", "relief_ratio", "gradient_ratio")}
        sp = os.path.join(c.run_dir(), "fit", "measures", f"{key}_steep.json")
        if os.path.exists(sp) and row["status"] == "done":
            row |= {k: load_json(sp)[k] for k in ("steep_share_hillslope", "steep_share_sq_error")}
        rows.append(row)
    return {"case": case, "rows": rows, "M": M, "values": c.case_values(case)}


def draws(n_sq: int) -> np.ndarray:
    """The 2,000 x n_sq matrix of how often each square is drawn; one set for every threshold, both cases and both scores."""
    rng = np.random.default_rng(c.SEED)
    d = rng.integers(0, n_sq, size=(c.N_BOOT, n_sq))
    W = np.zeros((c.N_BOOT, n_sq))
    np.add.at(W, (np.repeat(np.arange(c.N_BOOT), n_sq), d.ravel()), 1.0)
    return W


def good_fit_range(thr: np.ndarray, y: np.ndarray, i0: int) -> dict[str, Any]:
    lim = (1.0 + c.GOOD_FIT) * y[i0]
    x = np.log(thr)
    out: dict[str, Any] = {}
    for side, step in (("low", -1), ("high", 1)):
        k = i0
        while 0 <= k + step < thr.size and y[k + step] <= lim:
            k += step
        if 0 <= k + step < thr.size:
            xa, xb, ya, yb = x[k], x[k + step], y[k], y[k + step]
            out[side] = float(np.exp(xa + (lim - ya) / (yb - ya) * (xb - xa)))
            out[f"{side}_open"] = False
        else:
            out[side] = float(thr[k])
            out[f"{side}_open"] = True
    return out


def fit_case(Cs: dict[str, Any], W: np.ndarray, sq_count: np.ndarray) -> dict[str, Any] | None:
    thr = np.array(sorted(Cs["M"]))
    if thr.size < 3:
        return None
    x = np.log(thr)
    sse = np.stack([Cs["M"][t]["sse_sq"] for t in thr])                 # thresholds x squares
    se = np.stack([Cs["M"][t]["se_sq"] for t in thr])
    nb = W @ sq_count.astype(float)
    mse_b = (W @ sse.T) / nb[:, None]
    me_b = (W @ se.T) / nb[:, None]
    all_thr = [r["threshold"] for r in Cs["rows"]]
    out: dict[str, Any] = {"thresholds_solved": thr.tolist(), "thresholds_failed": [r["threshold"] for r in Cs["rows"] if r["status"] == "failed"]}
    for name in SCORES:
        y = np.array([float(Cs["M"][t]["mse" if name == "main" else "second"]) for t in thr])
        yb = mse_b if name == "main" else mse_b - me_b * me_b
        xb, i, at_end = c.best_threshold(x, y)
        i0 = int(i[0])
        pos = all_thr.index(float(thr[i0]))
        nbrs = [all_thr[k] for k in (pos - 1, pos + 1) if 0 <= k < len(all_thr)]
        xbb, ib, endb = c.best_threshold(x, yb)
        lo, hi = np.percentile(np.exp(xbb), [2.5, 97.5])
        o: dict[str, Any] = {"lowest_threshold": float(thr[i0]), "lowest_score": float(y[i0]), "best_value": float(np.exp(xb[0])), "interval": [float(lo), float(hi)],
                             "lowest_at_end_of_solved": bool(at_end[0]), "next_to_failed_or_missing": bool(any(t not in Cs["M"] for t in nbrs)), "share_draws_lowest_at_end": float(endb.mean()),
                             "draws_lowest_threshold_counts": {f"{t:g}": int((ib == k).sum()) for k, t in enumerate(thr) if (ib == k).any()},
                             "ratio": {f"{t:g}": float(v / y[i0]) for t, v in zip(thr, y, strict=True)}, "good_fit_range": good_fit_range(thr, y, i0), "best_over_1500": float(np.exp(xb[0]) / c.MD89["median"])}
        diff = {}
        for k, t in enumerate(thr):
            d = yb[:, k] - yb[:, i0]
            q = np.percentile(d, [2.5, 97.5])
            diff[f"{t:g}"] = {"difference": float(y[k] - y[i0]), "interval": [float(q[0]), float(q[1])], "excludes_zero": bool(q[0] > 0 or q[1] < 0)}
        o["difference_from_lowest"] = diff
        # R-1
        o["R1"] = {"best_value": o["best_value"], "range": list(c.MD_RANGE), "holds": bool(c.MD_RANGE[0] <= o["best_value"] <= c.MD_RANGE[1])}
        # R-2: the nearest solved threshold above the field range
        above = thr[thr > c.MD_RANGE[1]]
        if above.size:
            t = float(above.min())
            r, dd = o["ratio"][f"{t:g}"], diff[f"{t:g}"]
            o["R2"] = {"threshold": t, "ratio": r, "difference": dd, "holds": bool(r >= 1.0 + c.GOOD_FIT and dd["interval"][0] > 0)}
        else:
            o["R2"] = {"threshold": None, "holds": None, "note": "no solved threshold above the field range"}
        # R-3: a solved threshold below the field range, at least 10 % worse with the interval of the difference excluding zero,
        # and every lower solved threshold also at least 10 % worse
        below = thr[thr < c.MD_RANGE[0]]
        if below.size:
            tests = []
            for t in below:
                r, dd = o["ratio"][f"{t:g}"], diff[f"{t:g}"]
                lower_ok = all(o["ratio"][f"{u:g}"] >= 1.0 + c.GOOD_FIT for u in below if u < t)
                tests.append({"threshold": float(t), "ratio": r, "difference": dd, "lower_all_10pct_worse": bool(lower_ok), "meets": bool(r >= 1.0 + c.GOOD_FIT and dd["interval"][0] > 0 and lower_ok)})
            o["R3"] = {"tests": tests, "holds": bool(any(q["meets"] for q in tests))}
        else:
            o["R3"] = {"tests": [], "holds": None, "note": "no threshold below 500 m2 was solved: untested"}
        out[name] = o
    return out


def both(a: bool | None, b: bool | None) -> str:
    if a is False or b is False:
        return "fails"
    if a is None or b is None:
        return "untested"
    return "holds"


def fit_all(show: bool = True) -> dict[str, Any]:
    sq_count = np.load(out_path("fit", "squares.npz"))["sq_count"]
    W = draws(sq_count.size)
    res: dict[str, Any] = {"cases": {}, "n_squares": int(sq_count.size), "n_draws": c.N_BOOT, "seed": c.SEED, "field": {"MD1992_range": list(c.MD_RANGE), "MD1989_table1": c.MD89}}
    for case in ("A", "B"):
        Cs = load_case(case)
        res["cases"][case] = {"label": c.CASE_LABEL[case], "values": Cs["values"], "rows": Cs["rows"], "fit": fit_case(Cs, W, sq_count)}
        if show:
            v = Cs["values"]
            print(f"\n== case {case}: {c.CASE_LABEL[case]} (k_s {v['ks']:.3f}, K {v['K0']:.4e}, A_min {v['A_min']:.0f} m2)")
            print("  threshold  origin       starts A_start status            route       main  mean err  second relief grad  clip%")
            for r in Cs["rows"]:
                sc = f"{r['mse']:8.1f} {r['mean_error']:+8.2f} {r['second']:8.1f} {r['relief_ratio']:6.3f} {r['gradient_ratio']:5.2f} {100 * (r.get('share_at_clip') or 0):5.2f}" if "mse" in r else ""
                print(f"  {r['threshold']:8g}  {r['origin']:12s} {r.get('n_starts') or 0:5d} {r.get('A_start') or 0:8.0f} {r['status'] + (' flagged' if r.get('flagged') else ''):17s} {str(r.get('route'))[:10]:10s} {sc}")
            ft = res["cases"][case]["fit"]
            if ft:
                for nm in SCORES:
                    o = ft[nm]
                    print(f"  {nm}: lowest {o['lowest_score']:.1f} at {o['lowest_threshold']:g}; best value {o['best_value']:.0f} ({o['interval'][0]:.0f} to {o['interval'][1]:.0f}); good-fit range {o['good_fit_range']}; best / 1,500 = {o['best_over_1500']:.2f}")
                    print(f"     R-1 {o['R1']['holds']}; R-2 {o['R2']}; R-3 {o['R3']}")
    rd: dict[str, Any] = {}
    fa, fb = res["cases"]["A"]["fit"], res["cases"]["B"]["fit"]
    if fa and fb:
        for nm in SCORES:
            rd[nm] = {f"R{k}": {"A": fa[nm][f"R{k}"]["holds"], "B": fb[nm][f"R{k}"]["holds"], "reading": both(fa[nm][f"R{k}"]["holds"], fb[nm][f"R{k}"]["holds"])} for k in (1, 2, 3)}
    res["readings"] = rd
    if show:
        print("\nreadings:", rd)
    return res


def do_low_check() -> None:
    """Report only, asked for by Steve on 2027-01-01 AFTER he had seen the second interim report (so not planned in advance; R-3
    does not change): per case and score, the mean misfit of all solved thresholds below 400 m2 minus the mean misfit of those
    from 440 to 1,400 m2, with the 95 % interval and the share of draws above zero, on the same 2,000 draws."""
    sq_count = np.load(out_path("fit", "squares.npz"))["sq_count"]
    W = draws(sq_count.size)
    nb = W @ sq_count.astype(float)
    res: dict[str, Any] = {"label": "chosen after seeing interim 2; report only; R-3 does not change", "low": "below 400 m2", "middle": "440 to 1,400 m2", "n_draws": c.N_BOOT, "seed": c.SEED, "cases": {}, "time": c.stamp()}
    for case in ("A", "B"):
        Cs = load_case(case)
        thr = np.array(sorted(Cs["M"]))
        lo, mid = thr < 400.0, (thr >= 440.0) & (thr <= 1400.0)
        o: dict[str, Any] = {"low_thresholds": thr[lo].tolist(), "middle_thresholds": thr[mid].tolist(), "not_solved_below_400": [r["threshold"] for r in Cs["rows"] if r["threshold"] < 400.0 and r["threshold"] not in Cs["M"]]}
        if lo.any() and mid.any():
            mse_b = (W @ np.stack([Cs["M"][t]["sse_sq"] for t in thr]).T) / nb[:, None]
            me_b = (W @ np.stack([Cs["M"][t]["se_sq"] for t in thr]).T) / nb[:, None]
            for name in SCORES:
                y = np.array([float(Cs["M"][t]["mse" if name == "main" else "second"]) for t in thr])
                yb = mse_b if name == "main" else mse_b - me_b * me_b
                d = yb[:, lo].mean(axis=1) - yb[:, mid].mean(axis=1)
                q = np.percentile(d, [2.5, 97.5])
                o[name] = {"mean_low": float(y[lo].mean()), "mean_middle": float(y[mid].mean()), "difference": float(y[lo].mean() - y[mid].mean()), "ratio": float(y[lo].mean() / y[mid].mean()),
                           "interval": [float(q[0]), float(q[1])], "share_draws_above_zero": float((d > 0).mean())}
                print(f"case {case}, {name}: below 400 ({thr[lo].tolist()}) mean {y[lo].mean():.1f}; 440 to 1,400 ({int(mid.sum())} thresholds) mean {y[mid].mean():.1f}; difference {o[name]['difference']:+.1f} ({q[0]:+.1f} to {q[1]:+.1f}); {100 * o[name]['share_draws_above_zero']:.1f} % of draws above zero")
        else:
            print(f"case {case}: no solved threshold below 400 m2; not computed")
        res["cases"][case] = o
    dump(json_ready(res), out_path("fit", "low_check.json"))


def do_refine_b() -> None:
    Cs = load_case("B")
    ladder = sorted(set(c.B_LADDER) | {t for t, k in c.extra_thresholds("B").items() if k == "top"})
    st = {r["threshold"]: r["status"] for r in Cs["rows"]}
    assert all(st.get(t) in ("done", "failed") for t in ladder), f"case B's ladder is not finished: { {t: st.get(t) for t in ladder} }"
    ok = [t for t in ladder if t in Cs["M"]]
    y = np.array([float(Cs["M"][t]["mse"]) for t in ok])
    best = ok[int(np.argmin(y))]
    p_top, p_ref = out_path("fit", "refine_B_top.json"), out_path("fit", "refine_B.json")
    if best == 6500.0 and not os.path.exists(p_top):
        for t in c.B_TOP_EXTRA:
            c.add_extra("B", t, "top", "directive 3.1: the lowest main score of case B's ladder is at 6,500 m2")
        dump({"lowest": best, "scores": dict(zip([f"{t:g}" for t in ok], y.tolist(), strict=True)), "added": list(c.B_TOP_EXTRA), "time": c.stamp()}, p_top)
        print(f"case B: lowest main score at 6,500; {c.B_TOP_EXTRA} added first")
        return
    if os.path.exists(p_ref):
        print(f"case B: thresholds were already added: {load_json(p_ref)['added']}")
        return
    k = ladder.index(best)
    added = []
    for nb in (k - 1, k + 1):
        if 0 <= nb < len(ladder):
            for fr in (1 / 3, 2 / 3):
                added.append(float(round(float(np.exp(np.log(best) + fr * (np.log(ladder[nb]) - np.log(best)))))))
    for t in added:
        c.add_extra("B", t, "added", f"directive 3.1: two on each side of the lowest main score of the ladder ({best:g} m2)")
    dump({"lowest": best, "scores": dict(zip([f"{t:g}" for t in ok], y.tolist(), strict=True)), "added": sorted(added), "ladder": ladder, "time": c.stamp()}, p_ref)
    print(f"case B: lowest main score of the ladder at {best:g}; thresholds added: {sorted(added)}")


def main() -> None:
    p = argparse.ArgumentParser()
    for k in ("measure", "steep", "refine-b", "show", "final", "low-check"):
        p.add_argument(f"--{k}", action="store_true")
    a = p.parse_args()
    if a.measure:
        do_measure()
    if a.steep:
        do_steep()
    if a.refine_b:
        do_refine_b()
    if a.low_check:
        do_low_check()
    if a.show or a.final:
        res = fit_all()
        if a.final:
            path = os.path.join(c.run_dir(), "fit.json")
            if os.path.exists(path):
                raise SystemExit("fit.json exists; it is not rewritten")
            unfinished = [f"{k} {r['threshold']:g}: {r['status']}" for k, g in res["cases"].items() for r in g["rows"] if r["status"] not in ("done", "failed")]
            unmeasured = [f"{k} {r['threshold']:g}" for k, g in res["cases"].items() for r in g["rows"] if r["status"] == "done" and "mse" not in r]
            unmeasured += [f"{k} {r['threshold']:g} (steep cells)" for k, g in res["cases"].items() for r in g["rows"] if r["status"] == "done" and "steep_share_sq_error" not in r]
            if unfinished or unmeasured:
                raise SystemExit(f"Part B is not finished, fit.json is not written. Unfinished: {unfinished}; solved but not scored: {unmeasured}")
            res["ledger_core_h"] = c.ledger_total()
            res["written"] = c.stamp()
            res["note"] = "Addendum 47 Part B. Written before the comparison with the field numbers was drawn. Read-only."
            dump(json_ready(res), path)
            os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            print(f"wrote {path} at {res['written']} (read-only)")


if __name__ == "__main__":
    main()
