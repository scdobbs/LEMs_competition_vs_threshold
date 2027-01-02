#!/usr/bin/env python3
"""Addendum 48, directive 2, 3.2, 3.3 and 5: scores, best values, intervals, the 4 m test at Tennessee Valley and the readings
(a48_common's docstring, "Scoring"). No mapped head and no field head is read: the field range and medians are the directive's
constants.

  --measure        every accepted surface: local misfit (50 m, and 30 and 80 m), all elevations, mean error, relief and
                   hillslope gradient over the lidar's, and the squared errors summed in 200 m squares (<run>/fit/measures/)
  --parta          the 4 m test at Tennessee Valley -> <run>/fit/parta.json (written once, when every TTV threshold has ended)
  --refine         Coos Bay main case: the two thresholds to add on each side of the lowest local misfit, evenly spaced in log
                   (<run>/fit/refine_CB.json; written once)
  --show           print the tables without writing fit.json
  --final          everything to <run>/fit.json, time-stamped and read-only. Refuses if fit.json exists or a solve has not ended.
"""
from __future__ import annotations

import argparse
import os
import stat
import time
import warnings
from typing import Any

import numpy as np

import a48_common as c
from a48_common import dump, json_ready, load_json, out_path
from a48_prep import differs, network_table

CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
SIGMAS = (c.SIGMA_M,) + c.SIGMAS_REPORT
SKEY = {"local": "sse_s50_sq", "all": "sse_all_sq", "s30": "sse_s30_sq", "s80": "sse_s80_sq"}
MKEY = {"local": "mse_s50", "all": "mse_all", "s30": "mse_s30", "s80": "mse_s80"}
MAIN_CASE = {"TTV": "TTV", "CB": "CB"}


def grad_mag(Z: np.ndarray, d: float) -> np.ndarray:
    g = np.full(Z.shape, np.nan)
    gx = (Z[1:-1, 2:] - Z[1:-1, :-2]) / (2 * d)
    gy = (Z[2:, 1:-1] - Z[:-2, 1:-1]) / (2 * d)
    g[1:-1, 1:-1] = np.hypot(gx, gy)
    return g


def weights(n_sq: int) -> np.ndarray:
    rng = np.random.default_rng(c.SEED)
    d = rng.integers(0, n_sq, size=(c.N_BOOT, n_sq))
    W = np.zeros((c.N_BOOT, n_sq))
    np.add.at(W, (np.repeat(np.arange(c.N_BOOT), n_sq), d.ravel()), 1.0)
    return W


def lidar_products(S: dict[str, Any], site: str) -> dict[str, Any]:
    from a23_common import gaussian_smooth_nan
    from scipy.ndimage import binary_dilation
    G = S["G"]
    d = float(G["dx"])
    sel = G["score"]
    Zl = np.where(G["valid"], G["Z"], np.nan)
    ny, nx = Zl.shape
    rr, cc = np.nonzero(sel)
    nsx = int(np.ceil(nx * d / c.SQUARE_M))
    sq = (rr * d // c.SQUARE_M).astype(int) * nsx + (cc * d // c.SQUARE_M).astype(int)
    ids, inv = np.unique(sq, return_inverse=True)
    main = MAIN_CASE[site]
    dense = c.network(S, main, min(c.LADDER[main]))["net"]
    fx = dense | G["fixed"]
    g_l = grad_mag(Zl, d)
    hs = sel & ~binary_dilation(fx, structure=CROSS) & np.isfinite(g_l)
    return {"sel": sel, "Z": Zl, "res": {s: Zl - gaussian_smooth_nan(Zl, s / d) for s in SIGMAS}, "relief": float(np.nanmax(Zl[sel]) - np.nanmin(Zl[sel])), "hs": hs, "gradient": float(np.median(g_l[hs])),
            "sq_inv": inv, "n_sq": int(ids.size), "sq_count": np.bincount(inv, minlength=ids.size).astype(float), "sq_grid": (sq, nsx)}


def local_error(Z: np.ndarray, S: dict[str, Any], L: dict[str, Any], sigma: float) -> np.ndarray:
    """(model minus its own Gaussian mean) minus (lidar minus its own), on the grid (NaN outside the domain)."""
    from a23_common import gaussian_smooth_nan
    G = S["G"]
    Zm = np.where(G["valid"], Z.astype(float), np.nan)
    return (Zm - gaussian_smooth_nan(Zm, sigma / float(G["dx"]))) - L["res"][sigma]


def measure_surface(Z: np.ndarray, S: dict[str, Any], L: dict[str, Any]) -> dict[str, Any]:
    G = S["G"]
    Zm = np.where(G["valid"], Z.astype(float), np.nan)
    sel = L["sel"]
    assert np.isfinite(Zm[sel]).all()
    e = (Zm - L["Z"])[sel]
    out: dict[str, Any] = {"mse_all": float(np.mean(e * e)), "mean_error": float(np.mean(e)), "relief_ratio": float((np.nanmax(Zm[sel]) - np.nanmin(Zm[sel])) / L["relief"]),
                           "gradient_ratio": float(np.median(grad_mag(Zm, float(G["dx"]))[L["hs"]]) / L["gradient"]), "sse_all_sq": np.bincount(L["sq_inv"], weights=e * e, minlength=L["n_sq"])}
    for s in SIGMAS:
        e2 = local_error(Z, S, L, s)[sel]
        out[f"mse_s{s:g}"] = float(np.mean(e2 * e2))
        out[f"sse_s{s:g}_sq"] = np.bincount(L["sq_inv"], weights=e2 * e2, minlength=L["n_sq"])
    return out


SITES: dict[str, dict[str, Any]] = {}


def site_data(site: str) -> dict[str, Any]:
    if site not in SITES:
        S = c.load_site(site)
        SITES[site] = {"S": S, "L": lidar_products(S, site)}
    return SITES[site]


def do_measure(cases: list[str]) -> None:
    t0 = time.time()
    for case in cases:
        sd = site_data(c.site_of(case))
        S, L = sd["S"], sd["L"]
        for thr in c.accepted(case):
            key = c.key_of(case, thr)
            dst = out_path("fit", "measures", f"{key}.npz")
            if os.path.exists(dst):
                continue
            q = measure_surface(np.load(c.surface_path(case, thr))["Z"], S, L)
            np.savez_compressed(dst, **{k: np.asarray(v) for k, v in q.items()})
            print(f"{key}: local misfit {q['mse_s50']:.2f} m2 (30 m {q['mse_s30']:.2f}, 80 m {q['mse_s80']:.2f}); all elevations {q['mse_all']:.1f} m2; mean error {q['mean_error']:+.2f} m; relief {q['relief_ratio']:.3f}, "
                  f"gradient {q['gradient_ratio']:.3f} x the lidar's [{time.time() - t0:.0f} s]", flush=True)


def fit_score(thr: np.ndarray, Sq: np.ndarray, cnt: np.ndarray, W: np.ndarray, all_thr: list[float]) -> dict[str, Any]:
    """Best value, interval and the difference of every threshold from the lowest, for one score. Sq: thresholds x squares."""
    x = np.log(thr)
    y = Sq.sum(axis=1) / cnt.sum()
    yb = (W @ Sq.T) / (W @ cnt)[:, None]
    xb, i, at_end = c.best_threshold(x, y)
    i0 = int(i[0])
    xbb, ib, endb = c.best_threshold(x, yb)
    lo, hi = np.percentile(np.exp(xbb), [2.5, 97.5])
    pos = all_thr.index(float(thr[i0]))
    nb = [all_thr[k] for k in (pos - 1, pos + 1) if 0 <= k < len(all_thr)]
    diffs = {}
    for k, t in enumerate(thr):
        dd = yb[:, k] - yb[:, i0]
        q = np.percentile(dd, [2.5, 97.5])
        ratio = float(y[k] / y[i0])
        diffs[f"{t:g}"] = {"ratio": ratio, "difference": float(y[k] - y[i0]), "interval": [float(q[0]), float(q[1])], "worse": bool(ratio >= 1.0 + c.WORSE and (q[0] > 0 or q[1] < 0) and q[0] > 0)}
    return {"thresholds": thr.tolist(), "misfit": {f"{t:g}": float(v) for t, v in zip(thr, y, strict=True)}, "lowest_threshold": float(thr[i0]), "lowest_misfit": float(y[i0]), "best_value": float(np.exp(xb[0])),
            "interval": [float(lo), float(hi)], "lowest_at_end_of_solved": bool(at_end[0]), "next_to_failed_or_missing": bool(any(t not in thr for t in nb)), "share_draws_lowest_at_end": float(endb.mean()),
            "draws_lowest_threshold_counts": {f"{t:g}": int((ib == k).sum()) for k, t in enumerate(thr) if (ib == k).any()}, "vs_lowest": diffs}


def fit_case(case: str) -> dict[str, Any]:
    site = c.site_of(case)
    sd = site_data(site)
    S, L = sd["S"], sd["L"]
    T = network_table(S, case)
    all_thr = c.thresholds_of(case)
    rows = []
    M: dict[float, Any] = {}
    for r in T["rows"]:
        t = float(r["A_crit"])
        rec = c.solve_record(case, t)
        row: dict[str, Any] = {"threshold": t, "added": bool(r["added"]), "status": rec["status"] if rec else "not run"} | {k: r.get(k) for k in ("n_starts", "A_start", "S_start", "n_channel", "n_channel_ground", "share_removed",
                                                                                                                                              "differs_from_next_share", "same_as_next")}
        if rec:
            row.update({"route": rec.get("route"), "from": rec.get("from"), "flagged": rec.get("flagged"), "n_newton": rec.get("n_newton"), "solve_wall_s": rec.get("solve_wall_s"), "last_accepted_S_c": rec.get("last_accepted_S_c"),
                        "earlier_routes": [e.get("route") for e in rec.get("earlier_routes", [])], "near_solution": bool(rec.get("near_solution"))})
        mp = out_path("fit", "measures", f"{c.key_of(case, t)}.npz")
        if row["status"] == "done" and os.path.exists(mp):
            q = np.load(mp)
            M[t] = q
            row["scores"] = {k: float(q[k]) for k in ("mse_s50", "mse_all", "mse_s30", "mse_s80", "mean_error", "relief_ratio", "gradient_ratio")}
        rows.append(row)
    out: dict[str, Any] = {"case": case, "site": site, "plain": c.CASES[case]["plain"], "values": T["values"], "rows": rows, "n_cells": int(L["sel"].sum()), "n_squares": L["n_sq"], "lidar_relief_m": L["relief"],
                           "lidar_gradient": L["gradient"], "n_gradient_cells": int(L["hs"].sum()), "all_ended": bool(all(r["status"] in ("done", "failed") for r in rows))}
    thr = np.array(sorted(M))
    if thr.size >= 3:
        if "W" not in sd:
            sd["W"] = weights(L["n_sq"])
        out["fit"] = {name: fit_score(thr, np.stack([M[t][SKEY[name]] for t in thr]), L["sq_count"], sd["W"], all_thr) for name in SKEY}
    return out


def show_case(g: dict[str, Any]) -> None:
    v = g["values"]
    print(f"\n== {g['case']} ({g['plain']}): k_s {v['ks']:.4f}, D/U {v['D'] / v['U']:.2f} m, S_c {v['S_c']}, minimum area {v['A_min']:.1f} m2; {g['n_cells']:,} scored cells in {g['n_squares']} squares")
    print("  threshold status            route  starts start-A start-S  channel  differs | local  ratio (interval of diff)      all-elev ratio (interval)          mean-err relief grad | s30   s80")
    f = g.get("fit", {})
    for r in g["rows"]:
        t = r["threshold"]
        st = r["status"] + (" flagged" if r.get("flagged") else "") + (" +" if r["added"] else "")
        line = f"  {t:9,.0f} {st:17s} {r.get('route') or '':5s} {r['n_starts']:6d} {r['A_start']:7,.0f} {(r['S_start'] or float('nan')):7.3f} {r['n_channel']:8,d} " + (f"{r['differs_from_next_share']:7.1%}" if r.get("differs_from_next_share") is not None else "       ")
        if "scores" in r and f:
            s = r["scores"]
            dl, da = f["local"]["vs_lowest"][f"{t:g}"], f["all"]["vs_lowest"][f"{t:g}"]
            line += (f" | {s['mse_s50']:6.2f} {dl['ratio']:5.3f} ({dl['interval'][0]:+7.2f} to {dl['interval'][1]:+7.2f}){'*' if dl['worse'] else ' '} {s['mse_all']:8.1f} {da['ratio']:5.3f} ({da['interval'][0]:+8.1f} to {da['interval'][1]:+8.1f}){'*' if da['worse'] else ' '}"
                     f" {s['mean_error']:+7.2f} {s['relief_ratio']:6.3f} {s['gradient_ratio']:5.3f} | {f['s30']['vs_lowest'][f'{t:g}']['ratio']:5.3f} {f['s80']['vs_lowest'][f'{t:g}']['ratio']:5.3f}")
        print(line)
    for name in SKEY:
        if name in f:
            o = f[name]
            print(f"  {name}: lowest at {o['lowest_threshold']:g} ({o['lowest_misfit']:.3f}); best value {o['best_value']:.0f} ({o['interval'][0]:.0f} to {o['interval'][1]:.0f}); lowest at an end {o['lowest_at_end_of_solved']}; "
                  f"next to failed {o['next_to_failed_or_missing']}; draws with the lowest at an end {o['share_draws_lowest_at_end']:.1%}")
    print("  (* = worse: at least 10 % above the lowest and the interval of the difference excludes zero)", flush=True)


def parta(g: dict[str, Any]) -> dict[str, Any]:
    """Directive 2: the 4 m test at Tennessee Valley."""
    f = g.get("fit")
    out: dict[str, Any] = {"what": "Addendum 48, directive 2: does the 4 m test give the Tennessee Valley answer?", "ttv_1m": c.TTV_1M, "range": {k: list(v) for k, v in c.PARTA_RANGE.items()}, "all_ended": g["all_ended"]}
    if not f:
        return out | {"passes": False, "why": "fewer than three accepted thresholds"}
    ok = True
    for name in c.SCORES:
        o = f[name]
        lo, hi = c.PARTA_RANGE[name]
        hi4 = o["vs_lowest"].get(f"{c.PARTA_HIGH:g}")
        q = {"best_value": o["best_value"], "interval": o["interval"], "ratio_to_1m": o["best_value"] / c.TTV_1M[name], "within_factor": bool(lo <= o["best_value"] <= hi),
             "ratio_at_4400": hi4["ratio"] if hi4 else None, "high_at_least_10pct": bool(hi4 is not None and hi4["ratio"] >= 1.0 + c.WORSE)}
        ok = ok and q["within_factor"] and q["high_at_least_10pct"]
        out[name] = q
    low = f["local"]["vs_lowest"].get(f"{c.PARTA_LOW:g}")
    out["local_ratio_at_300"] = low["ratio"] if low else None
    out["can_show_lower_limit"] = bool(low is not None and low["ratio"] >= 1.0 + c.WORSE)
    out["passes"] = bool(ok)
    return out


def votes(case: str) -> dict[str, Any]:
    """a47_local.py Part 2 on the 4 m grid: one vote per channel added at each step down in threshold (report only)."""
    from scipy.ndimage import distance_transform_edt, label
    site = c.site_of(case)
    sd = site_data(site)
    S, L = sd["S"], sd["L"]
    G = S["G"]
    d = float(G["dx"])
    sel = L["sel"]
    min_cells = int(np.ceil(c.VOTE_MIN_LENGTH_M / d))
    thr = c.accepted(case)
    sq, _nsx = L["sq_grid"]
    sq_of = np.full(sel.shape, -1, dtype=int)
    sq_of[sel] = L["sq_inv"]
    n_sq = L["n_sq"]
    W = sd["W"]
    E2 = {}
    for t in thr:
        e2 = local_error(np.load(c.surface_path(case, t))["Z"], S, L, c.SIGMA_M)
        E2[t] = np.where(sel, e2 * e2, 0.0)
    nets = {t: c.network(S, case, t)["net"] & G["valid"] for t in thr}

    def stats(D: np.ndarray, N: np.ndarray) -> dict[str, Any]:
        n = int(D.shape[0])
        if n == 0:
            return {"n_groups": 0}
        v = D.sum(axis=1) / N.sum(axis=1)
        num, den = W @ D.T, W @ N.T
        pres = den > 0
        with np.errstate(invalid="ignore", divide="ignore"):
            vb = np.where(pres, num / den, np.nan)
            share_b = np.where(pres.sum(axis=1) > 0, ((vb < 0) & pres).sum(axis=1) / np.maximum(pres.sum(axis=1), 1), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            med_b = np.nanmedian(vb, axis=1)
        return {"n_groups": n, "n_improve": int((v < 0).sum()), "share_improve": float((v < 0).mean()), "median_change": float(np.median(v)), "share_interval": [float(x) for x in np.nanpercentile(share_b, [2.5, 97.5])],
                "median_interval": [float(x) for x in np.nanpercentile(med_b, [2.5, 97.5])]}

    steps = []
    keep: list[tuple[float, float, np.ndarray, np.ndarray]] = []
    desc = thr[::-1]
    for hi_t, lo_t in zip(desc[:-1], desc[1:], strict=True):
        new = nets[lo_t] & ~nets[hi_t]
        lab, n_lab = label(new, structure=np.ones((3, 3)))
        sizes = np.bincount(lab.ravel(), minlength=n_lab + 1)
        kept = np.flatnonzero(sizes >= min_cells)
        kept = kept[kept > 0]
        st: dict[str, Any] = {"higher": hi_t, "lower": lo_t, "n_added_cells": int(new.sum()), "n_groups_kept": int(kept.size), "n_groups_dropped": int(n_lab - kept.size)}
        D = N = np.zeros((0, n_sq))
        if kept.size:
            kmask = np.isin(lab, kept)
            dist, (ir, ic) = distance_transform_edt(~kmask, return_indices=True, sampling=d)
            owner = lab[ir, ic]
            idx = np.full(n_lab + 1, -1, dtype=int)
            idx[kept] = np.arange(kept.size)
            cells = sel & (dist <= c.VOTE_GROUND_M) & (idx[owner] >= 0)
            D = np.zeros((kept.size, n_sq))
            N = np.zeros((kept.size, n_sq))
            np.add.at(D, (idx[owner[cells]], sq_of[cells]), (E2[lo_t] - E2[hi_t])[cells])
            np.add.at(N, (idx[owner[cells]], sq_of[cells]), 1.0)
            has = N.sum(axis=1) > 0                                   # a group with no scored ground within 50 m has no vote
            st["n_groups_without_ground"] = int((~has).sum())
            D, N = D[has], N[has]
        st.update(stats(D, N))
        keep.append((hi_t, lo_t, D, N))
        steps.append(st)
    out: dict[str, Any] = {"case": case, "min_cells": min_cells, "ground_m": c.VOTE_GROUND_M, "steps": steps, "pooled": {}}
    for name, pick in (("low", [(D, N) for h, _l, D, N in keep if h <= c.VOTE_LOW_MAX_HI[site]]), ("high", [(D, N) for _h, lw, D, N in keep if lw >= c.VOTE_HIGH_MIN_LO[site]])):
        out["pooled"][name] = stats(np.vstack([a for a, _b in pick]), np.vstack([b for _a, b in pick])) if pick else {"n_groups": 0}
    out["pooled"]["low_rule"] = f"steps whose higher threshold is at most {c.VOTE_LOW_MAX_HI[site]:g} m2"
    out["pooled"]["high_rule"] = f"steps whose lower threshold is at least {c.VOTE_HIGH_MIN_LO[site]:g} m2"
    return out


def readings(res: dict[str, Any]) -> dict[str, Any]:
    """C-1 to C-3 on each score (directive 5); local misfit is the primary score."""
    g = res["cases"]["CB"]
    f = g.get("fit")
    pa = res["parta"]
    out: dict[str, Any] = {}
    if not f:
        return {"note": "Coos Bay has fewer than three accepted thresholds; nothing is read"}
    lo_f, hi_f = c.FIELD_RANGE["CB"]
    S = site_data("CB")["S"]
    for name in c.SCORES:
        o = f[name]
        thr = o["thresholds"]
        r: dict[str, Any] = {"C1": {"best_value": o["best_value"], "interval": o["interval"], "holds": bool(lo_f <= o["best_value"] <= hi_f)}}
        above = [t for t in thr if t > hi_f]
        if above:
            t2 = min(above)
            q = o["vs_lowest"][f"{t2:g}"]
            r["C2"] = {"threshold": t2, **q, "holds": bool(q["worse"])}
        else:
            r["C2"] = {"threshold": None, "holds": None, "untested": "no solved threshold above the field range"}
        below = [t for t in thr if t < lo_f]
        if not pa.get("can_show_lower_limit"):
            r["C3"] = {"holds": None, "untested": "the 4 m grid did not show a lower limit at Tennessee Valley (local misfit at 300 m2 under 10 % above the lowest)"}
            if below:
                t3 = max(below)
                r["C3"] |= {"threshold": t3, **o["vs_lowest"][f"{t3:g}"], "network_differs_from_300_share": differs(S, "CB", t3, lo_f)}
        elif not below:
            r["C3"] = {"holds": None, "untested": "nothing below 300 m2 solved"}
        else:
            t3 = max(below)
            q = o["vs_lowest"][f"{t3:g}"]
            df = differs(S, "CB", t3, lo_f)
            if df < c.SAME_NETWORK_SHARE:
                r["C3"] = {"threshold": t3, **q, "network_differs_from_300_share": df, "holds": None, "untested": "the network is the same as at 300 m2 (under 2 % of channel cells differ)"}
            else:
                r["C3"] = {"threshold": t3, **q, "network_differs_from_300_share": df, "holds": bool(q["worse"])}
        out[name] = r
    out["best_over_923"] = {n: f[n]["best_value"] / c.FIELD_MEDIAN["CB"] for n in c.SCORES}
    ft = res["cases"]["TTV"].get("fit")
    if ft:
        out["cb_best_over_ttv_4m_best"] = {n: f[n]["best_value"] / ft[n]["best_value"] for n in c.SCORES}
        out["field_medians_ratio"] = c.FIELD_MEDIAN["CB"] / c.FIELD_MEDIAN["TTV"]
    out["scores_agree"] = {k: bool(out["local"][k]["holds"] == out["all"][k]["holds"]) for k in ("C1", "C2", "C3")}
    return out


def do_refine() -> None:
    p = out_path("fit", "refine_CB.json")
    if os.path.exists(p):
        print(f"CB: thresholds were already added: {load_json(p)['added']}")
        return
    g = fit_case("CB")
    assert g["all_ended"], "the Coos Bay ladder has not ended"
    ladder = list(c.LADDER["CB"])
    y = {r["threshold"]: r["scores"]["mse_s50"] for r in g["rows"] if "scores" in r}
    best = min(y, key=y.get)
    k = ladder.index(best)
    added = []
    for nb in (k - 1, k + 1):
        if 0 <= nb < len(ladder):
            for fr in (1 / 3, 2 / 3):
                added.append(float(round(float(np.exp(np.log(best) + fr * (np.log(ladder[nb]) - np.log(best)))))))
    dump({"case": "CB", "lowest_local_first_pass": best, "first_pass_local_misfit": {f"{t:g}": v for t, v in sorted(y.items())}, "added": sorted(added), "time": c.stamp()}, p)
    print(f"CB: lowest first-pass local misfit at {best:g} m2; thresholds added: {sorted(added)}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--measure", action="store_true")
    p.add_argument("--parta", action="store_true")
    p.add_argument("--refine", action="store_true")
    p.add_argument("--show", action="store_true")
    p.add_argument("--final", action="store_true")
    p.add_argument("--cases", nargs="*", default=None)
    p.add_argument("--dump", default=None, help="with --show: also write what is shown to <run>/fit/<name>.json (not fit.json)")
    a = p.parse_args()
    t0 = time.time()
    led = c.Ledger("fit")
    have_cb = os.path.exists(os.path.join(c.run_dir(), "fit", "parta.json")) and load_json(os.path.join(c.run_dir(), "fit", "parta.json")).get("passes")
    cases = a.cases or (list(c.CASES) if have_cb else ["TTV"])
    if a.measure:
        do_measure(cases)
    if a.parta:
        pp = out_path("fit", "parta.json")
        g = fit_case("TTV")
        show_case(g)
        pa = parta(g)
        print("\n4 m test:", pa)
        if os.path.exists(pp):
            print("parta.json exists; it is not rewritten")
        elif not g["all_ended"]:
            print("a Tennessee Valley solve has not ended; parta.json is not written")
        else:
            dump(json_ready(pa | {"written": c.stamp()}), pp)
            os.chmod(pp, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            print(f"wrote {pp}: the 4 m test {'PASSES' if pa['passes'] else 'FAILS'}; a lower limit {'can' if pa['can_show_lower_limit'] else 'cannot'} be shown at 4 m")
    if a.refine:
        do_refine()
    if a.show or a.final:
        path = os.path.join(c.run_dir(), "fit.json")
        if a.final and os.path.exists(path):
            raise SystemExit("fit.json exists; it is not rewritten")
        res: dict[str, Any] = {"cases": {case: fit_case(case) for case in cases}}
        for g in res["cases"].values():
            show_case(g)
        res["parta"] = load_json(out_path("fit", "parta.json")) if os.path.exists(os.path.join(c.run_dir(), "fit", "parta.json")) else parta(res["cases"]["TTV"])
        print("\n4 m test:", res["parta"])
        res["votes"] = {case: votes(case) for case in ("TTV", "CB") if case in res["cases"] and "fit" in res["cases"][case]}
        for case, vt in res["votes"].items():
            print(f"\nvotes, {case} (groups under {vt['min_cells']} cells dropped)")
            for st in vt["steps"]:
                if st.get("n_groups"):
                    print(f"  {st['higher']:6,.0f} to {st['lower']:6,.0f}: {st['n_groups']:4d} groups, {100 * st['share_improve']:5.1f} % improve ({100 * st['share_interval'][0]:.1f} to {100 * st['share_interval'][1]:.1f}); median change {st['median_change']:+.3f}; dropped {st['n_groups_dropped']}")
                else:
                    print(f"  {st['higher']:6,.0f} to {st['lower']:6,.0f}: no groups kept; dropped {st['n_groups_dropped']}")
            for nm in ("low", "high"):
                s = vt["pooled"][nm]
                if s.get("n_groups"):
                    print(f"  pooled, {vt['pooled'][nm + '_rule']}: {s['n_groups']} groups, {100 * s['share_improve']:.1f} % improve ({100 * s['share_interval'][0]:.1f} to {100 * s['share_interval'][1]:.1f}); median change {s['median_change']:+.3f}")
        if "CB" in res["cases"]:
            res["readings"] = readings(res)
            print("\nreadings:", json_ready(res["readings"]))
            rc = [load_json(q) for q in sorted(__import__("glob").glob(os.path.join(c.run_dir(), "check_route", "check_*.json")))]
            res["route_checks"] = rc
            print("route checks:", rc)
        if a.dump and not a.final:
            dump(json_ready(res | {"written": c.stamp(), "note": "not fit.json: a copy of what --show printed"}), out_path("fit", f"{a.dump}.json"))
        if a.final:
            unfinished = [f"{k}: {r['threshold']:g} {r['status']}" for k, g in res["cases"].items() for r in g["rows"] if r["status"] not in ("done", "failed")]
            missing = [k for k in c.CASES if k not in res["cases"]]
            if unfinished or missing:
                raise SystemExit(f"Part B is not finished, fit.json is not written. Unfinished: {unfinished}; cases missing: {missing}")
            res.update({"n_draws": c.N_BOOT, "seed": c.SEED, "square_m": c.SQUARE_M, "field": {"range": c.FIELD_RANGE, "median": c.FIELD_MEDIAN, "note": "the directive's numbers; no head file was read"},
                        "ledger_core_h": c.ledger_total(), "written": c.stamp(),
                        "note": "Addendum 48 Parts A and B. Written before any a48 script read the digitized Coos Bay heads. Read-only."})
            dump(json_ready(res), path)
            os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            print(f"wrote {path} at {res['written']} (read-only)")
    led.tick()
    print(f"[{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
