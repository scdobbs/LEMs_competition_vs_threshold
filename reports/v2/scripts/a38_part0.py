#!/usr/bin/env python3
"""Addendum 38, Part 0 (directive section 1): the set-up at one site, before any solve. Every rule is in a38_common's module text.

  --stage ttv      the head threshold rule on TTV's stored 2 m slope-area bins (the validation of directive 1.5)
  --stage site     for --site AP or GM: the domain (1.1), concavity, k_s and K0 (1.2), the D check (1.3), the lidar's slope
                   against area and the threshold C_site (1.5), the lidar's own heads (1.6), S_c by E*-R* (1.4)
  --stage figs     the domain maps and the threshold-rule figure
Outputs <A38 run>/ttv_threshold.json, <A38 run>/<site>/{domain.npz, domain.json, part0.json, sa_hist.npz, erstar_pixels.parquet}
and reports/v2/figures/a38/fig_P0_*.png. No solve.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a38_common import (  # noqa: E402
    A23_TTV,
    A35_TTV,
    B_STAR,
    FIG_DIR,
    HILLTOP_A_C,
    KS_A_MIN,
    N_BOOT_SEG,
    ROAD_BUFFER_HILLTOP_M,
    SEED,
    SITES,
    THETA_A_C,
    THETA_A_C_SENS,
    TTV,
    W_F,
    build_domain,
    dump,
    json_ready,
    label_upstream,
    load_domain,
    load_json,
    out_path,
    save_domain,
    slurm_record,
    tiger_roads,
    two_segment_break,
)


def bins_xy(bins: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    return np.array([b["area_mid_m2"] for b in bins]), np.array([b["median"] for b in bins])


def stage_ttv(t0: float) -> None:
    sa = load_json(os.path.join(A35_TTV, "sa", "sa.json"))
    out: dict[str, Any] = {"source": "Addendum 35 sa.json (the lidar's binned medians in the M&D study area)", "C_field_m2": TTV["C_field"], "C_self_calibrated_m2": TTV["C_self"]}
    for ver in ("2m", "1m"):
        a, s = bins_xy(sa["versions"][ver]["per_surface"]["LID"]["bins"])
        r = two_segment_break(a, s)
        r["C_over_field"] = r["C_m2"] / TTV["C_field"]
        r["C_over_self_calibrated"] = r["C_m2"] / TTV["C_self"]
        r["within_factor_2_of_field"] = bool(0.5 <= r["C_over_field"] <= 2.0)
        out[ver] = r
        print(f"TTV {ver}: A_t {r['A_t_m2']:.0f} m2, S_t {r['S_t_binned_median']:.3f}, C {r['C_m2']:.0f} m2 = {r['C_over_field']:.2f} x the field threshold, {r['C_over_self_calibrated']:.2f} x the "
              f"self-calibrated one; slopes {r['slope_below_break']:.3f} / {r['slope_above_break']:.3f} [{time.time() - t0:.0f} s]", flush=True)
    out["validation"] = {"rule_version": "2m", "holds": out["2m"]["within_factor_2_of_field"]}
    dump(json_ready(out), out_path("ttv_threshold.json"))


# ----------------------------------------------------------------------------- one site

def concavity_and_ks(D: dict[str, Any], t0: float) -> dict[str, Any]:
    from a36_common import receiver_drop

    from lemcvt.measure.chi import channel_network
    from lemcvt.measure.concavity import fit_chi
    from lemcvt.measure.phase6_inputs import ks_at_theta
    cfg = SITES[D["site"]]
    Z, A, FD = D["Z"], D["A"], D["FD"]
    out: dict[str, Any] = {"E": cfg["E"], "perron": {"theta": cfg["theta_perron"], "K": cfg["K_perron"], "D": cfg["D"]}}
    for a_c in (THETA_A_C, THETA_A_C_SENS):
        f = fit_chi(channel_network(Z, A, FD, a_c, 1.0, 1.0), n_boot=200, seed=SEED).as_dict()
        f.pop("thetas"), f.pop("disorder_total")
        f["ssr_total"] = [float(v) for v in f["ssr_total"]]
        out[f"chi_fit_{a_c:g}"] = f
        print(f"{D['site']}: chi fit at A >= {a_c:g}: theta {f['theta_star']:.2f} {f['theta_ci68']}, pooled k_s {f['ks_pooled']:.3f}, basins {f['n_basins_used']}, pixels {f['n_pixels']} "
              f"[{time.time() - t0:.0f} s]", flush=True)
    theta = float(out[f"chi_fit_{THETA_A_C:g}"]["theta_star"])
    S, ok = receiver_drop(Z, {"dx": 1.0, "FD": FD, "valid": D["domain"]})
    sel = ok & D["poly"] & (A >= KS_A_MIN) & ~D["outlets"]
    s, a = S[sel], A[sel]
    pos = s > 0

    def measure(th: float) -> dict[str, Any]:
        lk = np.log(s[pos]) + th * np.log(a[pos])
        ks = float(np.exp(lk.mean()))
        return {"theta": th, "ks": ks, "K0": cfg["E"] / ks, "ks_median_SAm": float(np.median(s[pos] * a[pos] ** th)), "ln_ks_sd": float(lk.std())}
    out["ks_measure"] = measure(theta) | {"n_cells": int(sel.sum()), "n_nonpositive": int((~pos).sum())}
    sl, _ic = np.polyfit(np.log(a[pos]), np.log(s[pos]), 1)
    out["ks_measure"]["free_slope_area_concavity"] = float(-sl)
    out["ks_measure_at_perron_theta"] = measure(float(cfg["theta_perron"]))
    labels = label_upstream(FD, np.flatnonzero(D["outlets"].ravel()))
    for a_c in (1e3, 1e4):
        r = ks_at_theta(Z, A, FD, 1.0, 1.0, theta, a_c, labels, n_boot=200, seed=SEED)
        r.pop("_moments", None)
        out[f"ks_chi_pooled_{a_c:g}"] = r | {"K0": (cfg["E"] / r["ks"]) if r.get("ks") else None}
    out.update({"theta": theta, "m": theta, "n": 1.0, "ks": out["ks_measure"]["ks"], "K0": out["ks_measure"]["K0"]})
    print(f"{D['site']}: theta {theta:.2f}; k_s {out['ks']:.3f} on {int(pos.sum())} cells ({int((~pos).sum())} with no drop); K0 {out['K0']:.4g}; pooled chi k_s "
          f"{out['ks_chi_pooled_1000']['ks']} (1e3), {out['ks_chi_pooled_10000']['ks']} (1e4); at Perron's theta {out['ks_measure_at_perron_theta']['K0']:.4g} against {cfg['K_perron']:.4g} "
          f"[{time.time() - t0:.0f} s]", flush=True)
    return out


def d_check(D: dict[str, Any], t0: float) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    from a19_common import hilltop_set, segment_bootstrap_median, segments_of
    from scipy.ndimage import distance_transform_edt

    from lemcvt.measure.hilltop_curvature import total_curvature
    cfg = SITES[D["site"]]
    Z, A, FD = D["Z"], D["A"], D["FD"]
    ny, nx = D["shape"]
    rd = tiger_roads(cfg["tiger"], cfg["epsg"], D["x0"], D["y1"], nx, ny)
    road_dist = distance_transform_edt(~rd["cells"]) if rd["cells"].any() else np.full((ny, nx), np.inf)
    C = -total_curvature(Z, W_F, 1.0, 1.0)
    hs = hilltop_set(Z, A, FD, 1.0, 1.0, HILLTOP_A_C, w_f=W_F, road_mask=road_dist <= ROAD_BUFFER_HILLTOP_M, segment_min_px=50, C_at_Lf=C)
    counted = hs["masks"]["roadfree"] & np.isfinite(C) & (C > 1e-9)
    seg = segments_of(counted)
    out: dict[str, Any] = {"roads": {"n_features": rd["n_features"], "mtfcc": rd["mtfcc"], "n_line_cells_in_domain": int((rd["cells"] & D["domain"]).sum()), "source": rd["source"]},
                           "set": {k: v for k, v in hs.items() if k.startswith("n_")}, "n_counted": int(counted.sum()), "n_counted_in_study_area": int((counted & D["poly"]).sum()), "L_f_m": 2 * W_F + 1}
    for key, m in (("study_area", counted & D["poly"]), ("domain", counted)):
        cb = segment_bootstrap_median(C[m], seg[m], N_BOOT_SEG, seed=SEED)
        out[key] = {"C_ht": cb, "D_from_curvature": cfg["E"] / cb["median"] if cb.get("median") else None,
                    "D_ci68": [cfg["E"] / cb["ci68"][1], cfg["E"] / cb["ci68"][0]] if cb.get("ci68") else None}
    out["D_perron"] = cfg["D"]
    out["D_from_curvature_over_perron"] = out["study_area"]["D_from_curvature"] / cfg["D"] if out["study_area"]["D_from_curvature"] else None
    print(f"{D['site']}: crest pixels {out['n_counted_in_study_area']} in the study area; curvature {out['study_area']['C_ht']['median']:.4g} 1/m; D = E/C {out['study_area']['D_from_curvature']:.4g} "
          f"{out['study_area']['D_ci68']} against Perron's {cfg['D']:.4g}; roads {rd['mtfcc']} [{time.time() - t0:.0f} s]", flush=True)
    return out, counted, C


def slope_area(D: dict[str, Any], t0: float) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """a35_compute.stage_sa for the lidar alone on this site's domain (same functions, same constants)."""
    from a23_common import fill_and_route, gaussian_smooth_nan
    from a35_common import HIST_A, HIST_S, SMOOTH_M
    from a35_compute import binned, lidar_check, steepest_slope
    cells = D["poly"] & D["domain"]
    ea = np.arange(HIST_A[0], HIST_A[1] + 1e-9, HIST_A[2])
    es = np.arange(HIST_S[0], HIST_S[1] + 1e-9, HIST_S[2])
    rec: dict[str, Any] = {"n_study_area_cells": int(cells.sum()), "versions": {}}
    hist: dict[str, np.ndarray] = {"edges_log10_area": ea, "edges_log10_slope": es}
    for ver, sigma in (("1m", 0.0), ("2m", SMOOTH_M)):
        Z = np.where(D["domain"], D["Z"], np.nan)
        if sigma > 0:
            Z = gaussian_smooth_nan(Z, sigma)
        fr = fill_and_route(Z, 1.0)
        S = steepest_slope(Z)
        ok = cells & np.isfinite(fr["A"]) & np.isfinite(S) & (S > 0)
        A, Sv = fr["A"][ok], S[ok]
        b = binned(A, Sv)
        H, _, _ = np.histogram2d(np.log10(A) + 1e-9, np.log10(Sv), bins=[ea, es])
        hist[f"{ver}_LID"] = H.astype(np.int32)
        chk = lidar_check(b)
        rec["versions"][ver] = {"smoothing_m": sigma, "n_cells": int(ok.sum()), "n_cells_slope_not_positive": int((cells & np.isfinite(S) & ~(S > 0)).sum()), "area_max_m2": float(A.max()), "bins": b,
                                "lidar_check": chk}
        print(f"{D['site']}: slope-area {ver}: {int(ok.sum()):,} cells, {len(b)} bins, lidar check {'passes' if chk['pass'] else 'FAILS'} (peak at {chk['peak_area_mid_m2']:.0f} m2, "
              f"{chk['peak_over_lowest']:.2f} x the lowest bin, last bin {chk['highest_over_peak']:.2f} x the peak) [{time.time() - t0:.0f} s]", flush=True)
    return rec, hist


def threshold(sa: dict[str, Any], site: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for ver in ("2m", "1m"):
        a, s = bins_xy(sa["versions"][ver]["bins"])
        out[ver] = two_segment_break(a, s)
    r = out["2m"]
    out.update({"C_site_m2": r["C_m2"], "A_t_m2": r["A_t_m2"], "S_t": r["S_t_binned_median"], "C_ttv_sensitivity_m2": TTV["C_field"], "C_site_over_ttv_field": r["C_m2"] / TTV["C_field"]})
    print(f"{site}: threshold rule: A_t {r['A_t_m2']:.0f} m2, S_t {r['S_t_binned_median']:.3f}, C_site {r['C_m2']:.0f} m2 ({out['C_site_over_ttv_field']:.2f} x TTV's 876); segment slopes "
          f"{r['slope_below_break']:.3f} / {r['slope_above_break']:.3f}; with the fitted S_t {r['C_m2_with_fitted_S']:.0f}; from the 1 m bins {out['1m']['C_m2']:.0f}", flush=True)
    return out


def heads(D: dict[str, Any], C: float, t0: float) -> tuple[dict[str, Any], np.ndarray]:
    from a21_common import channel_heads
    from a27_heads import mask_from_surface
    res = mask_from_surface(D["Z"], D, B_STAR, C)
    inside = (D["poly"] & D["domain"])[res["seed_rows"], res["seed_cols"]]
    a_head = D["A"][res["seed_rows"], res["seed_cols"]][inside]
    cells = D["poly"] & D["domain"]
    rec = {"C_m2": C, "block_m": B_STAR, "n_heads_domain": int(res["n_heads"]), "n_heads_study_area": int(inside.sum()), "n_network_cells": int(res["mask"].sum()),
           "n_network_cells_study_area": int((res["mask"] & cells).sum()), "drainage_density_per_km": float((res["mask"] & cells).sum() / cells.sum() * 1e3),
           "heads_per_km2_study_area": float(inside.sum() / cells.sum() * 1e6), "head_1m_cell_area_median_m2": float(np.median(a_head)) if a_head.size else None,
           "n_1m_network_tops": int(channel_heads(res["mask"], D["FD"]).sum()),
           "head_rows": res["seed_rows"][inside].tolist(), "head_cols": res["seed_cols"][inside].tolist()}
    print(f"{D['site']}: lidar heads under C = {C:.0f} m2: {rec['n_heads_study_area']} in the study area ({rec['n_heads_domain']} in the domain), {rec['heads_per_km2_study_area']:.0f} per km2, "
          f"network {rec['n_network_cells_study_area']:,} cells [{time.time() - t0:.0f} s]", flush=True)
    return rec, res["mask"]


def erstar(D: dict[str, Any], counted: np.ndarray, C: np.ndarray, nets: dict[str, np.ndarray], t0: float, sub: str = "") -> dict[str, Any]:
    import pandas as pd
    from a19_common import segments_of
    from a26_common import N_BOOT_ERSTAR
    from a26_erstar import network_result

    from lemcvt.analyses.er_star import steady_nonlinear_R, verify_curve
    ver = verify_curve()
    assert ver["pass"], ver
    seg = segments_of(counted)
    rows, cols = np.nonzero(counted & D["poly"])
    out: dict[str, Any] = {"curve_verification": ver, "n_crest_pixels": int(rows.size), "n_segments": int(np.unique(seg[rows, cols]).size), "n_boot": N_BOOT_ERSTAR, "networks": {}}
    frames = []
    for name, target in nets.items():
        rec, df = network_result(name, target, D["Z"], D["FD"], rows, cols, seg[rows, cols], C[rows, cols], t0, N_BOOT_ERSTAR)
        out["networks"][name] = rec
        frames.append(df)
    out["primary_network"] = next(iter(nets))
    p = out["networks"][out["primary_network"]]
    out["S_c"] = p["S_c_fit"]["S_c"]
    out["S_c_ci68"] = p["S_c_fit"].get("S_c_ci68")
    out["S_c_at_bound"] = p["S_c_fit"].get("at_bound")
    E = np.geomspace(0.01, 200, 300)
    out["curve"] = {"E": E.tolist(), "R": steady_nonlinear_R(E).tolist()}
    pd.concat(frames, ignore_index=True).to_parquet(out_path(*([sub] if sub else []), D["site"], "erstar_pixels.parquet"), index=False)
    return out


def stage_site(site: str, t0: float) -> None:
    slurm_record(os.path.dirname(out_path(site, "x")))
    D = build_domain(site, t0)
    save_domain(D)
    D = load_domain(site)          # the float32-stored arrays, as every later stage will read them
    rec: dict[str, Any] = {"site": site, "name": SITES[site]["name"], "domain": D["rec"]}
    rec["channels"] = concavity_and_ks(D, t0)
    rec["D_check"], counted, C = d_check(D, t0)
    sa, hist = slope_area(D, t0)
    np.savez_compressed(out_path(site, "sa_hist.npz"), **hist)
    rec["slope_area"] = sa
    rec["threshold"] = threshold(sa, site)
    C_site = float(rec["threshold"]["C_site_m2"])
    rec["heads_C_site"], net_site = heads(D, C_site, t0)
    rec["heads_C_ttv"], net_ttv = heads(D, TTV["C_field"], t0)
    A = D["A"]
    nets = {"net_C_site": net_site, "net_C_ttv_876": net_ttv, "A_ge_1e3": np.isfinite(A) & (A >= 1e3), "A_ge_1e4": np.isfinite(A) & (A >= 1e4)}
    rec["erstar"] = erstar(D, counted, C, nets, t0)
    ttv_cells = int(load_json(os.path.join(A23_TTV, "domain", "domain.json"))["domain"]["n_cells"])
    rec["size_against_ttv"] = {"ttv_domain_cells": ttv_cells, "domain_cells": D["rec"]["domain"]["n_cells"], "ratio": D["rec"]["domain"]["n_cells"] / ttv_cells}
    rec["field_values"] = {"U": SITES[site]["E"], "m": rec["channels"]["m"], "n": 1.0, "K0": rec["channels"]["K0"], "D": SITES[site]["D"], "S_c_erstar": rec["erstar"]["S_c"],
                           "S_c_ci68": rec["erstar"]["S_c_ci68"], "C_site_m2": C_site,
                           "A_min_m2_at_S_c_erstar": float((rec["channels"]["ks"] / rec["erstar"]["S_c"]) ** (1.0 / rec["channels"]["m"])) if np.isfinite(rec["erstar"]["S_c"]) else None}
    rec["wall_s"] = time.time() - t0
    save_domain(D, {"net_C_site": net_site, "net_C_ttv": net_ttv, "crest_counted": counted})
    dump(json_ready(rec), out_path(site, "part0.json"))
    print(f"{site}: field values {rec['field_values']} [{time.time() - t0:.0f} s]", flush=True)


# ----------------------------------------------------------------------------- figures

def stage_figs(t0: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from a17_common import hillshade
    os.makedirs(FIG_DIR, exist_ok=True)
    recs = {}
    for site in SITES:
        if not os.path.exists(out_path(site, "part0.json")):
            continue
        D = load_domain(site)
        rec = load_json(out_path(site, "part0.json"))
        recs[site] = rec
        ny, nx = D["shape"]
        hs = hillshade(D["Z_all"], 1.0)
        tb = D["rec"]["tile_box"]
        fig, axes = plt.subplots(1, 2, figsize=(13, 13 * ny / (2 * nx) + 0.9), constrained_layout=True)
        for ax, key, col, ttl in ((axes[0], None, None, "Which ground does the model domain cover?"),
                                  (axes[1], "heads_C_site", "#D55E00", f"Where does the lidar start its channels under C = {rec['threshold']['C_site_m2']:,.0f} m²?")):
            ax.imshow(hs, cmap="gray", vmin=0, vmax=1, extent=(0, nx, ny, 0), interpolation="nearest")
            ax.imshow(np.where(D["domain"], np.nan, 1.0), cmap="Greys", vmin=0, vmax=1.6, alpha=0.55, extent=(0, nx, ny, 0), interpolation="nearest")
            ax.contour(D["domain"].astype(float), levels=[0.5], colors="#0072B2", linewidths=0.9)
            ax.plot([tb["c0"], tb["c1"], tb["c1"], tb["c0"], tb["c0"]], [tb["r0"], tb["r0"], tb["r1"], tb["r1"], tb["r0"]], color="k", lw=1.2, ls="--")
            o = D["rec"]["outlets"]["list"]
            ax.plot([q["col"] + 0.5 for q in o], [q["row"] + 0.5 for q in o], "o", ms=7, mfc="#F0E442", mec="k", mew=0.8, ls="none")
            if key:
                net = D["net_C_site"]
                rr, cc = np.nonzero(net)
                ax.plot(cc + 0.5, rr + 0.5, ",", color="#56B4E9")
                ax.plot(np.array(rec[key]["head_cols"]) + 0.5, np.array(rec[key]["head_rows"]) + 0.5, "o", ms=3.2, mfc=col, mec="k", mew=0.3, ls="none")
            ax.plot([20, 220], [ny - 20, ny - 20], color="k", lw=3)
            ax.text(120, ny - 30, "200 m", ha="center", va="bottom", fontsize=8)
            ax.set_title(ttl, fontsize=10)
            ax.set_xticks([]), ax.set_yticks([])
        fig.suptitle(f"{SITES[site]['name']}: dashed square = tile ({SITES[site]['paper_tile']}), blue line = domain edge, yellow = held outlets", fontsize=9)
        fig.savefig(os.path.join(FIG_DIR, f"fig_P0_domain_{site}.png"), dpi=200)
        plt.close(fig)
        print(f"figure fig_P0_domain_{site}.png [{time.time() - t0:.0f} s]", flush=True)
    # the threshold rule on the three lidars
    ttv_sa = load_json(os.path.join(A35_TTV, "sa", "sa.json"))["versions"]["2m"]["per_surface"]["LID"]["bins"]
    ttv_thr = load_json(out_path("ttv_threshold.json"))["2m"]
    panels = [("Tennessee Valley", ttv_sa, ttv_thr)] + [(SITES[s]["name"], recs[s]["slope_area"]["versions"]["2m"]["bins"], recs[s]["threshold"]["2m"]) for s in recs]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.2), constrained_layout=True, sharey=True)
    for ax, (name, bins, thr) in zip(np.atleast_1d(axes), panels, strict=True):
        a, s = bins_xy(bins)
        q25, q75 = np.array([b["q25"] for b in bins]), np.array([b["q75"] for b in bins])
        ax.fill_between(a, q25, q75, color="0.85", lw=0)
        ax.plot(a, s, "o", ms=3.5, color="0.25", label="lidar, binned median")
        x = np.log10(a)
        yfit = thr["intercept"] + thr["slope_below_break"] * x + (thr["slope_above_break"] - thr["slope_below_break"]) * np.maximum(x - thr["log10_A_t"], 0)
        ax.plot(a, 10 ** yfit, color="#D55E00", lw=1.5, label="two-segment fit")
        ax.axvline(thr["A_t_m2"], color="#D55E00", lw=0.8, ls=":")
        aa = np.geomspace(a.min(), a.max(), 50)
        ax.plot(aa, np.sqrt(thr["C_m2"] / aa), color="#0072B2", lw=1, ls="--", label=f"area × slope² = {thr['C_m2']:,.0f} m²")
        if name == "Tennessee Valley":
            ax.plot(aa, np.sqrt(TTV["C_field"] / aa), color="k", lw=1, ls="--", label="field threshold, 876 m²")
        ax.set_xscale("log"), ax.set_yscale("log")
        ax.set_ylim(0.01, 2)
        ax.set_xlabel("Drainage area (m²)")
        ax.set_title(f"{name}: where does the slope turn?\nA_t = {thr['A_t_m2']:,.0f} m², S_t = {thr['S_t_binned_median']:.2f}", fontsize=9)
        ax.legend(fontsize=7, loc="lower left")
    np.atleast_1d(axes)[0].set_ylabel("Slope (m/m), 2 m-smoothed lidar")
    fig.savefig(os.path.join(FIG_DIR, "fig_P0_threshold_rule.png"), dpi=200)
    plt.close(fig)
    print(f"figure fig_P0_threshold_rule.png [{time.time() - t0:.0f} s]", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["ttv", "site", "figs"])
    p.add_argument("--site", choices=list(SITES))
    a = p.parse_args()
    t0 = time.time()
    if a.stage == "ttv":
        stage_ttv(t0)
    elif a.stage == "site":
        stage_site(a.site, t0)
    else:
        stage_figs(t0)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
