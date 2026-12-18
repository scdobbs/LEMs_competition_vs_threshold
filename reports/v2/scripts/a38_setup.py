#!/usr/bin/env python3
"""Addendum 38, the re-set-up of paste a38-4 (replaces Part 0's parameters; Part 0's files are left as delivered).

  --stage ttv    the rollover rule (a38_common.rollover) on TTV's lidar cells, recomputed with a35_compute's functions (the
                 stored Addendum 35 bins must be reproduced), its pass or fail, and so C_site (item 1)
  --stage site   --site AP | GM: the domain (GM with the trunk held inside the tile, item 2), theta and k_s by TTV's estimators
                 at A >= 1e3 m2 (item 3), the D check, the lidar's slope against area and its rollover (for the record), the
                 lidar network under C_site, S_c by E*-R* on it and A_min (item 4)
  --stage figs   the domain maps and the rollover figure
Outputs <A38 run>/setup/{ttv_rollover.json, <site>/{domain.npz, domain.json, setup.json, sa_hist.npz}}.
Stop conditions of item 7 are written to setup.json under "stop" and printed.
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
    KS_A_MIN,
    SEED,
    SITES,
    TTV,
    build_domain,
    dump,
    json_ready,
    label_upstream,
    load_domain,
    load_json,
    out_path,
    rollover,
    save_domain,
    slurm_record,
)
from a38_part0 import d_check, erstar  # noqa: E402

SUB = "setup"
THETA_A_C = 1.0e3


def sa_cells(dom: dict[str, Any], sigma: float) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    from a23_common import fill_and_route, gaussian_smooth_nan
    from a35_compute import binned, lidar_check, steepest_slope
    cells = dom["poly"] & dom["domain"]
    Z = np.where(dom["domain"], dom["Z"], np.nan)
    if sigma > 0:
        Z = gaussian_smooth_nan(Z, sigma)
    fr = fill_and_route(Z, 1.0)
    S = steepest_slope(Z)
    ok = cells & np.isfinite(fr["A"]) & np.isfinite(S) & (S > 0)
    A, Sv = fr["A"][ok], S[ok]
    b = binned(A, Sv)
    return A, Sv, {"smoothing_m": sigma, "n_cells": int(ok.sum()), "bins": b, "lidar_check": lidar_check(b)}


def roll_both(dom: dict[str, Any], name: str, t0: float) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    from a35_common import HIST_A, HIST_S, SMOOTH_M
    ea = np.arange(HIST_A[0], HIST_A[1] + 1e-9, HIST_A[2])
    es = np.arange(HIST_S[0], HIST_S[1] + 1e-9, HIST_S[2])
    out: dict[str, Any] = {"versions": {}}
    hist: dict[str, np.ndarray] = {"edges_log10_area": ea, "edges_log10_slope": es}
    for ver, sigma in (("2m", SMOOTH_M), ("1m", 0.0)):
        A, S, rec = sa_cells(dom, sigma)
        rec["rollover"] = rollover(A, S)
        H, _, _ = np.histogram2d(np.log10(A) + 1e-9, np.log10(S), bins=[ea, es])
        hist[f"{ver}_LID"] = H.astype(np.int32)
        out["versions"][ver] = rec
        r = rec["rollover"]
        print(f"{name} {ver}: rollover A_r {r['A_r_m2']:.0f} m2 (68 % {r['A_r_ci68']}), S_r {r['S_r']:.3f}, C {r['C_m2']:.1f} m2; lidar check {'passes' if rec['lidar_check']['pass'] else 'fails'} "
              f"[{time.time() - t0:.0f} s]", flush=True)
    out["rollover"] = out["versions"]["2m"]["rollover"]
    return out, hist


def stage_ttv(t0: float) -> None:
    from a24_common import load_box
    slurm_record(os.path.dirname(out_path(SUB, "x")))
    dom = load_box()
    out, _h = roll_both(dom, "TTV", t0)
    stored = load_json(os.path.join(A35_TTV, "sa", "sa.json"))["versions"]
    for ver in ("2m", "1m"):
        a = [(b["bin"], b["n"], b["median"]) for b in out["versions"][ver]["bins"]]
        s = [(b["bin"], b["n"], b["median"]) for b in stored[ver]["per_surface"]["LID"]["bins"]]
        assert a == s, f"TTV {ver}: the stored Addendum 35 bins are not reproduced"
    r = out["rollover"]
    out["validation"] = {"C_m2": r["C_m2"], "C_over_876": r["C_m2"] / TTV["C_field"], "C_within_factor_2": r["C_within_factor_2_of_876"], "A_r_range_inside_1e2_1e4": r["A_r_range_inside_1e2_1e4"],
                         "passes": bool(r["C_within_factor_2_of_876"] and r["A_r_range_inside_1e2_1e4"])}
    out["C_site_rule"] = "each site's own rollover C" if out["validation"]["passes"] else "876.3 m2 at both sites (TTV's field-calibrated threshold)"
    print(f"TTV validation: C {r['C_m2']:.1f} m2 = {out['validation']['C_over_876']:.4f} x 876; passes {out['validation']['passes']}; C_site: {out['C_site_rule']}", flush=True)
    dump(json_ready(out), out_path(SUB, "ttv_rollover.json"))


def channels(D: dict[str, Any], t0: float) -> dict[str, Any]:
    from a36_common import receiver_drop

    from lemcvt.measure.chi import channel_network
    from lemcvt.measure.concavity import fit_chi
    from lemcvt.measure.phase6_inputs import ks_at_theta
    cfg = SITES[D["site"]]
    Z, A, FD = D["Z"], D["A"], D["FD"]
    f = fit_chi(channel_network(Z, A, FD, THETA_A_C, 1.0, 1.0), n_boot=200, seed=SEED).as_dict()
    grid = f.pop("thetas")
    f.pop("disorder_total")
    theta = float(f["theta_star"])
    labels = label_upstream(FD, np.flatnonzero(D["outlets"].ravel()))
    r = ks_at_theta(Z, A, FD, 1.0, 1.0, theta, THETA_A_C, labels, n_boot=200, seed=SEED)
    r.pop("_moments", None)
    S, ok = receiver_drop(Z, {"dx": 1.0, "FD": FD, "valid": D["domain"]})
    sel = ok & D["poly"] & (A >= KS_A_MIN) & ~D["outlets"]
    s, a = S[sel], A[sel]
    pos = s > 0
    ks36 = float(np.exp((np.log(s[pos]) + theta * np.log(a[pos])).mean())) if pos.sum() >= 3 else None
    out = {"E": cfg["E"], "theta": theta, "m": theta, "n": 1.0, "theta_at_grid_end": bool(theta <= grid[0] + 1e-9 or theta >= grid[-1] - 1e-9), "theta_grid": [grid[0], grid[-1]],
           "chi_fit": f, "ks": r["ks"], "ks_record": r, "K0": cfg["E"] / r["ks"],
           "a36_measure_on_lidar": {"ks": ks36, "ratio_to_ks": (ks36 / r["ks"]) if ks36 else None, "n_cells": int(sel.sum()), "n_nonpositive": int((~pos).sum())},
           "perron": {"theta": cfg["theta_perron"], "K": cfg["K_perron"], "D": cfg["D"]}}
    rp = ks_at_theta(Z, A, FD, 1.0, 1.0, float(cfg["theta_perron"]), THETA_A_C, labels, n_boot=0, seed=SEED)
    out["K0_at_perron_theta"] = cfg["E"] / rp["ks"] if rp.get("ks") else None
    print(f"{D['site']}: theta {theta:.2f} {f['theta_ci68']} (at a grid end: {out['theta_at_grid_end']}); pooled k_s {r['ks']:.4f} ({r['n_basins']} basins, 68 % {r.get('ks_ci68')}); K0 {out['K0']:.4g}; "
          f"Addendum 36 measure on the lidar {ks36} ({out['a36_measure_on_lidar']['ratio_to_ks']}); K0 at Perron's theta {out['K0_at_perron_theta']} against {cfg['K_perron']} [{time.time() - t0:.0f} s]", flush=True)
    return out


def stage_site(site: str, t0: float) -> None:
    from a27_heads import mask_from_surface
    slurm_record(os.path.dirname(out_path(SUB, site, "x")))
    tv = load_json(out_path(SUB, "ttv_rollover.json"))
    D = build_domain(site, t0, hold_trunk=(site == "GM"))
    save_domain(D, sub=SUB)
    D = load_domain(site, SUB)
    rec: dict[str, Any] = {"site": site, "name": SITES[site]["name"], "domain": D["rec"]}
    rec["channels"] = channels(D, t0)
    rec["D_check"], counted, C = d_check(D, t0)
    sa, hist = roll_both(D, site, t0)
    np.savez_compressed(out_path(SUB, site, "sa_hist.npz"), **hist)
    rec["slope_area"] = sa
    C_site = float(sa["rollover"]["C_m2"]) if tv["validation"]["passes"] else float(TTV["C_field"])
    rec["C_site_m2"] = C_site
    rec["C_site_source"] = tv["C_site_rule"]
    res = mask_from_surface(D["Z"], D, B_STAR, C_site)
    net = res["mask"]
    cells = D["poly"] & D["domain"]
    rec["lidar_network"] = {"C_m2": C_site, "n_cells": int(net.sum()), "n_cells_study_area": int((net & cells).sum()), "n_upper_ends_domain": int(res["n_heads"])}
    A = D["A"]
    rec["erstar"] = erstar(D, counted, C, {"net_C_site": net, "A_ge_1e3": np.isfinite(A) & (A >= 1e3), "A_ge_1e4": np.isfinite(A) & (A >= 1e4)}, t0, sub=SUB)
    ks, m, Sc = rec["channels"]["ks"], rec["channels"]["m"], rec["erstar"]["S_c"]
    a_min = float((ks / Sc) ** (1.0 / m))
    ttv_cells = int(load_json(os.path.join(A23_TTV, "domain", "domain.json"))["domain"]["n_cells"])
    rec["size_against_ttv"] = {"ttv_domain_cells": ttv_cells, "domain_cells": D["rec"]["domain"]["n_cells"], "ratio": D["rec"]["domain"]["n_cells"] / ttv_cells}
    rec["field_values"] = {"U": SITES[site]["E"], "m": m, "n": 1.0, "ks": ks, "K0": rec["channels"]["K0"], "D": SITES[site]["D"], "S_c_erstar": Sc, "S_c_ci68": rec["erstar"]["S_c_ci68"],
                           "C_site_m2": C_site, "A_min_m2_at_S_c_erstar": a_min, "n_network_cells_under_A_min": int((net & (A < a_min)).sum())}
    dd = D["rec"]["domain"]
    rec["stop"] = {"i_domain_on_or_next_to_lidar_edge": bool(dd["n_domain_cells_on_or_next_to_grid_edge"] > 0 or dd["n_domain_cells_next_to_missing_lidar"] > 0),
                   "ii_theta_at_grid_end": rec["channels"]["theta_at_grid_end"]}
    rec["wall_s"] = time.time() - t0
    save_domain(D, {"net_C_site": net, "crest_counted": counted}, sub=SUB)
    dump(json_ready(rec), out_path(SUB, site, "setup.json"))
    print(f"{site}: field values {rec['field_values']}; stop conditions {rec['stop']} [{time.time() - t0:.0f} s]", flush=True)


def stage_figs(t0: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from a17_common import hillshade
    os.makedirs(FIG_DIR, exist_ok=True)
    recs = {}
    for site in SITES:
        D = load_domain(site, SUB)
        rec = load_json(out_path(SUB, site, "setup.json"))
        recs[site] = rec
        ny, nx = D["shape"]
        hs = hillshade(D["Z_all"], 1.0)
        tb = D["rec"]["tile_box"]
        fig, ax = plt.subplots(figsize=(7.5, 7.5 * ny / nx + 0.6), constrained_layout=True)
        ax.imshow(hs, cmap="gray", vmin=0, vmax=1, extent=(0, nx, ny, 0), interpolation="nearest")
        ax.imshow(np.where(D["domain"], np.nan, 1.0), cmap="Greys", vmin=0, vmax=1.6, alpha=0.55, extent=(0, nx, ny, 0), interpolation="nearest")
        ax.contour(D["domain"].astype(float), levels=[0.5], colors="#0072B2", linewidths=0.9)
        rr, cc = np.nonzero(D["net_C_site"])
        ax.plot(cc + 0.5, rr + 0.5, ",", color="#56B4E9")
        ax.plot([tb["c0"], tb["c1"], tb["c1"], tb["c0"], tb["c0"]], [tb["r0"], tb["r0"], tb["r1"], tb["r1"], tb["r0"]], color="k", lw=1.2, ls="--")
        rr, cc = np.nonzero(D["outlets"])
        ax.plot(cc + 0.5, rr + 0.5, "o", ms=2.5 if rr.size > 20 else 7, mfc="#F0E442", mec="k" if rr.size <= 20 else "#F0E442", mew=0.6, ls="none")
        ax.plot([20, 220], [ny - 25, ny - 25], color="k", lw=3)
        ax.text(120, ny - 40, "200 m", ha="center", va="bottom", fontsize=8)
        ax.set_title(f"{SITES[site]['name']}: which ground does the model domain cover?", fontsize=10)
        ax.set_xticks([]), ax.set_yticks([])
        fig.savefig(os.path.join(FIG_DIR, f"fig_S_domain_{site}.png"), dpi=200)
        plt.close(fig)
        print(f"figure fig_S_domain_{site}.png [{time.time() - t0:.0f} s]", flush=True)
    tv = load_json(out_path(SUB, "ttv_rollover.json"))
    panels = [("Tennessee Valley", tv)] + [(SITES[s]["name"], recs[s]["slope_area"]) for s in recs]
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2), constrained_layout=True, sharey=True)
    for ax, (name, sa) in zip(axes, panels, strict=True):
        for ver, col, lab in (("1m", "0.65", "lidar, 1 m (not used)"), ("2m", "0.15", "lidar smoothed at 2 m")):
            b = sa["versions"][ver]["bins"]
            ax.plot([q["area_mid_m2"] for q in b], [q["median"] for q in b], "o-", ms=3, lw=0.8, color=col, label=lab)
        r = sa["rollover"]
        ax.axvspan(10, 1e4, color="#F0E442", alpha=0.15, lw=0)
        ax.plot([r["A_r_m2"]], [r["S_r"]], "D", ms=8, mfc="none", mec="#D55E00", mew=1.8, label=f"rollover: {r['A_r_m2']:,.0f} m², C = {r['C_m2']:,.1f} m²")
        aa = np.geomspace(1, 1e6, 50)
        ax.plot(aa, np.sqrt(TTV["C_field"] / aa), color="k", lw=1, ls="--", label="area × slope² = 876 m²")
        ax.set_xscale("log"), ax.set_yscale("log")
        ax.set_ylim(0.01, 2)
        ax.set_xlabel("Drainage area (m²)")
        ax.set_title(f"{name}: where is the lidar steepest?", fontsize=9)
        ax.legend(fontsize=7, loc="lower left")
    axes[0].set_ylabel("Median slope (m/m)")
    fig.savefig(os.path.join(FIG_DIR, "fig_S_rollover.png"), dpi=200)
    plt.close(fig)
    print(f"figure fig_S_rollover.png [{time.time() - t0:.0f} s]", flush=True)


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
