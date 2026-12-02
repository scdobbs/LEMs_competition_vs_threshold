#!/usr/bin/env python3
"""Addendum 26, section 2.2: S_c from the lidar alone by the Addendum 8 E*-R* method (Roering et al. 2007; Hurst et al. 2012) on the
Addendum 23 domain: crest pixels = the Addendum 23 counted set inside the polygon (1,569 in 285 segments); C_ht the 11 m quadratic
curvature; L_H and R traced along the lidar D8 to the mapped-head network (primary; the 876 m2 network and the A >= 1e3 and 1e4 m2
networks as sensitivities); S_c by least squares of log10 R* against the steady nonlinear curve with the 2,000-draw segment bootstrap
(68 %); the linear-limit ratio (1 = linear on the normalised ratio 2 Sbar / (C_ht L_H); the literal ratio, 0.5 on a linear hillslope,
beside it, as er_star.py states); the curve verified against the integrated 1-D profile first. Outputs <run>/erstar/erstar.json and
erstar_pixels.parquet. usage: a26_erstar.py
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
    ERSTAR_BINS,
    N_BOOT_ERSTAR,
    SEED,
    crest_sets,
    curvature_a,
    dump,
    json_ready,
    load_domain,
    out_path,
    slurm_record,
)

from lemcvt.analyses.er_star import (  # noqa: E402
    LINEAR_RATIO,
    _fit_with_bootstrap,
    _segment_bootstrap_median,
    steady_nonlinear_R,
    trace_to_channel,
    verify_curve,
)


def network_result(name: str, target: np.ndarray, Z, FD, rows, cols, seg, C, t0: float, n_boot: int) -> tuple[dict[str, Any], pd.DataFrame]:
    tr = trace_to_channel(Z, target.astype(float), FD, 1.0, 1.0, rows, cols, 0.5)
    L_H, R = tr["L_H"], tr["R"]
    okp = tr["reached"] & (L_H > 0) & (C > 0) & (R > 0)
    S = np.where(L_H > 0, R / np.where(L_H > 0, L_H, 1.0), np.nan)
    ratio_lit = np.where(okp, S / (C * L_H), np.nan)
    ratio_norm = ratio_lit / LINEAR_RATIO
    st_lit = _segment_bootstrap_median(ratio_lit, seg, n_boot, seed=SEED)
    st_norm = _segment_bootstrap_median(ratio_norm, seg, n_boot, seed=SEED)
    sc = _fit_with_bootstrap(np.where(okp, C, np.nan), L_H, S, seg, n_boot, seed=SEED)
    E = 2.0 * C * L_H / sc["S_c"]
    Rs = S / sc["S_c"]
    # bin medians and interquartile ranges of R* in E* (the figure)
    idx = np.digitize(E, ERSTAR_BINS) - 1
    bins = []
    for b in range(ERSTAR_BINS.size - 1):
        sel = okp & (idx == b) & np.isfinite(Rs)
        if sel.sum() >= 5:
            bins.append({"E_lo": float(ERSTAR_BINS[b]), "E_hi": float(ERSTAR_BINS[b + 1]), "E_mid": float(np.sqrt(ERSTAR_BINS[b] * ERSTAR_BINS[b + 1])), "n": int(sel.sum()),
                         "R_median": float(np.median(Rs[sel])), "R_q25": float(np.percentile(Rs[sel], 25)), "R_q75": float(np.percentile(Rs[sel], 75)),
                         "E_median": float(np.median(E[sel]))})
    rec = {"network": name, "n_pixels": int(rows.size), "n_reached": int(tr["reached"].sum()), "n_left": int(tr["left_tile"].sum()), "n_used": int(okp.sum()),
           "L_H_median_m": float(np.median(L_H[okp])), "L_H_q16_q84_m": [float(np.percentile(L_H[okp], 16)), float(np.percentile(L_H[okp], 84))],
           "R_median_m": float(np.median(R[okp])), "Sbar_median": float(np.median(S[okp])), "C_ht_median": float(np.median(C[okp])),
           "ratio_literal": st_lit, "ratio_normalised": st_norm, "S_c_fit": sc,
           "E_star_median_at_fit": float(np.nanmedian(E[okp])), "R_star_median_at_fit": float(np.nanmedian(Rs[okp])),
           "E_star_q16_q84_at_fit": [float(np.nanpercentile(E[okp], 16)), float(np.nanpercentile(E[okp], 84))], "bins": bins,
           "linear_limit_test": {"normalised_median": st_norm["median"], "ci68": st_norm.get("ci68"), "below_1": bool(st_norm["median"] < 1.0),
                                 "ci68_below_1": bool(st_norm.get("ci68") is not None and st_norm["ci68"][1] < 1.0)}}
    print(f"E*-R* on {name}: {okp.sum()} of {rows.size} pixels used; L_H median {rec['L_H_median_m']:.0f} m, R {rec['R_median_m']:.1f} m; normalised ratio {st_norm['median']:.3f} "
          f"{st_norm.get('ci68')}; S_c {sc['S_c']:.3f} {sc.get('S_c_ci68')}{' (at bound)' if sc.get('at_bound') else ''}; E* median {rec['E_star_median_at_fit']:.2f} [{time.time() - t0:.0f} s]", flush=True)
    df = pd.DataFrame({"network": name, "row": rows, "col": cols, "segment": seg, "C_ht": C, "L_H": L_H, "R": R, "Sbar": S, "used": okp, "ratio_literal": ratio_lit,
                       "ratio_normalised": ratio_norm, "E_star": E, "R_star": Rs})
    return rec, df


def main() -> None:
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("erstar", "x")))
    dom = load_domain()
    Z, A, FD = dom["Z"], dom["A"], dom["FD"]
    cs = crest_sets(dom)
    rows, cols, seg = cs["rows"], cs["cols"], cs["seg_at"]
    C = curvature_a(Z)[rows, cols]
    ver = verify_curve()
    print(f"curve verification: max rel diff {ver['max_rel_diff']:.2e} (pass {ver['pass']}); linear limit R*/E* -> {ver['linear_limit_R_over_E']:.4f} (expected 0.25) [{time.time() - t0:.0f} s]", flush=True)
    assert ver["pass"], ver
    out: dict[str, Any] = {"curve_verification": ver, "crest_set": {"n_in_poly": cs["n_in_poly"], "n_segments": cs["n_segments_in_poly"], "n_counted": cs["n_counted"]},
                           "C_ht_median_all": float(np.nanmedian(C)), "n_boot": N_BOOT_ERSTAR, "seed": SEED, "L_f_m": 11, "networks": {}}
    frames = []
    nets = {"mapped": dom["net_mapped"], "net_C_876": dom["net_C"], "A_ge_1e3": np.isfinite(A) & (A >= 1e3), "A_ge_1e4": np.isfinite(A) & (A >= 1e4)}
    for name, target in nets.items():
        rec, df = network_result(name, target, Z, FD, rows, cols, seg, C, t0, N_BOOT_ERSTAR)
        out["networks"][name] = rec
        frames.append(df)
    out["primary"] = out["networks"]["mapped"]
    # the curve for the figure
    E = np.geomspace(0.01, 200, 300)
    out["curve"] = {"E": E.tolist(), "R": steady_nonlinear_R(E).tolist(), "linear_R": (E / 4.0).tolist()}
    pd.concat(frames, ignore_index=True).to_parquet(out_path("erstar", "erstar_pixels.parquet"), index=False)
    out["wall_s"] = time.time() - t0
    dump(json_ready(out), out_path("erstar", "erstar.json"))
    p = out["primary"]
    print(f"E*-R* done: S_c {p['S_c_fit']['S_c']:.3f} (68 % {p['S_c_fit'].get('S_c_ci68')}), normalised linear ratio {p['ratio_normalised']['median']:.3f} [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
