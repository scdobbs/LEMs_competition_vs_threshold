#!/usr/bin/env python3
"""Addendum 34: the report's tables as Markdown, from the stored records (no computation). Writes <A34 run>/post/tables.md.
usage: a34_tables.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a23_common import load_json  # noqa: E402
from a34_common import D_LADDER, N_PROFILES, SC_LADDER, d_tag, out_path  # noqa: E402


def pct(v: float, nd: int = 2) -> str:
    return f"{100 * v:.{nd}f} %"


def main() -> None:
    out: list[str] = []
    sm = load_json(out_path("parta", "summary.json"))
    # ---- per-D solve tables
    for D in D_LADDER:
        p = out_path("ladder", f"{d_tag(D)}_rows.parquet")
        if not os.path.exists(p):
            out.append(f"**D = {D:g} m²/yr.** No solve was recorded.\n")
            continue
        df = pd.read_parquet(p).sort_values(["order", "kind"], ascending=[True, False])
        q = sm["per_D"][d_tag(D)]
        s1 = q.get("sc_1pct", {}).get("S_c")
        sb = q.get("sc_best", {}).get("S_c")
        out.append(f"**D = {D:g} m²/yr** ({len(df)} solves, {int(df.converged.sum())} converged, {df.wall_s.sum() / 3600:.2f} core-h)\n")
        out.append("| S_c | started from | converged | Newton iterations | why it stopped | mass-balance error | misfit (m²) | at the limit: hillslope, study area | at the limit: Addendum 26's rule | time (s) | note |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in df.itertuples():
            note = []
            if r.kind == "check":
                note.append("the check solve, not on the ladder")
            else:
                if s1 is not None and abs(r.S_c - s1) < 1e-12:
                    note.append("**S_c,1%**")
                if sb is not None and abs(r.S_c - sb) < 1e-12:
                    note.append("**S_c,best**")
            out.append(f"| {r.S_c:.6g} | {r.start} | {'yes' if r.converged else 'no'} | {r.n_iter} | {r.stop_reason.replace('_', ' ')} | {r.flux_rel_error:+.1e} | {r.mse_poly:.1f} | {pct(r.share_hill_sa)} | {pct(r.share_a26_rule)} | "
                       f"{r.wall_s:,.0f} | {'; '.join(note)} |")
        missing = [s for s in SC_LADDER if not ((df.kind == "ladder") & (np.abs(df.S_c - s) < 1e-12)).any()]
        if missing:
            out.append(f"\nNot solved (the guard or the time limit): S_c {', '.join(f'{s:g}' for s in missing)}.")
        out.append("")
    # ---- the profile
    out.append("**The misfit profile**\n")
    out.append("| D (m²/yr) | ladder solves converged | S_c,1% | misfit at S_c,1% (m²) | ÷ the lowest | share at the limit there | S_c,1% by Addendum 26's rule | S_c,best | misfit at S_c,best (m²) | share at the limit there |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    best = sm.get("profile_1pct", {}).get("best_mse_poly")
    for D in D_LADDER:
        q = sm["per_D"][d_tag(D)]
        a, b, c = q.get("sc_1pct"), q.get("sc_best"), q.get("sc_1pct_a26_rule")
        out.append(f"| {D:g} | {q['n_converged']} of {q['n_solves']} | " + (f"{a['S_c']:g} | {a['mse_poly']:.1f} | {a['mse_poly'] / best:.3f} | {pct(a['share_hill_sa'])}" if a else "none | | | ")
                   + " | " + (f"{c['S_c']:g}" if c else "none") + " | " + (f"{b['S_c']:g} | {b['mse_poly']:.1f} | {pct(b['share_hill_sa'])}" if b else "none | | ") + " |")
    out.append("")
    # ---- K check
    kp = out_path("parta", "kcheck.json")
    if os.path.exists(kp):
        k = load_json(kp)
        out.append("**K check**\n")
        out.append("| K ÷ K₀ | converged | Newton iterations | misfit (m²) | mass-balance error | time (s) |")
        out.append("|---|---|---|---|---|---|")
        rows = sorted(k["rows"], key=lambda r: r["K_over_K0"])
        for r in rows:
            out.append(f"| {r['K_over_K0']:g} | {'yes' if r['converged'] else 'no'} | {r['n_iter']} | {r['mse_poly']:.1f} | {r['flux_rel_error']:+.1e} | {r['wall_s']:,.0f} |")
        out.append(f"| 1 (the ladder's solve) | yes | | {k['points']['1']:.1f} | | |")
        out.append("")
    # ---- crest
    cp = out_path("parta", "crest.json")
    if os.path.exists(cp):
        c = load_json(cp)
        out.append("**Crests**\n")
        out.append("| surface | crest cells (own crests, study area) | 11 m crest curvature, median (1/m) | 68 % interval | ÷ the lidar's | curvature ÷ (U / D) |")
        out.append("|---|---|---|---|---|---|")
        for v in c["per_surface"].values():
            ci = v["ci68"]
            out.append(f"| {v['plain']} | {v['n']:,} | {v['own_crest_curvature']:.5f} | {ci[0]:.5f} to {ci[1]:.5f} | {v['ratio_to_lidar']:.2f} | " + (f"{v['over_U_over_D']:.2f}" if v["over_U_over_D"] else "") + " |")
        out.append("")
    # ---- Part B
    sp = out_path("partb", "sim.json")
    if os.path.exists(sp):
        s = load_json(sp)
        out.append("**1D comparison**\n")
        out.append("| hillslope length | form | relief (m) | mean slope of the lower half | crest curvature × D (m/Myr) | closest transient time | RMS difference at the closest time | at the start | at the new steady state |")
        out.append("|---|---|---|---|---|---|---|---|---|")
        for _fac, v in s["per_L"].items():
            for key, fm in s["forms"].items():
                f = v["forms"][key]
                out.append(f"| {v['L_m']:.0f} m | {fm['plain']} | {f['relief_m']:.1f} | {f['lower_half_slope']:.3f} | {f['crest_curvature_times_D_m_per_Myr']:.1f} | {f['best_t_yr'] / 1e3:,.0f} kyr | {pct(f['best_rms'], 1)} | "
                           f"{pct(f['rms_at_0'], 1)} | {pct(f['rms_at_end'], 1)} |")
            for key, lab in (("linear_35", "Linear steady state at 35 m/Myr"), ("linear_65", "Linear steady state at 65 m/Myr")):
                f = v[key]
                out.append(f"| {v['L_m']:.0f} m | {lab} | {f['relief_m']:.1f} | {f['lower_half_slope']:.3f} | {f['crest_curvature_times_D_m_per_Myr']:.1f} | | | | |")
        out.append("")
        out.append("| hillslope length | time after the rise | relief (m) | mean slope of the lower half | crest curvature × D (m/Myr) | crest lowering rate (m/Myr) | RMS difference from the nonlinear steady form |")
        out.append("|---|---|---|---|---|---|---|")
        for _fac, v in s["per_L"].items():
            tr = v["transient"]
            t = np.array(tr["t_yr"])
            for tt in (0, 5e3, 50e3, 100e3, 250e3, 500e3, 1e6, 2e6, 5e6, t[-1]):
                if tt > t[-1]:
                    continue
                j = int(np.argmin(np.abs(t - tt)))
                out.append(f"| {v['L_m']:.0f} m | {t[j] / 1e3:,.0f} kyr | {tr['relief_m'][j]:.1f} | {tr['lower_half_slope'][j]:.3f} | {tr['crest_curvature_times_D_m_per_Myr'][j]:.1f} | {tr['crest_lowering_m_per_Myr'][j]:.1f} | "
                           f"{pct(v['forms']['NL_field']['rms_by_time'][j], 1)} |")
        out.append("")
    fp = out_path("partb", "fit.json")
    if os.path.exists(fp):
        f = load_json(fp)
        out.append("**Lidar profiles**\n")
        out.append("| profile | length (m) | relief (m) | nonlinear: D ÷ U (m) | nonlinear: S_c | nonlinear RMS (m) | (% of relief) | transient linear: time (yr) | transient linear RMS (m) | (% of relief) | added, relief free: RMS (m) | (% of relief) | better |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in f["rows"]:
            out.append(f"| {r['profile'] + 1} | {r['L_m']:.0f} | {r['relief_m']:.1f} | {r['nl_D_over_U_m2']:.1f} | {r['nl_S_c']:.3f} | {r['nl_rms_m']:.2f} | {pct(r['nl_rms_share'], 1)} | {r['tl_t_yr']:.0f} | {r['tl_rms_m']:.1f} | "
                       f"{pct(r['tl_rms_share'], 0)} | {r['shape_rms_m']:.2f} | {pct(r['shape_rms_share'], 1)} | {r['better']} |")
        assert len(f["rows"]) == N_PROFILES
        out.append("")
    with open(out_path("post", "tables.md"), "w") as fh:
        fh.write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
