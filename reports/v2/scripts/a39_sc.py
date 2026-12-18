#!/usr/bin/env python3
"""Addendum 39, Part 1, item 1: the nonlinear split model's own-network loop at the second S_c (AP 0.312, GM 0.561), a test of
an explanation chosen after the Addendum 38 results were seen. Not a field-value run.

The loop is `a38_parta.run_nl`, unchanged and used by import, with two things redirected from this script:
  - `a38_parta.context` returns the Addendum 38 field values with `S_c_erstar` replaced by the directive's value (everything else,
    domain, theta, K0, Perron's D, C_site 876 m2, is the Addendum 38 set-up, read from <A38 run>/setup/<site>/);
  - `a38_parta.pa` writes under <A39 run>/parta/<site>/ (the Addendum 38 run directory is only read).
The minimum-area rule follows from the new S_c inside run_nl: A_min = (k_s / S_c)^(1/m).

No fallback (directive section 1, item 1). run_nl would go on at the lowest S_c the continuation reaches. So it is called twice:
first with max_passes = -1, which runs the continuation of paste a37-2 only (the pass loop has no pass to do); then, only if the
continuation reached the target S_c, again with the 10-pass limit (it resumes from the saved continuation state). If the target
was not reached the site stops there and the record says so.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a38_parta  # noqa: E402
from a38_common import SITES, dump, json_ready, load_json, slurm_record  # noqa: E402
from a39_common import NAME, SC_NEW, out_path  # noqa: E402

TAG = NAME[2:]
_context38 = a38_parta.context


def pa(site: str, *parts: str) -> str:
    return out_path("parta", site, *parts)


def install(site: str) -> None:
    def context(s: str) -> tuple[dict[str, Any], dict[str, Any]]:
        dom, fv = _context38(s)
        fv = dict(fv)
        fv["S_c_erstar_a38"] = fv["S_c_erstar"]
        fv["S_c_erstar"] = SC_NEW[s]
        return dom, fv
    a38_parta.context = context
    a38_parta.pa = pa
    assert a38_parta.pa(site, "x").startswith(os.path.dirname(out_path("parta", site, "x")))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--site", required=True, choices=list(SITES))
    p.add_argument("--guard", type=float, required=True)
    a = p.parse_args()
    site = a.site
    t0 = time.time()
    slurm_record(os.path.dirname(pa(site, "x")))
    install(site)
    D = a38_parta.context(site)[1]["D"]
    print(f"{site}: Addendum 39 test run at S_c {SC_NEW[site]} (Addendum 38 used {a38_parta.context(site)[1]['S_c_erstar_a38']:.6f}); D {D} (Perron's)", flush=True)
    json_path = pa(site, f"{NAME}.json")
    rec = load_json(json_path) if os.path.exists(json_path) else None
    if rec is None or rec["continuation"]["status"] == "running":
        a38_parta.run_nl(site, TAG, D, a.guard, -1, t0)
        rec = load_json(json_path)
    cont = rec["continuation"]
    reached = cont["status"] == "reached_target" and not rec.get("S_c_from_fallback", True) and abs(float(rec["S_c"]) - SC_NEW[site]) <= 1e-12
    if not reached:
        rec["status"] = "stopped_target_S_c_not_reached" if cont["status"] != "stopped_by_guard" else "stopped_by_guard"
        rec["a39_note"] = "the continuation did not reach the directive's S_c; no fallback is used; the site stops here"
        dump(json_ready(rec), json_path)
        print(f"{site} {NAME}: continuation {cont['status']}, last accepted S_c {cont.get('last_accepted_S_c')}; target {SC_NEW[site]} NOT reached; no fallback; stop [{time.time() - t0:.0f} s]", flush=True)
        return
    print(f"{site} {NAME}: continuation reached S_c {rec['S_c']}; A_min {rec['A_min_m2']:.1f} m2; starting the own-network loop [{time.time() - t0:.0f} s]", flush=True)
    a38_parta.run_nl(site, TAG, D, a.guard, a38_parta.NL_MAX_PASSES, t0)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
