#!/usr/bin/env python3
"""Addendum 46: an interim look at Part B (Steve, 31 December, in the session: report and figures of the models that are done,
while the six solves stopped by the cost guard are finished). The fit of every group is computed from the surfaces measured so
far, exactly as a46_fit.py --show does, and written to <run>/interim/fit_interim.json. fit.json is NOT written, no threshold is
added, and no mapped head, head band or valley start is read: Part C stays closed until fit.json exists. Tables go to
<run>/post/tables_interim.md and figures to reports/v2/figures/a46/interim_*.png.
usage: a46_interim.py
"""
from __future__ import annotations

import os

import a46_common as c
import a46_figs
import a46_fit
import a46_tables
from a46_common import dump, json_ready, out_path


def main() -> None:
    assert not os.path.exists(os.path.join(c.run_dir(), "fit.json")), "fit.json exists; use the final scripts"
    assert not os.path.exists(out_path("heads", "heads.json")), "Part C has run; use the final scripts"
    fit = a46_fit.fit_all(show=True)
    fit["readings"] = a46_fit.readings(fit)
    fit["snapshot"] = c.stamp()
    fit["unfinished"] = [f"{k}: {r['A_crit']:g} {r['status']}" for k, g in fit["groups"].items() for r in g["rows"] if r["status"] not in ("done", "failed")]
    fit["note"] = "Addendum 46, interim snapshot of Part B. Not fit.json. No mapped head was read."
    fit = json_ready(fit)
    dump(fit, out_path("interim", "fit_interim.json"))
    print("\nreadings that need no head (interim):", fit["readings"])
    print("unfinished:", fit["unfinished"])
    a46_tables.main(interim=fit)
    a46_figs.main(interim=fit)


if __name__ == "__main__":
    main()
