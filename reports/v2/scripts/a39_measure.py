#!/usr/bin/env python3
"""Addendum 39, Part 1, item 3: the Addendum 38 Part B measures on the nonlinear split surfaces at the second S_c.

`a38_measure.main` is run unchanged, by import, with three things redirected from this script:
  - its `surfaces` returns the lidar and the Addendum 39 surfaces (NLS0: pass 0, the lidar's network; NLS: the scored pass);
  - its `out_path` writes "partb" under <A39 run>/ (everything else, the Addendum 38 set-up, is read from <A38 run>/);
  - two names are added to its NAMES table (in memory only).
So every measure (channel steepness, hillslope gradient, crest curvature, relief, slope against area and its factors) is the
Addendum 38 code. Afterwards the lidar's row and slope-area bins are checked against the stored Addendum 38 ones (they must be
identical), so the new rows can be read beside the stored linear and nonlinear rows.
Outputs <A39 run>/partb/<site>/{measures.json, sa.json, hist.npz, check.json}.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a38_measure  # noqa: E402
from a38_common import SITES, dump, json_ready, load_json  # noqa: E402
from a38_common import out_path as a38_out  # noqa: E402
from a39_common import NAME, SC_NEW, out_path  # noqa: E402


def pa(site: str, *parts: str) -> str:
    return out_path("parta", site, *parts)


def surfaces(site: str, dom: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    Zs: dict[str, np.ndarray] = {"LID": dom["Z"]}
    info: dict[str, Any] = {}
    r = load_json(pa(site, f"{NAME}.json"))
    info[NAME] = r
    done = [q["pass"] for q in r["passes"] if "mse_study_area" in q]
    if 0 in done:
        Zs[f"{NAME}0"] = np.load(pa(site, f"{NAME}_it0.npy")).astype(float)
    if r.get("scored_pass") is not None and r["scored_pass"] in done:      # as a38_measure.surfaces; a run that is not settled or a cycle is flagged in its record
        Zs[NAME] = np.load(pa(site, f"{NAME}_it{r['scored_pass']}.npy")).astype(float)
    return Zs, info


def out_redirect(*parts: str) -> str:
    return out_path(*parts) if parts and parts[0] == "partb" else a38_out(*parts)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--site", required=True, choices=list(SITES))
    a = p.parse_args()
    site = a.site
    t0 = time.time()
    if not os.path.exists(pa(site, f"{NAME}.json")):
        print(f"{site}: no {NAME}.json; nothing to measure", flush=True)
        return
    a38_measure.surfaces = surfaces
    a38_measure.out_path = out_redirect
    a38_measure.NAMES[f"{NAME}0"] = f"Nonlinear split model at S_c {SC_NEW[site]} (Addendum 39 test), lidar's network (pass 0)"
    a38_measure.NAMES[NAME] = f"Nonlinear split model at S_c {SC_NEW[site]} (Addendum 39 test), own network"
    sys.argv = [sys.argv[0], "--site", site]
    a38_measure.main()
    # ---- the lidar must come out as stored in Addendum 38
    M39, M38 = load_json(out_path("partb", site, "measures.json")), load_json(a38_out("partb", site, "measures.json"))
    S39, S38 = load_json(out_path("partb", site, "sa.json")), load_json(a38_out("partb", site, "sa.json"))
    bad = [k for k, v in M38["rows"]["LID"].items() if M39["rows"]["LID"][k] != v]
    bins_same = all(S39["versions"][v]["per_surface"]["LID"]["bins"] == S38["versions"][v]["per_surface"]["LID"]["bins"] for v in ("1m", "2m"))
    chk = {"lidar_row_identical_to_a38": not bad, "lidar_row_keys_that_differ": bad, "lidar_slope_area_bins_identical_to_a38": bool(bins_same), "surfaces_measured": list(M39["rows"])}
    dump(json_ready(chk), out_path("partb", site, "check.json"))
    print(site, "check", chk, f"[{time.time() - t0:.0f} s]", flush=True)
    assert not bad and bins_same, chk


if __name__ == "__main__":
    main()
