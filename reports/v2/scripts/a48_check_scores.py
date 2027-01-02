#!/usr/bin/env python3
"""Addendum 48: a check of a48_fit.py's two scores against Addendum 46's own code on one Tennessee Valley 4 m surface
(a46_fit.measure_surface: "mse" is all elevations, "mse_second" is the local misfit at 50 m). Writes <run>/fit/check_scores.json."""
import numpy as np

import a48_common as c
import a48_fit as f48
from a48_common import dump, out_path


def main() -> None:
    import a46_fit as f46
    from a34b_measure import hillslope_set
    S = c.load_site("TTV")
    G = S["G"]
    dom1 = S["dom1"]
    hs = hillslope_set(dom1)
    L46 = f46.lidar_products(G, dom1, hs)
    L48 = f48.lidar_products(S, "TTV")
    out = {}
    for t in (440.0, 950.0, 4400.0):
        Z = np.load(c.surface_path("TTV", t))["Z"]
        a, b = f46.measure_surface(Z, G, L46, dom1, hs), f48.measure_surface(Z, S, L48)
        out[f"{t:g}"] = {"all_a46": a["mse"], "all_a48": b["mse_all"], "local_a46": a["mse_second"], "local_a48": b["mse_s50"], "gradient_ratio_a46_scorecard": a["gradient_ratio"], "gradient_ratio_a48": b["gradient_ratio"]}
        assert abs(a["mse"] / b["mse_all"] - 1) < 1e-9 and abs(a["mse_second"] / b["mse_s50"] - 1) < 1e-9, out
        print(t, out[f"{t:g}"], flush=True)
    dump(out | {"passes": True, "time": c.stamp()}, out_path("fit", "check_scores.json"))


if __name__ == "__main__":
    main()
