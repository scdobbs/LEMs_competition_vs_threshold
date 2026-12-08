#!/usr/bin/env python3
"""Addendum 34 scorecard (a34c-6): the channel-head F score of every scorecard row that can be scored, and a check of the AD
surface at the field's K and D. Stored surfaces only; no solve; 2 CPUs.

Rules, fixed here before any result was looked at:
  - Hit rate and accuracy are exactly those of the a33b hit-rate test (a33b_hitrate.rates): the hit rate is the share of the 67
    mapped heads with one of the surface's heads within X m; the accuracy is the share of the surface's heads inside the M&D study
    area that are within X m of a mapped head; X = 50 m (primary), 25 and 100 m (sensitivities); the distance is Addendum 33's
    flow-path distance on the lidar's 1 m D8.
  - F = 2 x hit x accuracy / (hit + accuracy); 0 where both are 0.
  - F / real: F divided by the F of the real landscape under the same head rule (a33_common.REF): the area x slope2 rule at
    876 m2 for the area x slope2 rows, the incision-to-diffusion rule calibrated at the mapped heads for the AD rows under
    that rule (25th and 75th percentile rows against the real landscape at the same percentile). The share-of-uplift rule has no
    real-landscape counterpart; as in Addendum 33 it is set against the real landscape under area x slope2.
  - Rows already scored in Addendum 33 are read from its stored distance matrices and its hit rates are reproduced first.
  - New here: the AD surface at K0 and Heimsath's D/U (Addendum 25 AD_f35_25: U 35 m/Myr, D 0.0025, K0 = 35 / k_s), under the
    same three AD rules as the fitted AD surface in Addendum 33: the incision-to-diffusion rule with the calibration scaled by
    its own K / D (R_cal x (K / D) / (K_1 / D_1)), the share-of-uplift rule (K A^m S >= half of U, with its own K and U) and the
    area x slope2 rule at 876 m2. The code path is a33_heads.py's, called on this surface.
  - A split-model surface that was solved on the lidar's channel network is not scored (the directive): it is listed with its
    network. Only the self-consistent surfaces (linear: Addendum 28; nonlinear: Addendum 32, minimum-area rule) carry their own
    network, and those were run at K0 and D = 0.0025 at 65 m/Myr, not at the scorecards' parameters.
Also: the AD field-value surface against the lidar at the fixed (outlet) cells, and its elevation range and relief.
Writes <A34C run>/heads/{table.json, table.md, ad_field_check.json}.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("A33_RUN", "20261207T181354Z_a33_ttv_ad_heads_all_heads")
import a34_common  # noqa: E402,F401  (sets the earlier run-id defaults)
from a23_common import M, dump, json_ready, load_json, slurm_record  # noqa: E402
from a23_common import out_path as a23_out  # noqa: E402
from a24_common import load_box  # noqa: E402
from a25_common import out_path as a25_out  # noqa: E402
from a27_common import md_products  # noqa: E402
from a27_heads import box_origin, mask_from_surface  # noqa: E402
from a28_bracket import receiver_rc  # noqa: E402
from a28_common import AD_SHARE, B_STAR, c_star  # noqa: E402
from a29_hollow import load_a28_field  # noqa: E402
from a33_common import PLAIN, REF, FlowDistance, channel_tops, ratio_products, seeds_and_mask  # noqa: E402
from a33_common import out_path as a33_out  # noqa: E402
from a33b_hitrate import N_MAPPED, rates  # noqa: E402
from a34c_measure import run_dir  # noqa: E402

B = B_STAR
STORED = ["OBS", "OBS453", "OBSR", "OBSR25", "OBSR75", "AD1", "ADR", "ADR25", "ADR75", "ADAS", "ADAS453", "SCF", "NL1", "NLS"] + [f"{p}_dx{dx}" for dx in (2, 4, 8) for p in ("AD1", "ADR", "ADR25", "ADR75")]
NEW = {"ADF_R": ("AD model at K₀ and Heimsath's D/U, incision-to-diffusion rule (calibrated with its own K and D)", "OBSR"),
       "ADF_R25": ("AD model at K₀ and Heimsath's D/U, incision-to-diffusion rule at the heads' 25th percentile", "OBSR25"),
       "ADF_R75": ("AD model at K₀ and Heimsath's D/U, incision-to-diffusion rule at the heads' 75th percentile", "OBSR75"),
       "ADF_1": ("AD model at K₀ and Heimsath's D/U, share-of-uplift rule (incision at least half of uplift)", "OBS"),
       "ADF_AS": ("AD model at K₀ and Heimsath's D/U, area × slope² rule at 876 m²", "OBS")}
NETWORK = {"SCF": "its own (self-consistent, Addendum 28)", "NLS": "its own (Addendum 32, minimum-area rule)", "NL1": "the lidar's (one pass; head rule applied to the surface)"}


def fscore(hit: float, acc: float) -> float:
    return 0.0 if hit + acc == 0 else 2.0 * hit * acc / (hit + acc)


def main() -> None:
    t0 = time.time()
    os.makedirs(os.path.join(run_dir(), "heads"), exist_ok=True)
    slurm_record(os.path.join(run_dir(), "heads"))
    print("ESTIMATE a34c_heads: the Addendum 33 head rules on one more surface and its flow-path distances (Addendum 33 did nine surfaces in 76 s): about 2 min on 2 CPUs.", flush=True)
    dom = load_box()
    ny, nx = dom["shape"]
    C = c_star()
    poly = dom["poly"] & dom["domain"]
    fr0, fc0 = box_origin(dom)
    off_r, off_c = (-fr0) % B, (-fc0) % B
    f, _fz = load_a28_field()
    mapped = f.head_cell_row.to_numpy(dtype=np.int64) * nx + f.head_cell_col.to_numpy(dtype=np.int64)
    assert mapped.size == N_MAPPED

    # ---- the stored rows
    hr = load_json(a33_out("hitrate", "table.json"))["rows"]
    rows: dict[str, dict[str, Any]] = {}
    for code in STORED:
        Dm = np.load(a33_out("heads", f"dist_{code}.npy")).astype(float)
        q = rates(Dm)
        if code in hr:
            assert q == hr[code]["rates"], f"{code}: the stored a33b rates are not reproduced"
        rows[code] = {"name": PLAIN[code], "n_heads": int(Dm.shape[0]), "rates": q, "ref": REF.get(code), "source": "Addendum 33 stored distances"}

    # ---- the AD surface at the field values
    rec = load_json(a25_out("fits", "AD_field.json"))["runs"]["AD_f35_25"]
    Kf, Df, Uf = float(rec["K0"]), float(rec["D"]), float(rec["U"])
    Z = np.load(a25_out("fits", "AD_field_surfaces.npz"))["AD_f35_25"].astype(float)
    rules = load_json(a33_out("heads", "rules.json"))
    ad1 = load_json(a23_out("fits", "AD.json"))["optimum_poly"]
    scale = (Kf / Df) / (float(ad1["K"]) / float(ad1["D"]))
    P = md_products(np.where(dom["domain"], Z, np.nan)[off_r:, off_c:], B)
    Q = ratio_products(P, B, Kf, Df)
    nets: dict[str, dict[str, Any]] = {}
    for code, p in (("ADF_R", "p50"), ("ADF_R25", "p25"), ("ADF_R75", "p75")):
        thr = float(rules["percentiles"][p]) * scale
        res = seeds_and_mask(Q["MR"], Q["MRdon"], thr, dom, B, off_r, off_c)
        nets[code] = {"mask": res["mask"], "seeds": res["seed_rows"] * nx + res["seed_cols"], "threshold": thr}
    res = mask_from_surface(Z, dom, B, C)
    nets["ADF_AS"] = {"mask": res["mask"], "seeds": res["seed_rows"] * nx + res["seed_cols"], "threshold": C}
    # share of uplift, as a28_bracket.ad_fields: E = K A^m S along the lidar's 1 m D8, with this surface's K and U
    nr, nc, good = receiver_rc(dom["FD"])
    rr, cc = np.indices(dom["shape"])
    ok = good & dom["domain"]
    S = np.full(dom["shape"], np.nan)
    S[ok] = (Z[ok] - Z[nr[ok], nc[ok]]) / np.hypot(nr - rr, nc - cc)[ok]
    with np.errstate(invalid="ignore"):
        E = np.nan_to_num(Kf * np.power(dom["A"], M) * S, nan=-np.inf)
    m1 = E >= AD_SHARE * Uf
    nets["ADF_1"] = {"mask": m1, "seeds": channel_tops(m1, dom), "threshold": AD_SHARE, "share_of_domain_cells": float(m1[dom["domain"]].mean())}
    print(f"AD at the field values: K {Kf:.4g}, D {Df:.4g}, U {Uf:.3g}; R calibration scale {scale:.4g}; share-of-uplift cells {nets['ADF_1']['share_of_domain_cells']:.3f} of the domain [{time.time() - t0:.0f} s]", flush=True)
    fd = FlowDistance(dom, mapped)
    for code, q in nets.items():
        hs = np.asarray(q["seeds"], dtype=np.int64)
        hs_in = hs[poly.ravel()[hs]]
        Dm = fd.matrix(hs_in).astype(np.float32).astype(float)
        np.save(os.path.join(run_dir(), "heads", f"dist_{code}.npy"), Dm.astype(np.float32))
        rows[code] = {"name": NEW[code][0], "n_heads": int(hs_in.size), "n_heads_all": int(hs.size), "n_channel_cells": int(q["mask"].sum()), "threshold": q["threshold"], "rates": rates(Dm), "ref": NEW[code][1],
                      "source": "new: Addendum 25 AD_f35_25 through the Addendum 33 rules"}
        print(f"{code}: {hs_in.size} heads inside the study area, {int(q['mask'].sum()):,} channel cells [{time.time() - t0:.0f} s]", flush=True)

    # ---- F and F / real
    for _code, r in rows.items():
        for q in r["rates"].values():
            q["F"] = fscore(q["hit_rate"], q["accuracy"])
    for code, r in rows.items():
        ref = r["ref"]
        for x, q in r["rates"].items():
            fr = rows[ref]["rates"][x]["F"] if ref else (q["F"] if code == "OBS" else None)
            q["F_over_real"] = None if fr is None else (q["F"] / fr if fr > 0 else None)
            q["F_real"] = fr
        r["network"] = NETWORK.get(code, "does not apply (head rule on the surface)" if not code.startswith("OBS") else "the lidar itself")
    order = ["OBS", "OBSR", "ADF_R", "ADF_1", "ADF_AS", "ADF_R25", "ADF_R75", "ADR", "AD1", "ADAS", "ADR25", "ADR75", "ADR_dx8", "AD1_dx8", "ADR25_dx8", "ADR75_dx8", "ADR_dx2", "AD1_dx2", "ADR_dx4", "AD1_dx4",
             "SCF", "NLS", "NL1", "OBS453", "OBSR25", "OBSR75", "ADAS453", "ADR25_dx2", "ADR75_dx2", "ADR25_dx4", "ADR75_dx4"]
    assert sorted(order) == sorted(rows), sorted(set(rows) ^ set(order))
    md = ["| surface and head rule | heads inside the study area | hit rate at 50 m (of 67) | accuracy at 50 m | F at 50 m | real landscape under the same rule | F ÷ real at 50 m | F ÷ real at 25 m | F ÷ real at 100 m | network |",
          "|---|---|---|---|---|---|---|---|---|---|"]

    def fr(v: float | None) -> str:
        return "none" if v is None else f"{v:.2f}"

    for code in order:
        r = rows[code]
        q = r["rates"]
        md.append(f"| {r['name']} | {r['n_heads']:,} | {q['50']['hit_rate']:.2f} ({q['50']['mapped_hit']}) | {q['50']['accuracy']:.2f} ({q['50']['heads_within']:,}) | {q['50']['F']:.3f} | "
                  f"{PLAIN[r['ref']] if r['ref'] else 'itself'} (F {fr(q['50']['F_real'])}) | {fr(q['50']['F_over_real'])} | {fr(q['25']['F_over_real'])} | {fr(q['100']['F_over_real'])} | {r['network']} |")
    open(os.path.join(run_dir(), "heads", "table.md"), "w").write("\n".join(md) + "\n")
    dump(json_ready({"X_primary": 50.0, "n_mapped": N_MAPPED, "order": order, "rows": rows, "ad_field": {"K": Kf, "D": Df, "U": Uf, "R_scale": scale, "R_cal_1m": rules["R_cal"]}}), os.path.join(run_dir(), "heads", "table.json"))
    print("\n".join(md), flush=True)

    # ---- the AD surface at the field values: base level, boundaries, range
    out = dom["outlets"] & dom["domain"]
    dmn = dom["domain"]
    chk: dict[str, Any] = {"n_outlet_cells": int(out.sum()), "n_domain_cells": int(dmn.sum()), "n_missing_in_domain": int((~np.isfinite(Z) & dmn).sum()), "n_defined_outside_domain": int((np.isfinite(Z) & ~dmn).sum()),
                           "recorded_mse_poly_m2": rec["mse_poly"], "surfaces": {}}
    others = {"lidar": dom["Z"], "AD at the field values (AD_f35_25)": Z, "AD at D 0.0025 and 65 m/Myr (AD_f65_25)": np.load(a25_out("fits", "AD_field_surfaces.npz"))["AD_f65_25"].astype(float),
              "AD fitted at 1 m": np.load(a23_out("fits", "AD_surfaces.npz"))["AD"].astype(float), "Linear split at the field values (SP_f35_25)": np.load(a25_out("fits", "split_field_surfaces.npz"))["SP_f35_25"].astype(float)}
    for name, Zs in others.items():
        d = Zs[out] - dom["Z"][out]
        zi = Zs[dmn]
        zp = Zs[poly]
        chk["surfaces"][name] = {"max_abs_difference_from_lidar_at_outlets_m": float(np.nanmax(np.abs(d))), "outlet_elevation_min_m": float(np.nanmin(Zs[out])), "outlet_elevation_max_m": float(np.nanmax(Zs[out])),
                                 "domain_min_m": float(np.nanmin(zi)), "domain_max_m": float(np.nanmax(zi)), "domain_relief_m": float(np.nanmax(zi) - np.nanmin(zi)),
                                 "study_area_min_m": float(np.nanmin(zp)), "study_area_max_m": float(np.nanmax(zp)), "study_area_relief_m": float(np.nanmax(zp) - np.nanmin(zp)),
                                 "same_defined_cells_as_lidar": bool(np.array_equal(np.isfinite(Zs) & dmn, np.isfinite(dom["Z"]) & dmn))}
        print(name, chk["surfaces"][name], flush=True)
    # where the outlets are, and how far the highest point is from the nearest outlet
    from scipy.ndimage import distance_transform_edt
    dist_out = distance_transform_edt(~out)
    top = np.unravel_index(int(np.nanargmax(np.where(dmn, Z, -np.inf))), Z.shape)
    chk["highest_cell"] = {"row": int(top[0]), "col": int(top[1]), "elevation_m": float(Z[top]), "distance_to_nearest_outlet_m": float(dist_out[top]), "lidar_elevation_there_m": float(dom["Z"][top])}
    chk["furthest_domain_cell_from_an_outlet_m"] = float(dist_out[dmn].max())
    dump(json_ready(chk), os.path.join(run_dir(), "heads", "ad_field_check.json"))
    print(chk["highest_cell"], chk["furthest_domain_cell_from_an_outlet_m"], flush=True)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
