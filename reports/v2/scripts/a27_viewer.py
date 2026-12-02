#!/usr/bin/env python3
"""Addendum 27, directive 5.4: the Addendum 24 viewer rebuilt as reports/v2/viewer/a27_ttv_heads.html with one layer per model (each
model's channel start on each hollow axis, one marker shape per model) and the hollow axes as a thin line. Self-contained, <= 12 MB,
the built-in check (the Addendum 23 row 86 / 18 / 68) unchanged. The M&D auto-traced channel layer and its channel-head layer of the
Addendum 24 viewer are NOT embedded (barred by the Addendum 27 directive, section 0.2); the study-area polygon stays.
Page logic: reports/v2/viewer/a27_page.js (a24_page.js plus the new layers) and a24_core.js (unchanged).
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a27_common  # noqa: E402,F401  (sets the run-id defaults)
from a24_common import BASE_KEY, THRESHOLD_FIELD, VIEWER_DIR, dump, load_box, load_json, variant_list, xy_to_index  # noqa: E402
from a24_common import out_path as a24_out  # noqa: E402
from a24_viewer import (  # noqa: E402
    EXPECTED,
    HTML,
    SIZE_CAP,
    T_PRIMARY_M,
    b64,
    check_float32,
    hillshade_data_uri,
    outline_polylines,
    variant_payload,
)
from a27_common import out_path  # noqa: E402

VIEWER_HTML27 = os.path.join(VIEWER_DIR, "a27_ttv_heads.html")
SIZE_TARGET27 = int(11.5 * 1024 * 1024)
MODELS = [("AD", "AD model, fitted (1 m)", "#d95f02", "square"), ("SC", "Split model, self-consistent", "#1f78b4", "circle"),
          ("PF_C", "Split model as fitted (channels copied from the lidar; reference)", "#7fb3d9", "hex"), ("NL1", "Nonlinear split model, one pass", "#1b7837", "diamond"),
          ("AD_dx2", "AD model fitted at 2 m", "#e08a3c", "down"), ("AD_dx4", "AD model fitted at 4 m", "#e8a96b", "down"), ("AD_dx8", "AD model fitted at 8 m", "#f0c9a0", "down"),
          ("obs12", "Real landscape, 12 m method at 876 m² (reference)", "#6a3d9a", "plus"), ("obs_rule", "Real landscape through the same rule (reference, added)", "#555555", "plus")]
DEFAULT_ON = {"AD", "SC"}


def main() -> None:
    t0 = time.time()
    dom = load_box()
    pa = load_json(a24_out("parta", "parta.json"))
    ge = load_json(a24_out("georef", "georef.json"))
    va = load_json(a24_out("variants", "variants.json"))
    gz = np.load(a24_out("georef", "georef.npz"))
    st = load_json(out_path("heads", "starts.json"))
    df = pd.read_parquet(out_path("heads", "per_pick.parquet"))
    az = np.load(out_path("heads", "axes.npz"))
    pk = dom["picks"]
    ids = pk["id"]
    Z, x0, y1 = dom["Z"], dom["x0"], dom["y1"]
    ny, nx = Z.shape
    chk = check_float32(BASE_KEY, dom, float(THRESHOLD_FIELD), EXPECTED)
    assert chk["pass"], chk
    per = {q["pick_id"]: q for q in pa["per_pick"]}
    sh_r, sh_c = gz["shifted_row"], gz["shifted_col"]
    picks = []
    for i, pid in enumerate(ids.tolist()):
        q = per[pid]
        picks.append({"id": pid, "x": q["x"], "y": q["y"], "row": q["row"], "col": q["col"], "tile": q["tile"], "T12": q["T12_cross"], "A12": q["A12_at_T"], "T12_cell": q["T12_cell"], "M12_cell": q["M12_cell"],
                      "A12_cell": q["A12_cell"], "T1m_mfd": q["T1m_mfd"], "T1m_d8s3": q["T1m_d8s3"], "T1m_d8s6": q["T1m_d8s6"], "lateral2000": q["lateral_2000_m"], "lateral1000": q["lateral_1000_m"],
                      "wrong": q["wrong_hollow"], "median_sep": q["median_sep_100m_m"], "end_sep": q["end_sep_m"], "snapped": q["snapped"], "snap_move": q["snap_move_m"], "snapped_row": q["snapped_row"],
                      "snapped_col": q["snapped_col"], "shifted_row": float(sh_r[i]), "shifted_col": float(sh_c[i]), "signed_field": q["signed_field_m"], "signed_self": q["signed_self_m"],
                      "predicted_field": q["predicted_field_m"], "predicted_self": q["predicted_self_m"], "L_divide": q["L_divide_m"]})
    poly_xy = np.array(ge["polygon_vertices_xy"])
    pr_, pc_ = xy_to_index(poly_xy[:, 0], poly_xy[:, 1], x0, y1)
    roads = np.stack(np.nonzero(dom["road_dist"] <= 0.5), axis=1).astype(np.uint16).ravel()
    axes = np.stack([gz["axis_rows"], gz["axis_cols"]], axis=1).astype(np.uint16).ravel()
    layers = {"md_channels": b64(np.zeros(0, dtype=np.float32)), "md_polygon": [[round(float(a), 1), round(float(b), 1)] for a, b in zip(pr_, pc_, strict=True)],
              "domain_outline": outline_polylines(dom["domain"], 4), "roads": b64(roads), "axes": b64(axes), "md_heads": []}
    # Addendum 27 layers
    present = [m for m in MODELS if m[0] in st["models"]]
    a27: dict[str, Any] = {"models": [{"key": k, "label": lab, "colour": c, "shape": s} for k, lab, c, s in present], "axes": {}, "starts": {}}
    for pid in ids.tolist():
        cells = az[f"cells_{pid}"]
        sel = np.unique(np.concatenate([np.arange(0, cells.shape[0], 3), [cells.shape[0] - 1]]))
        a27["axes"][str(pid)] = cells[sel].astype(int).ravel().tolist()
    for k, _lab, _c, _s in present:
        g = df[df.model == k]
        a27["starts"][k] = [[int(r.pick_id), int(r.row), int(r.col), None if not np.isfinite(r.signed_m) else round(float(r.signed_m), 1), bool(r.at_divide),
                             None if not np.isfinite(r.T_start) else round(float(r.T_start), 1)] for r in g.itertuples()]
    best_key = va["best_by_pooled_found"]["key"]
    vl = {v["key"]: v for v in variant_list()}
    order = [BASE_KEY] + ([best_key] if best_key != BASE_KEY else [])
    for b in (12, 18, 9, 6):
        for v in variant_list():
            if v["b"] == b and v["key"] not in order:
                order.append(v["key"])
    core = open(os.path.join(VIEWER_DIR, "a24_core.js")).read()
    page = open(os.path.join(VIEWER_DIR, "a27_page.js")).read()
    hs_uri, hs_bytes = hillshade_data_uri(Z, 1)
    fixed = len(core) + len(page) + len(json.dumps(picks)) + len(json.dumps(layers)) + len(json.dumps(a27)) + 30000
    variants: dict[str, Any] = {}
    included: list[str] = []
    sizes: dict[str, int] = {}
    total = fixed + len(hs_uri)
    for key in order:
        payload, size = variant_payload(key, ids, vl[key]["plain"])
        if total + size > SIZE_TARGET27 and key not in (BASE_KEY, best_key):
            continue
        variants[key] = payload
        included.append(key)
        sizes[key] = size
        total += size
    meta = {"x0": x0, "y1": y1, "ny": ny, "nx": nx, "hs_step": 1, "C_field": float(THRESHOLD_FIELD), "C_self": pa["thresholds"]["self"], "tol_default": int(T_PRIMARY_M), "a23_expected": EXPECTED,
            "base_key": BASE_KEY, "best_key": best_key, "variant_keys": included, "built": time.strftime("%Y-%m-%d %H:%M PST", time.localtime()), "n_variants_total": 32, "epsg": 6339, "block_m": 12,
            "notes": ["Hillshade: the 1 m lidar of the domain box, lit from the north-west (azimuth 315°, altitude 45°).",
                      f"Addendum 27 layers: the 64 hollow axes (the 1 m D8 path through each mapped head on the lidar smoothed at 6 m, from the divide to 300 m below the head) and, along each axis, the "
                      f"first place where each model's channel condition holds and keeps holding for 5 m (lateral tolerance {st['r_tol_m']:g} m). Chosen grid scale {st['b_star']} m, head statistic "
                      f"{st['C_star']:,.0f} m². The AD model's condition is K A^m S ≥ 0.5 U.",
                      "The channel layer auto-traced from the scanned M&D map, shown in the Addendum 24 viewer, is not embedded here (it mixes contours with channels). The study-area outline is M&D's.",
                      f"{len(included)} of the 32 coarse-method variants of Addendum 24 are embedded; positions are 1 m cells of the box (origin 539160 E, 4191578 N, EPSG:6339)."]}
    data = {"meta": meta, "hillshade": hs_uri, "picks": picks, "variants": variants, "layers": layers, "a27": a27}

    def no_nan(o):
        if isinstance(o, float):
            return o if np.isfinite(o) else None
        if isinstance(o, dict):
            return {k: no_nan(v) for k, v in o.items()}
        if isinstance(o, list):
            return [no_nan(v) for v in o]
        return o

    html = HTML
    md_line = [ln for ln in html.splitlines() if 'data-layer="md"' in ln]
    assert len(md_line) == 1
    new_lines = ['  <label><input type="checkbox" class="layer" data-layer="a27_axes" checked><span class="sw" style="background:#ffe14d"></span>Hollow axes (Addendum 27): divide to 300 m below each mapped head</label>']
    shape_word = {"square": "square", "circle": "circle", "hex": "hexagon", "diamond": "diamond", "down": "down-pointing triangle", "plus": "plus sign"}
    for k, lab, c, s in present:
        new_lines.append(f'  <label><input type="checkbox" class="layer" data-layer="a27_{k}"{" checked" if k in DEFAULT_ON else ""}><span class="sw" style="background:{c}"></span>Channel start: {lab} ({shape_word[s]})</label>')
    html = html.replace(md_line[0], "\n".join(new_lines))
    for cb in ("heads", "cross", "flow"):                                        # the Addendum 24 layers start switched off, so the new ones read clearly
        html = html.replace(f'data-layer="{cb}" checked', f'data-layer="{cb}"')
    sub_old = html[html.index('<div class="sub">'):html.index('<div id="check">')]
    sub_new = ('<div class="sub">Where does each model start its channels? Steve\'s mapped heads (orange triangles) on the 1 m lidar, the hollow axis through each (yellow), and along it each model\'s channel '
               'start (one marker shape per model; tick the layers below). The Addendum 24 layers (the 12 m method\'s heads, crossings and flow lines, recomputed in the page) are still here, switched off '
               'at the start. Pan by dragging, zoom with the wheel or the buttons, click a head for its details (including each model\'s signed distance), click a table row to centre on it.</div>\n')
    html = html.replace(sub_old, sub_new)
    data_json = json.dumps(no_nan(data), separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    html = html.replace("__CORE__", core).replace("__PAGE__", page).replace("__DATA__", data_json).replace("__TITLE__", "Tennessee Valley: where each model starts its channels, beside the mapped heads (Addendum 27)")
    html = html.replace("from the Addendum 24 run", "from the Addendum 24 and 27 runs")
    with open(VIEWER_HTML27, "w") as f:
        f.write(html)
    size = os.path.getsize(VIEWER_HTML27)
    print(f"wrote {VIEWER_HTML27}: {size:,} bytes ({size / 1e6:.2f} MB; cap {SIZE_CAP / 1e6:.2f} MB); variants {len(included)}; models {[m[0] for m in present]} [{time.time() - t0:.0f} s]", flush=True)
    assert size <= SIZE_CAP, size
    assert "md1989" not in html and '"md_heads":[]' in html
    dump({"size_bytes": size, "hillshade_jpeg_bytes": hs_bytes, "variants_included": included, "float32_check": chk, "models": [m[0] for m in present],
          "n_starts": {k: int(sum(1 for q in a27["starts"][k] if q[1] >= 0)) for k in a27["starts"]}, "n_axes": len(a27["axes"]), "md_traced_layers_embedded": False}, out_path("viewer", "build.json"))


if __name__ == "__main__":
    main()
