#!/usr/bin/env python3
"""Addendum 24, decision 2.7: build the self-contained viewer `reports/v2/viewer/a24_ttv_heads.html` from the Part A and B
outputs. Inline JavaScript (a24_core.js, a24_page.js) and CSS; the hillshade as a data: URI (1 m, or 2 m if the file would
exceed the size cap); the coarse arrays (receiver index, T, M, A, inside mask) base64-encoded per variant; every vector
layer in 1 m index coordinates of the domain box. Asserts the Addendum 23 Appendix H row (86 / 18 / 68) from the embedded
float32 arrays before writing. Also writes <run>/viewer/viewer_check.json for the Node check (a24_node_check.js).
usage: a24_viewer.py
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a24_common import (  # noqa: E402
    BASE_KEY,
    BLOCK_M,
    T_PRIMARY_M,
    THRESHOLD_FIELD,
    VIEWER_DIR,
    VIEWER_HTML,
    criterion_sets,
    dump,
    hillshade,
    load_box,
    load_json,
    match_summary,
    out_path,
    variant_list,
    xy_to_index,
)

SIZE_CAP = 12 * 1024 * 1024
SIZE_TARGET = int(11.6 * 1024 * 1024)
EXPECTED = [86, 18, 68]


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def hillshade_data_uri(Z: np.ndarray, step: int) -> tuple[str, int]:
    from PIL import Image
    Zs = Z[::step, ::step] if step > 1 else Z
    hs = hillshade(Zs, float(step))
    img = (np.clip(np.nan_to_num(hs, nan=1.0), 0, 1) * 255).astype(np.uint8)
    im = Image.fromarray(img, mode="L")
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=78, optimize=True)
    b = buf.getvalue()
    return "data:image/jpeg;base64," + base64.b64encode(b).decode("ascii"), len(b)


def outline_polylines(mask: np.ndarray, every: int = 3) -> list[list[list[float]]]:
    import contourpy
    cg = contourpy.contour_generator(z=mask.astype(float), line_type="Separate")
    out = []
    for line in cg.lines(0.5):
        pts = np.asarray(line)
        if pts.shape[0] < 3:
            continue
        pts = pts[::every]
        out.append([[round(float(y), 1), round(float(x), 1)] for x, y in pts])      # contour gives (x=col, y=row)
    return out


def variant_payload(key: str, pick_ids: np.ndarray, plain: str) -> tuple[dict[str, Any], int]:
    z = np.load(out_path("variants", f"{key}.npz"))
    meta = z["meta"]
    b, off, dinf = int(meta[0]), int(meta[1]), int(meta[2])
    M32 = z["M"].astype(np.float32)
    prof = {}
    for i in pick_ids.tolist():
        cells = z[f"prof_{i}_cells"]
        dist = z[f"prof_{i}_dist"]
        Tp = z["T"][cells[:, 0], cells[:, 1]]
        Mp = z["M"][cells[:, 0], cells[:, 1]]
        prof[str(i)] = {"cells": cells.tolist(), "dist": [round(float(d), 1) for d in dist], "ipick": int(z[f"prof_{i}_ipick"][0]),
                        "T": [None if not np.isfinite(q) else round(float(q), 2) for q in Tp], "M": [None if not np.isfinite(q) else round(float(q), 2) for q in Mp]}
    payload = {"b": b, "off": off, "routing": "dinf" if dinf else "d8", "plain": plain, "nbr": int(z["T"].shape[0]), "nbc": int(z["T"].shape[1]),
               "recv": b64(z["recv"].astype(np.int32)), "T": b64(z["T"].astype(np.float32)), "M": b64(M32), "M_kind": "f32", "A": b64(z["A"].astype(np.float32)),
               "inside_bits": b64(np.packbits(z["inside"].ravel())), "C_self": float(np.nanmedian(z["pick_T"])), "pickRC": np.stack([z["pick_R"], z["pick_C"]], axis=1).tolist(),
               "pickT": [None if not np.isfinite(q) else round(float(q), 2) for q in z["pick_T"]], "pickA": [None if not np.isfinite(q) else round(float(q), 1) for q in z["pick_A"]], "prof": prof}
    size = len(json.dumps(payload))
    return payload, size


def check_float32(key: str, dom: dict[str, Any], C: float, expected: list[int] | None) -> dict[str, Any]:
    """Heads and matching from the float32 arrays exactly as the page will compute them."""
    z = np.load(out_path("variants", f"{key}.npz"))
    M32 = z["M"].astype(np.float32).astype(np.float64)
    recv = z["recv"]
    n = M32.size
    Mdon = np.full(n, -np.inf)
    Mf = M32.ravel()
    src = np.nonzero((recv >= 0) & np.isfinite(Mf))[0]
    np.maximum.at(Mdon, recv[src], Mf[src])
    _ch, hd = criterion_sets(M32, Mdon.reshape(M32.shape), C)
    hd &= z["inside"]
    hr, hc = np.nonzero(hd)
    meta = z["meta"]
    b, off = int(meta[0]), int(meta[1])
    heads = np.stack([off + b * hr + b // 2, off + b * hc + b // 2], axis=1).astype(float)
    pk = dom["picks"]
    mapped = np.stack([pk["row"], pk["col"]], axis=1).astype(float)
    mt = match_summary(mapped, heads, T_PRIMARY_M)
    got = [mt["n_model"], mt["n_matched"], mt["n_extra"]]
    return {"C": C, "got": got, "expected": expected, "pass": (got == expected) if expected else None}


def main() -> None:
    t0 = time.time()
    dom = load_box()
    pa = load_json(out_path("parta", "parta.json"))
    ge = load_json(out_path("georef", "georef.json"))
    va = load_json(out_path("variants", "variants.json"))
    gz = np.load(out_path("georef", "georef.npz"))
    pk = dom["picks"]
    ids = pk["id"]
    Z, x0, y1 = dom["Z"], dom["x0"], dom["y1"]
    ny, nx = Z.shape
    # the float32 check of the Appendix H row before anything is written
    chk = check_float32(BASE_KEY, dom, float(THRESHOLD_FIELD), EXPECTED)
    print(f"float32 check at C_F: {chk}", flush=True)
    assert chk["pass"], chk
    chk_self = check_float32(BASE_KEY, dom, pa["thresholds"]["self"], [pa["matching"]["self"]["n_heads"], pa["matching"]["self"]["unsnapped"][f"{T_PRIMARY_M:g}"]["n_matched"], pa["matching"]["self"]["unsnapped"][f"{T_PRIMARY_M:g}"]["n_extra"]])
    print(f"float32 check at C_self: {chk_self}", flush=True)
    assert chk_self["pass"], chk_self

    # picks
    per = {q["pick_id"]: q for q in pa["per_pick"]}
    sh_r, sh_c = gz["shifted_row"], gz["shifted_col"]
    picks = []
    for i, pid in enumerate(ids.tolist()):
        q = per[pid]
        picks.append({"id": pid, "x": q["x"], "y": q["y"], "row": q["row"], "col": q["col"], "tile": q["tile"], "T12": q["T12_cross"], "A12": q["A12_at_T"], "T12_cell": q["T12_cell"], "M12_cell": q["M12_cell"], "A12_cell": q["A12_cell"],
                      "T1m_mfd": q["T1m_mfd"], "T1m_d8s3": q["T1m_d8s3"], "T1m_d8s6": q["T1m_d8s6"], "lateral2000": q["lateral_2000_m"], "lateral1000": q["lateral_1000_m"], "wrong": q["wrong_hollow"], "median_sep": q["median_sep_100m_m"], "end_sep": q["end_sep_m"],
                      "snapped": q["snapped"], "snap_move": q["snap_move_m"], "snapped_row": q["snapped_row"], "snapped_col": q["snapped_col"], "shifted_row": float(sh_r[i]), "shifted_col": float(sh_c[i]),
                      "signed_field": q["signed_field_m"], "signed_self": q["signed_self_m"], "predicted_field": q["predicted_field_m"], "predicted_self": q["predicted_self_m"], "L_divide": q["L_divide_m"]})
    # vector layers
    pl = np.load(out_path("georef", "md_channels_polylines_rc.npy"))
    pl_r = np.round(pl, 1)
    poly_xy = np.array(ge["polygon_vertices_xy"])
    pr_, pc_ = xy_to_index(poly_xy[:, 0], poly_xy[:, 1], x0, y1)
    road_cells = np.nonzero(dom["road_dist"] <= 0.5)
    roads = np.stack(road_cells, axis=1).astype(np.uint16).ravel()
    axes = np.stack([gz["axis_rows"], gz["axis_cols"]], axis=1).astype(np.uint16).ravel()
    layers = {"md_channels": b64(pl_r.astype(np.float32).ravel()), "md_polygon": [[round(float(a), 1), round(float(b), 1)] for a, b in zip(pr_, pc_, strict=True)], "domain_outline": outline_polylines(dom["domain"], 4),
              "roads": b64(roads), "axes": b64(axes), "md_heads": [[round(float(r), 1), round(float(c), 1), int(h), int(k)] for r, c, h, k in zip(gz["md_head_r"], gz["md_head_c"], gz["md_head_id"], gz["md_head_cont"], strict=True)]}
    # variants in priority order: base, best, then 12 m, 18 m, 9 m, 6 m
    best_key = va["best_by_pooled_found"]["key"]
    vl = {v["key"]: v for v in variant_list()}
    order = [BASE_KEY] + ([best_key] if best_key != BASE_KEY else [])
    for b in (12, 18, 9, 6):
        for v in variant_list():
            if v["b"] == b and v["key"] not in order:
                order.append(v["key"])
    core = open(os.path.join(VIEWER_DIR, "a24_core.js")).read()
    page = open(os.path.join(VIEWER_DIR, "a24_page.js")).read()
    hs_uri, hs_bytes = hillshade_data_uri(Z, 1)
    hs_step = 1
    fixed = len(core) + len(page) + len(json.dumps(picks)) + len(json.dumps(layers)) + 20000
    variants: dict[str, Any] = {}
    included: list[str] = []
    sizes: dict[str, int] = {}
    total = fixed + len(hs_uri)
    for key in order:
        payload, size = variant_payload(key, ids, vl[key]["plain"])
        mandatory = key in (BASE_KEY, best_key)
        if total + size > SIZE_TARGET and not mandatory:
            continue
        variants[key] = payload
        included.append(key)
        sizes[key] = size
        total += size
    if total > SIZE_TARGET:
        hs_uri, hs_bytes = hillshade_data_uri(Z, 2)
        hs_step = 2
        total = fixed + len(hs_uri) + sum(sizes.values())
        print(f"1 m hillshade too large for the cap; using the 2 m hillshade ({hs_bytes:,} bytes)", flush=True)
    print(f"variants included {len(included)} of 32: {included}; hillshade {hs_step} m ({hs_bytes:,} bytes JPEG); estimated total {total / 1e6:.1f} MB [{time.time() - t0:.0f} s]", flush=True)
    meta = {"x0": x0, "y1": y1, "ny": ny, "nx": nx, "hs_step": hs_step, "C_field": float(THRESHOLD_FIELD), "C_self": pa["thresholds"]["self"], "tol_default": int(T_PRIMARY_M), "a23_expected": EXPECTED, "base_key": BASE_KEY, "best_key": best_key,
            "variant_keys": included, "built": time.strftime("%Y-%m-%d %H:%M PST", time.localtime()), "n_variants_total": 32, "epsg": 6339, "block_m": BLOCK_M,
            "notes": [f"Hillshade: the {hs_step} m lidar of the domain box, lit from the north-west (azimuth 315°, altitude 45°)." + (" The 1 m hillshade would exceed the 12 MB cap, so the 2 m one is shown." if hs_step == 2 else ""),
                      f"{len(included)} of the 32 variants of section 2.6 are embedded (the base case, the best variant by pooled share found, then every 12 m and 18 m variant that fits under the 12 MB cap); the others are in the report's table.",
                      "Positions follow Addendum 23: a mapped head at its 1 m cell, a coarse head at its cell centre (12 R + 6 for the base case); distances in metres on the 1 m lattice of the box (origin 539160 E, 4191578 N, EPSG:6339)."]}
    data = {"meta": meta, "hillshade": hs_uri, "picks": picks, "variants": variants, "layers": layers}

    def no_nan(o):
        if isinstance(o, float):
            return o if np.isfinite(o) else None
        if isinstance(o, dict):
            return {k: no_nan(v) for k, v in o.items()}
        if isinstance(o, list):
            return [no_nan(v) for v in o]
        return o

    data_json = json.dumps(no_nan(data), separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    html = HTML.replace("__CORE__", core).replace("__PAGE__", page).replace("__DATA__", data_json).replace("__TITLE__", "Tennessee Valley: the mapped channel heads beside the 12 m method's heads (Addendum 24)")
    os.makedirs(VIEWER_DIR, exist_ok=True)
    with open(VIEWER_HTML, "w") as f:
        f.write(html)
    size = os.path.getsize(VIEWER_HTML)
    print(f"wrote {VIEWER_HTML}: {size:,} bytes ({size / 1e6:.2f} MB; cap {SIZE_CAP / 1e6:.0f} MB) [{time.time() - t0:.0f} s]", flush=True)
    assert size <= SIZE_CAP, size
    # the Node check file: the base case arrays and the Python results at several thresholds and tolerances
    checks = []
    for C in (float(THRESHOLD_FIELD), pa["thresholds"]["self"], 300.0, 1500.0, 3000.0):
        for t in (15.0, 25.0, 40.0):
            z = np.load(out_path("variants", f"{BASE_KEY}.npz"))
            M32 = z["M"].astype(np.float32).astype(np.float64)
            recv = z["recv"]
            Mdon = np.full(M32.size, -np.inf)
            Mf = M32.ravel()
            src = np.nonzero((recv >= 0) & np.isfinite(Mf))[0]
            np.maximum.at(Mdon, recv[src], Mf[src])
            _ch, hd = criterion_sets(M32, Mdon.reshape(M32.shape), C)
            hd &= z["inside"]
            hr, hc = np.nonzero(hd)
            heads = np.stack([hr * BLOCK_M + BLOCK_M // 2, hc * BLOCK_M + BLOCK_M // 2], axis=1).astype(float)
            mt = match_summary(np.stack([pk["row"], pk["col"]], axis=1).astype(float), heads, t)
            checks.append({"C": C, "tol": t, "n_heads": mt["n_model"], "n_matched": mt["n_matched"], "n_extra": mt["n_extra"], "total_dist": float(sum(p[2] for p in mt["pairs"]))})
    dump({"base_key": BASE_KEY, "variant": variants[BASE_KEY], "picks": [[p["row"], p["col"]] for p in picks], "checks": checks, "expected_a23": EXPECTED, "C_field": float(THRESHOLD_FIELD)}, out_path("viewer", "viewer_check.json"))
    dump({"size_bytes": size, "hillshade_step_m": hs_step, "hillshade_jpeg_bytes": hs_bytes, "variants_included": included, "variant_sizes": sizes, "float32_check": chk, "float32_check_self": chk_self, "n_md_heads": len(layers["md_heads"]),
          "n_axis_cells": int(axes.size // 2), "n_road_cells": int(roads.size // 2)}, out_path("viewer", "build.json"))
    print(f"viewer build done [{time.time() - t0:.0f} s]", flush=True)


HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  body { font-family: system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; margin: 0; padding: 0 12px 24px 12px; color: #222; background: #fff; }
  h1 { font-size: 18px; margin: 12px 0 4px 0; }
  .sub { font-size: 12px; color: #444; margin-bottom: 8px; }
  #check.ok { color: #1a7f37; font-weight: 600; } #check.bad { color: #b00020; font-weight: 600; }
  #counts { font-size: 13px; margin: 6px 0; padding: 6px 8px; background: #f3f5f7; border-radius: 4px; }
  .controls { display: flex; flex-wrap: wrap; gap: 14px 24px; align-items: flex-start; font-size: 12px; margin: 6px 0 8px 0; }
  .controls > div { display: flex; flex-direction: column; gap: 4px; }
  .controls label { font-weight: 600; }
  .controls input[type=range] { width: 260px; }
  button { font-size: 12px; padding: 3px 8px; cursor: pointer; }
  .layers { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 2px 14px; font-size: 12px; }
  .layers label { font-weight: normal; display: flex; gap: 6px; align-items: baseline; }
  .sw { display: inline-block; width: 12px; height: 12px; border-radius: 2px; vertical-align: middle; margin-right: 3px; }
  .main { display: flex; gap: 10px; align-items: flex-start; }
  .mapwrap { flex: 1 1 auto; position: relative; min-width: 300px; }
  canvas#map { display: block; width: 100%; border: 1px solid #999; cursor: grab; background: #e8e8e8; }
  .zoom { position: absolute; top: 8px; left: 8px; display: flex; flex-direction: column; gap: 4px; }
  .zoom button { width: 30px; height: 28px; font-size: 15px; }
  #panel { display: none; flex: 0 0 380px; max-width: 380px; border: 1px solid #bbb; border-radius: 4px; padding: 8px; font-size: 12px; background: #fafafa; }
  #panel table { border-collapse: collapse; width: 100%; } #panel th { text-align: left; font-weight: 600; padding: 3px 6px 3px 0; vertical-align: top; width: 55%; color: #333; } #panel td { padding: 3px 0; }
  #panel tr { border-bottom: 1px solid #e3e3e3; }
  #profile { width: 100%; height: 190px; border: 1px solid #ccc; background: #fff; margin-top: 8px; }
  table#pick-table { border-collapse: collapse; font-size: 12px; margin-top: 10px; width: 100%; }
  #pick-table th { cursor: pointer; background: #eef1f4; position: sticky; top: 0; padding: 4px 6px; text-align: left; border-bottom: 1px solid #999; }
  #pick-table td { padding: 2px 6px; border-bottom: 1px solid #eee; } #pick-table tr:hover td { background: #f6f8fa; cursor: pointer; } #pick-table tr.sel td { background: #fff1e6; }
  .tablewrap { max-height: 420px; overflow: auto; border: 1px solid #ccc; }
  .notes { font-size: 11px; color: #555; margin-top: 10px; }
  @media (max-width: 700px) { .main { flex-direction: column; } #panel { max-width: none; flex: 1 1 auto; } .controls input[type=range] { width: 180px; } }
</style>
</head>
<body>
<h1>__TITLE__</h1>
<div class="sub">Steve's mapped heads (orange triangles) beside the heads the 12 m method finds on the real lidar at the chosen threshold, recomputed in this page from the embedded coarse arrays (Hungarian one-to-one pairing within the tolerance). Pan by dragging, zoom with the wheel or the buttons, click a head for its details, click a table row to centre on it.</div>
<div id="check">Check: running…</div>
<div id="counts"></div>
<div class="controls">
  <div><label for="thr">Threshold on area × slope² (100 to 5,000 m², log scale): <span id="thr-val"></span></label><input type="range" id="thr" min="0" max="1000" step="1">
    <div><button id="thr-field">set to 876 m² (the field value)</button> <button id="thr-self">set to this variant's own median</button></div></div>
  <div><label for="tol">Matching tolerance: <span id="tol-val"></span></label><input type="range" id="tol" min="10" max="50" step="1"></div>
  <div><label for="variant">Variant of the coarse method</label><select id="variant"></select>
    <label for="flow-area">Flow lines carry at least</label><select id="flow-area"><option value="500">500 m²</option><option value="1000">1,000 m²</option><option value="2000" selected>2,000 m²</option><option value="5000">5,000 m²</option><option value="10000">10,000 m²</option></select></div>
</div>
<div class="layers">
  <label><input type="checkbox" class="layer" data-layer="picks" checked><span class="sw" style="background:#e6550d"></span>Mapped heads (Steve's picks); orange triangles, numbered on hover; red ring = wrong-hollow pick</label>
  <label><input type="checkbox" class="layer" data-layer="heads" checked><span class="sw" style="background:#1a9850"></span>The finder's heads at the current threshold: filled circle = paired one-to-one within the tolerance, open = extra; thin line to its pick</label>
  <label><input type="checkbox" class="layer" data-layer="cross" checked><span class="sw" style="background:#6a3d9a"></span>Each pick's threshold crossing along its own hollow (square), joined to the pick along the path</label>
  <label><input type="checkbox" class="layer" data-layer="flow" checked><span class="sw" style="background:#2b6cb0"></span>Coarse flow lines carrying at least the chosen area (this variant)</label>
  <label><input type="checkbox" class="layer" data-layer="axes"><span class="sw" style="background:#1f78b4"></span>The 1 m valley axes (contour curvature at 5 m smoothing, thinned)</label>
  <label><input type="checkbox" class="layer" data-layer="md" checked><span class="sw" style="background:#d7191c"></span>M&amp;D (1989) traced channels (map registered in Addendum 15)</label>
  <label><input type="checkbox" class="layer" data-layer="outlines" checked><span class="sw" style="background:#000"></span>M&amp;D study area (dashed) and the domain outline (blue)</label>
  <label><input type="checkbox" class="layer" data-layer="roads" checked><span class="sw" style="background:#5a5a5a"></span>Roads (TIGER 2024, grey)</label>
  <label><input type="checkbox" class="layer" data-layer="snapped"><span class="sw" style="background:#ff7f00"></span>Snapped picks (moved to the nearest 12 m flow-line cell beside them, within 15 m); orange diamonds</label>
  <label><input type="checkbox" class="layer" data-layer="shifted"><span class="sw" style="background:#984ea3"></span>Picks shifted by the fitted map translation (sensitivity only); purple open triangles</label>
</div>
<div class="main">
  <div class="mapwrap"><canvas id="map" width="1200" height="700"></canvas>
    <div class="zoom"><button id="zoom-in" title="zoom in">+</button><button id="zoom-out" title="zoom out">−</button><button id="zoom-fit" title="fit the domain">⤢</button></div></div>
  <aside id="panel"><div style="display:flex;justify-content:space-between;align-items:center"><strong>Selected mapped head</strong><button id="panel-close">close</button></div>
    <table><tbody id="panel-body"></tbody></table>
    <canvas id="profile" width="360" height="190"></canvas>
    <div class="notes">Profile: area × slope² (T, blue) and its upstream maximum (M, black) along the pick's hollow from the divide, on the current variant; dashed line = the current threshold; orange = the mapped head; purple square = the crossing.</div></aside>
</div>
<div style="margin-top:10px;display:flex;gap:10px;align-items:center"><strong style="font-size:13px">Pick table</strong><button id="copy-csv">Copy pick table as CSV</button><span id="copy-msg" style="font-size:12px;color:#555"></span><span style="font-size:11px;color:#555">(click a header to sort, a row to centre the map)</span></div>
<div class="tablewrap"><table id="pick-table"></table></div>
<div class="notes" id="notes"></div>
<script>__CORE__</script>
<script id="a24-data" type="application/json">__DATA__</script>
<script>__PAGE__</script>
<script>(function(){var d=JSON.parse(document.getElementById("a24-data").textContent).meta;document.getElementById("notes").innerHTML=d.notes.map(function(n){return "<div>"+n+"</div>"}).join("")+"<div>Built "+d.built+" from the Addendum 24 run; no network request, no storage, no external resource.</div>";})();</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
