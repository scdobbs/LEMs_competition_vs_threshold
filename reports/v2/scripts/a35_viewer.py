#!/usr/bin/env python3
"""Addendum 35, directive section 2 (B2): the interactive map `reports/v2/figures/a35/ttv_heads_map.html`, a new version of the
Addendum 27 viewer that carries only the four current surfaces. Self-contained (inline JavaScript and CSS, the hillshade as a
data: URI), under 25 MB.

From the earlier viewers: the map canvas, pan, zoom, pick panel, pick table and CSV button (a27_page.js, rewritten as
reports/v2/viewer/a35_page.js), the decoding helpers of a24_core.js (inlined unchanged), and a24_viewer's hillshade and outline
helpers. Removed: the fitted AD, the D/U 38 m runs, the Addendum 24 finder layers (threshold, tolerance, variants, crossings,
flow lines, valley axes), the snapped and shifted picks, the hollow axes and the profile plot.

The page does not carry finished heads or networks. It carries, for each surface, the 12 m upstream maximum of area x slope2
and the donors' maximum (float64), and of the lidar the 1 m D8 codes, the study-area mask and each 12 m block's seed cell; it
finds the heads, traces the networks and measures the flow-path distances itself, and its check compares them with the Python
results embedded beside them (a35_compute.py, which has already checked a plain-loop emulation of the same steps). Networks are
therefore drawn as polylines traced in the page, not rasters.
Never reads the `channels` or `channel_heads` layers of md1989_fig3.gpkg; the study-area outline is the Addendum 24 record of
the `study_area` polygon.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a35_common import MARGIN_M, NAMES, ORDER, SHORT, SIZE_CAP, VIEWER_HTML, VIEWER_JS_DIR, X_M, out_path  # noqa: E402
from a23_common import dump, load_json  # noqa: E402

# viewer colours: distinct from one another and from the orange mapped heads (the scorecard's orange for the nonlinear model is
# the mapped heads' colour, so the paper figures' colours are not used here)
VCOL = {"LID": "#1f6fd0", "AD": "#6a3d9a", "LS71": "#b2182b", "NL71": "#1b7837"}
DEFAULT_ON = {"LID"}


def main() -> None:
    from a24_common import load_box, xy_to_index
    from a24_common import out_path as a24_out
    from a24_viewer import b64, hillshade_data_uri, outline_polylines
    t0 = time.time()
    dom = load_box()
    ny, nx = dom["shape"]
    hd = load_json(out_path("heads", "heads.json"))
    Z = np.load(out_path("heads", "heads.npz"))
    ge = load_json(a24_out("georef", "georef.json"))
    poly_xy = np.array(ge["polygon_vertices_xy"])
    pr_, pc_ = xy_to_index(poly_xy[:, 0], poly_xy[:, 1], dom["x0"], dom["y1"])
    roads = np.stack(np.nonzero(dom["road_dist"] <= 0.5), axis=1).astype(np.uint16).ravel()
    layers = {"md_polygon": [[round(float(a), 1), round(float(b), 1)] for a, b in zip(pr_, pc_, strict=True)], "domain_outline": outline_polylines(dom["domain"], 4), "roads": b64(roads)}
    rr, cc = np.nonzero(dom["poly"] & dom["domain"])
    m = int(MARGIN_M)
    fit = [int(max(rr.min() - m, 0)), int(min(rr.max() + 1 + m, ny)), int(max(cc.min() - m, 0)), int(min(cc.max() + 1 + m, nx))]
    mapped = Z["mapped"]
    picks = [{"id": q["id"], "row": q["row"], "col": q["col"]} for q in hd["picks"]]
    assert [p["row"] * nx + p["col"] for p in picks] == mapped.tolist()
    surfaces = []
    for k in ORDER:
        s = hd["surfaces"][k]
        near = Z[f"{k}_near_mapped"]
        q = s["rates"]["50"]
        e = {"n_heads": s["n_heads"], "heads": np.sort(Z[f"{k}_heads"]).astype(int).tolist(), "mapped_hit": q["mapped_hit"], "heads_within": q["heads_within"], "n_network_cells": s["n_network_cells"],
             "near": [None if not np.isfinite(v) else round(float(v), 4) for v in near]}
        assert e["mapped_hit"] == int(np.sum(near <= X_M)) and e["heads_within"] == int(Z[f"{k}_within"].sum())
        rec: dict[str, Any] = {"key": k, "label": NAMES[k], "short": SHORT[k], "colour": VCOL[k], "M": b64(Z[f"{k}_M"].astype(np.float64)), "Mdon": b64(Z[f"{k}_Mdon"].astype(np.float64)), "min_area": None, "expected": e}
        if k == "NL71":
            rec |= {"min_area": hd["A_min_m2"], "raw_cells": b64(Z["NL71_raw_cells"].astype(np.int32)), "raw_area": b64(Z["NL71_raw_area"].astype(np.float64))}
        surfaces.append(rec)
    core = open(os.path.join(VIEWER_JS_DIR, "a24_core.js")).read()
    page = open(os.path.join(VIEWER_JS_DIR, "a35_page.js")).read()
    hs_uri, hs_bytes = hillshade_data_uri(dom["Z"], 1)
    meta = {"x0": dom["x0"], "y1": dom["y1"], "ny": ny, "nx": nx, "C": hd["C_star"], "x_m": X_M, "block_m": hd["block_m"], "fit": fit, "epsg": 6339, "built": time.strftime("%Y-%m-%d %H:%M PST", time.localtime()),
            "notes": ["Hillshade: the 1 m lidar of the domain box, lit from the north-west (azimuth 315°, altitude 45°).",
                      f"The four surfaces are those of the scorecard report's section 3.4, all at K₀ and Heimsath's D/U of 71 m: the real landscape (lidar); the AD model (the Addendum 25 steady surface, not the fitted AD); "
                      f"the linear split model on its own network, pass 20; the nonlinear split model on its own network, pass 5, S_c 0.50. Neither split model's network loop had settled.",
                      f"Heads: the area × slope² rule at {hd['C_star']:.1f} m² on {hd['block_m']} m blocks, applied to each surface itself; a head sits at the largest-area 1 m cell of its block on the lidar, and the network is "
                      f"that cell followed down the lidar's 1 m D8. The nonlinear split model's network is cut by its minimum area ({hd['A_min_m2']:.1f} m²) and its heads are the upper ends of what is left. "
                      "Heads are marked and counted inside the study area only; the networks are drawn over the whole domain.",
                      f"Distance: flow-path distance on the lidar's 1 m D8, each of two heads followed down to the first cell their paths share. Hit rate: the share of the 67 mapped heads with a head of the surface within {X_M:g} m. "
                      f"Accuracy: the share of the surface's heads within {X_M:g} m of a mapped head. A mapped head is drawn at the 1 m cell used for the distances (Addendum 28).",
                      "Roads: TIGER 2024. Positions are 1 m cells of the box (origin 539160 E, 4191578 N, EPSG:6339)."]}
    data = {"meta": meta, "hillshade": hs_uri, "mapped": picks, "lidar": {"code": b64(Z["code"].astype(np.uint8)), "inside_bits": b64(Z["inside_bits"]), "seed": b64(Z["seed"].astype(np.int32).ravel())},
            "surfaces": surfaces, "layers": layers}
    assert Z["seed"].shape == tuple(hd["nb"]) and Z["LID_M"].shape == tuple(hd["nb"])
    lab = "\n".join(f'  <label><input type="checkbox" class="layer" data-layer="s_{k}"{" checked" if k in DEFAULT_ON else ""}><span class="sw" style="background:{VCOL[k]}"></span>{SHORT[k]}: its heads '
                    f'(filled = within {X_M:g} m of a mapped head, open = not) and its channel network</label>' for k in ORDER)
    data_json = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    html = HTML.replace("__SURFACE_LAYERS__", lab).replace("__CORE__", core).replace("__PAGE__", page).replace("__DATA__", data_json).replace("__X__", f"{X_M:g}")
    html = html.replace("__TITLE__", "Tennessee Valley: where does each model put its channel heads, against the mapped heads?")
    assert "md1989" not in html and "md_channels" not in html and "md_heads" not in html
    os.makedirs(os.path.dirname(VIEWER_HTML), exist_ok=True)
    with open(VIEWER_HTML, "w") as f:
        f.write(html)
    size = os.path.getsize(VIEWER_HTML)
    print(f"wrote {VIEWER_HTML}: {size:,} bytes ({size / 1e6:.2f} MB; cap {SIZE_CAP / 1e6:.1f} MB); hillshade {hs_bytes:,} bytes JPEG [{time.time() - t0:.0f} s]", flush=True)
    assert size <= SIZE_CAP, size
    dump({"size_bytes": size, "hillshade_jpeg_bytes": hs_bytes, "d8_code_bytes": int(Z["code"].size), "surfaces": list(ORDER), "networks": "polylines traced in the page from the embedded D8", "fit": fit,
          "expected": {s["key"]: [s["expected"]["n_heads"], s["expected"]["mapped_hit"], s["expected"]["heads_within"]] for s in surfaces}}, out_path("viewer", "build.json"))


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
  #check { font-size: 12px; } #check.ok { color: #1a7f37; font-weight: 600; } #check.bad { color: #b00020; font-weight: 600; }
  #counts { font-size: 13px; margin: 6px 0; padding: 6px 8px; background: #f3f5f7; border-radius: 4px; line-height: 1.5; }
  button { font-size: 12px; padding: 3px 8px; cursor: pointer; }
  .layers { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 2px 14px; font-size: 12px; margin: 6px 0 8px 0; }
  .layers label { font-weight: normal; display: flex; gap: 6px; align-items: baseline; }
  .sw { display: inline-block; flex: 0 0 12px; width: 12px; height: 12px; border-radius: 2px; vertical-align: middle; margin-right: 3px; }
  .main { display: flex; gap: 10px; align-items: flex-start; }
  .mapwrap { flex: 1 1 auto; position: relative; min-width: 300px; }
  canvas#map { display: block; width: 100%; border: 1px solid #999; cursor: grab; background: #e8e8e8; }
  .zoom { position: absolute; top: 8px; left: 8px; display: flex; flex-direction: column; gap: 4px; }
  .zoom button { width: 30px; height: 28px; font-size: 15px; }
  #panel { display: none; flex: 0 0 360px; max-width: 360px; border: 1px solid #bbb; border-radius: 4px; padding: 8px; font-size: 12px; background: #fafafa; }
  #panel table { border-collapse: collapse; width: 100%; } #panel th { text-align: left; font-weight: 600; padding: 3px 6px 3px 0; vertical-align: top; width: 55%; color: #333; } #panel td { padding: 3px 0; }
  #panel tr { border-bottom: 1px solid #e3e3e3; }
  table#pick-table { border-collapse: collapse; font-size: 12px; width: 100%; }
  #pick-table th { cursor: pointer; background: #eef1f4; position: sticky; top: 0; padding: 4px 6px; text-align: left; border-bottom: 1px solid #999; }
  #pick-table td { padding: 2px 6px; border-bottom: 1px solid #eee; } #pick-table tr:hover td { background: #f6f8fa; cursor: pointer; } #pick-table tr.sel td { background: #fff1e6; }
  #pick-table td.hit { font-weight: 700; color: #1a7f37; }
  .tablewrap { max-height: 420px; overflow: auto; border: 1px solid #ccc; margin-top: 6px; }
  .notes { font-size: 11px; color: #555; margin-top: 10px; }
  @media (max-width: 700px) { .main { flex-direction: column; } #panel { max-width: none; flex: 1 1 auto; } }
</style>
</head>
<body>
<h1>__TITLE__</h1>
<div class="sub">Steve's 67 mapped heads (orange triangles) on the 1 m lidar, with each surface's channel heads and network (tick a surface below). Pan by dragging, zoom with the wheel or the buttons, click a mapped head for its distances, click a table row to centre on it.</div>
<div id="check">Check: running…</div>
<div id="counts"></div>
<div class="layers">
  <label><input type="checkbox" class="layer" data-layer="picks" checked><span class="sw" style="background:#ff7f0e"></span>Mapped heads (Steve's picks); orange triangles, numbered when zoomed in</label>
__SURFACE_LAYERS__
  <label><input type="checkbox" class="layer" data-layer="outlines" checked><span class="sw" style="background:#000"></span>M&amp;D study area (dashed) and the domain outline (grey)</label>
  <label><input type="checkbox" class="layer" data-layer="roads" checked><span class="sw" style="background:#785a3c"></span>Roads (TIGER 2024, brown)</label>
</div>
<div class="main">
  <div class="mapwrap"><canvas id="map" width="1200" height="700"></canvas>
    <div class="zoom"><button id="zoom-in" title="zoom in">+</button><button id="zoom-out" title="zoom out">−</button><button id="zoom-fit" title="fit the study area">⤢</button></div></div>
  <aside id="panel"><div style="display:flex;justify-content:space-between;align-items:center"><strong>Selected mapped head</strong><button id="panel-close">close</button></div>
    <table><tbody id="panel-body"></tbody></table>
    <div class="notes">Dashed lines on the map join the selected head to its nearest head of each surface shown (nearest by flow-path distance).</div></aside>
</div>
<div style="margin-top:10px;display:flex;gap:10px;align-items:center;flex-wrap:wrap"><strong style="font-size:13px">Mapped heads</strong><button id="copy-csv">Copy the table as CSV</button><span id="copy-msg" style="font-size:12px;color:#555"></span><span style="font-size:11px;color:#555">(click a header to sort, a row to centre the map; bold green = hit at __X__ m)</span></div>
<div class="tablewrap"><table id="pick-table"></table></div>
<div class="notes" id="notes"></div>
<script>__CORE__</script>
<script id="a35-data" type="application/json">__DATA__</script>
<script>__PAGE__</script>
<script>(function(){var d=JSON.parse(document.getElementById("a35-data").textContent).meta;document.getElementById("notes").innerHTML=d.notes.map(function(n){return "<div>"+n+"</div>"}).join("")+"<div>Built "+d.built+" from the Addendum 35 run; no network request, no storage, no external resource.</div>";})();</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
