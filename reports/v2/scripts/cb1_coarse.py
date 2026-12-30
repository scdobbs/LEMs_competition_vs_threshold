#!/usr/bin/env python3
"""Coos Bay step 1, item 2 (finding the site): a coarse ground surface from the COPC tiles of NOAA Digital Coast dataset 519.

Reads only the coarse octree levels of each tile over HTTP (readers.copc, `resolution`), keeps class 2 (ground), and writes
the cell mean on a `--cell` m lattice in the files' own CRS (EPSG:3717 + NAVD88 m, read from each header and checked).
Nothing is downloaded to disk except the output raster. usage: cb1_coarse.py --index GPKG --box x0 y0 x1 y1 --out TIF
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def read_tile(args):
    url, res = args
    import pdal
    t0 = time.time()
    p = pdal.Pipeline(json.dumps([{"type": "readers.copc", "filename": url, "resolution": res, "threads": 2},
                                  {"type": "filters.range", "limits": "Classification[2:2]"}]))
    p.execute()
    a = p.arrays[0]
    md = p.metadata["metadata"]["readers.copc"]
    srs = md.get("srs", {})
    return url, np.asarray(a["X"]), np.asarray(a["Y"]), np.asarray(a["Z"]), {"horizontal": srs.get("horizontal", "")[:60], "vertical": srs.get("vertical", "")[:60],
                                                                                "units": srs.get("units"), "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--box", nargs=4, type=float, required=True)
    ap.add_argument("--cell", type=float, default=4.0)
    ap.add_argument("--res", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from osgeo import ogr
    ogr.UseExceptions()
    ds = ogr.Open(a.index)                      # keep the dataset alive while the layer is used
    lyr = ds.GetLayer()
    x0, y0, x1, y1 = a.box
    lyr.SetSpatialFilterRect(x0, y0, x1, y1)
    urls = sorted(f["url"] for f in lyr)
    print(len(urls), "tiles", flush=True)
    nx, ny = int(round((x1 - x0) / a.cell)), int(round((y1 - y0) / a.cell))
    ssum = np.zeros(nx * ny)
    cnt = np.zeros(nx * ny, np.int32)
    seen = set()
    with ProcessPoolExecutor(a.workers) as ex:
        for k, (url, x, y, z, info) in enumerate(ex.map(read_tile, [(u, a.res) for u in urls])):
            seen.add((info["horizontal"], info["vertical"], json.dumps(info["units"])))
            c = np.floor((x - x0) / a.cell).astype(np.int64)
            r = np.floor((y1 - y) / a.cell).astype(np.int64)
            ok = (c >= 0) & (c < nx) & (r >= 0) & (r < ny)
            idx = r[ok] * nx + c[ok]
            ssum += np.bincount(idx, weights=z[ok], minlength=nx * ny)
            cnt += np.bincount(idx, minlength=nx * ny).astype(np.int32)
            if k % 10 == 0:
                print(k, url.rsplit("/", 1)[1], x.size, f"{info['seconds']:.1f} s", flush=True)
    print("CRS statements seen:", seen, flush=True)
    Z = np.full(nx * ny, np.nan, np.float32)
    has = cnt > 0
    Z[has] = (ssum[has] / cnt[has]).astype(np.float32)
    Z = Z.reshape(ny, nx)
    print("cells with ground", float(has.mean()), flush=True)
    import rasterio
    from rasterio.transform import Affine
    with rasterio.open(a.out, "w", driver="GTiff", height=ny, width=nx, count=1, dtype="float32", crs="EPSG:3717", nodata=np.nan,
                       transform=Affine(a.cell, 0, x0, 0, -a.cell, y1), compress="deflate") as ds:
        ds.write(Z, 1)
    print("wrote", a.out)


if __name__ == "__main__":
    sys.exit(main())
