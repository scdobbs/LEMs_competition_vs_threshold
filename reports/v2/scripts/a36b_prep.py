#!/usr/bin/env python3
"""Addendum 36, follow-up a36-2, step 1 (lemcvt environment): for each grid, the domain's filled lidar surface at d (NaN outside the
domain) and its bilinear interpolation to d/2 (a36_common.bilinear_half, as in the D8 version), written as .npy for a36b_dinf.py.
Outputs <run>/dinf/dx<d>_Z.npy, dx<d>_Zhalf.npy. usage: a36b_prep.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a36_common import SPACINGS, bilinear_half, load_grid, out_path  # noqa: E402

for d in SPACINGS:
    G = load_grid(d)
    Z = np.where(G["valid"], G["Z"], np.nan)
    np.save(out_path("dinf", f"dx{d}_Z.npy"), Z)
    np.save(out_path("dinf", f"dx{d}_Zhalf.npy"), bilinear_half(Z))
    print(f"{d} m: {Z.shape} and {tuple(2 * s for s in Z.shape)} written", flush=True)
