#!/usr/bin/env python
# -*- coding: utf-8 -*

"""
compares "fixed" vs "naive" Foster-Boys localization for H2O, for every
scheme (ao/mo/orb) and diff_method (implicit/jacfwd/jacrev) that has data
saved on both sides

just run: python3 compare_fixed_naive.py
"""

import os

import numpy as np

FIXED_DIR = "water_fb_orb_respon_fixed/orbs"
NAIVE_DIR = "water_fb_orb_respon_notfixed/orbs"

THEORY = "dft"
SCHEMES = ("ao", "mo", "orb")
DIFF_METHODS = ("implicit", "jacfwd", "jacrev")


def load(path):
    return dict(np.load(path))


for scheme in SCHEMES:
    for diff_method in DIFF_METHODS:
        fixed_path = os.path.join(
            FIXED_DIR, f"values_{THEORY}_{scheme}_{diff_method}_fb.npz"
        )
        naive_path = os.path.join(
            NAIVE_DIR, f"values_{THEORY}_{scheme}_{diff_method}_fb_naive.npz"
        )
        if not (os.path.exists(fixed_path) and os.path.exists(naive_path)):
            continue

        fixed = load(fixed_path)
        naive = load(naive_path)
        keys = sorted(set(fixed) & set(naive))

        print(f"\n=== {scheme}, {diff_method} ===")
        for key in keys:
            a, b = np.asarray(fixed[key]), np.asarray(naive[key])
            if a.shape != b.shape:
                print(f"  {key}: shape mismatch {a.shape} vs {b.shape}")
                continue
            d = float(np.abs(a - b).max())
            print(f"  {key:40s} max|fixed - naive| = {d:.3e}")
