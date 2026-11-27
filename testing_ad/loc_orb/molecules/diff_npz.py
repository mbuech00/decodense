#!/usr/bin/env python
# -*- coding: utf-8 -*

"""
generic tool: load two values_*.npz files and print, per shared key, the
max|diff| plus the raw values side by side -- e.g. to compare "fixed" vs
"naive" localization for the same molecule/scheme/diff_method

usage: python3 diff_npz.py <file_a.npz> <file_b.npz> [label_a] [label_b]
"""

import sys

import numpy as np


def load(path):
    return dict(np.load(path))


def diff_npz(path_a, path_b, label_a="A", label_b="B"):
    a = load(path_a)
    b = load(path_b)

    only_in_b = sorted(set(b) - set(a))
    only_in_a = sorted(set(a) - set(b))
    if only_in_b:
        print(f"keys only in {label_b}: {only_in_b}")
    if only_in_a:
        print(f"keys only in {label_a}: {only_in_a}")

    for key in sorted(set(a) & set(b)):
        va, vb = np.asarray(a[key]), np.asarray(b[key])
        if va.shape != vb.shape:
            print(f"{key}: shape mismatch {va.shape} vs {vb.shape}")
            continue
        d = va - vb
        print(f"\n{key}  (max|diff| = {np.abs(d).max():.3e})")
        print(f"  {label_a}: {va.ravel()}")
        print(f"  {label_b}: {vb.ravel()}")
        print(f"  diff:   {d.ravel()}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    path_a, path_b = sys.argv[1], sys.argv[2]
    label_a = sys.argv[3] if len(sys.argv) > 3 else "A"
    label_b = sys.argv[4] if len(sys.argv) > 4 else "B"
    diff_npz(path_a, path_b, label_a, label_b)
