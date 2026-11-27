#!/usr/bin/env python
# -*- coding: utf-8 -*

"""
LaTeX tables of |jacrev - jacfwd| for every theory/scheme saved in both modes

"""

import os

from decodense.testing_ad.loc_orb.molecules.checks_store_PM import to_latex_diff_table

VALUES_DIR = "compare_values"

# the two AD modes being compared against each other
A_MODE, B_MODE = "jacrev", "jacfwd"
# fb / pm localization, each with a plain and a naive variant
SUFFIXES = ("_fb", "_pm", "_fb_naive", "_pm_naive")


for theory in ("dft",):
    for scheme in ("ao", "mo", "orb"):
        for suffix in SUFFIXES:

            a_mode = A_MODE + suffix
            b_mode = B_MODE + suffix

            # skip whatever was not run in both modes
            a = f"values_{theory}_{scheme}_{a_mode}.npz"
            b = f"values_{theory}_{scheme}_{b_mode}.npz"
            if not os.path.exists(os.path.join(VALUES_DIR, a)):
                continue
            if not os.path.exists(os.path.join(VALUES_DIR, b)):
                continue

            print(
                to_latex_diff_table(theory, scheme, a_mode, b_mode, outdir=VALUES_DIR)
            )
            print()
