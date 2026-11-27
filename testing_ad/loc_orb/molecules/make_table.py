#!/usr/bin/env python
# -*- coding: utf-8 -*

"""
LaTeX tables of the consistency checks saved in compare_checks

"""

import os

from decodense.testing_ad.loc_orb.molecules.checks_store_PM import THEORY_LABELS, load_checks, to_latex_table

CHECKS_DIR = "compare_checks"

# fb / pm localization, each with a plain and a naive variant
SUFFIXES = ("_fb", "_fb_naive", "_pm", "_pm_naive")


for theory in ("dft",):
    for scheme in ("ao", "mo", "orb"):
        for mode in ("implicit", "jacrev"):
            for suffix in SUFFIXES:

                # skip whatever was not run
                diff_method = mode + suffix
                fname = f"checks_{theory}_{scheme}_{diff_method}.npz"
                if not os.path.exists(os.path.join(CHECKS_DIR, fname)):
                    continue

                data = load_checks(theory, scheme, diff_method, outdir=CHECKS_DIR)
                caption = (
                    f"{THEORY_LABELS.get(theory, theory.upper())}, "
                    f"{scheme}, {diff_method.replace('_', ' ')}"
                )
                print(to_latex_table(data, label=caption))
                print()
