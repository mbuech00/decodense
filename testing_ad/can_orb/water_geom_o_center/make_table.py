#!/usr/bin/env python
# -*- coding: utf-8 -*

"""
LaTeX tables of the consistency checks saved in compare_checks

"""

import os

from checks_store import THEORY_LABELS, load_checks, to_latex_table

CHECKS_DIR = "compare_checks"

# canonical orbitals have no localization suffix
SUFFIXES = ("",)


for scheme in ("mo", "ao", "orb"):
    for theory in ("dft", "hf"):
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
