#!/usr/bin/env python
# -*- coding: utf-8 -*

"""
build LaTeX tables of |jacrev - jacfwd| for every saved theory/scheme
combination that has both runs on disk

"""

import os

from checks_store import to_latex_diff_table

A_MODE, B_MODE = "jacrev", "jacfwd"
THEORIES = ("dft",)  # or ("hf", "dft") for everything
SCHEMES = ("orb",)  # or ("mo", "ao", "orb") for everything


def available(outdir="../compare_values"):
    """
    this function returns the (theory, scheme) pairs that have both runs saved
    """
    pairs = []
    for theory in THEORIES:
        for scheme in SCHEMES:
            if all(
                os.path.exists(
                    os.path.join(outdir, f"values_{theory}_{scheme}_{mode}.npz")
                )
                for mode in (A_MODE, B_MODE)
            ):
                pairs.append((theory, scheme))
    return pairs


if __name__ == "__main__":
    for theory, scheme in available():
        print(
            to_latex_diff_table(
                theory, scheme, A_MODE, B_MODE, outdir="../compare_values"
            )
        )
        print()
