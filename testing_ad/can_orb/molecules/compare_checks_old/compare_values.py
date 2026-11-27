#!/usr/bin/env python
# -*- coding: utf-8 -*

"""
compare the per-atom/per-orbital values (energy, orbital response, dipole) of
two saved runs, e.g. jacrev vs jacfwd

run the battery script once per AD_MODE first, so both values_*.npz exist
"""

import numpy as np
import pandas as pd

from checks_store import load_values, diff_values

# which two saved runs to compare
THEORY = "dft"  # or "dft"
SCHEME = "mo"  # or "mo", "orb"
A_MODE, B_MODE = "jacrev", "jacfwd"

SAME = 1e-10  # below this, two runs count as giving the same values


def compare(theory, scheme, a_mode="jacrev", b_mode="jacfwd"):
    """
    this function returns a dataframe of max |a - b| per molecule and quantity
    """
    a = load_values(theory, scheme, a_mode, outdir="../compare_values")
    b = load_values(theory, scheme, b_mode, outdir="../compare_values")
    d = diff_values(a, b)

    # keys are "<molecule>|<quantity>" or "<pop_method>|<molecule>|<quantity>"
    rows = {}
    for key, arr in d.items():
        *prefix, quantity = key.split("|")
        rows.setdefault(" | ".join(prefix), {})[quantity] = float(np.abs(arr).max())

    df = pd.DataFrame(rows).T.sort_index()
    return df.reindex(sorted(df.columns), axis=1)


if __name__ == "__main__":
    theory, scheme, a_mode, b_mode = THEORY, SCHEME, A_MODE, B_MODE

    df = compare(theory, scheme, a_mode, b_mode)
    worst = float(np.nanmax(df.to_numpy()))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    pd.set_option("display.float_format", lambda x: f"{x:.2e}")
    print(f"\n{theory}, {scheme}: max |{a_mode} - {b_mode}| per value\n")
    print(df)
    print(
        f"\nlargest anywhere: {worst:.3e}  ->  "
        f"{'SAME' if worst < SAME else 'NOT the same'}"
    )
