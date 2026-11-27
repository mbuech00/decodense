#!/usr/bin/env python
# -*- coding: utf-8 -*

"""
compare the quantity arrays (energy, orb_1, mu_K, ...) of the pre-merge run in
compare_values_old against the current one in compare_values

"""

import os

import numpy as np

from checks_store_PM import QUANTITY_LABELS, load_values, to_latex_table

OLD_DIR = "compare_values_old"
NEW_DIR = "compare_values"

# fb / pm localization, each with a plain and a naive variant
SUFFIXES = ("_fb", "_pm", "_fb_naive", "_pm_naive")

# anything below this counts as plain floating-point roundoff
TOL = 1e-12

by_run = {}  # (run, molecule) -> every difference seen
by_quantity = {}  # (run, quantity, molecule) -> every difference seen
worst = {}  # molecule -> biggest difference anywhere


for theory in ("hf", "dft"):
    for scheme in ("ao", "mo", "orb"):
        for mode in ("implicit", "jacrev", "jacfwd"):
            for suffix in SUFFIXES:

                # skip whatever was not run in both versions
                name = f"{theory}_{scheme}_{mode}{suffix}"
                if not os.path.exists(os.path.join(OLD_DIR, f"values_{name}.npz")):
                    continue
                if not os.path.exists(os.path.join(NEW_DIR, f"values_{name}.npz")):
                    continue

                old = load_values(theory, scheme, mode + suffix, outdir=OLD_DIR)
                new = load_values(theory, scheme, mode + suffix, outdir=NEW_DIR)
                run = f"{theory} {scheme}{suffix}"  # hf and dft stay apart

                print(f"\n=== {name} ===")

                for key in old:
                    # "H2O|orb_1", or "becke|H2O|orb_1" for the mo scheme
                    molecule, quantity = key.split("|")[-2], key.split("|")[-1]
                    diff = np.abs(old[key] - new[key]).max()

                    by_run.setdefault((run, molecule), []).append(diff)
                    by_quantity.setdefault((run, quantity, molecule), []).append(diff)
                    worst[molecule] = max(worst.get(molecule, 0.0), diff)

                    if diff > TOL:
                        print(f"{key:34s} differs by {diff:.2e}")


runs = sorted({r for r, _ in by_run})
molecules = sorted(worst, key=lambda m: -worst[m])  # biggest offender first


def latex(rows, values, columns, caption):
    """this function wraps to_latex_table, which wants a loaded-checks dict"""
    return to_latex_table(
        {
            "values": np.array(values),
            "checks": np.array(rows),
            "molecules": np.array(columns),
            "theory": np.array(""),
            "scheme": np.array(""),
            "diff_method": np.array(""),
        },
        label=caption,
    )


def tex(name):
    """this function escapes underscores, which are subscripts in LaTeX"""
    return name.replace("_", r"\_")


# ---- table 1: max and mean per run, every molecule
rows, values = [], []
for run in runs:
    rows.append(f"{tex(run)}, max")
    values.append([max(by_run.get((run, m), [0.0])) for m in molecules])

    rows.append(f"{tex(run)}, mean")
    values.append([np.mean(by_run.get((run, m), [0.0])) for m in molecules])

print()
print(latex(rows, values, molecules, r"$|\mathrm{old} - \mathrm{new}|$ per scheme"))


# ---- table 2: the molecules that really differ, split by quantity
bad = [m for m in molecules if worst[m] > TOL]

if bad:
    rows, values = [], []
    for run, quantity in sorted({(r, q) for r, q, _ in by_quantity}):
        rows.append(f"{tex(run)}, {QUANTITY_LABELS.get(quantity, tex(quantity))}")
        values.append([max(by_quantity.get((run, quantity, m), [0.0])) for m in bad])

    print()
    print(latex(rows, values, bad, r"where the differences are, per quantity"))
