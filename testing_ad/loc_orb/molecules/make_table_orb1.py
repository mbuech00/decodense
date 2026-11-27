#!/usr/bin/env python
# -*- coding: utf-8 -*

"""
LaTeX tables of max/min/mean |orb_1|, i.e. how big the orbital response is,
from the stats saved in orb1

"""

import os

import numpy as np

from decodense.testing_ad.loc_orb.molecules.checks_store_PM import THEORY_LABELS, load_checks

ORB1_DIR = "orb1"

# fb / pm localization, each with a plain and a naive variant
SUFFIXES = ("_fb", "_pm", "_fb_naive", "_pm_naive")

# which molecules to put in the table -- set to () to show all of them
KEEP = ()

# mo scheme saves one value per pop_method -- show just this one, instead of
# the lo--hi range across all of them
MO_POP_METHOD = "iao"

def plain(values, nd=2):
    """this function renders a cell as a plain decimal, or a lo--hi range"""
    values = np.atleast_1d(values)
    lo, hi = float(np.min(values)), float(np.max(values))
    if hi - lo < 10 ** (-nd):
        return f"{hi:.{nd}f}"
    return f"{lo:.{nd}f}--{hi:.{nd}f}"


def stats_table(data, method, caption):
    """
    this function builds one table: one row per stat (max/min/mean), with an
    extra leftmost column repeating the method name (fb/pm/...) next to each
    row, and the caption as a real \\caption{} above the table
    """
    molecules = list(data["molecules"])
    check_names = list(data["checks"])
    values = np.asarray(data["values"])

    lines = [
        r"\begin{table}[H]", r"\centering", r"\caption{" + caption + "}",
        r"\small", r"\setlength{\tabcolsep}{6pt}", r"\rowcolors{3}{white}{rowstripe}",
        r"\begin{tabular}{@{}ll *{%d}{c}@{}}" % len(molecules), r"\toprule",
        r"\rowcolor{headergray}",
        " & & " + " & ".join(f"{{{m}}}" for m in molecules) + r" \\",
        r"\midrule",
    ]
    for i, stat in enumerate(check_names):
        stat_label = stat.rsplit(" ", 1)[-1]  # "orb_1 max" / "orb response max" -> "max"
        row_values = values[..., i, :] if values.ndim == 3 else values[i]
        cells = [plain(row_values[..., j]) for j in range(len(molecules))]
        lines.append(
            f"{method} & {stat_label} & " + " & ".join(cells) + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    print("\n".join(lines))


for theory in ("dft",):
    for scheme in ("ao", "mo", "orb"):
        for mode in ("implicit", "jacrev"):
            for suffix in SUFFIXES:

                diff_method = mode + suffix
                fname = f"checks_{theory}_{scheme}_{diff_method}.npz"
                if not os.path.exists(os.path.join(ORB1_DIR, fname)):
                    continue

                data = load_checks(theory, scheme, diff_method, outdir=ORB1_DIR)
                if scheme == "mo":
                    pop_methods = list(data["pop_methods"])
                    p = pop_methods.index(MO_POP_METHOD)
                    data = dict(data)
                    data["values"] = np.asarray(data["values"])[p]
                if KEEP:
                    molecules = list(data["molecules"])
                    keep = [molecules.index(m) for m in KEEP if m in molecules]
                    data = dict(data)
                    data["values"] = np.asarray(data["values"])[..., keep]
                    data["molecules"] = np.array([molecules[i] for i in keep])

                method = suffix.strip("_").replace("_", " ")  # "_fb" -> "fb", "_pm_naive" -> "pm naive"
                caption = f"{THEORY_LABELS.get(theory, theory.upper())}, {scheme}, {mode}"
                stats_table(data, method, caption)
