#!/usr/bin/env python
# -*- coding: utf-8 -*

"""
LaTeX tables of max/min/mean |orb_1|, combining canonical (from can_orb/orb1)
and localized fb/pm/fb_naive/pm_naive (from loc_orb/orb1) into one table per
theory/scheme/mode, with a \\midrule between each method's block of rows

"""

import os

import numpy as np

CAN_DIR = "orb1"
LOC_DIR = os.path.join("..", "loc_orb", "orb1")

THEORY_LABELS = {"dft": "DFT (RKS, UKS*)", "hf": "HF (HF, UHF*)"}

# (method label, directory, diff_method suffix)
METHODS = [
    ("can", CAN_DIR, ""),
    ("pm", LOC_DIR, "_pm"),
    ("fb", LOC_DIR, "_fb"),
    ("pm naive", LOC_DIR, "_pm_naive"),
    ("fb naive", LOC_DIR, "_fb_naive"),
]

# which molecules to put in the table -- set to () to show all of them
KEEP = ("HF", "H2O2", "H2S", "H2O", "H2CO", "NH3")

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


def load_method(outdir, theory, scheme, diff_method):
    """this function loads one method's data, or None if it was never run"""
    path = os.path.join(outdir, f"checks_{theory}_{scheme}_{diff_method}.npz")
    if not os.path.exists(path):
        return None
    return dict(np.load(path))


def combined_table(groups, molecules, caption):
    """
    this function prints one table: groups is a list of (method_label, data)
    pairs, each contributing a max/min/mean block of rows, separated by a
    \\midrule; the caption sits above the table, not inside it
    """
    lines = [
        r"\begin{table}[H]", r"\centering", r"\caption{" + caption + "}",
        r"\small", r"\setlength{\tabcolsep}{6pt}", r"\rowcolors{3}{white}{rowstripe}",
        r"\begin{tabular}{@{}ll *{%d}{c}@{}}" % len(molecules), r"\toprule",
        r"\rowcolor{headergray}",
        " & & " + " & ".join(f"{{{m}}}" for m in molecules) + r" \\",
        r"\midrule",
    ]
    for g, (method, data) in enumerate(groups):
        check_names = list(data["checks"])
        values = np.asarray(data["values"])
        all_mols = list(data["molecules"])
        for i, stat in enumerate(check_names):
            stat_label = stat.rsplit(" ", 1)[-1]  # "orb_1 max" -> "max"
            row_values = values[..., i, :] if values.ndim == 3 else values[i]
            cells = [plain(row_values[..., all_mols.index(m)]) for m in molecules]
            lines.append(f"{method} & {stat_label} & " + " & ".join(cells) + r" \\")
        if g != len(groups) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    print("\n".join(lines))


for mode in ("jacrev", "implicit"):
    for theory in ("dft",):
        for scheme in ("ao", "mo", "orb"):

            groups = []
            molecules = None
            for method, outdir, suffix in METHODS:
                data = load_method(outdir, theory, scheme, mode + suffix)
                if data is None:
                    continue
                if scheme == "mo":
                    pop_methods = list(data["pop_methods"])
                    p = pop_methods.index(MO_POP_METHOD)
                    data["values"] = np.asarray(data["values"])[p]
                if molecules is None:
                    molecules = list(data["molecules"])
                    if KEEP:
                        molecules = [m for m in KEEP if m in molecules]
                groups.append((method, data))

            if not groups:
                continue

            caption = f"{THEORY_LABELS.get(theory, theory.upper())}, {scheme}, {mode}"
            combined_table(groups, molecules, caption)
