#!/usr/bin/env python
# -*- coding: utf-8 -*

"""
exactly four LaTeX tables, from one fixed configuration: one timings table
(every saved run) and one dipole table each for ao, mo, orb

"""

import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # checks_store lives one level up, in can_orb

import numpy as np

from checks_store_PM import load_checks, load_values

MOLECULE = "H2O"
ATOMS = ["O", "H", "H"]  # same order as in the molecules dict

# which saved run to show -- only dft + implicit is trustworthy (see notes)
THEORY = "dft"
DIFF_METHOD = "implicit_pm"
POP_METHODS_MO = ["mulliken", "lowdin", "meta_lowdin", "becke", "iao"]


def plain(value):
    """this function renders a number as a plain decimal, nan as a dash"""
    return "--" if np.isnan(value) else f"{value:.3f}"


def atom_table(mu_direct, orb, mu_ad, mu_ref, orb_label, rows, caption):
    """
    one row per atom (or orbital), the three quantities (each x/y/z) as
    columns -- mu_direct and mu_ad next to each other, so they're easy to
    compare. the last row is the column sum: mu_direct and mu_ad should sum
    to the same total (orb sums to ~0), which is the whole consistency check
    """
    quantities = [
        (r"$\mu^{\mathrm{direct}}$", mu_direct),
        (r"$\mu^{\mathrm{AD}}$", mu_ad),
        (f"${orb_label}$", orb),
    ]
    header = " & ".join(r"\multicolumn{3}{c}{%s}" % label for label, _ in quantities)
    subheader = " & ".join(["x", "y", "z"] * 3)
    body = [
        row + " & " + " & ".join(plain(arr[k, d]) for _, arr in quantities for d in range(3)) + r" \\"
        for k, row in enumerate(rows)
    ]
    sum_row = "sum & " + " & ".join(
        plain(arr[:, d].sum()) for _, arr in quantities for d in range(3)
    ) + r" \\"

    lines = [
        r"\begin{table}[H]", r"\centering", r"\caption{" + caption + "}",
        r"\small", r"\setlength{\tabcolsep}{6pt}", r"\rowcolors{3}{white}{rowstripe}",
        r"\begin{tabular}{@{}l|ccc|ccc|ccc@{}}", r"\toprule", r"\rowcolor{headergray}",
        "atom & " + header + r" \\",
        " & " + subheader + r" \\",
        r"\midrule",
        *body,
        r"\midrule",
        sum_row,
        r"\bottomrule", r"\end{tabular}", "",
        r"reference ($\mu^{\mathrm{mf}}$): (" + ", ".join(f"{v:.3f}" for v in mu_ref) + ")",
        r"\end{table}", "",
    ]
    print("\n".join(lines))


# ============================================================ table 1: timings
# one table per theory: rows = ao / orb / mo (per pop_method), columns = how
# the derivative was taken (implicit / jacfwd / jacrev)
DIFF_METHODS = ["implicit_pm", "jacfwd_pm", "jacrev_pm"]

times = {}  # (theory, row_label) -> {diff_method: seconds}
for path in sorted(glob.glob(os.path.join("times", "checks_*.npz"))):
    theory, scheme, diff_method = os.path.basename(path)[7:-4].split("_", 2)
    data = load_checks(theory, scheme, diff_method, outdir="times")
    for i, column in enumerate(data["molecules"]):
        row_label = scheme if scheme != "mo" else f"mo, {column}"
        times.setdefault((theory, row_label), {})[diff_method] = float(
            data["values"][0][i]
        )

for theory in (THEORY,):
    row_labels = [r for t, r in times if t == theory]
    row_labels = sorted(set(row_labels), key=lambda r: (r.startswith("mo"), r))

    lines = [
        r"\begin{table}[H]", r"\centering",
        r"\caption{" + f"{theory}: timings" + "}",
        r"\small", r"\rowcolors{2}{white}{rowstripe}",
        r"\begin{tabular}{@{}l c c c@{}}", r"\toprule", r"\rowcolor{headergray}",
        "run & " + " & ".join(DIFF_METHODS) + r" \\", r"\midrule",
    ]
    for row_label in row_labels:
        seconds = times[(theory, row_label)]
        cells = [f"{seconds.get(dm, float('nan')):.2f}" for dm in DIFF_METHODS]
        lines.append(f"{row_label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    print("\n".join(lines))


# ============================================================ table 2: ao
a = load_values(THEORY, "ao", DIFF_METHOD, outdir="orbs")
atom_table(
    a[f"{MOLECULE}|mu_direct"], a[f"{MOLECULE}|orb_1"], a[f"{MOLECULE}|mu_K"],
    a[f"{MOLECULE}|mu_ref"], r"\mathrm{o}_1", ATOMS,
    caption=f"{MOLECULE}, {THEORY}, ao, {DIFF_METHOD}: per-atom dipole",
)

# ============================================================ table 3: mo
a = load_values(THEORY, "mo", DIFF_METHOD, outdir="orbs")
for pop_method in POP_METHODS_MO:
    atom_table(
        a[f"{pop_method}|{MOLECULE}|mu_direct"],
        a[f"{pop_method}|{MOLECULE}|orb_1"],
        a[f"{pop_method}|{MOLECULE}|mu_K"],
        a[f"{pop_method}|{MOLECULE}|mu_ref"],
        r"\mathrm{o}_1", ATOMS,
        caption=f"{MOLECULE}, {THEORY}, mo, {DIFF_METHOD}, {pop_method}: per-atom dipole",
    )

# ============================================================ table 4: orb
# alpha + beta combined, so the sum matches the full reference (alpha alone
# would only be half, since H2O is closed-shell and alpha == beta)
a = load_values(THEORY, "orb", DIFF_METHOD, outdir="orbs")
norb = a[f"{MOLECULE}|orb_response_alpha"].shape[0]
mu_direct_orb = a[f"{MOLECULE}|mu_direct_alpha"] + a[f"{MOLECULE}|mu_direct_beta"]
orb_response = a[f"{MOLECULE}|orb_response_alpha"] + a[f"{MOLECULE}|orb_response_beta"]
mu_ad_orb = a[f"{MOLECULE}|mu_orb_alpha"] + a[f"{MOLECULE}|mu_orb_beta"]
atom_table(
    mu_direct_orb, orb_response, mu_ad_orb, a[f"{MOLECULE}|mu_ref"], r"\mathrm{o}",
    [f"orb {m}" for m in range(norb)],
    caption=f"{MOLECULE}, {THEORY}, orb, {DIFF_METHOD}: per-orbital dipole (alpha+beta)",
)
