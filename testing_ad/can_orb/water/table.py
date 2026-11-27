#!/usr/bin/env python
# -*- coding: utf-8 -*

"""
exactly three LaTeX tables, from one fixed configuration: one dipole table
each for ao, mo, orb

"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # checks_store lives one level up, in can_orb

import numpy as np

from checks_store import load_values

AU_TO_DEBYE = 2.54174623

MOLECULE = "H2O"
ATOMS = ["O", "H", "H"]  # same order as in the molecules dict

# which saved run to show -- only dft + implicit is trustworthy (see notes)
THEORY = "dft"
DIFF_METHOD = "implicit"
POP_METHODS_MO = ["mulliken", "lowdin", "meta_lowdin", "becke", "iao"]

def plain(value):
    """this function renders a number as a plain decimal, nan as a dash"""
    return "--" if np.isnan(value) else f"{value:.3f}"


def atom_table(mu_direct, orb, mu_ad, mu_ref, orb_label, rows, caption):
    """
    one row per atom (or orbital), the three quantities (each x/y/z) as
    columns -- mu_direct and mu_ad next to each other, so they're easy to
    compare. the last row is the column sum: mu_direct and mu_ad should sum
    to the same total (orb sums to ~0), which is the whole consistency check.
    values shown in Debye.
    """
    quantities = [
        (r"$\mu^{\mathrm{direct}}$", mu_direct),
        (r"$\mu^{\mathrm{AD}}$", mu_ad),
        (f"${orb_label}$", orb),
    ]
    header = " & ".join(r"\multicolumn{3}{c}{%s}" % label for label, _ in quantities)
    subheader = " & ".join(["x", "y", "z"] * 3)
    body = [
        row + " & " + " & ".join(
            plain(arr[k, d] * AU_TO_DEBYE) for _, arr in quantities for d in range(3)
        ) + r" \\"
        for k, row in enumerate(rows)
    ]
    sum_row = "sum & " + " & ".join(
        plain(arr[:, d].sum() * AU_TO_DEBYE) for _, arr in quantities for d in range(3)
    ) + r" \\"

    lines = [
        r"\begin{table}[H]", r"\centering", r"\caption{" + caption + " (Debye)." + "}",
        r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\rowcolors{3}{white}{rowstripe}",
        r"\begin{tabular}{@{}l|ccc|ccc|ccc@{}}", r"\toprule", r"\rowcolor{headergray}",
        "atom & " + header + r" \\",
        " & " + subheader + r" \\",
        r"\midrule",
        *body,
        r"\midrule",
        sum_row,
        r"\bottomrule", r"\end{tabular}", "",
        r"reference ($\mu^{\mathrm{mf}}$, Debye): ("
        + ", ".join(f"{v * AU_TO_DEBYE:.3f}" for v in mu_ref) + ")",
        r"\end{table}", "",
    ]
    print("\n".join(lines))


def atom_table_elecnuc(mu_direct_elec, mu_K_elec, mu_direct_nuc, mu_K_nuc, orb, mu_ref, rows, caption):
    """
    one row per atom: electronic dipole (direct + AD) and nuclear dipole
    (direct + AD, both exact and numerically identical -- shown separately
    as a consistency check), plus orb_1, each x/y/z. values in Debye.
    """
    quantities = [
        (r"$\mu_{\mathrm{elec}}^{\mathrm{direct}}$", mu_direct_elec),
        (r"$\mu_{\mathrm{elec}}^{\mathrm{AD}}$", mu_K_elec),
        (r"$\mu_{\mathrm{nuc}}^{\mathrm{direct}}$", mu_direct_nuc),
        (r"$\mu_{\mathrm{nuc}}^{\mathrm{AD}}$", mu_K_nuc),
        (r"$\mathrm{o}_1$", orb),
    ]
    header = " & ".join(r"\multicolumn{3}{c}{%s}" % label for label, _ in quantities)
    subheader = " & ".join(["x", "y", "z"] * len(quantities))
    body = [
        row + " & " + " & ".join(
            plain(arr[k, d] * AU_TO_DEBYE) for _, arr in quantities for d in range(3)
        ) + r" \\"
        for k, row in enumerate(rows)
    ]
    sum_row = "sum & " + " & ".join(
        plain(arr[:, d].sum() * AU_TO_DEBYE) for _, arr in quantities for d in range(3)
    ) + r" \\"

    col_spec = "|".join(["ccc"] * len(quantities))
    lines = [
        r"\begin{table}[H]", r"\centering", r"\caption{" + caption + " (Debye)." + "}",
        r"\tiny", r"\setlength{\tabcolsep}{2pt}", r"\rowcolors{3}{white}{rowstripe}",
        r"\begin{tabular}{@{}l|" + col_spec + r"@{}}", r"\toprule", r"\rowcolor{headergray}",
        "atom & " + header + r" \\",
        " & " + subheader + r" \\",
        r"\midrule",
        *body,
        r"\midrule",
        sum_row,
        r"\bottomrule", r"\end{tabular}", "",
        r"reference ($\mu^{\mathrm{mf}}$, Debye): ("
        + ", ".join(f"{v * AU_TO_DEBYE:.3f}" for v in mu_ref) + ")",
        r"\end{table}", "",
    ]
    print("\n".join(lines))


# ============================================================ table 1: ao
a = load_values(THEORY, "ao", DIFF_METHOD, outdir="save")
atom_table_elecnuc(
    a[f"{MOLECULE}|mu_direct"], a[f"{MOLECULE}|mu_K"],
    a[f"{MOLECULE}|mu_nuc"], a[f"{MOLECULE}|mu_K_nuc"],
    a[f"{MOLECULE}|orb_1"], a[f"{MOLECULE}|mu_ref"], ATOMS,
    caption=f"{MOLECULE}, {THEORY}, ao, {DIFF_METHOD}: per-atom dipole, electronic/nuclear split",
)

# ============================================================ table 2: mo
a = load_values(THEORY, "mo", DIFF_METHOD, outdir="save")
for pop_method in POP_METHODS_MO:
    atom_table_elecnuc(
        a[f"{pop_method}|{MOLECULE}|mu_direct"],
        a[f"{pop_method}|{MOLECULE}|mu_K"],
        a[f"{pop_method}|{MOLECULE}|mu_nuc"],
        a[f"{pop_method}|{MOLECULE}|mu_K_nuc"],
        a[f"{pop_method}|{MOLECULE}|orb_1"],
        a[f"{pop_method}|{MOLECULE}|mu_ref"],
        ATOMS,
        caption=f"{MOLECULE}, {THEORY}, mo, {DIFF_METHOD}, {pop_method}: per-atom dipole, electronic/nuclear split",
    )

# ============================================================ table 3: orb
# alpha + beta combined, so the sum matches the full reference (alpha alone
# would only be half, since H2O is closed-shell and alpha == beta)
a = load_values(THEORY, "orb", DIFF_METHOD, outdir="save")
norb = a[f"{MOLECULE}|orb_response_alpha"].shape[0]
mu_direct_orb = a[f"{MOLECULE}|mu_direct_alpha"] + a[f"{MOLECULE}|mu_direct_beta"]
orb_response = a[f"{MOLECULE}|orb_response_alpha"] + a[f"{MOLECULE}|orb_response_beta"]
mu_ad_orb = a[f"{MOLECULE}|mu_orb_alpha"] + a[f"{MOLECULE}|mu_orb_beta"]
atom_table(
    mu_direct_orb, orb_response, mu_ad_orb, a[f"{MOLECULE}|mu_ref"], r"\mathrm{o}",
    [f"orb {m}" for m in range(norb)],
    caption=f"{MOLECULE}, {THEORY}, orb, {DIFF_METHOD}: per-orbital dipole (alpha+beta)",
)
