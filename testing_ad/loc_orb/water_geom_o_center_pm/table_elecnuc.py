#!/usr/bin/env python
# -*- coding: utf-8 -*

"""
per-atom dipole table with electronic and nuclear contributions shown
separately (both for the direct formula and for the AD route), in Debye --
wb97x-d3bj/aug-pc-1, O at the gauge origin

"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # checks_store lives one level up

import numpy as np

from decodense.testing_ad.loc_orb.molecules.checks_store_PM import load_values

AU_TO_DEBYE = 2.54174623

MOLECULE = "H2O"
ATOMS = ["O", "H", "H"]

THEORY = "dft"
DIFF_METHOD = "implicit_pm_elecnuc"
POP_METHODS = ["mulliken", "iao"]


def plain(value):
    return "--" if np.isnan(value) else f"{value:.3f}"


def atom_table_elecnuc(mu_direct_elec, mu_K_elec, mu_nuc, orb_1, mu_ref, rows, caption):
    """
    one row per atom: electronic direct, electronic AD, nuclear (exact,
    same for both routes), and o_1 -- all in Debye
    """
    mu_tot = mu_direct_elec + mu_nuc  # == mu_K_elec + mu_nuc too (verified elsewhere)
    quantities = [
        (r"$\mu_{\mathrm{elec}}^{\mathrm{direct}}$", mu_direct_elec),
        (r"$\mu_{\mathrm{elec}}^{\mathrm{AD}}$", mu_K_elec),
        (r"$\mu_{\mathrm{nuc}}$", mu_nuc),
        (r"$\mu^{\mathrm{tot}}$", mu_tot),
        (r"$\mathrm{o}_1$", orb_1),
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

    ncols = 3 * len(quantities)
    col_spec = "|".join(["ccc"] * len(quantities))
    lines = [
        r"\begin{table}[H]", r"\centering", r"\caption{" + caption + "}",
        r"\small", r"\setlength{\tabcolsep}{6pt}", r"\rowcolors{3}{white}{rowstripe}",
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


def atom_table_elec_nuc_only(mu_elec, mu_nuc, rows, caption, elec_label):
    """one row per atom: an electronic dipole (direct or AD) and nuclear dipole, in Debye"""
    quantities = [
        (elec_label, mu_elec),
        (r"$\mu_{\mathrm{nuc}}$", mu_nuc),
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
        r"\begin{table}[H]", r"\centering", r"\caption{" + caption + "}",
        r"\small", r"\setlength{\tabcolsep}{6pt}", r"\rowcolors{3}{white}{rowstripe}",
        r"\begin{tabular}{@{}l|" + col_spec + r"@{}}", r"\toprule", r"\rowcolor{headergray}",
        "atom & " + header + r" \\", " & " + subheader + r" \\", r"\midrule",
        *body, r"\midrule", sum_row, r"\bottomrule", r"\end{tabular}", "",
        r"\end{table}", "",
    ]
    print("\n".join(lines))


a = load_values(THEORY, "mo", DIFF_METHOD, outdir="orbs")
for pop_method in POP_METHODS:
    atom_table_elecnuc(
        a[f"{pop_method}|{MOLECULE}|mu_direct_elec"],
        a[f"{pop_method}|{MOLECULE}|mu_K_elec"],
        a[f"{pop_method}|{MOLECULE}|mu_nuc"],
        a[f"{pop_method}|{MOLECULE}|orb_1"],
        a[f"{pop_method}|{MOLECULE}|mu_ref"],
        ATOMS,
        caption=(
            f"{MOLECULE}, {THEORY}, mo, {pop_method}: per-atom dipole, "
            "electronic/nuclear split (wb97x-d3bj/aug-pc-1, O at origin, Debye)"
        ),
    )
    atom_table_elec_nuc_only(
        a[f"{pop_method}|{MOLECULE}|mu_direct_elec"],
        a[f"{pop_method}|{MOLECULE}|mu_nuc"],
        ATOMS,
        caption=f"{MOLECULE}, {pop_method}: direct electronic + nuclear only (Debye)",
        elec_label=r"$\mu_{\mathrm{elec}}^{\mathrm{direct}}$",
    )
    atom_table_elec_nuc_only(
        a[f"{pop_method}|{MOLECULE}|mu_K_elec"],
        a[f"{pop_method}|{MOLECULE}|mu_nuc"],
        ATOMS,
        caption=f"{MOLECULE}, {pop_method}: AD electronic + nuclear only (Debye)",
        elec_label=r"$\mu_{\mathrm{elec}}^{\mathrm{AD}}$",
    )
