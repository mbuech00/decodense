#!/usr/bin/env python
# -*- coding: utf-8 -*

""" """

import os
import numpy as np


def _path(theory, scheme, diff_method, outdir="."):
    return os.path.join(outdir, f"checks_{theory}_{scheme}_{diff_method}.npz")


def save_checks(
    theory,
    scheme,
    diff_method,
    check_names,
    molecule_names,
    values,
    pop_methods=None,
    outdir=".",
):
    """
    this function saves one run's results to a .npz file
    """
    kwargs = dict(
        values=np.asarray(values),
        checks=np.array(check_names),
        molecules=np.array(molecule_names),
        theory=np.array(theory),
        scheme=np.array(scheme),
        diff_method=np.array(diff_method),
    )
    if pop_methods is not None:
        kwargs["pop_methods"] = np.array(pop_methods)
    np.savez(_path(theory, scheme, diff_method, outdir), **kwargs)


def load_checks(theory, scheme, diff_method, outdir="."):
    """
    this function loads one run's results back from its .npz file
    """
    return dict(np.load(_path(theory, scheme, diff_method, outdir)))


def diff_checks(a, b):
    """
    this function returns a's values minus b's values
    """
    if not np.array_equal(a["checks"], b["checks"]):
        raise ValueError("check names differ between the two runs")
    if not np.array_equal(a["molecules"], b["molecules"]):
        raise ValueError("molecule names differ between the two runs")
    if ("pop_methods" in a) != ("pop_methods" in b):
        raise ValueError("one run has pop_methods and the other doesn't")
    if "pop_methods" in a and not np.array_equal(a["pop_methods"], b["pop_methods"]):
        raise ValueError("pop_methods differ between the two runs")
    return a["values"] - b["values"]


def _values_path(theory, scheme, diff_method, outdir="."):
    return os.path.join(outdir, f"values_{theory}_{scheme}_{diff_method}.npz")


def save_values(theory, scheme, diff_method, arrays, outdir="."):
    """
    this function saves the raw per-atom/per-orbital quantity arrays
    """
    np.savez(_values_path(theory, scheme, diff_method, outdir), **arrays)


def load_values(theory, scheme, diff_method, outdir="."):
    """
    this function loads the raw quantity arrays back from their .npz file
    """
    return dict(np.load(_values_path(theory, scheme, diff_method, outdir)))


def diff_values(a, b):
    """
    this function returns a's arrays minus b's, elementwise
    """
    missing = set(a) ^ set(b)
    if missing:
        raise ValueError(f"runs don't cover the same quantities: {sorted(missing)}")
    result = {}
    for k in a:
        result[k] = a[k] - b[k]
    return result


def format_value(values):
    """
    collapse a value (or list of values, e.g. one per pop_method) into a display
    string: below 1e-10 -> "0", below 1e-8 -> "0*", otherwise \\sci{mantissa}{exp}
    (or a \\sci{..}--\\sci{..} range, if the values span more than one order of
    magnitude)
    """
    values = np.atleast_1d(values)
    lo, hi = float(np.min(np.abs(values))), float(np.max(np.abs(values)))
    if hi < 1e-10:
        return "0"
    if hi < 1e-8:
        return "0*"

    def sci(x):
        exp = int(np.floor(np.log10(x)))
        mant = round(x / 10**exp)
        if mant == 10:
            mant, exp = 1, exp + 1
        return f"\\sci{{{mant}}}{{{exp}}}"

    lo_s, hi_s = sci(lo), sci(hi)
    return hi_s if lo_s == hi_s else f"{lo_s}--{hi_s}"


CHECK_LABELS = {
    "energy, jax vs real decodense": r"$\Delta E$",
    # mo/ao-scheme names
    "orb_1, ad vs fd": r"$\Delta\mathrm{o}_1$",
    "orb_1 sums to zero over atoms": r"$\Sigma\mathrm{o}_1$",
    "mu_K, ad vs fd": r"$\Delta\mu_K$",
    "sum_K mu_K vs mf.dip_moment": r"$\Sigma\mu_K$",
    "identity mu_K_A + orb_1 = mu_K_B": "id.",
    "mu_direct vs mu_ad": r"$\Delta\mu$",
    "mu_direct vs mu_ad (route A vs B)": r"$\Delta\mu$",
    # orbitals-scheme names
    "orb response, ad vs fd": r"$\Delta\mathrm{o}$",
    "orb response sums to zero (both spins)": r"$\Sigma\mathrm{o}$",
    "mu_orb, ad vs fd": r"$\Delta\mu_{\mathrm{o}}$",
    "sum mu_ad vs electronic dipole": r"$\Sigma\mu$",
    "identity mu_direct + orb_response = mu_ad": r"id.$'$",
    # orb_1 magnitude stats
    "orb_1 max": r"$\max|\mathrm{o}_1|$",
    "orb_1 min": r"$\min|\mathrm{o}_1|$",
    "orb_1 mean": r"$\mathrm{mean}|\mathrm{o}_1|$",
}


CHECK_ORDER_MO_AO = [
    "energy, jax vs real decodense",
    "orb_1, ad vs fd",
    "orb_1 sums to zero over atoms",
    "mu_K, ad vs fd",
    "mu_direct vs mu_ad",
    "mu_direct vs mu_ad (route A vs B)",
    "sum_K mu_K vs mf.dip_moment",
    "identity mu_K_A + orb_1 = mu_K_B",
]

CHECK_ORDER_ORBITALS = [
    "energy, jax vs real decodense",
    "orb response, ad vs fd",
    "orb response sums to zero (both spins)",
    "mu_orb, ad vs fd",
    "mu_direct vs mu_ad",
    "sum mu_ad vs electronic dipole",
    "identity mu_direct + orb_response = mu_ad",
]


def _ordered_checks(check_names):
    """
    this function returns check_names sorted into the canonical display order
    (mo/ao-style or orbitals-style, whichever one actually contains these check
    names), falling back to the given order for anything unrecognized
    """
    check_names = list(check_names)
    order = (
        CHECK_ORDER_ORBITALS
        if any(
            c in CHECK_ORDER_ORBITALS and c not in CHECK_ORDER_MO_AO
            for c in check_names
        )
        else CHECK_ORDER_MO_AO
    )
    known = [c for c in order if c in check_names]
    unknown = [c for c in check_names if c not in order]
    return known + unknown


THEORY_LABELS = {
    "dft": "DFT (RKS, UKS*)",
    "hf": "HF (HF, UHF*)",
}


def _display_molecule(name):
    """
    this function renders a molecule name for the table header: "X (uhf)" -> "X*"
    """
    return name[: -len(" (uhf)")] + "*" if name.endswith(" (uhf)") else name


def to_latex_table(data, label=None, fmt=None):
    """
    this function builds one LaTeX table block (as used in the decodense AD
    consistency-check writeup) from a loaded-checks dict (as returned by
    load_checks). the caption is built automatically from the saved
    theory/scheme/diff_method, unless label overrides it. fmt overrides how a
    cell is rendered (default: format_value, i.e. \\sci{mantissa}{exponent}).
    """
    if fmt is None:
        fmt = format_value
    values = np.asarray(data["values"])
    check_names = data["checks"]
    molecule_names = data["molecules"]
    theory = str(data["theory"])
    if label is None:
        theory_label = THEORY_LABELS.get(theory, theory.upper())
        label = f"{theory_label}, {data['scheme']}, {data['diff_method']}"
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{6pt}",
        r"\rowcolors{4}{white}{rowstripe}",
        r"\begin{tabular}{@{}l *{%d}{c}@{}}" % len(molecule_names),
        r"\toprule",
        r"\rowcolor{headergray}",
        " & "
        + " & ".join(f"{{{_display_molecule(m)}}}" for m in molecule_names)
        + r" \\",
        r"\midrule",
        r"\multicolumn{%d}{l}{\textbf{%s}} \\" % (len(molecule_names) + 1, label),
        r"\midrule",
    ]
    check_index = {c: i for i, c in enumerate(check_names)}
    for check in _ordered_checks(check_names):
        i = check_index[check]
        row_values = values[..., i, :] if values.ndim == 3 else values[i]
        cells = [fmt(row_values[..., j]) for j in range(len(molecule_names))]
        lines.append(f"{CHECK_LABELS.get(check, check)} &")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


QUANTITY_LABELS = {
    "energy": r"$E$",
    "orb_1": r"$\mathrm{o}_1$",
    "mu_K": r"$\mu_K$",
    "energy_alpha": r"$E^{\alpha}$",
    "energy_beta": r"$E^{\beta}$",
    "orb_response_alpha": r"$\mathrm{o}^{\alpha}$",
    "orb_response_beta": r"$\mathrm{o}^{\beta}$",
    "mu_orb_alpha": r"$\mu_{\mathrm{o}}^{\alpha}$",
    "mu_orb_beta": r"$\mu_{\mathrm{o}}^{\beta}$",
}


def to_latex_diff_table(theory, scheme, a_mode="jacrev", b_mode="jacfwd", outdir="."):
    """
    this function builds a LaTeX table of max |a - b| per molecule for every
    saved quantity (and every pop_method, for the mo scheme)
    """
    d = diff_values(
        load_values(theory, scheme, a_mode, outdir),
        load_values(theory, scheme, b_mode, outdir),
    )

    molecules, rows = [], {}
    for key, arr in d.items():
        parts = key.split("|")
        quantity, mol = parts[-1], parts[-2]
        pop = parts[0] if len(parts) == 3 else None
        label = QUANTITY_LABELS.get(quantity, quantity)
        if pop is not None:
            label = f"{pop.replace('_', r'\_')}, {label}"
        if mol not in molecules:
            molecules.append(mol)
        rows.setdefault(label, {})[mol] = float(np.abs(arr).max())

    theory_label = THEORY_LABELS.get(theory, theory.upper())
    caption = f"{theory_label}, {scheme}: $|{a_mode} - {b_mode}|$"

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{6pt}",
        r"\rowcolors{4}{white}{rowstripe}",
        r"\begin{tabular}{@{}l *{%d}{c}@{}}" % len(molecules),
        r"\toprule",
        r"\rowcolor{headergray}",
        " & " + " & ".join(f"{{{_display_molecule(m)}}}" for m in molecules) + r" \\",
        r"\midrule",
        r"\multicolumn{%d}{l}{\textbf{%s}} \\" % (len(molecules) + 1, caption),
        r"\midrule",
    ]
    for label in sorted(rows):
        cells = [format_value(rows[label].get(m, 0.0)) for m in molecules]
        lines.append(f"{label} &")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def to_latex_diff_table_old_new(theory, scheme, old, new):
    """
    this function builds a LaTeX table of max |a - b| per molecule for every
    saved quantity (and every pop_method, for the mo scheme)
    """
    d = diff_values(old, new)

    molecules, rows = [], {}
    for key, arr in d.items():
        parts = key.split("|")
        quantity, mol = parts[-1], parts[-2]
        pop = parts[0] if len(parts) == 3 else None
        label = QUANTITY_LABELS.get(quantity, quantity)
        if pop is not None:
            label = f"{pop.replace('_', r'\_')}, {label}"
        if mol not in molecules:
            molecules.append(mol)
        rows.setdefault(label, {})[mol] = float(np.abs(arr).max())

    theory_label = THEORY_LABELS.get(theory, theory.upper())
    caption = f"{theory_label}, {scheme}: old vs new"

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{6pt}",
        r"\rowcolors{4}{white}{rowstripe}",
        r"\begin{tabular}{@{}l *{%d}{c}@{}}" % len(molecules),
        r"\toprule",
        r"\rowcolor{headergray}",
        " & " + " & ".join(f"{{{_display_molecule(m)}}}" for m in molecules) + r" \\",
        r"\midrule",
        r"\multicolumn{%d}{l}{\textbf{%s}} \\" % (len(molecules) + 1, caption),
        r"\midrule",
    ]
    for label in sorted(rows):
        cells = [format_value(rows[label].get(m, 0.0)) for m in molecules]
        lines.append(f"{label} &")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)
