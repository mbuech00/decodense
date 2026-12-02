#!/usr/bin/env python
# -*- coding: utf-8 -*

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from pyscf import gto, scf
from pyscf.opentrustregion import PipekMezeyOTR, mf_to_otr

import decodense
from decodense.orbitals import assign_rdm1s

XYZ_FILE = sys.argv[1] if len(sys.argv) > 1 else "xyz/h2o.xyz"
XYZ_FILE2 = sys.argv[2] if len(sys.argv) > 2 else  "xyz/h2o_shifted.xyz"   # optional, drawn dashed
SHIFTS = [0.0, 5.0, 10.0]           # gauge origins to compare, in bohr along z
AU_TO_DEBYE = 2.54174623

RED, BLUE, GREEN, ORANGE, PURPLE = "#c44e52", "#4c72b0", "#55a868", "#dd8452", "#9b59b6"


# ----------------------------------------------------------------- chemistry

def compute(xyz_file):
   
    """All dipoles for one molecule, at every gauge origin in SHIFTS."""
    mol = gto.M(atom=xyz_file, basis="pcseg1", verbose=0, output=None)

    mf = mf_to_otr(scf.RKS(mol, xc="pbe0"))
    mf.conv_tol = 1.0e-10
    mf.kernel()
    mf.stability_check()

    # localize the occupied orbitals
    occ_mo = np.where(mf.mo_occ == 2.0)[0]
    loc = PipekMezeyOTR(mol, mf.mo_coeff[:, occ_mo])
    loc.pop_method = "iao"
    loc.conv_tol = 1e-10
    loc_coeff = loc.kernel()
    loc.stability_check()

    mo_coeff = (loc_coeff, loc_coeff)      
    mo_occ = (np.ones(occ_mo.size), np.ones(occ_mo.size))

    # partial charge per atom: nuclear charge minus assigned electrons
    weights = assign_rdm1s(mol, mf, mo_coeff, mo_occ, "MINAO", "iao", False, 0)
    electrons = np.asarray(weights[0]).sum(0) + np.asarray(weights[1]).sum(0)
    charges = mol.atom_charges().astype(float) - electrons

    positions = mol.atom_coords()      # bohr

    nuc, elec, tot, charge_term, local = [], [], [], [], []
    for shift in SHIFTS:
        origin = np.array([0.0, 0.0, shift])
        decomp = decodense.DecompCls(pop_method="iao", part="atoms", prop="dipole",
                                     gauge_origin=list(origin))
        res = decodense.main(mol, decomp, mf, mo_coeff, mo_occ)

        # same calculation again, only the printed units differ (a.u. -> debye)
        decomp_debye = decodense.DecompCls(pop_method="iao", part="atoms", prop="dipole",
                                           gauge_origin=list(origin), unit="debye")
        res_debye = decodense.main(mol, decomp_debye, mf, mo_coeff, mo_occ)
        print(xyz_file, shift)
        print(res_debye)

        nuc.append(np.asarray(res.struct))
        elec.append(np.asarray(res.el))
        tot.append(np.asarray(res.tot))

        # point charge term q_K*(R_K - R_gauge); subtracting it gives "local"
        point_charge = charges.reshape(-1, 1) * (positions - origin)
        charge_term.append(point_charge)
        local.append(np.asarray(res.tot) - point_charge)

    nuc, elec, tot, charge_term, local = (
        np.asarray(a) * AU_TO_DEBYE for a in (nuc, elec, tot, charge_term, local)
    )

    assert np.allclose(nuc + elec, tot)        # the two halves must add up
    assert np.allclose(local[0], local[-1])    # local must not depend on the origin

    # q_K times the FIXED atom position; local + this sums to the real dipole
    ct = np.tile(charges.reshape(-1, 1) * positions * AU_TO_DEBYE, (len(SHIFTS), 1, 1))

    return dict(mol=mol, charges=charges, nuc=nuc, elec=elec, tot=tot,
                charge_term=charge_term, local=local, ct=ct)


m1 = compute(XYZ_FILE)
m2 = compute(XYZ_FILE2) if XYZ_FILE2 else None


# -------------------------------------------------------------------- figure

# one row per quantity: its dict key, legend label, colour, and whether all
# 3 columns share one scale (needed to see "this doesn't change")
PANEL_GROUPS = [
    ([("nuc", r"$\mu_{\mathrm{nuc}}$", RED), ("elec", r"$\mu_{\mathrm{elec}}$", BLUE)],
     True),
    ([("charge_term", r"$q_K(R_K-R_{\mathrm{gauge}})$", GREEN)], True),
    ([("local", r"$\mu_{\mathrm{local}}$", ORANGE)], True),
    ([("ct", r"$q_K R_K$", PURPLE)], True),   # scale copied from "local" below
]

fig, axes = plt.subplots(len(PANEL_GROUPS), len(SHIFTS),
                         figsize=(3.6 * len(SHIFTS), 3.7 * len(PANEL_GROUPS) + 1.0))


def draw_arrow(ax, dip, colour, dashed):
    """One thin arrow from the origin; dashed = the 2nd geometry."""
    if np.hypot(dip[0], dip[1]) < 1e-9:
        return
    ax.annotate("", xy=dip, xytext=(0.0, 0.0),
                arrowprops=dict(arrowstyle="-|>", color=colour,
                                lw=1.8 if dashed else 2.4,
                                linestyle="--" if dashed else "-", alpha=0.95),
                zorder=3 if dashed else 2)


molecules = (m1, m2) if m2 else (m1,)

local_limit = None   # remembered so the "ct" row can reuse it

for row, (quantities, shared_scale) in enumerate(PANEL_GROUPS):
    is_nuc_row = quantities[0][0] == "nuc"   # col 0 own scale, cols 1&2 shared
    if is_nuc_row:
        cols_1_2_limit = 1.25 * max(np.abs(m[key][1:, :, [0, 2]]).max()
                                    for key, _, _ in quantities for m in molecules)
    elif quantities[0][0] == "ct":
        limit = local_limit
    elif shared_scale:    # one scale for all 3 columns, so growth stays visible
        limit = 1.25 * max(np.abs(m[key][:, :, [0, 2]]).max()
                           for key, _, _ in quantities for m in molecules)
    if quantities[0][0] == "local":
        local_limit = limit

    for col, shift in enumerate(SHIFTS):
        ax = axes[row, col]
        if is_nuc_row:
            limit = (1.25 * max(np.abs(m[key][0][:, [0, 2]]).max()
                                for key, _, _ in quantities for m in molecules)
                     if col == 0 else cols_1_2_limit)
        elif not shared_scale:
            limit = 1.25 * max(np.abs(m[key][col][:, [0, 2]]).max()
                               for key, _, _ in quantities for m in molecules)
        limit = max(limit, 1e-3)

        for key, _, colour in quantities:
            for i in range(m1["mol"].natm):
                draw_arrow(ax, m1[key][col, i, [0, 2]], colour, dashed=False)
            if m2:
                for i in range(m2["mol"].natm):
                    draw_arrow(ax, m2[key][col, i, [0, 2]], colour, dashed=True)

        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3, linewidth=0.6)

        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8)

        if row == 0:
            ax.set_title(rf"$R_{{\mathrm{{gauge}}}} = (0,0,{shift:.0f})\,a_0$", fontsize=11, pad=20)
        if row == len(PANEL_GROUPS) - 1:
            ax.set_xlabel(r"$\mu_x$/ Debye")
        if col == 0:
            ax.set_ylabel(r"$\mu_z$/ Debye")
            # name of each quantity in this row, written in its own colour
            for n, (_, label, colour) in enumerate(quantities):
                ax.text(0.97, 0.97 - 0.09 * n, label, transform=ax.transAxes,
                        color=colour, fontsize=10, va="top", ha="right", fontweight="bold")

handles = []
if m2:
    o1 = [round(float(v), 2) for v in m1["mol"].atom_coords()[0]]
    o2 = [round(float(v), 2) for v in m2["mol"].atom_coords()[0]]
    handles += [
        plt.Line2D([0], [0], color="0.3", lw=1.8, linestyle="-",
                   label=f"h2o with O at {tuple(o1)}"),
        plt.Line2D([0], [0], color="0.3", lw=1.4, linestyle="--",
                   label=f"h2o with O at {tuple(o2)}"),
    ]
legend = fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.98, 1.02),
                    ncol=1, frameon=True, fontsize=10, handlelength=1.5)
legend.get_frame().set_edgecolor("0.6")
legend.get_frame().set_linewidth(0.8)


fig.subplots_adjust(left=0.07, right=0.98, top=0.95, bottom=0.07,
                    hspace=0.25, wspace=0.2)

suffix = Path(XYZ_FILE).stem
if m2:
    suffix += "_vs_" + Path(XYZ_FILE2).stem
out = f"gauge_origin_{suffix}.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"saved to {out}")


# --------------------------------------------------------------- the numbers

def numbers_table(tag, m):
    """One table (as a DataFrame) with every quantity shown in the plot."""
    mol = m["mol"]
    table = {"file": tag, "atom": mol.elements, "charge": m["charges"]}
    for key in ("nuc", "elec", "charge_term"):
        for c, s in enumerate(SHIFTS):
            table[f"|{key}@{s:.0f}|"] = np.linalg.norm(m[key][c], axis=1)
    table["|local|"] = np.linalg.norm(m["local"][0], axis=1)
    table["|ct|"] = np.linalg.norm(m["ct"][0], axis=1)
    return pd.DataFrame(table)


tables = [numbers_table(Path(XYZ_FILE).stem, m1)]
if m2:
    tables.append(numbers_table(Path(XYZ_FILE2).stem, m2))
print(pd.concat(tables, ignore_index=True).round(3).to_string(index=False))
