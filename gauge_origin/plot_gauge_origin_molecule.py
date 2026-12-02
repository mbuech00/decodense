#!/usr/bin/env python
# -*- coding: utf-8 -*

# Draws atomic dipoles on a molecule, for 3 different gauge origins.
# Usage: python plot_gauge_origin_molecule.py xyz/pentanal.xyz

import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from pyscf import gto, scf
from pyscf.opentrustregion import PipekMezeyOTR, mf_to_otr

import decodense
from decodense.orbitals import assign_rdm1s

pd.set_option("display.max_columns", None)   # never truncate decodense's tables
pd.set_option("display.width", 200)

XYZ_FILE = sys.argv[1] if len(sys.argv) > 1 else "xyz/h2o.xyz"
SHIFTS = [0.0, 5.0, 10.0]          # gauge origins to compare, in bohr
AU_TO_DEBYE = 2.54174623
BOHR = 0.52917721092               # 1 bohr in angstrom

# colour, dot size for each element
ELEMENTS = {"H": ("white", 150), "C": ("0.55", 330),
            "N": ("#9b59b6", 350), "O": ("#f0c419", 350)}

RULERS = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
LABEL_ALL_UP_TO = 6     # label every arrow only up to this many atoms
LABEL_LONGEST = 4       # else label at most this many
SAME_VALUE = 0.12       # arrows within 12% count as "the same value"


# ----------------------------------------------------------------- chemistry

mol = gto.M(atom=XYZ_FILE, basis="pcseg1", verbose=0, output=None)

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

mo_coeff = (loc_coeff, loc_coeff)          # closed shell: alpha == beta
mo_occ = (np.ones(occ_mo.size), np.ones(occ_mo.size))

# partial charge of each atom: nuclear charge minus assigned electrons
weights = assign_rdm1s(mol, mf, mo_coeff, mo_occ, "MINAO", "iao", False, 0)
electrons = np.asarray(weights[0]).sum(0) + np.asarray(weights[1]).sum(0)
nuclear_charge = mol.atom_charges().astype(float)
charges = nuclear_charge - electrons

positions = mol.atom_coords()              # bohr, shape (atom, 3)

# the 2 directions the molecule is widest in; the gauge origin slides along the 1st
spread = positions.max(0) - positions.min(0)
across, up = np.argsort(spread)[::-1][:2]
axis_name = "xyz"


def decompose(shift):
    """Run decodense once, with the gauge origin moved by `shift` bohr."""
    origin = np.zeros(3)
    origin[across] = shift
    decomp = decodense.DecompCls(pop_method="iao", part="atoms", prop="dipole",
                                 gauge_origin=list(origin))
    return origin, decodense.main(mol, decomp, mf, mo_coeff, mo_occ)


# one decomposition per gauge origin; kept for both the plot and the printout
results = [decompose(shift) for shift in SHIFTS]

nuc = np.array([np.asarray(res.struct) for _, res in results]) * AU_TO_DEBYE
elec = np.array([np.asarray(res.el) for _, res in results]) * AU_TO_DEBYE
tot = np.array([np.asarray(res.tot) for _, res in results]) * AU_TO_DEBYE

# mu_local: mu_tot with the point-charge term q_K*(R_K - R_gauge) removed.
# it must NOT depend on the gauge origin -- checked right below
local = np.array([
    np.asarray(res.tot) - charges.reshape(-1, 1) * (positions - origin)
    for origin, res in results
]) * AU_TO_DEBYE

assert np.allclose(nuc + elec, tot)        # the two halves must add up
assert np.allclose(local[0], local[-1])    # local must not depend on the origin

# charge-transfer term: charge times the atom's FIXED position, so it never
# moves either. mu_local + this sums to pyscf's own dipole -- see the printout
ct_once = charges.reshape(-1, 1) * positions * AU_TO_DEBYE
ct = np.tile(ct_once, (len(SHIFTS), 1, 1))

RED, BLUE, GREEN, ORANGE, PURPLE = "#c44e52", "#4c72b0", "#55a868", "#dd8452", "#9b59b6"

# label, the data, colour, how much longer the arrow is drawn than mu_tot's
rows = [
    (r"$\mu_{\mathrm{nuc}}$",   nuc,   RED,    2.0),
    (r"$\mu_{\mathrm{elec}}$",  elec,  BLUE,   2.0),
    (r"$\mu_{\mathrm{tot}}$",   tot,   GREEN,  1.0),
    (r"$\mu_{\mathrm{local}}$", local, ORANGE, 1.0),
    (r"$q_K R_K$",              ct,    PURPLE, 1.0),
]


# ------------------------------------------------------------------- scaling

ARROW_ROOM = 0.70 * max(spread[across], spread[up]) + 3.2   # longest arrow, bohr

scales, rulers = [], []
for _, dipoles, _, stretch in rows:
    longest = max(np.linalg.norm(dipoles[..., [across, up]], axis=-1).max(), 1e-6)
    scales.append(stretch * ARROW_ROOM / longest)
    rulers.append(max((n for n in RULERS if n <= 0.30 * longest), default=RULERS[0]))

# mu_local and q_K*R_K get a round 1 debye ruler, same bar length as mu_tot's
TOT_ROW = 2
bar_length = rulers[TOT_ROW] * scales[TOT_ROW]
for row in (3, 4):
    rulers[row], scales[row] = 1.0, bar_length

# the picture frame follows the molecule + gauge origins, not the (much
# longer) arrow tips -- the big nuc/elec arrows are simply allowed to run off
margin = 0.55 * max(spread[across], spread[up]) + 2.0
x_min = min(positions[:, across].min(), min(SHIFTS)) - margin
x_max = max(positions[:, across].max(), max(SHIFTS)) + margin
y_min = min(positions[:, up].min() - margin, -3.0)
y_max = max(positions[:, up].max() + margin, 3.0)
width, height = x_max - x_min, y_max - y_min

# bonds: close atoms, but never H-H
bonds = [(i, j) for i in range(mol.natm) for j in range(i + 1, mol.natm)
         if np.linalg.norm(positions[i] - positions[j]) * BOHR < 1.75
         and not (mol.elements[i] == "H" and mol.elements[j] == "H")]


def pick_labels(lengths):
    """Which arrows get a number: the longest ones, skipping near-duplicates."""
    if mol.natm <= LABEL_ALL_UP_TO:
        return set(range(mol.natm))
    chosen = []
    for i in np.argsort(lengths)[::-1]:
        if len(chosen) >= LABEL_LONGEST:
            break
        if not any(abs(lengths[i] - lengths[j]) <= SAME_VALUE * lengths[j]
                   for j in chosen):
            chosen.append(i)
    return set(chosen)


def label_spot(start, step):
    """Where to put the number: past the tip, or where the arrow leaves the frame."""
    reach = 1.0
    for k, (lo, hi) in enumerate(((x_min, x_max), (y_min, y_max))):
        if step[k] > 1e-9:
            reach = min(reach, (hi - 0.6 - start[k]) / step[k])
        elif step[k] < -1e-9:
            reach = min(reach, (lo + 0.6 - start[k]) / step[k])
    reach = min(max(reach, 0.0), 1.0)
    extra = 0.55 if reach >= 1.0 else 0.0
    return start + reach * step + extra * step / max(np.linalg.norm(step), 1e-9)


# -------------------------------------------------------------------- figure

panel_width = 5.4
fig, axes = plt.subplots(len(rows), len(SHIFTS),
                         figsize=(panel_width * len(SHIFTS) + 1.3,
                                  len(rows) * panel_width * height / width + 2.1))

for row, (label, dipoles, colour, _) in enumerate(rows):
    scale, ruler = scales[row], rulers[row]

    for col, shift in enumerate(SHIFTS):
        ax = axes[row, col]

        # draw the molecule
        for i, j in bonds:
            ax.plot(positions[[i, j], across], positions[[i, j], up],
                    color="0.86", lw=3.5, solid_capstyle="round", zorder=1)
        for i in range(mol.natm):
            face, size = ELEMENTS.get(mol.elements[i], ("0.6", 250))
            ax.scatter(positions[i, across], positions[i, up], s=0.62 * size,
                       c=face, edgecolors="0.6", linewidths=0.8, zorder=2)
            ax.annotate(str(i), positions[i, [across, up]], fontsize=7,
                        ha="center", va="center", color="0.3", zorder=3)

        # one arrow per atom
        lengths = np.linalg.norm(dipoles[col][:, [across, up]], axis=-1)
        to_label = pick_labels(lengths)
        for i in range(mol.natm):
            if lengths[i] * scale < 1e-3:
                continue
            step = dipoles[col, i, [across, up]] * scale
            ax.arrow(positions[i, across], positions[i, up], step[0], step[1],
                     facecolor=colour, edgecolor="none", width=0.07,
                     head_width=0.40, head_length=0.36, alpha=0.95,
                     length_includes_head=True, zorder=6)
            if i in to_label:
                full = np.linalg.norm(dipoles[col, i])
                star = "*" if full > 1e-9 and lengths[i] / full < 0.9 else ""
                spot = label_spot(positions[i, [across, up]], step)
                ax.annotate(f"{lengths[i]:.1f}{star}", spot, ha="center",
                            va="center", fontsize=10, color=colour, zorder=7,
                            path_effects=[pe.withStroke(linewidth=2.5,
                                                        foreground="white")])

        ax.scatter([shift], [0.0], marker="x", s=150, c="black",
                   linewidths=2.2, zorder=5)

        # ruler bar: one dipole of known length, so arrow lengths are readable
        bar_y = y_max - 0.16 * height
        ax.plot([x_min + 0.04 * width, x_min + 0.04 * width + ruler * scale],
                [bar_y, bar_y], color="0.2", lw=2.5, zorder=5)
        ax.text(x_min + 0.04 * width, bar_y + 0.025 * height,
                f"{ruler:g} debye", fontsize=11, color="0.2", zorder=5)

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=10, colors="0.3")
        for side in ax.spines.values():
            side.set_color("0.75")
            side.set_linewidth(0.8)

        if row == 0:
            ax.set_title(f"gauge origin {axis_name[across]} = {shift:.0f} bohr",
                         fontsize=14, pad=12)
        if row == len(rows) - 1:
            ax.set_xlabel(f"{axis_name[across]} (bohr)", fontsize=12)
        if col == 0:
            ax.set_ylabel(f"{axis_name[up]} (bohr)", fontsize=12)
        if col == len(SHIFTS) - 1:
            ax.text(1.04, 0.5, label, transform=ax.transAxes, fontsize=13,
                    color=colour, rotation=270, va="center", ha="left")

axes[0, 0].text(0.02, 0.03, "* part of this arrow points out of the page",
                transform=axes[0, 0].transAxes, fontsize=9, color="0.5")

seen = list(dict.fromkeys(mol.elements))
handles = [plt.Line2D([0], [0], marker="o", linestyle="none", markersize=9,
                      markerfacecolor=ELEMENTS.get(e, ("0.6", 0))[0],
                      markeredgecolor="0.3", label=e) for e in seen]
handles += [plt.Line2D([0], [0], color=c, lw=4, label=l) for l, _, c, _ in rows]
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.995),
           ncol=len(handles), frameon=False, fontsize=13)
fig.text(0.5, 0.998, f"{XYZ_FILE}, PBE0/pcseg1, IAO", fontsize=12,
         color="0.35", va="top", ha="center")
fig.subplots_adjust(left=0.055, right=0.90, top=0.87, bottom=0.05,
                    hspace=0.26, wspace=0.12)

out = "molecule_" + XYZ_FILE.split("/")[-1].replace(".xyz", "") + ".png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"saved to {out}")


# --------------------------------------------------------------- the numbers

# decodense's own table for each gauge origin (same as print(res) would give)
for shift, (_, res) in zip(SHIFTS, results):
    print(f"\n--- gauge origin: {shift:.0f} bohr along {axis_name[across]} ---")
    print(res)

ref = mf.dip_moment(unit="DEBYE", verbose=0)   # pyscf's own dipole, for comparison

print("\nreference check: pyscf mf.dip_moment() vs. decodense atoms summed")
for shift, t in zip(SHIFTS, tot):
    summed = t.sum(axis=0)
    print(f"  gauge origin {shift:5.1f} bohr:  pyscf = {ref}  decodense sum = {summed}  "
          f"max diff = {np.abs(ref - summed).max():.2e} D")

# mu_local alone does NOT sum to the molecular dipole -- adding q_K*R_K back
# (the FIXED atom position, not R_K-R_gauge) does, and both stay gauge
# independent on their own
print("\nreference check: sum(mu_local + q_K*R_K) vs. pyscf mf.dip_moment()")
print(f"  mu_local alone, summed over atoms: {local[0].sum(0)}  (NOT the molecular dipole)")
for shift, r in zip(SHIFTS, (local + ct).sum(axis=1)):
    print(f"  gauge origin {shift:5.1f} bohr:  sum(local+q*R) = {r}  pyscf = {ref}  "
          f"max diff = {np.abs(r - ref).max():.2e} D")

# compact summary table, lengths in debye
print(f"\nmoving the gauge origin along {axis_name[across]}, lengths in debye")
print("atom      charge" + "".join(f"      nuc@{s:<4.0f}" for s in SHIFTS)
      + "".join(f"     elec@{s:<4.0f}" for s in SHIFTS)
      + "".join(f"      tot@{s:<4.0f}" for s in SHIFTS) + "      local")
for i in range(mol.natm):
    cols = "".join(f" {np.linalg.norm(a[c, i]):11.3f}"
                   for a in (nuc, elec, tot) for c in range(len(SHIFTS)))
    print(f"{mol.elements[i]:2s} {i:3d} {charges[i]:+9.3f}{cols}"
          f" {np.linalg.norm(local[0, i]):10.3f}")
