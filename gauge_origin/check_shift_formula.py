#!/usr/bin/env python
# -*- coding: utf-8 -*

# the per-atom gauge dependence is not vague, it is exactly one term:
#
#     dipole of atom K, origin moved by R  =  dipole at origin  -  R * charge of K
#
# so the slope is that atom's partial charge, nothing else. this script checks
# that. the charges come from decodense's own population analysis and not from
# the dipole shift itself, so this is a real check and not a circular one.

import numpy as np
from pyscf import gto, scf
from pyscf.opentrustregion import PipekMezeyOTR, mf_to_otr

import decodense
from decodense.orbitals import assign_rdm1s

# init molecule
mol = gto.M(
    atom="xyz/h2o.xyz",
    verbose=0,
    output=None,
    basis="pcseg1",
)

# mf calc
mf = mf_to_otr(scf.RKS(mol, xc="pbe0"))
mf.conv_tol = 1.0e-10
mf.kernel()

# verify SCF solution is a true minimum
stable, direction = mf.stability_check()

# occupied orbitals
occ_mo = np.where(mf.mo_occ == 2.0)[0]

# pipek-mezey procedure with OTR
loc = PipekMezeyOTR(mol, mf.mo_coeff[:, occ_mo])
loc.pop_method = "iao"
loc.conv_tol = 1e-10
loc_coeff = loc.kernel()

# verify optimum is a true minimum
stable, direction = loc.stability_check()

# decodense wants orbitals and occupations per spin. this molecule is closed
# shell, so the alpha and the beta set are the same
mo_coeff = (loc_coeff, loc_coeff)
mo_occ = (np.ones(occ_mo.size), np.ones(occ_mo.size))

# how much of each orbital sits on each atom, shape (orbital, atom) per spin
weights = assign_rdm1s(mol, mf, mo_coeff, mo_occ, "MINAO", "iao", False, 0)

# electrons on each atom: add up all orbitals of both spins, shape (atom,)
electrons = np.asarray(weights[0]).sum(axis=0) + np.asarray(weights[1]).sum(axis=0)

# partial charge of each atom: its nuclear charge minus its electrons
nuclear_charges = mol.atom_charges().astype(np.float64)
partial_charges = nuclear_charges - electrons

print("atom   nuclear charge   electrons   partial charge")
for i in range(mol.natm):
    print(
        f"{mol.elements[i]:4s} {nuclear_charges[i]:14.2f} {electrons[i]:11.6f}"
        f" {partial_charges[i]:+16.6f}"
    )
print(f"\nthey add up to {partial_charges.sum():+.1e}, as they must for a neutral molecule")

# decomposition, origin at (0, 0, 0). one dipole vector per atom, shape (atom, 3)
decomp = decodense.DecompCls(
    pop_method="iao", part="atoms", prop="dipole", gauge_origin=[0.0, 0.0, 0.0]
)
dipoles_here = np.asarray(decodense.main(mol, decomp, mf, mo_coeff, mo_occ).tot)

# now move the origin along z, and compare with what the formula says
print("\nshift along z (bohr)   largest deviation from the formula")
for shift in (1.0, 5.0, 10.0, 100.0):
    # the new origin, the same for every atom
    new_origin = np.array([0.0, 0.0, shift])

    # dipole at origin minus (shift times charge). partial_charges has shape
    # (atom,), reshaping it to (atom, 1) multiplies it into all three columns
    predicted = dipoles_here - partial_charges.reshape(-1, 1) * new_origin

    # and what decodense actually computes with that origin
    decomp = decodense.DecompCls(
        pop_method="iao", part="atoms", prop="dipole", gauge_origin=list(new_origin)
    )
    computed = np.asarray(decodense.main(mol, decomp, mf, mo_coeff, mo_occ).tot)

    print(f"{shift:18.1f}   {np.abs(computed - predicted).max():.1e}")
