#!/usr/bin/env python
# -*- coding: utf-8 -*

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from pyscfad import gto, scf, dft
from pyscfad.lo import boys

from pyscf import gto as pyscf_gto, dft as pyscf_dft
from pyscf.lo import boys as pyscf_boys

import decodense_ad
from tools_ad import mf_info as mf_info_AD

import decodense
from decodense.tools import mf_info

# init molecule
mol = gto.Mole(
    atom="""
        O  0.00000000  0.00000000  0.00000000
        H -0.75390364  0.00000000 -0.58783729
        H  0.75390364  0.00000000 -0.58783729
    """,
    verbose=0,
    output=None,
    basis="pcseg1",
)

# mf calc
mf = dft.UKS(mol, xc="pbe0")
mf.conv_tol = 1.0e-12
mf.conv_tol_grad = 1.0e-10
mf.kernel()


# Foster-Boys localization
def localize(mol, mo_coeff_occ):
    mo_coeff_occ = np.asarray(mo_coeff_occ)
    loc = boys.Boys(mol, mo_coeff_occ)
    loc.conv_tol = 1.0e-10
    return loc.kernel(mo_coeff_occ)


# decomposition
mo_coeff_ad, mo_occ_ad = mf_info_AD(mf)
mo_coeff_loc_ad = (localize(mol, mo_coeff_ad[0]), localize(mol, mo_coeff_ad[1]))
decomp_ad = decodense_ad.DecompCls(pop_method="iao", part="atoms", mo_basis="fb")
res_ad = decodense_ad.main(mol, decomp_ad, mf, mo_coeff_loc_ad, mo_occ_ad)
print(res_ad)

# decodense
mo_coeff_plain, mo_occ_plain = mf_info(mf)
mo_coeff_loc_plain = (
    localize(mol, np.array(mo_coeff_plain[0])),
    localize(mol, np.array(mo_coeff_plain[1])),
)
decomp_plain = decodense.DecompCls(pop_method="iao", part="atoms", mo_basis="fb")
res_plain = decodense.main(
    mol, decomp_plain, mf, tuple(np.array(c) for c in mo_coeff_loc_plain)
)
print(res_plain)

# fully plain pyscf: own mol, own SCF, own Boys localizer -- no pyscfad at all,
# checks that pyscfad's SCF/localization reproduce plain pyscf's numbers
mol_pyscf = pyscf_gto.Mole()
mol_pyscf.atom = mol.atom
mol_pyscf.basis = mol.basis
mol_pyscf.verbose = 0
mol_pyscf.build()

mf_pyscf = pyscf_dft.UKS(mol_pyscf, xc="pbe0")
mf_pyscf.conv_tol = 1.0e-12
mf_pyscf.conv_tol_grad = 1.0e-10
mf_pyscf.kernel()

mo_coeff_pyscf, mo_occ_pyscf = mf_info(mf_pyscf)


def localize_pyscf(mol, mo_coeff_occ):
    loc = pyscf_boys.Boys(mol, mo_coeff_occ)
    loc.conv_tol = 1.0e-10
    return loc.kernel(mo_coeff_occ)


mo_coeff_loc_pyscf = (
    localize_pyscf(mol_pyscf, mo_coeff_pyscf[0]),
    localize_pyscf(mol_pyscf, mo_coeff_pyscf[1]),
)
decomp_pyscf = decodense.DecompCls(pop_method="iao", part="atoms", mo_basis="fb")
res_pyscf = decodense.main(mol_pyscf, decomp_pyscf, mf_pyscf, mo_coeff_loc_pyscf)
print(res_pyscf)

# compare, component by component
print("\n--- max |AD - real decodense| per component ---")
for key in res_ad.res_dict:
    diff = np.abs(
        np.asarray(res_ad.res_dict[key]) - np.asarray(res_plain.res_dict[key])
    ).max()
    print(f"  {str(key):12s} {diff:.3e}")

print("\n--- max |pyscfad mf+loc - plain pyscf mf+loc| per component ---")
for key in res_ad.res_dict:
    diff = np.abs(
        np.asarray(res_ad.res_dict[key]) - np.asarray(res_pyscf.res_dict[key])
    ).max()
    print(f"  {str(key):12s} {diff:.3e}")
