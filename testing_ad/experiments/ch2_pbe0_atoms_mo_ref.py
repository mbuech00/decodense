#!/usr/bin/env python
# -*- coding: utf-8 -*

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from pyscfad import gto, scf, dft

import decodense_ad
from tools_ad import mf_info as mf_info_AD

import decodense
from decodense.tools import mf_info

# init molecule
mol = gto.Mole()
mol.atom = """
    C  0.00000000     0.00000000    -0.06142879
    H  0.00000000     0.98919961     0.36571104
    H  0.00000000    -0.98919961     0.36571104
"""
mol.verbose = 0
mol.basis = "pcseg1"
mol.spin = 2
mol.build()

# mean-field calculation (CH2 triplet carbene -> unrestricted)
mf = dft.UKS(mol, xc="pbe0")
mf.conv_tol = 1.0e-12
mf.kernel()

# reference atomic energies
atom_ref_dict = {
    "H": -0.500429058214292,
    "C": -37.63763262290564,
}

# decodense AD decomposition
mo_coeff_ad, mo_occ_ad = mf_info_AD(mf)
decomp_ad = decodense_ad.DecompCls(
    pop_method="iao",
    part="atoms",
    atom_ref=atom_ref_dict,
    write="numpy",
    writename="ch2_rdm1",
)
res_ad = decodense_ad.main(mol, decomp_ad, mf, mo_coeff_ad, mo_occ_ad)
print(res_ad)

# decodense
mo_coeff_plain, mo_occ_plain = mf_info(mf)
decomp_plain = decodense.DecompCls(
    pop_method="iao", part="atoms", atom_ref=atom_ref_dict
)
res_plain = decodense.main(
    mol, decomp_plain, mf, tuple(np.array(c) for c in mo_coeff_plain)
)
print(res_plain)

# compare, component by component
print("\n--- max |AD - real decodense| per component ---")
for key in res_ad.res_dict:
    diff = np.abs(
        np.asarray(res_ad.res_dict[key]) - np.asarray(res_plain.res_dict[key])
    ).max()
    print(f"  {str(key):12s} {diff:.3e}")
