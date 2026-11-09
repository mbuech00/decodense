#!/usr/bin/env python
# -*- coding: utf-8 -*

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import jax.numpy as jnp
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
mf = dft.RKS(mol, xc="pbe0")
mf.conv_tol = 1.0e-12
mf.conv_tol_grad = 1.0e-10
mf.kernel()

mo_coeff_ad, mo_occ_ad = mf_info_AD(mf)

# decomposition
# default part_method = "mo"
decomp_ad = decodense_ad.DecompCls(pop_method="iao", part="bonds")
res_ad = decodense_ad.main(mol, decomp_ad, mf, mo_coeff_ad)

print(res_ad)


mo_coeff, mo_occ = mf_info(mf)

# decomposition
# default part_method = "mo"
decomp = decodense.DecompCls(pop_method="iao", part="bonds")
res = decodense.main(mol, decomp, mf, tuple(np.array(c) for c in mo_coeff))

print(res)

# compare, component by component
print("\n--- max |AD - real decodense| per component ---")
for key in res_ad.res_dict:
    if key == "Symm.":
        continue
    diff = np.abs(np.asarray(res_ad.res_dict[key]) - np.asarray(res.res_dict[key])).max()
    print(f"  {str(key):12s} {diff:.3e}")


# --- testing schemes_ad ---

# Test 

