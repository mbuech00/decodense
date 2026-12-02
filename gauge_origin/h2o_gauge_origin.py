#!/usr/bin/env python
# -*- coding: utf-8 -*

# the smallest case: a single water molecule. one and the same calculation,
# decomposed twice, with the coordinate origin moved in between. the total
# dipole must not care, the per-atom dipoles do.

import numpy as np
import pandas as pd
from pyscf import gto, scf
from pyscf.opentrustregion import PipekMezeyOTR, mf_to_otr

import decodense

pd.set_option("display.width", None)
pd.set_option("display.max_columns", None)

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
mo_coeff = loc.kernel()

# verify optimum is a true minimum
stable, direction = loc.stability_check()

# the two gauge origins to compare, in bohr
gauge_origins = {"origin": [0.0, 0.0, 0.0], "10 bohr along z": [0.0, 0.0, 10.0]}

# decompose once per gauge origin
mu = {}
for label, gauge_origin in gauge_origins.items():
    decomp = decodense.DecompCls(
        pop_method="iao", part="atoms", prop="dipole", gauge_origin=gauge_origin
    )
    res = decodense.main(mol, decomp, mf, mo_coeff)
    mu[label] = np.asarray(res.tot)

    print(f"\n--- gauge origin: {label} ---")
    print(res)

# the total is an observable and must be gauge invariant, the partitioning is not
first, second = mu.values()
print(f"\ntotal identical:    {np.allclose(first.sum(axis=0), second.sum(axis=0))}")
print(f"per atom identical: {np.allclose(first, second)}")
