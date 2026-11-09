#!/usr/bin/env python
# -*- coding: utf-8 -*

import os
import sys

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from functools import reduce

import numpy as np
import pyscfad
from pyscfad import gto, scf, dft
from pyscfad import config_update
from pyscfad import ops

import decodense_ad
from tools_ad import mf_info as mf_info_AD, make_rdm1 as make_rdm1_AD
from orbitals_ad import assign_rdm1s as assign_rdm1s_AD

import decodense
from decodense.tools import mf_info, make_natorb

import jax
import jax.numpy as jnp


def mom_occ_AD_(mf, occorb, setocc):
    """Use maximum overlap method to determine occupation number for each orbital in every iteration."""

    if mf.mol.spin != (np.sum(setocc[0]) - np.sum(setocc[1])):
        raise ValueError(
            "Wrong occupation setting for restricted open-shell calculation."
        )
    occorb = ops.to_numpy(occorb)
    setocc = ops.to_numpy(setocc)
    coef_occ_a = occorb[:, setocc[0] > 0]
    coef_occ_b = occorb[:, setocc[1] > 0]

    nocc_a = int(np.sum(setocc[0]))
    nocc_b = int(np.sum(setocc[1]))

    def get_occ(mo_energy=None, mo_coeff=None):
        if mo_energy is None:
            mo_energy = mf.mo_energy
        if mo_coeff is None:
            mo_coeff = mf.mo_coeff
        # ROHF: one set of spatial orbitals, shared by both spins
        s = mf.get_ovlp()
        s_a = jnp.linalg.multi_dot((coef_occ_a.conj().T, s, mo_coeff))
        s_b = jnp.linalg.multi_dot((coef_occ_b.conj().T, s, mo_coeff))
        idx_a = jnp.argsort(jnp.einsum("ij,ij->j", s_a, s_a))[::-1]
        idx_b = jnp.argsort(jnp.einsum("ij,ij->j", s_b, s_b))[::-1]
        mo_occ = jnp.zeros(setocc.shape, dtype=jnp.float64)
        mo_occ = mo_occ.at[0, idx_a[:nocc_a]].set(1.0)
        mo_occ = mo_occ.at[1, idx_b[:nocc_b]].set(1.0)
        return mo_occ[0, :] + mo_occ[1, :]

    mf.get_occ = get_occ
    return mf


# init molecule
mol = gto.Mole(
    atom="""
        C  0.00000000     0.00000000    -0.06142879
        H  0.00000000     0.98919961     0.36571104
        H  0.00000000    -0.98919961     0.36571104
    """,
    verbose=0,
    output=None,
    basis="pcseg1",
    spin=2,
)


# ground state mf calc
mf_gs = pyscfad.scf.ROHF(mol)
mf_gs.conv_tol = 1.0e-10
mf_gs.kernel()
rdm1_gs = mf_gs.make_rdm1()

# convert mo coefficients and mo occupation to unrestricted quantities
mo_coeff = jnp.asarray((mf_gs.mo_coeff,) * 2)
mo_occ = jnp.asarray((jnp.zeros(mf_gs.mo_occ.size, dtype=jnp.float64),) * 2)
mo_occ = mo_occ.at[0, jnp.where(0.0 < mf_gs.mo_occ)[0]].add(1.0)
mo_occ = mo_occ.at[1, jnp.where(1.0 < mf_gs.mo_occ)[0]].add(1.0)

# excited state mf calc
mo_occ = mo_occ.at[0, 4].set(0.0)
mo_occ = mo_occ.at[0, 5].set(1.0)
mf_ex = pyscfad.scf.ROHF(mol).density_fit(auxbasis="weigend", only_dfj=True)
mf_ex.conv_tol = 1.0e-10
mf_ex = mom_occ_AD_(mf_ex, mo_coeff[0], mo_occ)
dm = mf_ex.make_rdm1(mo_coeff[0], mo_occ[0] + mo_occ[1])
mf_ex.kernel(dm)
rdm1_ex = mf_ex.make_rdm1()

# dm_sum & dm_delta
rdm1_sum = rdm1_ex + rdm1_gs
rdm1_delta = rdm1_ex - rdm1_gs

mo_coeff, mo_occ = make_natorb(mol, mf_ex.mo_coeff, rdm1_delta, thres=1.0e-12)

# decomposition
# default part_method = "mo"
decomp = decodense_ad.DecompCls(pop_method="mulliken", part="atoms", ndo=True)
res = decodense_ad.main(mol, decomp, mf_ex, mo_coeff, mo_occ, rdm1=rdm1_sum)

print(res)


# # ground state mf calc
# mf_gs = pyscfad.scf.ROHF(mol)
# mf_gs.conv_tol = 1.0e-10
# mf_gs.kernel()
# rdm1_gs = mf_gs.make_rdm1()

# # convert mo coefficients and mo occupation to unrestricted quantities
# mo_coeff = jnp.asarray((mf_gs.mo_coeff,) * 2)
# mo_occ = jnp.asarray((jnp.zeros(mf_gs.mo_occ.size, dtype=jnp.float64),) * 2)
# mo_occ = mo_occ.at[0, jnp.where(0.0 < mf_gs.mo_occ)[0]].add(1.0)
# mo_occ = mo_occ.at[1, jnp.where(1.0 < mf_gs.mo_occ)[0]].add(1.0)

# # excited state mf calc
# mo_occ = mo_occ.at[0, 4].set(0.0)
# mo_occ = mo_occ.at[0, 5].set(1.0)
# mf_ex = pyscfad.scf.ROHF(mol).density_fit(auxbasis="weigend", only_dfj=True)
# mf_ex.conv_tol = 1.0e-10
# mf_ex = mom_occ_AD_(mf_ex, mo_coeff[0], mo_occ)
# dm = mf_ex.make_rdm1(mo_coeff[0], mo_occ[0] + mo_occ[1])
# mf_ex.kernel(dm)
# rdm1_ex = mf_ex.make_rdm1()

# # dm_sum & dm_delta
# rdm1_sum = rdm1_ex + rdm1_gs
# rdm1_delta = rdm1_ex - rdm1_gs

# # get mo coefficients as unrestricted quantities
# c = jnp.asarray((mf_ex.mo_coeff,) * 2)

# # overlap matrix
# s = mol.intor_symmetric("int1e_ovlp")

# # ao to mo transformation of dm difference
# rdm1_mo = jnp.einsum("xpi,pq,xqr,rs,xsj->xij", c, s, rdm1_delta, s, c)

# # diagonalize dm difference to get natural difference orbitals
# occ_no, u = jnp.linalg.eigh(rdm1_mo)

# # transform to ndo basis
# mo_no = jnp.einsum("xip,xpj->xij", c, u)


# idx_alpha = np.where(np.abs(ops.to_numpy(occ_no[0])) >= 1.0e-12)[0]
# idx_beta = np.where(np.abs(ops.to_numpy(occ_no[1])) >= 1.0e-12)[0]

# # retain only the significant ndos
# mo_coeff = (
#     mo_no[0][:, idx_alpha],
#     mo_no[1][:, idx_beta],
# )
# mo_occ = (
#     occ_no[0][idx_alpha],
#     occ_no[1][idx_beta],
# )

# mf_ex, rdm1_sum, mo_coeff, mo_occ = _ndo_pipeline()

# # decomposition
# # default part_method = "mo"
# decomp = decodense_ad.DecompCls(pop_method="mulliken", part="atoms", ndo=True)
# res = decodense_ad.main(mol, decomp, mf_ex, mo_coeff, mo_occ, rdm1=rdm1_sum)

# print(res)
