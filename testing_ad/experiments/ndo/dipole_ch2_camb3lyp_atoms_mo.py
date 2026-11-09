#!/usr/bin/env python
# -*- coding: utf-8 -*

import os
import sys

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from functools import reduce
import numpy as np
import jax
import jax.numpy as jnp

import pyscfad
from pyscfad import gto, scf, dft
from pyscfad import config_update
from pyscfad import ops

import decodense_ad
from tools_ad import mf_info as mf_info_AD, make_rdm1 as make_rdm1_AD, make_natorb
from orbitals_ad import assign_rdm1s as assign_rdm1s_AD

import decodense
from decodense.tools import mf_info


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


def _ndo_pipeline(E, idx_alpha=None, idx_beta=None, return_idx=False):
    """
    ground state -> MOM-tracked excited state -> difference density ->
    natural difference orbitals (NDOs), at a given field E
    """
    # ground state mf calc
    mf_gs = pyscfad.scf.ROHF(mol)
    mf_gs.conv_tol = 1.0e-10
    h1_gs = mf_gs.get_hcore()
    ao_dip = mol.intor_symmetric("int1e_r", comp=3)
    mf_gs.get_hcore = lambda *a, **k: h1_gs + jnp.einsum("x,xij->ij", E, ao_dip)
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
    h1_ex = mf_ex.get_hcore()
    mf_ex.get_hcore = lambda *a, **k: h1_ex + jnp.einsum("x,xij->ij", E, ao_dip)
    mf_ex = mom_occ_AD_(mf_ex, mo_coeff[0], mo_occ)
    dm = mf_ex.make_rdm1(mo_coeff[0], mo_occ[0] + mo_occ[1])
    mf_ex.kernel(dm)
    rdm1_ex = mf_ex.make_rdm1()

    # dm_sum & dm_delta
    rdm1_sum = rdm1_ex + rdm1_gs
    rdm1_delta = rdm1_ex - rdm1_gs

    # diagonalize the difference density into natural difference orbitals,)
    if return_idx:
        mo_coeff, mo_occ, idx = make_natorb(
            mol, mf_ex.mo_coeff, rdm1_delta, idx_alpha, idx_beta, return_idx=True
        )
        return mf_ex, rdm1_sum, mo_coeff, idx
    mo_coeff, mo_occ = make_natorb(mol, mf_ex.mo_coeff, rdm1_delta, idx_alpha, idx_beta)
    return mf_ex, rdm1_sum, mo_coeff, mo_occ


_, _, _, (idx_alpha, idx_beta) = _ndo_pipeline(jnp.zeros(3), return_idx=True)


def decompose_at_field(E):
    """this function returns the full atom-wise ndo decomposition at a given field"""
    mf_ex, rdm1_sum, mo_coeff, mo_occ = _ndo_pipeline(E, idx_alpha, idx_beta)

    # decomposition
    # default part_method = "mo"
    decomp = decodense_ad.DecompCls(pop_method="mulliken", part="atoms", ndo=True)
    return decodense_ad.main(mol, decomp, mf_ex, mo_coeff, mo_occ, rdm1=rdm1_sum)


def energy_at_field(E):
    return decompose_at_field(E).el


def energy_at_field_full(E):
    """
    electronic energy plus the explicit field term
    """
    mf_ex, rdm1_sum, mo_coeff, mo_occ = _ndo_pipeline(E, idx_alpha, idx_beta)

    decomp = decodense_ad.DecompCls(pop_method="mulliken", part="atoms", ndo=True)
    res = decodense_ad.main(mol, decomp, mf_ex, mo_coeff, mo_occ, rdm1=rdm1_sum)

    # weights, then delta_K the same way prop_atom_mo builds it
    w = assign_rdm1s_AD(mol, mf_ex, mo_coeff, mo_occ, "MINAO", "mulliken", True, 0)
    ao_dip = mol.intor_symmetric("int1e_r", comp=3)
    rdm1_atom = []
    for k in range(mol.natm):
        d = jnp.zeros((mo_coeff[0].shape[0], mo_coeff[0].shape[0]))
        for i in range(2):
            for m in range(mo_occ[i].shape[0]):
                orb = mo_coeff[i][:, m].reshape(-1, 1)
                d = d + make_rdm1_AD(orb, mo_occ[i][m]) * w[i][m][k] / jnp.sum(w[i][m])
        rdm1_atom.append(d)
    rdm1_atom = jnp.stack(rdm1_atom)
    e_field_K = jnp.einsum("ij,kij->k", jnp.einsum("x,xij->ij", E, ao_dip), rdm1_atom)

    return res.el + e_field_K


# --- decomposition at zero field, no differentiation ---

print("\n--- decomposition at zero field ---\n")
print(decompose_at_field(jnp.zeros(3)))


# --- orbital response: ad ---

print("\n--- orbital response ---\n")

E0 = jnp.zeros(3)
with config_update("pyscfad_scf_implicit_diff", True):
    dE_dF = np.asarray(jax.jacrev(energy_at_field)(E0))

print("dE_K/dF from ad:\n", dE_dF)
print("\nall finite:", bool(np.all(np.isfinite(dE_dF))))
print("sum over atoms:", dE_dF.sum(axis=0))


# --- orbital response: fd, as an independent check ---

h = 1e-4
cols = []
for d in range(3):
    step = np.zeros(3)
    step[d] = h
    e1 = np.asarray(energy_at_field(jnp.array(step)))
    e2 = np.asarray(energy_at_field(jnp.array(-step)))
    cols.append((e1 - e2) / (2 * h))
dE_dF_fd = np.stack(cols, axis=-1)

print("\ndE_K/dF from fd:\n", dE_dF_fd)
print("\nmax |fd - ad| =", np.abs(dE_dF_fd - dE_dF).max())


# --- dipole moment, per atom ---

print("\n--- dipole moment, per atom ---\n")

orb_1 = -dE_dF

with config_update("pyscfad_scf_implicit_diff", True):
    mu_K_ad = -np.asarray(jax.jacrev(energy_at_field_full)(E0))

print("mu_K from ad:\n", mu_K_ad)
print("\nsum over atoms:", mu_K_ad.sum(axis=0))

# reference: decodense's own direct dipole route, same calculation
mf_ex0, rdm1_sum0, mo_coeff0, mo_occ0 = _ndo_pipeline(jnp.zeros(3), idx_alpha, idx_beta)
decomp_dip = decodense_ad.DecompCls(
    pop_method="mulliken", part="atoms", ndo=True, prop="dipole"
)
res_dip = decodense_ad.main(mol, decomp_dip, mf_ex0, mo_coeff0, mo_occ0, rdm1=rdm1_sum0)
mu_K_direct = np.asarray(res_dip.tot)
print("\nmu_K from decodense direct dipole route:\n", mu_K_direct)

print("\nmax |direct + orb_1 - ad| =", np.abs(mu_K_direct + orb_1 - mu_K_ad).max())
print("\nmax |fd - ad| =", np.abs(dE_dF_fd - dE_dF).max())
