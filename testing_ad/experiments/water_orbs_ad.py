from pyscfad import gto, scf
from pyscf import gto as pyscg_gto, scf as pyscf_scf
import pyscfad.scf.hf as adhf
from pyscfad.tools.linear_solver import gen_gmres_with_default_kwargs
from pyscfad import config_update

from decodense.orbitals import assign_rdm1s
from decodense.tools import mf_info, make_rdm1
from decodense import decodense
from decodense.properties import prop_tot
from decodense.decomp import CompKeys

import numpy as np
from functools import partial
import jax
import jax.numpy as jnp

# --------decodense functions rewritten with jax.numpy so they're differentiable
from tools_ad import mf_info as mf_info_AD, make_rdm1 as make_rdm1_AD
from orbitals_ad import assign_rdm1s as assign_rdm1s_AD
from properties_ad import prop_tot as prop_tot_ad

# implicit diff solves for the derivative with GMRES, whose tolerance pyscfad
# hardcodes to 1e-6
adhf.gen_gmres = partial(
    gen_gmres_with_default_kwargs, tol=1e-12, atol=1e-14, maxiter=100
)

ATOM = [
    ["O", [0.0000, 0.0000, 0.1157]],
    ["H", [0.0000, 0.7488, -0.4629]],
    ["H", [0.0000, -0.7488, -0.4629]],
]
BASIS = "631g"

print("\n--- check if energy is the same (part_method=orbitals) ---\n")

mol_e = gto.Mole()
mol_e.atom = ATOM
mol_e.basis = BASIS
mol_e.verbose = 0
mol_e.build()
mf_e = scf.RHF(mol_e)
mf_e.conv_tol = 1.0e-12
mf_e.conv_tol_grad = 1.0e-10
mf_e.verbose = 0
mf_e.kernel()
mo_coeff_e, mo_occ_e = mf_info_AD(mf_e)


res_old_e = prop_tot(
    mol_e,
    mf_e,
    mo_coeff_e,
    mo_occ_e,
    None,
    "MINAO",
    "iao",
    "energy",
    None,
    False,
    np.zeros(3),
    None,
)


res_new_e = prop_tot_ad(
    mol_e,
    mf_e,
    mo_coeff_e,
    mo_occ_e,
    None,
    "MINAO",
    "iao",
    "energy",
    None,
    False,
    np.zeros(3),
    None,
)


keys = [key for key in res_old_e if key not in (CompKeys.mo_occ, CompKeys.orbsym)]

# only keep per-orbital keys
spin_keys = []
for key in keys:
    if isinstance(res_old_e[key], list):
        spin_keys.append(key)

# one table per spin, real decodense vs jax port, one row per orbital
for spin, spin_name in enumerate(("alpha", "beta")):
    n_orb = len(res_old_e[spin_keys[0]][spin])

    print(f"\n  {spin_name}")
    header = "      "
    for key in spin_keys:
        header += f"{str(key):>16s}"
    print(header)

    print("  real decodense")
    for m in range(n_orb):
        row = f"  {spin_name}{m:<5d}"
        for key in spin_keys:
            val = float(np.asarray(res_old_e[key][spin])[m])
            row += f"{val:>16.9f}"
        print(row)

    print("  jax port")
    for m in range(n_orb):
        row = f"  {spin_name}{m:<5d}"
        for key in spin_keys:
            val = float(np.asarray(res_new_e[key][spin])[m])
            row += f"{val:>16.9f}"
        print(row)

    row = "  max diff   "
    for key in spin_keys:
        old_vals = np.asarray(res_old_e[key][spin])
        new_vals = np.asarray(res_new_e[key][spin])
        diff = np.abs(old_vals - new_vals).max()
        row += f"{diff:>16.2e}"
    print(row)


def total_el(res):
    el = res[CompKeys.el]
    return (
        sum(np.asarray(s).sum() for s in el)
        if isinstance(el, list)
        else np.asarray(el).sum()
    )


print("\nsum_K E_K old        =", total_el(res_old_e))
print("sum_K E_K new        =", total_el(res_new_e))
print("mf.e_tot - E_nuc ref =", mf_e.e_tot - mol_e.energy_nuc())


# --- is prop_tot_ad under part_method=None traceable? ---

print("\n--- orbital response, per spin-orbital ---\n")


def energy_orbs(E):
    mol = gto.Mole()
    mol.atom = ATOM
    mol.basis = BASIS
    mol.verbose = 0
    mol.build()
    mf = scf.RHF(mol)
    mf.conv_tol = 1.0e-12
    mf.conv_tol_grad = 1.0e-10
    mf.verbose = 0
    h1 = mf.get_hcore()
    ao_dip = mol.intor_symmetric("int1e_r", comp=3)
    mf.get_hcore = lambda *a, **k: h1 + jnp.einsum("x,xij->ij", E, ao_dip)
    mf.kernel()
    mo_coeff, mo_occ = mf_info_AD(mf)
    res = prop_tot_ad(
        mol,
        mf,
        mo_coeff,
        mo_occ,
        None,
        "MINAO",
        "iao",
        "energy",
        None,
        False,
        jnp.zeros(3),
        None,
    )
    return res[CompKeys.el]  # [alpha_array, beta_array]


from pyscfad import config_update

with config_update("pyscfad_scf_implicit_diff", True):
    J = jax.jacrev(energy_orbs)(jnp.zeros(3))

J_alpha, J_beta = np.asarray(J[0]), np.asarray(J[1])
print("alpha: dE_orb/dF shape =", J_alpha.shape, " max |J| =", np.abs(J_alpha).max())
print("beta:  dE_orb/dF shape =", J_beta.shape, " max |J| =", np.abs(J_beta).max())
print("any NaN:", bool(np.isnan(J_alpha).any() or np.isnan(J_beta).any()))

# finite difference
h = 1e-4
cols_a, cols_b = [], []
for d in range(3):
    step = np.zeros(3)
    step[d] = h
    e1 = energy_orbs(jnp.array(step))
    e2 = energy_orbs(jnp.array(-step))
    cols_a.append((np.asarray(e1[0]) - np.asarray(e2[0])) / (2 * h))
    cols_b.append((np.asarray(e1[1]) - np.asarray(e2[1])) / (2 * h))
J_alpha_fd = np.stack(cols_a, axis=-1)
J_beta_fd = np.stack(cols_b, axis=-1)

print("\nmax |fd - ad|, alpha =", np.abs(J_alpha_fd - J_alpha).max())
print("max |fd - ad|, beta  =", np.abs(J_beta_fd - J_beta).max())


# --- dipole moment, per spin-orbital ---

print("\n--- dipole moment (part_method=orbitals) ---\n")


def energy_at_field_full_orbs(E):
    mol = gto.Mole()
    mol.atom = ATOM
    mol.basis = BASIS
    mol.verbose = 0
    mol.build()
    mf = scf.RHF(mol)
    mf.conv_tol = 1.0e-12
    mf.conv_tol_grad = 1.0e-10
    mf.verbose = 0
    h1 = mf.get_hcore()
    ao_dip = mol.intor_symmetric("int1e_r", comp=3)
    mf.get_hcore = lambda *a, **k: h1 + jnp.einsum("x,xij->ij", E, ao_dip)
    mf.kernel()
    mo_coeff, mo_occ = mf_info_AD(mf)
    res = prop_tot_ad(
        mol,
        mf,
        mo_coeff,
        mo_occ,
        None,
        "MINAO",
        "iao",
        "energy",
        None,
        False,
        jnp.zeros(3),
        None,
    )
    field_op = jnp.einsum("x,xij->ij", E, ao_dip)
    out = []
    for i in range(2):
        e_field_orb = []
        for m in range(mo_occ[i].shape[0]):
            orb = mo_coeff[i][:, m].reshape(-1, 1)
            rdm1_orb = make_rdm1_AD(orb, mo_occ[i][m])
            e_field_orb.append(jnp.einsum("ij,ij->", field_op, rdm1_orb))
        out.append(res[CompKeys.el][i] + jnp.stack(e_field_orb))
    return out


# ad
with config_update("pyscfad_scf_implicit_diff", True):
    J_full = jax.jacrev(energy_at_field_full_orbs)(jnp.zeros(3))
mu_ad = [-np.asarray(J_full[s]) for s in range(2)]

# fd
cols_a, cols_b = [], []
for d in range(3):
    step = np.zeros(3)
    step[d] = h
    e1 = energy_at_field_full_orbs(jnp.array(step))
    e2 = energy_at_field_full_orbs(jnp.array(-step))
    cols_a.append((np.asarray(e1[0]) - np.asarray(e2[0])) / (2 * h))
    cols_b.append((np.asarray(e1[1]) - np.asarray(e2[1])) / (2 * h))
mu_fd = [-np.stack(cols_a, axis=-1), -np.stack(cols_b, axis=-1)]


# ref
res_ref_dip = prop_tot(
    mol_e,
    mf_e,
    mo_coeff_e,
    mo_occ_e,
    None,
    "MINAO",
    "iao",
    "dipole",
    None,
    False,
    np.zeros(3),
    None,
)

mu_ref = [np.asarray(res_ref_dip[CompKeys.el][s]) for s in range(2)]

print(" ad vs fd:")
for spin, spin_name in enumerate(("alpha", "beta")):
    print(
        f"  {spin_name}: max |fd - ad| = {np.abs(mu_fd[spin] - mu_ad[spin]).max():.3e}"
    )

print(" ad vs ref:")
for spin, spin_name in enumerate(("alpha", "beta")):
    print(
        f"  {spin_name}: max |ref - ad| = {np.abs(mu_ref[spin] - mu_ad[spin]).max():.3e}"
    )

print("(mu_ref + orb_response) - ad =?")
print("  alpha:", (mu_ref[0] + (-J_alpha)) - mu_ad[0])
print("  beta: ", (mu_ref[1] + (-J_beta)) - mu_ad[1])
