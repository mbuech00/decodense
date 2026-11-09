from pyscfad import gto, scf
from pyscf import gto as pyscg_gto, scf as pyscf_scf
from pyscfad import dft
import pyscfad.scf.hf as adhf
from pyscfad.tools.linear_solver import gen_gmres_with_default_kwargs
from pyscfad import config_update

from decodense.orbitals import assign_rdm1s
from decodense.tools import mf_info, make_rdm1
from decodense import decodense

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

E0 = jax.numpy.zeros(3)

# comparison if rewritten Jax function change anyhting on results

# pyscfad mol and mf
# def f(E):
#     mol = gto.Mole()
#     mol.atom = ATOM
#     mol.basis = BASIS
#     mol.build()
#     mf = dft.RKS(mol)
#     mf.conv_tol = 1.0e-12
#     mf.conv_tol_grad = 1.0e-10
#     h1 = mf.get_hcore()
#     ao_dip = mol.intor_symmetric('int1e_r', comp=3)
#     mf.get_hcore = lambda *a, **k: h1 + jax.numpy.einsum('x,xij->ij', E, ao_dip)
#     mf.verbose = 0
#     mf.kernel()
#     mo_coeff, mo_occ = mf_info_AD(mf)
#     # weights via the jax-differentiable rewrites
#     weights = assign_rdm1s_AD(mol, mf, mo_coeff, mo_occ, "MINAO", "becke", False, 0)
#     rdm1_tot = make_rdm1_AD(mo_coeff[0], mo_occ[0]) + make_rdm1_AD(mo_coeff[1], mo_occ[1])
#     # weights via the real decodense functions
#     weights_noAD = assign_rdm1s(mol, mf, mo_coeff, mo_occ, "MINAO", "becke", False, 0)
#     rdm1_noAD = make_rdm1(mo_coeff[0], mo_occ[0]) + make_rdm1(mo_coeff[1], mo_occ[1])
#     return rdm1_tot, rdm1_noAD, weights, weights_noAD

# rdm1_tot, rdm1_noAD, weights, weights_noAD = f(E0)

# # pyscf mol and mf
# mol = pyscg_gto.Mole()
# mol.atom = ATOM
# mol.basis = BASIS
# mol.build()
# mf = pyscf_dft.RKS(mol)
# mf.conv_tol = 1.0e-12
# mf.conv_tol_grad = 1.0e-10
# mf.verbose = 0
# mf.kernel()
# mo_coeff, mo_occ = mf_info(mf)
# # weights via the jax-differentiable rewrites
# weights_pyscf = assign_rdm1s_AD(mol, mf, mo_coeff, mo_occ, "MINAO", "becke", False, 0)
# rdm1_tot_pyscf = make_rdm1_AD(mo_coeff[0], mo_occ[0]) + make_rdm1_AD(mo_coeff[1], mo_occ[1])
# # weights and rdm1 via the real decodense functions
# weights_noAD_pyscf = assign_rdm1s(mol, mf, mo_coeff, mo_occ, "MINAO", "becke", False, 0)
# rdm1_noAD_pyscf = make_rdm1(mo_coeff[0], mo_occ[0]) + make_rdm1(mo_coeff[1], mo_occ[1])
# print("energy pyscf", mf.e_tot)

# print("Compare rdm1")

# compare rdm1 across all four combinations
# rdm1_versions = {
#     "pyscfad mf, jax-rewritten functions": rdm1_tot,
#     "pyscfad mf, real decodense functions": rdm1_noAD,
#     "plain pyscf mf, jax-rewritten functions": rdm1_tot_pyscf,
#     "plain pyscf mf, real decodense functions": rdm1_noAD_pyscf,
# }
# reference_name = "pyscfad mf, jax-rewritten functions"
# reference = rdm1_versions[reference_name]
# for name, value in rdm1_versions.items():
#     if name == reference_name:
#         continue
#     diff = jnp.abs(jnp.array(value) - jnp.array(reference)).max()
#     print(f"{name:45s} vs {reference_name}: max diff = {diff:.3e}")
# diff = jnp.abs(jnp.array(rdm1_tot_pyscf) - jnp.array(rdm1_noAD_pyscf)).max()
# print(f"{'plain pyscf mf, jax-rewritten functions':45s} vs {'plain pyscf mf, real decodense functions':45s}: max diff = {diff:.3e}")

# print("Compare weights")

# # compare weights across all four combinations
# weights_versions = {
#     "pyscfad mf, jax-rewritten functions": weights,
#     "pyscfad mf, real decodense functions": weights_noAD,
#     "plain pyscf mf, jax-rewritten functions": weights_pyscf,
#     "plain pyscf mf, real decodense functions": weights_noAD_pyscf,
# }
# reference_name = "pyscfad mf, jax-rewritten functions"
# reference = weights_versions[reference_name]
# for name, value in weights_versions.items():
#     if name == reference_name:
#         continue
#     diff = jnp.abs(jnp.array(value) - jnp.array(reference)).max()
#     print(f"{name:45s} vs {reference_name}: max diff = {diff:.3e}")
# diff = jnp.abs(jnp.array(weights_pyscf) - jnp.array(weights_noAD_pyscf)).max()
# print(f"{'plain pyscf mf, jax-rewritten functions':45s} vs {'plain pyscf mf, real decodense functions':45s}: max diff = {diff:.3e}")


# comparison if rewritten Jax function change anyhting on results for derivatives

# pyscf mol and mf
# def weight_at_field(E):
#     mol = pyscg_gto.Mole()
#     # mol = gto.Mole()
#     mol.atom = ATOM
#     mol.basis = BASIS
#     mol.build()
#     mf = pyscf_dft.RKS(mol)
#     # mf = dft.RKS(mol)
#     mf.conv_tol = 1.0e-12
#     mf.conv_tol_grad = 1.0e-10
#     mf.verbose = 0
#     h1 = mf.get_hcore()
#     ao_dip = mol.intor_symmetric('int1e_r', comp=3)
#     mf.get_hcore = lambda *a, **k: h1 + np.einsum('x,xij->ij', E, ao_dip)
#     mf.kernel()
#     mo_coeff, mo_occ = mf_info(mf)
#     w = assign_rdm1s(mol, mf, mo_coeff, mo_occ, "MINAO", "becke", False, 0)
#     return w

# # finite difference
# h = 1e-4
# e1 = weight_at_field(np.array([h, 0, 0]))
# e2 = weight_at_field(np.array([-h, 0, 0]))
# fdx = (np.array(e1) - np.array(e2)) / (2 * h)

# e1 = weight_at_field(np.array([0, h, 0]))
# e2 = weight_at_field(np.array([0,-h, 0]))
# fdy = (np.array(e1) - np.array(e2)) / (2 * h)

# e1 = weight_at_field(np.array([0, 0, h]))
# e2 = weight_at_field(np.array([0, 0,-h]))
# fdz = (np.array(e1) - np.array(e2)) / (2 * h)

# fd = np.stack([fdx, fdy, fdz], axis=-1)

# # pyscfad mol and mf
# def weight_at_field_AD(E):
#     mol = gto.Mole()
#     mol.atom = ATOM
#     mol.basis = BASIS
#     mol.build()
#     mf = dft.RKS(mol)
#     mf.conv_tol = 1.0e-12
#     mf.conv_tol_grad = 1.0e-10
#     mf.verbose = 0
#     h1 = mf.get_hcore()
#     ao_dip = mol.intor_symmetric('int1e_r', comp=3)
#     mf.get_hcore = lambda *a, **k: h1 + jnp.einsum('x,xij->ij', E, ao_dip)
#     mf.kernel()
#     mo_coeff, mo_occ = mf_info_AD(mf)
#     w = assign_rdm1s_AD(mol, mf, mo_coeff, mo_occ, "MINAO", "becke", False, 0)
#     return w

# # AD for weights
# with config_update('pyscfad_scf_implicit_diff', True):
#     grad_ad = jax.jacrev(weight_at_field_AD)(E0)
# # grad_ad = jax.jacrev(weight_at_field_AD)(E0)
# grad_ad = np.array(grad_ad)

# # diffrence between values for weights with AD and FD
# diff = np.abs(fd - grad_ad)
# print("max |fd - grad_ad| =", diff.max())

# # sum over atoms for weights should be zero
# sum_over_atoms = np.array(grad_ad).sum(axis=2)
# print("max |deviation from 0| =", np.abs(sum_over_atoms).max())


# "mulliken", "becke", "meta_becke", "becke", "becke"

# --- check if energy is the same ---

print("\n--- check if energy is the same ---\n")

from decodense.properties import prop_tot
from decodense.decomp import CompKeys

mol_e = gto.Mole()
mol_e.atom = ATOM
mol_e.basis = BASIS
mol_e.verbose = 0
mol_e.build()
mf_e = dft.RKS(mol_e, xc="pbe0")
mf_e.conv_tol = 1.0e-12
mf_e.conv_tol_grad = 1.0e-10
mf_e.verbose = 0
mf_e.kernel()
mo_coeff_e, mo_occ_e = mf_info_AD(mf_e)

weights_old_e = assign_rdm1s(
    mol_e, mf_e, mo_coeff_e, mo_occ_e, "MINAO", "becke", False, 0
)
weights_new_e = assign_rdm1s_AD(
    mol_e, mf_e, mo_coeff_e, mo_occ_e, "MINAO", "becke", False, 0
)

res_old_e = prop_tot(
    mol_e,
    mf_e,
    mo_coeff_e,
    mo_occ_e,
    None,
    "MINAO",
    "becke",
    "energy",
    "mo",
    False,
    np.zeros(3),
    weights_old_e,
)
res_new_e = prop_tot_ad(
    mol_e,
    mf_e,
    mo_coeff_e,
    mo_occ_e,
    None,
    "MINAO",
    "becke",
    "energy",
    "mo",
    False,
    np.zeros(3),
    weights_new_e,
)

keys = list(res_old_e)
labels = [f"{mol_e.atom_pure_symbol(k)}{k}" for k in range(mol_e.natm)]

print(f"  {'':6s}" + "".join(f"{str(k):>16s}" for k in keys))
for title, res in (("real decodense", res_old_e), ("jax port", res_new_e)):
    print(f"  {title}")
    for k in range(mol_e.natm):
        row = "".join(f"{float(np.asarray(res[key])[k]):>16.9f}" for key in keys)
        print(f"  {labels[k]:6s}" + row)
print(
    f"  {'max diff':6s}"
    + "".join(
        f"{np.abs(np.asarray(res_old_e[key]) - np.asarray(res_new_e[key])).max():>16.2e}"
        for key in keys
    )
)

print("\nsum_K E_K old        =", res_old_e[CompKeys.el].sum())
print("sum_K E_K new        =", res_new_e[CompKeys.el].sum())
print("mf.e_tot - E_nuc ref =", mf_e.e_tot - mol_e.energy_nuc())


# --- differentiate through prop_tot_ad ---

print("\n--- orbital response ---")


def energy_at_field(E):
    mol = gto.Mole()
    mol.atom = ATOM
    mol.basis = BASIS
    mol.verbose = 0
    mol.build()
    mf = dft.RKS(mol, xc="pbe0")
    mf.conv_tol = 1.0e-12
    mf.conv_tol_grad = 1.0e-10
    mf.verbose = 0
    h1 = mf.get_hcore()
    ao_dip = mol.intor_symmetric("int1e_r", comp=3)
    mf.get_hcore = lambda *a, **k: h1 + jnp.einsum("x,xij->ij", E, ao_dip)
    mf.kernel()
    mo_coeff, mo_occ = mf_info_AD(mf)
    w = assign_rdm1s_AD(mol, mf, mo_coeff, mo_occ, "MINAO", "becke", False, 0)
    res = prop_tot_ad(
        mol,
        mf,
        mo_coeff,
        mo_occ,
        None,
        "MINAO",
        "becke",
        "energy",
        "mo",
        False,
        jnp.zeros(3),
        w,
    )
    return res[CompKeys.el]


with config_update("pyscfad_scf_implicit_diff", True):
    dE_dF = np.array(jax.jacrev(energy_at_field)(E0))

# orbital response orb_1, not the full per-atom dipole
print("\n-dE_K/dF (orb_1) from ad:\n", -dE_dF)

# orb_1 sums to zero
print("max |sum over atoms| =", np.abs(dE_dF.sum(axis=0)).max())

# finite difference
h = 1e-4
cols = []
for d in range(3):
    step = np.zeros(3)
    step[d] = h
    e1 = np.array(energy_at_field(jnp.array(step)))
    e2 = np.array(energy_at_field(jnp.array(-step)))
    cols.append((e1 - e2) / (2 * h))
dE_dF_fd = np.stack(cols, axis=-1)

print("\n-dE_K/dF (orb_1) from fd:\n", -dE_dF_fd)
print("max |fd - ad| for orb_1 =", np.abs(dE_dF_fd - dE_dF).max())


# --- dipole moment ---

print("\n--- dipole moment, per atom ---")


def energy_at_field_full(E):
    mol = gto.Mole()
    mol.atom = ATOM
    mol.basis = BASIS
    mol.verbose = 0
    mol.build()
    mf = dft.RKS(mol, xc="pbe0")
    mf.conv_tol = 1.0e-12
    mf.conv_tol_grad = 1.0e-10
    mf.verbose = 0
    h1 = mf.get_hcore()
    ao_dip = mol.intor_symmetric("int1e_r", comp=3)
    mf.get_hcore = lambda *a, **k: h1 + jnp.einsum("x,xij->ij", E, ao_dip)
    mf.kernel()
    mo_coeff, mo_occ = mf_info_AD(mf)
    w = assign_rdm1s_AD(mol, mf, mo_coeff, mo_occ, "MINAO", "becke", False, 0)
    res = prop_tot_ad(
        mol,
        mf,
        mo_coeff,
        mo_occ,
        None,
        "MINAO",
        "becke",
        "energy",
        "mo",
        False,
        jnp.zeros(3),
        w,
    )
    # delta_K, same way prop_atom_mo builds it
    rdm1_atom = []
    for k in range(mol.natm):
        d = jnp.zeros((mo_coeff[0].shape[0], mo_coeff[0].shape[0]))
        for i in range(2):
            for m in range(mo_occ[i].shape[0]):
                orb = mo_coeff[i][:, m].reshape(-1, 1)
                d = d + make_rdm1_AD(orb, mo_occ[i][m]) * w[i][m][k] / jnp.sum(w[i][m])
        rdm1_atom.append(d)
    rdm1_atom = jnp.stack(rdm1_atom)
    # the two terms decodense's _h_core never sees
    e_field_K = jnp.einsum("ij,kij->k", jnp.einsum("x,xij->ij", E, ao_dip), rdm1_atom)
    mu_nuc_K = jnp.einsum("k,kx->kx", mol.atom_charges(), mol.atom_coords())
    e_nuc_field_K = -jnp.einsum("x,kx->k", E, mu_nuc_K)
    return res[CompKeys.el] + e_field_K + e_nuc_field_K


with config_update("pyscfad_scf_implicit_diff", True):
    mu_K_ad = -np.array(jax.jacrev(energy_at_field_full)(E0))

print("\nmu_K from ad:\n", mu_K_ad)

# fd of the same full energy, has to match the ad above
cols = []
for d in range(3):
    step = np.zeros(3)
    step[d] = h
    e1 = np.array(energy_at_field_full(jnp.array(step)))
    e2 = np.array(energy_at_field_full(jnp.array(-step)))
    cols.append((e1 - e2) / (2 * h))
mu_K_fd = -np.stack(cols, axis=-1)

print("\nmu_K from fd:\n", mu_K_fd)
print("max |fd - ad| for mu_K =", np.abs(mu_K_fd - mu_K_ad).max())

# reference: decodense's own dipole route
decomp = decodense.DecompCls(pop_method="becke", part="atoms", prop="dipole")
res = decodense.main(mol_e, decomp, mf_e, tuple(np.array(c) for c in mo_coeff_e))

mu_K_decodense = np.array(res.tot)
print("\nmu_K from decodense (direct dipole formula):\n", mu_K_decodense)


print("\n--- dipole moment, molecule ---\n")

print("sum over atoms ad        =", mu_K_ad.sum(axis=0))
print("sum over atoms fd        =", mu_K_fd.sum(axis=0))
print("sum over atoms decodense =", mu_K_decodense.sum(axis=0))
print(
    "reference                =",
    mf_e.dip_moment(
        mol_e,
        np.array(
            make_rdm1_AD(mo_coeff_e[0], mo_occ_e[0])
            + make_rdm1_AD(mo_coeff_e[1], mo_occ_e[1])
        ),
        unit="AU",
        verbose=0,
    ),
)


print("\nmax |decodense - ad| for mu_K =", np.abs(mu_K_ad - mu_K_decodense).max())

# that difference is exactly orb_1, so decodense + orb_1 gives back the ad result
orb_1 = -dE_dF
print("max |decodense + orb_1 - ad| =", np.abs(mu_K_decodense + orb_1 - mu_K_ad).max())
