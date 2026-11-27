import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# repo root is four levels up, and checks_store lives one level up in can_orb
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, os.path.dirname(HERE))

from pyscfad import gto, scf
import pyscfad.scf.hf as adhf
from pyscfad.tools.linear_solver import gen_gmres_with_default_kwargs
from pyscfad import config_update
from pyscfad import dft

import decodense
import numpy as np
from functools import partial
import jax
import jax.numpy as jnp
from decodense.tools import mf_info, make_rdm1
from pyscfad.lo.boys import boys as foster_boys, Boys
from decodense.testing_ad.loc_orb.molecules.checks_store_PM import save_checks as save_times, save_values as save_orbs


# conv_tol_grad below ~1e-6 is not reachable
LOC_KWARGS = dict(
    conv_tol=1e-12,
    conv_tol_grad=1e-6,
    max_cycle=100,
)

def localize(mol, mo_coeff):
    """apply Foster-Boys localization to each spin channel"""
    return tuple(foster_boys(mol, c, **LOC_KWARGS) for i, c in enumerate(mo_coeff))


# implicit diff solves for the derivative with GMRES, whose tolerance pyscfad
# hardcodes to 1e-6
adhf.gen_gmres = partial(
    gen_gmres_with_default_kwargs, tol=1e-12, atol=1e-14, maxiter=100
)

molecules = {
    "H2O": dict(
        atom="""
            O   0.0000000	0.0000000	0.1196980
            H	0.0000000	0.7645680	-0.4787910
            H	0.0000000	-0.7645680	-0.4787910
        """,
        basis="631g",
    ),
}

E0 = jnp.zeros(3)
H = 1e-4  # fd step


# -----  HF and DFT  -----
THEORY = os.environ.get("THEORY", "dft")

# AD modes
AD_MODE = os.environ.get("AD_MODE", "jacrev")
JAC = jax.jacrev if AD_MODE == "jacrev" else jax.jacfwd
IMPLICIT_DIFF = os.environ.get("IMPLICIT_DIFF", "True") == "True"

print(THEORY)

XC_FUNCTIONAL = "pbe"

MF_CLASS = {
    ("rhf", "hf"): scf.RHF,
    ("uhf", "hf"): scf.UHF,
    ("rohf", "hf"): scf.ROHF,
    ("rhf", "dft"): dft.RKS,
    ("uhf", "dft"): dft.UKS,
}


def build_mf(mol, method):
    try:
        mf = MF_CLASS[(method, THEORY)](mol)
    except KeyError:
        raise ValueError(f"no {THEORY} implementation for method={method!r}")
    if THEORY == "dft":
        mf.xc = XC_FUNCTIONAL
    mf.conv_tol = 1.0e-12
    mf.conv_tol_grad = 1.0e-10
    mf.verbose = 0
    return mf


def run_molecule(atom, basis, h=H, spin=0, charge=0, method="rhf"):
    mol_e = gto.Mole()
    mol_e.atom = atom
    mol_e.basis = basis
    mol_e.spin = spin
    mol_e.charge = charge
    mol_e.verbose = 0
    mol_e.build()
    mf_e = build_mf(mol_e, method)
    mf_e.kernel()
    mo_coeff_e, mo_occ_e = mf_info(mf_e)
    mo_coeff_e = localize(mol_e, mo_coeff_e)

    # --- differentiate through main: orbital response orb_1 ---
    def energy_at_field(E):
        mol = gto.Mole()
        mol.atom = atom
        mol.basis = basis
        mol.spin = spin
        mol.charge = charge
        mol.verbose = 0
        mol.build()
        mf = build_mf(mol, method)
        h1 = mf.get_hcore()
        ao_dip = mol.intor_symmetric("int1e_r", comp=3)
        mf.get_hcore = lambda *a, **k: h1 + jnp.einsum("x,xij->ij", E, ao_dip)
        mf.kernel()
        mo_coeff, mo_occ = mf_info(mf)
        mo_coeff = localize(mol, mo_coeff)
        decomp = decodense.DecompCls(pop_method="iao", part="atoms", part_method="ao")
        res = decodense.main(mol, decomp, mf, mo_coeff, mo_occ)
        return res.el

    with config_update("pyscfad_scf_implicit_diff", IMPLICIT_DIFF):
        dE_dF = np.array(JAC(energy_at_field)(E0))

    orb_1 = -dE_dF

    # --- dipole moment: energy + field terms, differentiated ---
    def energy_at_field_full(E):
        mol = gto.Mole()
        mol.atom = atom
        mol.basis = basis
        mol.spin = spin
        mol.charge = charge
        mol.verbose = 0
        mol.build()
        mf = build_mf(mol, method)
        h1 = mf.get_hcore()
        ao_dip = mol.intor_symmetric("int1e_r", comp=3)
        mf.get_hcore = lambda *a, **k: h1 + jnp.einsum("x,xij->ij", E, ao_dip)
        mf.kernel()
        mo_coeff, mo_occ = mf_info(mf)
        mo_coeff = localize(mol, mo_coeff)
        decomp = decodense.DecompCls(pop_method="iao", part="atoms", part_method="ao")
        res = decodense.main(mol, decomp, mf, mo_coeff, mo_occ)
        rdm1_tot = make_rdm1(mo_coeff[0], mo_occ[0]) + make_rdm1(mo_coeff[1], mo_occ[1])
        field_op = jnp.einsum("x,xij->ij", E, ao_dip)
        ao_labels = mol.ao_labels(fmt=None)
        e_field_K = []
        for k in range(mol.natm):
            select = np.where([atom[0] == k for atom in ao_labels])[0]
            e_field_K.append(jnp.einsum("ij,ij->", field_op[select], rdm1_tot[select]))
        e_field_K = jnp.stack(e_field_K)
        # refurmalted decodense style 
        # ao_atm = np.array([lbl[0] for lbl in mol.ao_labels(fmt=None)])
        # per_ao = jnp.einsum("ij,ij->i", field_op, rdm1_tot)
        # e_field_K = jnp.bincount(ao_atm, weights=per_ao, minlength=mol.natm)
        mu_nuc_K = jnp.einsum("k,kx->kx", mol.atom_charges(), mol.atom_coords())
        e_nuc_field_K = -jnp.einsum("x,kx->k", E, mu_nuc_K)
        return res.el + e_field_K + e_nuc_field_K

    with config_update("pyscfad_scf_implicit_diff", IMPLICIT_DIFF):
        mu_K_ad = -np.array(JAC(energy_at_field_full)(E0))


    # reference: decodense's own direct dipole formula
    decomp = decodense.DecompCls(
        pop_method="iao", part="atoms", part_method="ao", prop="dipole"
    )
    res = decodense.main(mol_e, decomp, mf_e, tuple(np.array(c) for c in mo_coeff_e))
    mu_K_decodense = np.array(res.tot)

    # dm left to default (mf_e.make_rdm1()), so this is independent of make_rdm1
    mu_ref = mf_e.dip_moment(unit="AU", verbose=0)
    sum_diff = float(np.abs(mu_K_ad.sum(axis=0) - mu_ref).max())

    # that difference is exactly orb_1, so decodense + orb_1 gives back the ad result
    identity_diff = float(np.abs(mu_K_decodense + orb_1 - mu_K_ad).max())

    # not a correctness check: route A and route B are expected to differ by
    # orb_1, shown here just so the size of that gap is always visible
    direct_vs_ad = float(np.abs(mu_K_decodense - mu_K_ad).max())

    return {
        "orb_1": orb_1,
        "mu_K": mu_K_ad,
        "mu_direct": mu_K_decodense,
        "mu_ref": np.asarray(mu_ref),
    }



all_arrays = {}
for mol_name, mol_spec in molecules.items():
    print(f"running {mol_name} ...")
    arrays = run_molecule(
        mol_spec["atom"],
        mol_spec["basis"],
        H,
        spin=mol_spec.get("spin", 0),
        charge=mol_spec.get("charge", 0),
        method=mol_spec.get("method", "rhf"),
    )
    for key, arr in arrays.items():
        all_arrays[f"{mol_name}|{key}"] = arr

diff_method = ("implicit" if IMPLICIT_DIFF else AD_MODE) + "_fb_naive"
save_orbs(THEORY, "ao", diff_method, all_arrays, outdir="orbs")


