import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# repo root is four levels up now, and checks_store lives one level up in can_orb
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

# --------decodense functions rewritten with jax.numpy so they're differentiable
from decodense.tools import mf_info, make_rdm1, dim
from decodense.orbitals import assign_rdm1s
from decodense.prop_tools import _orb_atom_occ, _mo_diag

from pyscfad.lo import pipek

from checks_store_PM import save_checks as save_times, save_values as save_orbs

LOC_MODE = "fixed"  # or "reoptimize"

# conv_tol_grad below ~1e-6 is not reachable
LOC_KWARGS = dict(
    conv_tol=1e-12,
    conv_tol_grad=1e-6,
    max_cycle=100,
    gmres_options=dict(tol=1e-12, atol=1e-14, maxiter=100),
)


def seed_rotations(mol, mo_coeff):
    """
    this function localizes once at zero field and keeps the rotation matrices,
    including the column sorting that pipek applies at the end
    """
    u0s = []
    for c in mo_coeff:
        c = np.asarray(c)
        loc = pipek.PM(mol, mo_coeff=c)
        loc.pop_method = "iao"
        loc.conv_tol = LOC_KWARGS["conv_tol"]
        loc.conv_tol_grad = LOC_KWARGS["conv_tol_grad"]
        loc.max_cycle = LOC_KWARGS["max_cycle"]
        u0, sorted_idx = loc.kernel(mo_coeff=c, return_u=True)
        u0s.append(np.asarray(u0)[:, sorted_idx])
    return u0s


def localize(mol, mo_coeff, u0s):
    """apply PM localization to each spin channel"""
    if LOC_MODE == "fixed":
        return tuple(c @ jnp.asarray(u0s[i]) for i, c in enumerate(mo_coeff))
    return tuple(
        pipek.pm(mol, c, pop_method="iao", init_guess=u0s[i], **LOC_KWARGS)
        for i, c in enumerate(mo_coeff)
    )


def fix_signs(mol, mo_coeff_ref, mo_coeff):
    """
    this function pins each orbital's sign to match the reference (zero-field)
    orbitals
    """
    s = mol.intor_symmetric("int1e_ovlp")
    out = []
    for c_ref, c in zip(mo_coeff_ref, mo_coeff):
        overlap = jnp.diag(jnp.asarray(c_ref).T @ s @ c)
        sign = jnp.sign(overlap)
        out.append(c * sign[None, :])
    return tuple(out)


# gauge origin at the O nucleus (already the case: O sits at (0,0,0))
molecules = {
    "H2O": dict(
        atom="""
                O  0.00000000  0.00000000  0.00000000
                H -0.75390364  0.00000000 -0.58783729
                H  0.75390364  0.00000000 -0.58783729
        """,
        basis="aug-pc-1",
    ),
}

E0 = jnp.zeros(3)
H = 1e-4  # fd step

FD_STEP = {"H2O2": 1e-6, "NH3": 1e-8}


# ----- HF and DFT  -----
THEORY = os.environ.get("THEORY", "dft")

# wb97x-d is not supported by this pyscf version's dispersion parser (black-listed);
# wb97x-d3bj (D3 with Becke-Johnson damping) is the closest supported standard
XC_FUNCTIONAL = "pbe0"

AD_MODE = os.environ.get("AD_MODE", "jacrev")
JAC = jax.jacrev if AD_MODE == "jacrev" else jax.jacfwd
IMPLICIT_DIFF = os.environ.get("IMPLICIT_DIFF", "True") == "True"

print(THEORY)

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


def run_molecule(
    atom, basis, h=H, spin=0, charge=0, method="rhf", pop_method="mulliken"
):
    mol_e = gto.Mole()
    mol_e.atom = atom
    mol_e.basis = basis
    mol_e.spin = spin
    mol_e.charge = charge
    mol_e.verbose = 0
    mol_e.build(trace_exp=False, trace_ctr_coeff=False)
    mf_e = build_mf(mol_e, method)
    mf_e.kernel()
    mo_coeff_e, mo_occ_e = mf_info(mf_e)
    mo_coeff_e_canonical = mo_coeff_e  # reference signs, before localization
    u0s = seed_rotations(mol_e, mo_coeff_e)
    mo_coeff_e = localize(mol_e, mo_coeff_e, u0s)

    # --- differentiate through main(): orbital response orb_1 (always electronic) ---
    def energy_at_field(E):
        mol = gto.Mole()
        mol.atom = atom
        mol.basis = basis
        mol.spin = spin
        mol.charge = charge
        mol.verbose = 0
        mol.build(trace_exp=False, trace_ctr_coeff=False)
        mf = build_mf(mol, method)
        h1 = mf.get_hcore()
        ao_dip = mol.intor_symmetric("int1e_r", comp=3)
        mf.get_hcore = lambda *a, **k: h1 + jnp.einsum("x,xij->ij", E, ao_dip)
        mf.kernel()
        mo_coeff, mo_occ = mf_info(mf)
        mo_coeff = fix_signs(mol, mo_coeff_e_canonical, mo_coeff)
        mo_coeff = localize(mol, mo_coeff, u0s)
        decomp = decodense.DecompCls(
            pop_method=pop_method, part="atoms", part_method="mo"
        )
        res = decodense.main(mol, decomp, mf, mo_coeff, mo_occ)
        return res.el

    with config_update("pyscfad_scf_implicit_diff", IMPLICIT_DIFF):
        dE_dF = np.array(JAC(energy_at_field)(E0))
    orb_1 = -dE_dF

    # --- dipole moment, ELECTRONIC part only: no e_nuc_field_K term at all ---
    def energy_at_field_elec(E):
        mol = gto.Mole()
        mol.atom = atom
        mol.basis = basis
        mol.spin = spin
        mol.charge = charge
        mol.verbose = 0
        mol.build(trace_exp=False, trace_ctr_coeff=False)
        mf = build_mf(mol, method)
        h1 = mf.get_hcore()
        ao_dip = mol.intor_symmetric("int1e_r", comp=3)
        mf.get_hcore = lambda *a, **k: h1 + jnp.einsum("x,xij->ij", E, ao_dip)
        mf.kernel()
        mo_coeff, mo_occ = mf_info(mf)
        mo_coeff = fix_signs(mol, mo_coeff_e_canonical, mo_coeff)
        mo_coeff = localize(mol, mo_coeff, u0s)
        decomp = decodense.DecompCls(
            pop_method=pop_method, part="atoms", part_method="mo"
        )
        res = decodense.main(mol, decomp, mf, mo_coeff, mo_occ)
        w = assign_rdm1s(mol, mf, mo_coeff, mo_occ, "MINAO", pop_method, False, 0)
        rdm1_atom = []
        for k in range(mol.natm):
            d = jnp.zeros((mo_coeff[0].shape[0], mo_coeff[0].shape[0]))
            for i in range(2):
                for m in range(mo_occ[i].shape[0]):
                    orb = mo_coeff[i][:, m].reshape(-1, 1)
                    d = d + make_rdm1(orb, mo_occ[i][m]) * w[i][m][k] / jnp.sum(w[i][m])
            rdm1_atom.append(d)
        rdm1_atom = jnp.stack(rdm1_atom)
        # electronic field-coupling term only -- no nuclear term added here
        e_field_K = jnp.einsum(
            "ij,kij->k", jnp.einsum("x,xij->ij", E, ao_dip), rdm1_atom
        )
        return res.el + e_field_K

    with config_update("pyscfad_scf_implicit_diff", IMPLICIT_DIFF):
        mu_K_ad_elec = -np.array(JAC(energy_at_field_elec)(E0))

    # nuclear per-atom dipole: Z_A * (R_A - gauge_origin), exact and field-independent
    mu_nuc_K = np.asarray(
        np.einsum("k,kx->kx", mol_e.atom_charges(), mol_e.atom_coords())
    )

    # full AD dipole = electronic AD part + exact nuclear part (consistency route)
    mu_K_ad = mu_K_ad_elec + mu_nuc_K

    # reference: decodense's own direct dipole formula, electronic and nuclear parts separately
    decomp = decodense.DecompCls(pop_method=pop_method, part="atoms", prop="dipole")
    res = decodense.main(mol_e, decomp, mf_e, tuple(np.array(c) for c in mo_coeff_e))
    mu_direct_elec = np.array(res.el)
    mu_direct_nuc = np.array(res.struct)
    mu_K_decodense = np.array(res.tot)

    mu_ref = mf_e.dip_moment(unit="AU", verbose=0)
    sum_diff = float(np.abs(mu_K_ad.sum(axis=0) - mu_ref).max())
    identity_diff = float(np.abs(mu_K_decodense + orb_1 - mu_K_ad).max())
    direct_vs_ad = float(np.abs(mu_K_decodense - mu_K_ad).max())

    return {
        "orb_1": orb_1,
        "mu_K": mu_K_ad,
        "mu_K_elec": mu_K_ad_elec,
        "mu_nuc": mu_nuc_K,
        "mu_direct": mu_K_decodense,
        "mu_direct_elec": mu_direct_elec,
        "mu_direct_nuc": mu_direct_nuc,
        "mu_ref": np.asarray(mu_ref),
    }


POP_METHODS = ["mulliken", "iao"]

all_arrays = {}
for pop_method in POP_METHODS:
    print(f"running pop_method = {pop_method} ...")
    for mol_name, mol_spec in molecules.items():
        arrays = run_molecule(
            mol_spec["atom"],
            mol_spec["basis"],
            FD_STEP.get(mol_name, H),
            spin=mol_spec.get("spin", 0),
            charge=mol_spec.get("charge", 0),
            method=mol_spec.get("method", "rhf"),
            pop_method=pop_method,
        )
        for key, arr in arrays.items():
            all_arrays[f"{pop_method}|{mol_name}|{key}"] = arr


diff_method = ("implicit" if IMPLICIT_DIFF else AD_MODE) + "_pm_elecnuc"
save_orbs(THEORY, "mo", diff_method, all_arrays, outdir="orbs")
