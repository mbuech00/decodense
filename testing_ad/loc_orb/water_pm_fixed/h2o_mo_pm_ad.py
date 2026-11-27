import os
import sys
import time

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
    pop_method="iao",
)


def seed_rotations(mol, mo_coeff):
    """
    this function localizes once at zero field and keeps the rotation matrices,
    including the column sorting that Boys applies at the end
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

molecules = {
    # ground-state geometry from cccbdb CCSD(T)/6-31g*
    "H2O": dict(
        atom="""O   0.0000000	0.0000000	0.1196980
            H	0.0000000	0.7645680	-0.4787910
            H	0.0000000	-0.7645680	-0.4787910""",
        basis="631g",
    ),
}

E0 = jnp.zeros(3)
H = 1e-4  # fd step

# H2O2 and NH3 have near-degenerate occupied orbitals
FD_STEP = {"H2O2": 1e-6, "NH3": 1e-8}


# ----- HF and DFT  -----
# can be overridden via env vars for sweeping multiple combinations
THEORY = os.environ.get("THEORY", "hf")

# forward- or reverse-mode AD
AD_MODE = os.environ.get("AD_MODE", "jacfwd")
JAC = jax.jacrev if AD_MODE == "jacrev" else jax.jacfwd
IMPLICIT_DIFF = os.environ.get("IMPLICIT_DIFF", "False") == "True"

print(THEORY)

XC_FUNCTIONAL = "pbe"

MF_CLASS = {
    ("rhf", "hf"): scf.RHF,
    ("uhf", "hf"): scf.UHF,
    ("rohf", "hf"): scf.ROHF,
    ("rhf", "dft"): dft.RKS,
    ("uhf", "dft"): dft.UKS,
    # pyscfad has no ROKS, so ("rohf", "dft") is deliberately missing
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



    # --- differentiate through main(): orbital response orb_1 ---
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
  

    # --- dipole moment: energy + field terms, differentiated ---
    def energy_at_field_full(E):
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
        # the two terms decodense's _h_core never sees
        e_field_K = jnp.einsum(
            "ij,kij->k", jnp.einsum("x,xij->ij", E, ao_dip), rdm1_atom
        )
        # reforumlated in deconse new style
        # spin_mos = dim(mo_occ)
        # F = _orb_atom_occ(mo_occ, w, spin_mos, mol.natm)
        # c = [mo_coeff[i][:, spin_mo] for i, spin_mo in enumerate(spin_mos)]
        # field_op = jnp.einsum("x,xij->ij", E, ao_dip)
        # e_field_K = sum(_mo_diag(field_op, c[i]) @ F[i] for i in range(2))
        mu_nuc_K = jnp.einsum("k,kx->kx", mol.atom_charges(), mol.atom_coords())
        e_nuc_field_K = -jnp.einsum("x,kx->k", E, mu_nuc_K)
        return res.el + e_field_K + e_nuc_field_K

    with config_update("pyscfad_scf_implicit_diff", IMPLICIT_DIFF):
        mu_K_ad = -np.array(JAC(energy_at_field_full)(E0))


    # reference: decodense's own direct dipole formula
    decomp = decodense.DecompCls(pop_method=pop_method, part="atoms", prop="dipole")
    res = decodense.main(mol_e, decomp, mf_e, tuple(np.array(c) for c in mo_coeff_e))
    mu_K_decodense = np.array(res.tot)

    mu_ref = mf_e.dip_moment(unit="AU", verbose=0)
    sum_diff = float(np.abs(mu_K_ad.sum(axis=0) - mu_ref).max())

    # that difference is exactly orb_1, so decodense + orb_1 gives back the ad result
    identity_diff = float(np.abs(mu_K_decodense + orb_1 - mu_K_ad).max())

    direct_vs_ad = float(np.abs(mu_K_decodense - mu_K_ad).max())

    return {
        "orb_1": orb_1,
        "mu_K": mu_K_ad,
        "mu_direct": mu_K_decodense,
        "mu_ref": np.asarray(mu_ref),
    }


POP_METHODS = ["mulliken", "lowdin", "meta_lowdin", "becke", "iao"]

all_arrays = {}
timings = {}
for pop_method in POP_METHODS:
    print(f"running pop_method = {pop_method} ...")
    start = time.perf_counter()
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
    timings[pop_method] = time.perf_counter() - start
    print(f"{pop_method} took {timings[pop_method]:.2f} seconds to run")

diff_method = ("implicit" if IMPLICIT_DIFF else AD_MODE) + "_pm"
save_orbs(THEORY, "mo", diff_method, all_arrays, outdir="orbs")
save_times(
    THEORY,
    "mo",
    diff_method,
    ["wall time / s"],
    POP_METHODS,
    np.array([[timings[pm] for pm in POP_METHODS]]),
    outdir="times",
)
