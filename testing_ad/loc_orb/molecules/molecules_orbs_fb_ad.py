import os
import sys

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from pyscfad import gto, scf
import pyscfad.scf.hf as adhf
from pyscfad.tools.linear_solver import gen_gmres_with_default_kwargs
from pyscfad import config_update
from pyscfad import dft

from decodense_no_ad import decodense as decodense_no_ad
from decodense.decomp import CompKeys
import decodense

import numpy as np
from functools import partial
import jax
import jax.numpy as jnp

# --------decodense functions rewritten with jax.numpy so they're differentiable
from decodense.tools import mf_info, make_rdm1
from pyscfad.lo.boys import boys as foster_boys, Boys

from checks_store_PM import save_checks, save_values

# "fixed":      apply the zero-field rotation as a constant
# "reoptimize": re-localize at every field and differentiate through the localizer.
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
    including the column sorting that Boys applies at the end
    """
    u0s = []
    for c in mo_coeff:
        c = np.asarray(c)
        loc = Boys(mol, mo_coeff=c)
        loc.conv_tol = LOC_KWARGS["conv_tol"]
        loc.conv_tol_grad = LOC_KWARGS["conv_tol_grad"]
        loc.max_cycle = LOC_KWARGS["max_cycle"]
        u0, sorted_idx = loc.kernel(mo_coeff=c, return_u=True)
        u0s.append(np.asarray(u0)[:, sorted_idx])
    return u0s


def localize(mol, mo_coeff, u0s):
    """apply Foster-Boys localization to each spin channel"""
    if LOC_MODE == "fixed":
        return tuple(c @ jnp.asarray(u0s[i]) for i, c in enumerate(mo_coeff))
    return tuple(
        foster_boys(mol, c, init_guess=u0s[i], **LOC_KWARGS)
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


# implicit diff solves for the derivative with GMRES, whose tolerance pyscfad
# hardcodes to 1e-6
adhf.gen_gmres = partial(
    gen_gmres_with_default_kwargs, tol=1e-12, atol=1e-14, maxiter=100
)

molecules = {
    # geometry from cccbdb CCSD(T)/6-31g*
    "HF": dict(
        atom="""H  ,  0.   0.   0.
                F  ,  0.   0.   .934""",
        basis="631g",
    ),
    # geometry from cccbdb CCSD(T)/6-31g*
    "H2O2": dict(
        atom="""
        O	0.0000000	0.7394870	-0.0528720
        O	0.0000000	-0.7394870	-0.0528720
        H	0.8399340	0.8892990	0.4229790
        H	-0.8399340	-0.8892990	0.4229790""",
        basis="631g",
    ),
    # geometry from cccbdb CCSD(T)/6-31g*
    "H2S": dict(
        atom="""
        S	0.0000000	0.0000000	0.1031600
        H	0.0000000	0.9780350	-0.8252840
        H	0.0000000	-0.9780350	-0.8252840
        """,
        basis="631g",
    ),
    # NOTE: close to but not identical geomtry to the example files' geometry
    # ground-state geometry from cccbdb CCSD(T)/6-31g*
    "H2O": dict(
        atom="""
            O   0.0000000	0.0000000	0.1196980
            H	0.0000000	0.7645680	-0.4787910
            H	0.0000000	-0.7645680	-0.4787910
        """,
        basis="631g",
    ),
    # ground-state geometry from cccbdb CCSD(T)/6-31g*
    "H2CO": dict(
        atom="""
        O	0.0000000	0.0000000	0.6837970
        C	0.0000000	0.0000000	-0.5364230
        H	0.0000000	0.9385160	-1.1259190
        H	0.0000000	-0.9385160	-1.1259190""",
        basis="631g",
    ),
    "NH3": dict(
        atom="""
        N	0.0000000	0.0000000	0.1193440
        H	0.0000000	0.9409730	-0.2784680
        H	0.8149060	-0.4704860	-0.2784680
        H	-0.8149060	-0.4704860	-0.2784680""",
        basis="631g",
    ),
    # uhf
    "H2O (uhf)": dict(
        atom="""
        O   0.0000000	0.0000000	0.1196980
        H	0.0000000	0.7645680	-0.4787910
        H	0.0000000	-0.7645680	-0.4787910""",
        basis="631g",
        charge=1,
        spin=1,
        method="uhf",
    ),
    # NOTE: close to but not identical geomtry to the example files' geometry
    # ground-state geometry from cccbdb CCSD(T)/6-31g*
    "CH2 (uhf)": dict(
        atom="""
        C	0.0000000	0.0000000	0.1097870
        H	0.0000000	0.9903610	-0.3293620
        H	0.0000000	-0.9903610	-0.3293620""",
        basis="631g",
        spin=2,
        method="uhf",
    ),
}

E0 = jnp.zeros(3)
H = 1e-4  # fd step
OK = 1e-6  # below this, a check counts as passing

# H2O2 and NH3 have near-degenerate occupied orbitals
FD_STEP = {"H2O2": 1e-6, "NH3": 1e-8}


# ----- switch everything between HF and DFT here -----
# can be overridden via env vars for sweeping multiple combinations
THEORY = os.environ.get("THEORY", "dft")

# forward- or reverse-mode AD (LOC_MODE="fixed" below means jacfwd works fine here)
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
    mo_coeff_e_canonical = mo_coeff_e  # reference signs, before localization
    u0s = seed_rotations(mol_e, mo_coeff_e)
    mo_coeff_e = localize(mol_e, mo_coeff_e, u0s)

    # --- check if energy is the same ---
    decomp_old_e = decodense_no_ad.DecompCls(pop_method="iao", part="orbitals")
    res_old_e = decodense_no_ad.main(
        mol_e,
        decomp_old_e,
        mf_e,
        tuple(np.array(c) for c in mo_coeff_e),
        tuple(np.array(c) for c in mo_occ_e),
    )
    decomp_new_e = decodense.DecompCls(pop_method="iao", part="orbitals")
    res_new_e = decodense.main(mol_e, decomp_new_e, mf_e, mo_coeff_e, mo_occ_e)
    energy_diff = 0.0
    for key in res_old_e.res_dict:
        if key in (CompKeys.mo_occ, CompKeys.orbsym):
            continue
        old_val, new_val = res_old_e.res_dict[key], res_new_e.res_dict[key]
        if isinstance(old_val, list):
            for s in range(2):
                diff = float(
                    np.abs(np.asarray(old_val[s]) - np.asarray(new_val[s])).max()
                )
                energy_diff = max(energy_diff, diff)
        else:
            diff = float(np.abs(np.asarray(old_val) - np.asarray(new_val)).max())
            energy_diff = max(energy_diff, diff)

    # --- differentiate through main(): per-orbital energy response ---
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
        mo_coeff = fix_signs(mol, mo_coeff_e_canonical, mo_coeff)
        mo_coeff = localize(mol, mo_coeff, u0s)
        decomp = decodense.DecompCls(pop_method="iao", part="orbitals")
        res = decodense.main(mol, decomp, mf, mo_coeff, mo_occ)
        return res.el  # [alpha_array, beta_array]

    with config_update("pyscfad_scf_implicit_diff", IMPLICIT_DIFF):
        J = JAC(energy_at_field)(E0)
    orb_response = [-np.asarray(J[s]) for s in range(2)]
    orb_response_sum_diff = float(
        np.abs(orb_response[0].sum(axis=0) + orb_response[1].sum(axis=0)).max()
    )

    orb_response_max = max(np.abs(orb_response[s]).max() for s in range(2))
    orb_response_min = min(np.abs(orb_response[s]).min() for s in range(2))
    orb_response_mean = np.mean(
        np.concatenate(
            [np.abs(orb_response[0]).ravel(), np.abs(orb_response[1]).ravel()]
        )
    )

    cols_a, cols_b = [], []
    for d in range(3):
        step = np.zeros(3)
        step[d] = h
        e1 = energy_at_field(jnp.array(step))
        e2 = energy_at_field(jnp.array(-step))
        cols_a.append((np.asarray(e1[0]) - np.asarray(e2[0])) / (2 * h))
        cols_b.append((np.asarray(e1[1]) - np.asarray(e2[1])) / (2 * h))
    orb_response_fd = [-np.stack(cols_a, axis=-1), -np.stack(cols_b, axis=-1)]
    orb_response_fd_diff = max(
        float(np.abs(orb_response_fd[s] - orb_response[s]).max()) for s in range(2)
    )

    # --- dipole moment, per orbital: energy + field term, differentiated ---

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
        mo_coeff = fix_signs(mol, mo_coeff_e_canonical, mo_coeff)
        mo_coeff = localize(mol, mo_coeff, u0s)
        decomp = decodense.DecompCls(pop_method="iao", part="orbitals")
        res = decodense.main(mol, decomp, mf, mo_coeff, mo_occ)
        field_op = jnp.einsum("x,xij->ij", E, ao_dip)
        out = []
        for i in range(2):
            e_field_orb = []
            for m in range(
                mo_occ[i].shape[0]
            ):  # however many orbitals THIS molecule has
                orb = mo_coeff[i][:, m].reshape(-1, 1)
                rdm1_orb = make_rdm1(orb, mo_occ[i][m])
                e_field_orb.append(jnp.einsum("ij,ij->", field_op, rdm1_orb))
            out.append(res.el[i] + jnp.stack(e_field_orb))
        return out

    with config_update("pyscfad_scf_implicit_diff", IMPLICIT_DIFF):
        J_full = JAC(energy_at_field_full)(E0)
    mu_ad = [-np.asarray(J_full[s]) for s in range(2)]

    cols_a, cols_b = [], []
    for d in range(3):
        step = np.zeros(3)
        step[d] = h
        e1 = energy_at_field_full(jnp.array(step))
        e2 = energy_at_field_full(jnp.array(-step))
        cols_a.append((np.asarray(e1[0]) - np.asarray(e2[0])) / (2 * h))
        cols_b.append((np.asarray(e1[1]) - np.asarray(e2[1])) / (2 * h))
    mu_fd = [-np.stack(cols_a, axis=-1), -np.stack(cols_b, axis=-1)]
    mu_fd_diff = max(float(np.abs(mu_fd[s] - mu_ad[s]).max()) for s in range(2))

    # reference: decodense's own direct per-orbital dipole formula
    decomp_ref_dip = decodense.DecompCls(
        pop_method="iao", part="orbitals", prop="dipole"
    )
    res_ref_dip = decodense.main(
        mol_e,
        decomp_ref_dip,
        mf_e,
        tuple(np.array(c) for c in mo_coeff_e),
        tuple(np.array(c) for c in mo_occ_e),
    )
    mu_direct = [np.asarray(res_ref_dip.el[s]) for s in range(2)]

    # that gap is exactly orb_response, so direct + orb_response = mu_ad
    identity_diff = max(
        float(np.abs(mu_direct[s] + orb_response[s] - mu_ad[s]).max()) for s in range(2)
    )

    # independent of make_rdm1: mf_e's own default rdm1, minus the nuclear term
    mu_total_ref = mf_e.dip_moment(unit="AU", verbose=0)
    nuc_dip_ref = np.einsum("k,kx->x", mol_e.atom_charges(), mol_e.atom_coords())
    mu_elec_ref = mu_total_ref - nuc_dip_ref
    mu_ad_total = mu_ad[0].sum(axis=0) + mu_ad[1].sum(axis=0)
    sum_diff = float(np.abs(mu_ad_total - mu_elec_ref).max())

    direct_vs_ad = max(float(np.abs(mu_direct[s] - mu_ad[s]).max()) for s in range(2))

    return (
        {
            "energy, jax vs real decodense": energy_diff,
            "orb response, ad vs fd": orb_response_fd_diff,
            "orb response sums to zero (both spins)": orb_response_sum_diff,
            "mu_orb, ad vs fd": mu_fd_diff,
            "mu_direct vs mu_ad": direct_vs_ad,
            "sum mu_ad vs electronic dipole": sum_diff,
            "identity mu_direct + orb_response = mu_ad": identity_diff,
        },
        {
            "energy_alpha": np.asarray(res_new_e.el[0]),
            "energy_beta": np.asarray(res_new_e.el[1]),
            "orb_response_alpha": orb_response[0],
            "orb_response_beta": orb_response[1],
            "mu_orb_alpha": mu_ad[0],
            "mu_orb_beta": mu_ad[1],
        },
        {
            "orb response max": orb_response_max,
            "orb response min": orb_response_min,
            "orb response mean": orb_response_mean,
        },
    )


results = {}
all_arrays = {}
orb1 = {}
for mol_name, mol_spec in molecules.items():
    print(f"running {mol_name} ...")
    results[mol_name], arrays, orb1[mol_name] = run_molecule(
        mol_spec["atom"],
        mol_spec["basis"],
        FD_STEP.get(mol_name, H),
        spin=mol_spec.get("spin", 0),
        charge=mol_spec.get("charge", 0),
        method=mol_spec.get("method", "rhf"),
    )
    for key, arr in arrays.items():
        all_arrays[f"{mol_name}|{key}"] = arr

# one table, all molecules, all checks -- read top to bottom, ok or BAD
check_names = list(next(iter(results.values())))
name_width = 42
print("\n" + "=" * (name_width + 12 * len(molecules)))
print(" " * name_width + "".join(f"{name:>12s}" for name in molecules))
for check in check_names:
    row = f"{check:<{name_width}s}"
    for mol_name in molecules:
        row += f"{results[mol_name][check]:>12.2e}"
    print(row)

# save for later comparison/LaTeX-table-building
values_2d = np.array(
    [[results[mol_name][check] for mol_name in molecules] for check in check_names]
)

if IMPLICIT_DIFF:
    save_checks(
        THEORY,
        "orb",
        "implicit_fb",
        check_names,
        list(molecules),
        values_2d,
        outdir="compare_checks",
    )
    save_values(THEORY, "orb", "implicit_fb", all_arrays, outdir="compare_values")
else:
    save_checks(
        THEORY,
        "orb",
        f"{AD_MODE}_fb",
        check_names,
        list(molecules),
        values_2d,
        outdir="compare_checks",
    )
    save_values(THEORY, "orb", f"{AD_MODE}_fb", all_arrays, outdir="compare_values")

# orb_1 magnitude stats, saved for make_table_orb1.py
orb1_check_names = list(next(iter(orb1.values())))

orb1_values_2d = np.array(
    [[orb1[mol_name][check] for mol_name in molecules] for check in orb1_check_names]
)

if IMPLICIT_DIFF:
    save_checks(
        THEORY,
        "orb",
        "implicit_fb",
        orb1_check_names,
        list(molecules),
        orb1_values_2d,
        outdir="orb1",
    )
else:
    save_checks(
        THEORY,
        "orb",
        f"{AD_MODE}_fb",
        orb1_check_names,
        list(molecules),
        orb1_values_2d,
        outdir="orb1",
    )

# shown in the table but never part of the pass/fail verdict
INFO_ONLY = {"mu_direct vs mu_ad"}

print()
