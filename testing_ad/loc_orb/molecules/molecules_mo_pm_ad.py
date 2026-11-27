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
import decodense

import numpy as np
from functools import partial
import jax
import jax.numpy as jnp

# --------decodense functions rewritten with jax.numpy so they're differentiable
from decodense.tools import mf_info, make_rdm1
from decodense.orbitals import assign_rdm1s

from pyscfad.lo import pipek

from decodense.testing_ad.loc_orb.molecules.checks_store_PM import save_checks, save_values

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

    # --- check if energy is the same ---
    decomp_old_e = decodense_no_ad.DecompCls(
        pop_method=pop_method, part="atoms", part_method="mo"
    )
    res_old_e = decodense_no_ad.main(
        mol_e,
        decomp_old_e,
        mf_e,
        tuple(np.array(c) for c in mo_coeff_e),
        tuple(np.array(c) for c in mo_occ_e),
    )
    decomp_new_e = decodense.DecompCls(
        pop_method=pop_method, part="atoms", part_method="mo"
    )
    res_new_e = decodense.main(mol_e, decomp_new_e, mf_e, mo_coeff_e, mo_occ_e)
    energy_diff = 0.0
    for key in res_old_e.res_dict:
        diff = float(
            np.abs(
                np.asarray(res_old_e.res_dict[key])
                - np.asarray(res_new_e.res_dict[key])
            ).max()
        )
        energy_diff = max(energy_diff, diff)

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
    orb_1_sum_diff = float(np.abs(dE_dF.sum(axis=0)).max())

    orb_1_max = np.abs(orb_1).max()
    orb_1_min = np.abs(orb_1).min()
    orb_1_mean = np.mean(np.abs(orb_1))

    cols = []
    for d in range(3):
        step = np.zeros(3)
        step[d] = h
        e1 = np.array(energy_at_field(jnp.array(step)))
        e2 = np.array(energy_at_field(jnp.array(-step)))
        cols.append((e1 - e2) / (2 * h))
    dE_dF_fd = np.stack(cols, axis=-1)
    orb_1_fd_diff = float(np.abs(dE_dF_fd - dE_dF).max())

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
        mu_nuc_K = jnp.einsum("k,kx->kx", mol.atom_charges(), mol.atom_coords())
        e_nuc_field_K = -jnp.einsum("x,kx->k", E, mu_nuc_K)
        return res.el + e_field_K + e_nuc_field_K

    with config_update("pyscfad_scf_implicit_diff", IMPLICIT_DIFF):
        mu_K_ad = -np.array(JAC(energy_at_field_full)(E0))

    cols = []
    for d in range(3):
        step = np.zeros(3)
        step[d] = h
        e1 = np.array(energy_at_field_full(jnp.array(step)))
        e2 = np.array(energy_at_field_full(jnp.array(-step)))
        cols.append((e1 - e2) / (2 * h))
    mu_K_fd = -np.stack(cols, axis=-1)
    mu_fd_diff = float(np.abs(mu_K_fd - mu_K_ad).max())

    # reference: decodense's own direct dipole formula
    decomp = decodense.DecompCls(pop_method=pop_method, part="atoms", prop="dipole")
    res = decodense.main(mol_e, decomp, mf_e, tuple(np.array(c) for c in mo_coeff_e))
    mu_K_decodense = np.array(res.tot)

    mu_ref = mf_e.dip_moment(unit="AU", verbose=0)
    sum_diff = float(np.abs(mu_K_ad.sum(axis=0) - mu_ref).max())

    # that difference is exactly orb_1, so decodense + orb_1 gives back the ad result
    identity_diff = float(np.abs(mu_K_decodense + orb_1 - mu_K_ad).max())

    direct_vs_ad = float(np.abs(mu_K_decodense - mu_K_ad).max())

    return (
        {
            "energy, jax vs real decodense": energy_diff,
            "orb_1, ad vs fd": orb_1_fd_diff,
            "orb_1 sums to zero over atoms": orb_1_sum_diff,
            "mu_K, ad vs fd": mu_fd_diff,
            "mu_direct vs mu_ad": direct_vs_ad,
            "sum_K mu_K vs mf.dip_moment": sum_diff,
            "identity mu_K_A + orb_1 = mu_K_B": identity_diff,
        },
        {
            "energy": np.asarray(res_new_e.el),
            "orb_1": orb_1,
            "mu_K": mu_K_ad,
        },
        {
            "orb_1 max": orb_1_max,
            "orb_1 min": orb_1_min,
            "orb_1 mean": orb_1_mean,
        },
    )


# shown in the table but never part of the pass/fail verdict
def format_value(values):
    """
    collapse one check's values across all pop_methods into a single display string:
    below 1e-10 -> "0", below 1e-8 -> "0*", otherwise the min--max range
    """
    lo, hi = min(values), max(values)
    if hi < 1e-10:
        return "0"
    if hi < 1e-8:
        return "0*"
    lo_s, hi_s = f"{lo:.0e}", f"{hi:.0e}"
    return hi_s if lo_s == hi_s else f"{lo_s}--{hi_s}"


# POP_METHODS = ["mulliken"]
POP_METHODS = ["mulliken", "lowdin", "meta_lowdin", "becke", "iao"]

# run every molecule for every pop_method first, store all_results[pop_method][mol_name]
all_results = {}
all_arrays = {}
all_orb1 = {}
for pop_method in POP_METHODS:
    print(f"running pop_method = {pop_method} ...")
    all_results[pop_method] = {}
    all_orb1[pop_method] = {}
    for mol_name, mol_spec in molecules.items():
        all_results[pop_method][mol_name], arrays, all_orb1[pop_method][mol_name] = (
            run_molecule(
                mol_spec["atom"],
                mol_spec["basis"],
                FD_STEP.get(mol_name, H),
                mol_spec.get("spin", 0),
                mol_spec.get("charge", 0),
                mol_spec.get("method", "rhf"),
                pop_method,
            )
        )
        for key, arr in arrays.items():
            all_arrays[f"{pop_method}|{mol_name}|{key}"] = arr

check_names = list(next(iter(all_results[POP_METHODS[0]].values())))

# one combined table, all molecules, all checks, all pop_methods folded in
name_width = 34
col_width = 16  # wider than before, to fit "lo--hi" ranges

print("\n" + "=" * (name_width + col_width * len(molecules)))
print(" " * name_width + "".join(f"{name:>{col_width}s}" for name in molecules))
for check in check_names:
    row = f"{check:<{name_width}s}"
    for mol_name in molecules:
        values = [all_results[pm][mol_name][check] for pm in POP_METHODS]
        row += f"{format_value(values):>{col_width}s}"
    print(row)

# save for later comparison/LaTeX-table-building (e.g. against a jacrev run)
values_3d = np.array(
    [
        [
            [all_results[pm][mol_name][check] for mol_name in molecules]
            for check in check_names
        ]
        for pm in POP_METHODS
    ]
)
if IMPLICIT_DIFF:
    save_checks(
        THEORY,
        "mo",
        "implicit_pm",
        check_names,
        list(molecules),
        values_3d,
        pop_methods=POP_METHODS,
        outdir="compare_checks",
    )
    save_values(THEORY, "mo", "implicit_pm", all_arrays, outdir="compare_values")
else:
    save_checks(
        THEORY,
        "mo",
        f"{AD_MODE}_pm",
        check_names,
        list(molecules),
        values_3d,
        pop_methods=POP_METHODS,
        outdir="compare_checks",
    )
    save_values(THEORY, "mo", f"{AD_MODE}_pm", all_arrays, outdir="compare_values")

# orb_1 magnitude stats, saved for make_table_orb1.py
orb1_check_names = list(next(iter(all_orb1[POP_METHODS[0]].values())))

orb1_values_3d = np.array(
    [
        [
            [all_orb1[pm][mol_name][check] for mol_name in molecules]
            for check in orb1_check_names
        ]
        for pm in POP_METHODS
    ]
)
if IMPLICIT_DIFF:
    save_checks(
        THEORY,
        "mo",
        "implicit_pm",
        orb1_check_names,
        list(molecules),
        orb1_values_3d,
        pop_methods=POP_METHODS,
        outdir="orb1",
    )
else:
    save_checks(
        THEORY,
        "mo",
        f"{AD_MODE}_pm",
        orb1_check_names,
        list(molecules),
        orb1_values_3d,
        pop_methods=POP_METHODS,
        outdir="orb1",
    )
