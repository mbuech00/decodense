import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))

from pyscf import gto, scf, lo
import decodense
import matplotlib.pyplot as plt


AU_TO_DEBYE = 2.54174623

BASES = ["aug-pc-1", "aug-pc-2", "aug-pc-3"]
SCHEMES = [
    ("iao", dict(pop_method="iao", part="atoms", part_method="mo", prop="dipole")),
    ("mulliken", dict(pop_method="mulliken", part="atoms", part_method="mo", prop="dipole")),
    ("ao", dict(pop_method="iao", part="atoms", part_method="ao", prop="dipole")),
]

atoms = ["O", "H", "H"]
STYLES = ["-", "--", ":"]

fig, axes = plt.subplots(3, 3, figsize=(13, 13))

for col, basis in enumerate(BASES):
    mol = gto.Mole()
    mol.atom = """
            O  0.00000000  0.00000000  0.00000000
            H -0.75390364  0.00000000 -0.58783729
            H  0.75390364  0.00000000 -0.58783729
    """
    mol.basis = basis
    mol.verbose = 0
    mol.build()

    mf = scf.RHF(mol)
    mf.conv_tol = 1.0e-12
    mf.kernel()

    occ_mo = np.where(mf.mo_occ == 2.0)[0]

    loc = lo.PM(mol, mf.mo_coeff[:, occ_mo])
    loc.pop_method = "iao"
    loc.conv_tol = 1e-10
    mo_coeff = loc.kernel(mf.mo_coeff[:, occ_mo])

    # jacobi sweep to ensure a true (symmetry-broken) minimum is found
    mo_coeff, isstable = loc.stability_jacobi(return_status=True)
    while not isstable:
        mo_coeff = loc.kernel(mo_coeff)
        mo_coeff, isstable = loc.stability_jacobi(return_status=True)

    for row, (label, kwargs) in enumerate(SCHEMES):
        ax = axes[row, col]
        decomp = decodense.DecompCls(**kwargs)
        res = decodense.main(mol, decomp, mf, mo_coeff)
        mu_nuc = res.struct * AU_TO_DEBYE
        mu_elec = res.el * AU_TO_DEBYE

        for k in range(mol.natm):
            ls = STYLES[k]
            ax.quiver(0, 0, mu_nuc[k, 0], mu_nuc[k, 2], color="red", angles="xy",
                      scale_units="xy", scale=1, width=0.01, linestyle=ls)
            ax.quiver(0, 0, mu_elec[k, 0], mu_elec[k, 2], color="blue", angles="xy",
                      scale_units="xy", scale=1, width=0.01, linestyle=ls)

        ax.set_xlim(-5, 5)
        ax.set_ylim(-5, 5)
        ax.set_xticks([-2.5, 0.0, 2.5])
        ax.set_yticks([-2.5, 0.0, 2.5])
        ax.set_aspect("equal")
        ax.axhline(0, color="gray", lw=0.5)
        ax.axvline(0, color="gray", lw=0.5)
        if row == 0:
            ax.set_title(basis)
        if col == 0:
            ax.set_ylabel(f"{label}\n" + r"$\mu_z$ (Debye)")
        else:
            ax.set_yticklabels([])
        if row == 2:
            ax.set_xlabel(r"$\mu_x$ (Debye)")

from matplotlib.lines import Line2D
legend_elems = [
    Line2D([0], [0], color="red", lw=2, label=r"$\mu_{\mathrm{nuc}}$"),
    Line2D([0], [0], color="blue", lw=2, label=r"$\mu_{\mathrm{elec}}$"),
]
fig.legend(handles=legend_elems, loc="upper center", ncol=2, frameon=False,
           bbox_to_anchor=(0.5, 1.02))
fig.suptitle("H2O, HF -- ground state molecular dipole moments", y=1.06)

out = os.path.join(HERE, "dipole_vectors.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"saved to {out}")
