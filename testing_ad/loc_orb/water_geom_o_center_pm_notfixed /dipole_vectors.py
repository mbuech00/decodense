import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))

from pyscf import gto, scf
import decodense
from decodense.tools import mf_info

"""
reproduction, step 1: ground state only, HF, aug-pc-1, O at the gauge
origin -- total nuclear and electronic dipole vectors (x,z), in Debye,
for three decodense schemes: ao, mo+mulliken, mo+iao
(no localization, no excited state/MOM yet)
"""

AU_TO_DEBYE = 2.54174623

mol = gto.Mole()
mol.atom = """
        O  0.00000000  0.00000000  0.00000000
        H -0.75390364  0.00000000 -0.58783729
        H  0.75390364  0.00000000 -0.58783729
"""
mol.basis = "aug-pc-1"
mol.verbose = 0
mol.build()

mf = scf.RHF(mol)
mf.conv_tol = 1.0e-12
mf.kernel()

mo_coeff, mo_occ = mf_info(mf)
mo_coeff = tuple(c for c in mo_coeff)

SCHEMES = [
    ("ao", dict(pop_method="iao", part="atoms", part_method="ao", prop="dipole")),
    ("mo + mulliken", dict(pop_method="mulliken", part="atoms", part_method="mo", prop="dipole")),
    ("mo + iao", dict(pop_method="iao", part="atoms", part_method="mo", prop="dipole")),
]

ATOMS = ["O", "H", "H"]

results = {}
for label, kwargs in SCHEMES:
    decomp = decodense.DecompCls(**kwargs)
    res = decodense.main(mol, decomp, mf, mo_coeff)
    mu_nuc = res.struct * AU_TO_DEBYE   # per atom, shape (natm, 3)
    mu_elec = res.el * AU_TO_DEBYE      # per atom, shape (natm, 3)
    results[label] = (mu_nuc, mu_elec)
    print(f"{label}:")
    for atom, nuc, elec in zip(ATOMS, mu_nuc, mu_elec):
        print(f"  {atom}: mu_nuc (Debye) = {nuc}   mu_elec (Debye) = {elec}")
    print(f"  sum: mu_nuc = {mu_nuc.sum(axis=0)}   mu_elec = {mu_elec.sum(axis=0)}")

mu_ref_total = mf.dip_moment(unit="DEBYE", verbose=0)
print(f"\nreference (mf.dip_moment, Debye): {mu_ref_total}")
