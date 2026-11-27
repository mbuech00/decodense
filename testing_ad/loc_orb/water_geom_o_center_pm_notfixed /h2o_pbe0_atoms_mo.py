import numpy as np
from pyscf import gto, scf, lo

import decodense

# init molecule
mol = gto.M(
    atom="""
        O  0.00000000  0.00000000  0.00000000
        H -0.75390364  0.00000000 -0.58783729
        H  0.75390364  0.00000000 -0.58783729
    """,
    verbose=0,
    output=None,
    basis="pcseg1",
)

# mf calc
mf = scf.HF(mol)
mf.conv_tol = 1.0e-10
mf.kernel()

# occupied orbitals
occ_mo = np.where(mf.mo_occ == 2.0)[0]

# pipek-mezey procedure
loc = lo.PM(mol, mf.mo_coeff[:, occ_mo])
loc.pop_method = "iao"
loc.conv_tol = 1e-10
mo_coeff = loc.kernel(mf.mo_coeff[:, occ_mo])

# jacobi sweep to ensure optimum is found
mo_coeff, isstable = loc.stability_jacobi(return_status=True)
while not isstable:
    mo_coeff = loc.kernel(mo_coeff)
    mo_coeff, isstable = loc.stability_jacobi(return_status=True)

# decomposition
decomp_iao = decodense.DecompCls(pop_method="iao", part="atoms", prop="dipole", unit="DEBYE")
res_iao = decodense.main(mol, decomp_iao, mf, mo_coeff)

decomp_mulliken = decodense.DecompCls(pop_method="mulliken", part="atoms", prop="dipole", unit="DEBYE")
res_mulliken = decodense.main(mol, decomp_mulliken, mf, mo_coeff)

decomp_ao = decodense.DecompCls(part="atoms", part_method="ao", prop="dipole", unit="DEBYE")
res_ao = decodense.main(mol, decomp_ao, mf, mo_coeff)

print(res_iao)
print(res_mulliken)
print(res_ao)