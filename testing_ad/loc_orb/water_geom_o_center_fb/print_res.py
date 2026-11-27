import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))

import pandas as pd
pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)

from pyscf import gto, scf
import decodense
from decodense.tools import mf_info

"""
quick look, no AD: just decodense's own direct result, printed as its
default pandas table -- HF, aug-pc-1 (first basis in the paper's set),
O at the gauge origin
"""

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

decomp = decodense.DecompCls(pop_method="iao", part="atoms", part_method="ao")
res = decodense.main(mol, decomp, mf, mo_coeff, mo_occ)

print(res)
