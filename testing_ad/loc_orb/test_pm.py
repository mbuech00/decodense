
import os
import sys

sys.path.insert(
    0, os.path.dirname((os.path.dirname(os.path.abspath(__file__))))
)

from pyscfad import gto, scf

import numpy as np
import jax
import jax.numpy as jnp

from tools_ad import mf_info as mf_info_AD
from pyscfad.lo.pipek import pm as pipek_pm
from pyscfad import config_update
from pyscfad.lo import pipek



def cost_function(mol, pop_method, exponent):
    mf = scf.RHF(mol)
    mf.kernel()
    orbocc = mf.mo_coeff[:,mf.mo_occ>0]
    mo_coeff = pipek_pm(mol, orbocc, conv_tol=1e-10, init_guess='atomic')
    pop = pipek.atomic_pops(mol, mo_coeff, pop_method)
    return -(jnp.einsum('xii->xi', pop)**exponent).sum()

with config_update('pyscfad_scf_implicit_diff', True):
    mol = gto.Mole()
    mol.atom = """
        O	0.0000000	0.0000000	0.6837970
        C	0.0000000	0.0000000	-0.5364230
        H	0.0000000	0.9385160	-1.1259190
        H	0.0000000	-0.9385160	-1.1259190"""
    mol.basis = "631G"
    mol.verbose = 0
    mol.build(trace_exp=False, trace_ctr_coeff=False)
    mf = scf.RHF(mol)
    mf.kernel()
    g0 = jax.grad(cost_function)(mol, 'iao', 4).coords  


mol = gto.Mole()
mol.atom = """
    O	0.0000000	0.0000000	0.6837970
    C	0.0000000	0.0000000	-0.5364230
    H	0.0000000	0.9385160	-1.1259190
    H	0.0000000	-0.9385160	-1.1259190"""
mol.basis = "631G"
mol.verbose = 0
mol.build(trace_exp=False, trace_ctr_coeff=False)
mf = scf.RHF(mol)
mf.kernel()
mo_coeff, mo_occ = mf_info_AD(mf)
c0 = mo_coeff[0]

def f(scale):
    c = c0 * scale
    loc = pipek_pm(mol, c, pop_method='iao', conv_tol=1e-10, init_guess='atomic')
    return jnp.sum(loc**2)

g = jax.jacrev(f)(1.0)

