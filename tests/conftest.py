#!/usr/bin/env python
# -*- coding: utf-8 -*

import pytest
from pyscf import gto as pyscf_gto, scf as pyscf_scf
from pyscfad import gto as ad_gto, scf as ad_scf


@pytest.fixture(params=["pyscf", "pyscfad"])
def backend(request):
    return request.param


@pytest.fixture
def mf_h2o_rhf(backend):
    if backend == "pyscf":
        mol = pyscf_gto.M(
            verbose=0, output=None, basis="sto-3g", symmetry=True, atom="geom/h2o.xyz"
        )
        return pyscf_scf.RHF(mol).run()
    mol = ad_gto.Mole(
        verbose=0, output=None, basis="sto-3g", symmetry=True, atom="geom/h2o.xyz"
    )
    mol.build()
    return ad_scf.RHF(mol).run()
