"""Check the RDMs of the restricted SBD driver (``--rdm 1``) against PySCF FCI.

Set SBD_NATIVE_BINARY to the restricted driver (``native/diag``); SBD_NATIVE_LAUNCHER and
SBD_NATIVE_OMP_THREADS as in test_sbd_native.py. Normal Python-only installations skip these
tests.

With every determinant in the subspace the SBD state is the FCI state, so its RDMs must be
PySCF's ``make_rdm1s`` / ``make_rdm12`` of the same integrals. In a smaller subspace the
RDMs must reproduce the SBD energy.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import ao2mo, gto, scf
from pyscf.fci import cistring, direct_spin1
from qcsc_prefect_sbd import solver_job

NATIVE_BINARY = os.environ.get("SBD_NATIVE_BINARY")
OMP_THREADS = os.environ.get("SBD_NATIVE_OMP_THREADS") or "1"
pytestmark = pytest.mark.skipif(
    not NATIVE_BINARY, reason="Set SBD_NATIVE_BINARY to test the RDMs of the SBD driver"
)

TIGHT = dict(block=30, iteration=60, tolerance=1e-10)

MOLECULES = {
    # Closed shell: one shared determinant set.
    "lih": dict(atom="Li 0 0 0; H 0 0 1.6", spin=0),
    # Restricted open shell, (5, 4) electrons: separate alpha and beta sets.
    "nh2_doublet": dict(atom="N 0 0 0; H 0 0.80 0.59; H 0 -0.80 0.59", spin=1),
}


@pytest.fixture(autouse=True)
def quiet_logger(monkeypatch):
    logger = SimpleNamespace(
        debug=lambda *a, **k: None, info=lambda *a, **k: None, warning=lambda *a, **k: None
    )
    monkeypatch.setattr(solver_job, "get_run_logger", lambda: logger)


def restricted_problem(name):
    spec = MOLECULES[name]
    mol = gto.M(atom=spec["atom"], basis="sto-3g", spin=spec["spin"], verbose=0)
    mf = (scf.ROHF(mol) if spec["spin"] else scf.RHF(mol)).run(conv_tol=1e-12)
    n = mol.nao
    return SimpleNamespace(
        norb=n,
        nelec=mol.nelec,
        h1=mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff,
        h2=ao2mo.restore(1, ao2mo.full(mol, mf.mo_coeff), n),
    )


def all_strings(norb, n_elec):
    hartree_fock = (1 << n_elec) - 1
    strings = sorted(int(s) for s in cistring.make_strings(range(norb), n_elec))
    return np.array([hartree_fock] + [s for s in strings if s != hartree_fock], dtype=np.int64)


def solve(work_dir, p, alpha, beta, ranks=1, **grid):
    solver_job._prep_files(
        work_dir=work_dir,
        ci_strings=(alpha, beta),
        one_body_tensor=p.h1,
        two_body_tensor=p.h2,
        norb=p.norb,
        nelec=p.nelec,
    )
    separate_beta = not np.array_equal(alpha, beta)
    solver = solver_job.SBDSolverJob(root_dir=str(work_dir), do_rdm=True, **TIGHT, **grid)
    launcher = shlex.split(os.environ.get("SBD_NATIVE_LAUNCHER", "mpiexec"))
    command = launcher + ["-n", str(ranks), str(Path(NATIVE_BINARY).resolve())]
    command += solver_job._build_solver_args(solver, separate_beta=separate_beta)
    environment = dict(os.environ, OMP_NUM_THREADS=OMP_THREADS, OPENBLAS_NUM_THREADS="1")
    run = subprocess.run(
        command, cwd=work_dir, env=environment, capture_output=True, text=True, timeout=300
    )
    assert run.returncode == 0, run.stdout + run.stderr
    return solver_job._read_files(
        work_dir=work_dir, norb=p.norb, separate_beta=separate_beta, do_rdm=True
    )


def rdm_energy(p, result):
    return np.einsum("pq,pq", p.h1, result.rdm1) + 0.5 * np.einsum("pqrs,pqrs", p.h2, result.rdm2)


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("name", list(MOLECULES))
def test_full_space_rdms_match_fci(tmp_path, name, ranks):
    p = restricted_problem(name)
    result = solve(
        tmp_path, p, all_strings(p.norb, p.nelec[0]), all_strings(p.norb, p.nelec[1]), ranks
    )
    fs = direct_spin1.FCI()
    fs.conv_tol = 1e-12
    e_fci, civec = fs.kernel(p.h1, p.h2, p.norb, p.nelec)
    assert result.energy == pytest.approx(e_fci, abs=1e-8)
    dm1s = fs.make_rdm1s(civec, p.norb, p.nelec)
    dm1, dm2 = fs.make_rdm12(civec, p.norb, p.nelec)
    for got, expected in zip(result.rdm1s, dm1s, strict=True):
        np.testing.assert_allclose(got, expected, atol=1e-6)
    np.testing.assert_allclose(result.rdm1, dm1, atol=1e-6)
    np.testing.assert_allclose(result.rdm2, dm2, atol=1e-6)
    assert result.rdm2s is None
    # The diagonal of the 1-RDMs is the occupancy SBD reports.
    for occupancy, rdm in zip(result.orbital_occupancies, result.rdm1s, strict=True):
        np.testing.assert_allclose(occupancy, np.diag(rdm), atol=1e-12)


@pytest.mark.parametrize(
    "ranks, grid", [(1, {}), (2, {"adet_comm_size": 2}), (2, {"bdet_comm_size": 2})]
)
def test_subspace_rdms_reproduce_the_energy(tmp_path, ranks, grid):
    p = restricted_problem("nh2_doublet")
    alpha = all_strings(p.norb, p.nelec[0])[:12]
    beta = all_strings(p.norb, p.nelec[1])[:15]
    result = solve(tmp_path, p, alpha, beta, ranks, **grid)
    assert rdm_energy(p, result) == pytest.approx(result.energy, abs=1e-8)
    n_elec = sum(p.nelec)
    assert np.trace(result.rdm1) == pytest.approx(n_elec, abs=1e-8)
    assert np.einsum("ppqq", result.rdm2) == pytest.approx(n_elec * (n_elec - 1), abs=1e-8)
    np.testing.assert_allclose(result.rdm2, result.rdm2.transpose(2, 3, 0, 1), atol=1e-10)
