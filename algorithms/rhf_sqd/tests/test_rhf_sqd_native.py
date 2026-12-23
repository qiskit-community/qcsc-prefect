"""The RHF-SQD walker with the real restricted SBD driver reaches FCI in the full space.

Set SBD_NATIVE_BINARY to the restricted driver (``native/diag``); SBD_NATIVE_LAUNCHER (default
``mpiexec``) and SBD_NATIVE_OMP_THREADS as in the native tests of ``qcsc-prefect-sbd``. Normal
installations skip these tests.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import fci, tools
from qcsc_prefect_sbd import SBDSolverJob
from qcsc_prefect_sbd import solver_job as sbd_job
from rhf_sqd import reference
from rhf_sqd_helpers import prepare_walker, run_walker

NATIVE_BINARY = os.environ.get("SBD_NATIVE_BINARY")
OMP_THREADS = os.environ.get("SBD_NATIVE_OMP_THREADS") or "1"
pytestmark = pytest.mark.skipif(
    not NATIVE_BINARY, reason="Set SBD_NATIVE_BINARY to run the walker with the SBD driver"
)
DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture
def native_solver(monkeypatch, tmp_path):
    """An SBDSolverJob whose job runs the driver here instead of through Prefect blocks."""
    logger = SimpleNamespace(
        **{k: (lambda *a, **kw: None) for k in ("info", "debug", "exception", "warning")}
    )
    monkeypatch.setattr(sbd_job, "get_run_logger", lambda: logger)
    monkeypatch.setattr(reference, "_get_logger", lambda: logger)
    monkeypatch.setattr(sbd_job, "_run_sbd_inner", sbd_job._run_sbd_inner.fn)
    launcher = shlex.split(os.environ.get("SBD_NATIVE_LAUNCHER", "mpiexec"))

    async def run_job_from_blocks(*, work_dir, user_args, **kwargs):
        command = launcher + ["-n", "1", str(Path(NATIVE_BINARY).resolve()), *user_args]
        environment = dict(os.environ, OMP_NUM_THREADS=OMP_THREADS, OPENBLAS_NUM_THREADS="1")
        run = subprocess.run(command, cwd=work_dir, env=environment, timeout=300)
        return SimpleNamespace(exit_status=run.returncode)

    monkeypatch.setattr(sbd_job, "run_job_from_blocks", run_job_from_blocks)
    return SBDSolverJob(root_dir=str(tmp_path), block=30, iteration=60, tolerance=1e-10)


@pytest.mark.parametrize("name", ["fcidump_H2O_STO3G.txt", "fcidump_H6_chain2A_STO3G.txt"])
def test_full_space_walker_reaches_fci(monkeypatch, native_solver, name):
    props = reference.compute_rhf_reference_from_fcidump.fn(str(DATA / name))
    prepare_walker(monkeypatch, solver=native_solver)
    norb, nelec = props.num_orbitals, props.num_electrons
    # A subspace dimension above the full space: every string of the samples is kept.
    (energy, carryover, result), telemetry = run_walker(
        ep=props, carryover=np.zeros((0, norb), bool), sqd_dim=10**6, shots=20_000
    )
    mf = tools.fcidump.to_scf(str(DATA / name))
    mf.verbose = 0
    mf.kernel()
    e_fci = fci.FCI(mf).kernel()[0]
    assert telemetry["net_subspace_dim"] == fci.cistring.num_strings(norb, nelec[0]) ** 2
    assert energy == pytest.approx(e_fci, abs=1e-8)
    assert result.integrals == "RESTRICTED"
    assert sum(np.sum(occ) for occ in result.orbital_occupancies) == pytest.approx(sum(nelec))
