"""Closed-shell RHF reference from an FCIDUMP.

Ported from the source flow (``riken_sqd_de``), RHF path: the FCIDUMP Hamiltonian is converged
as RHF with the Newton solver from the aufbau density, the integrals are transformed to its MO
basis, CCSD gives the t2 amplitudes of the LUCJ ansatz, and configuration recovery starts from
the Hartree-Fock occupancies (1 for the lowest ``n_alpha`` orbitals of each spin, 0 otherwise).
The source read the CCSD cycle limit from ``SEED_CCSD_MAX_CYCLE``; here it is a parameter with
the same default.

Unlike ``sqd_de.chem``, the initial occupancies are the Hartree-Fock ones, not the eigenvalues
of the SCF density, and the CCSD runs once with up to ``ccsd_max_cycle`` cycles and a DIIS space
of 12.
"""

import hashlib
import io
import os
import re

import numpy as np
from prefect import get_run_logger, task
from pydantic import BaseModel
from pyscf import ao2mo, cc, scf, tools

from .np_type_extension import NpStrict1DArrayF64, NpStrict2DArrayF64, NpStrict4DArrayF64


class RHFElectronicProperties(BaseModel):
    """Electronic properties of a closed-shell RHF reference, in its MO basis.

    ``two_body_tensor`` is in chemist notation.
    """

    one_body_tensor: NpStrict2DArrayF64
    two_body_tensor: NpStrict4DArrayF64
    t2: NpStrict4DArrayF64
    initial_occupancy: tuple[NpStrict1DArrayF64, NpStrict1DArrayF64]
    """Per-spin occupancies the first recovery step starts from."""
    nuclear_repulsion_energy: float
    """The FCIDUMP constant term (ECORE)."""
    num_orbitals: int
    num_electrons: tuple[int, int]

    fcidump_sha256: str
    """sha256 of the FCIDUMP the reference was built from."""
    reference_energy: float
    """RHF total energy (``mf.e_tot``, including the constant term). Diagnostic only."""


def _get_logger():
    """Prefect run logger inside a flow/task, stdlib logger otherwise (direct calls, tests)."""
    try:
        return get_run_logger()
    except Exception:
        import logging

        return logging.getLogger(__name__)


def file_sha256(path: str | os.PathLike, chunk_size: int = 1 << 20) -> str:
    """sha256 hex digest of a file, streamed in 1 MiB chunks (FCIDUMPs can be ~100 MB)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_fcidump_header(path: str | os.PathLike) -> dict[str, str]:
    """Header keys and values of an FCIDUMP, tokenized as ``pyscf.tools.fcidump.read`` does.

    Only the header is read (at most 10 lines, up to ``&END`` or ``/``); keys and values are
    upper-case strings without spaces or trailing commas.
    """
    lines = []
    with open(path) as f:
        for _ in range(10):
            line = f.readline().upper()
            lines.append(line)
            if "&END" in line or "/" in line:
                break
        else:
            raise ValueError(f"{path}: no FCIDUMP header end (&END or /) in the first 10 lines")
    tokens = ",".join(lines).replace("&FCI", "").replace("&END", "").replace("/", "")
    tokens = tokens.replace(" ", "").replace("\n", "").replace(",,", ",")
    header = {}
    for token in re.split(",(?=[a-zA-Z])", tokens):
        if "=" in token:
            key, value = token.split("=", 1)
            header[key] = value.strip(",")
    return header


def check_closed_shell_fcidump(path: str | os.PathLike) -> None:
    """Refuse an FCIDUMP that is not a closed-shell, restricted spatial-orbital Hamiltonian.

    Two other layouts would be read by ``pyscf.tools.fcidump`` into a different Hamiltonian
    without an error: a MOLPRO-style UHF FCIDUMP (``IUHF`` other than 0), and the interleaved
    spin-orbital FCIDUMP of the SBD ``-D_UHF`` driver (``QCSC_INTEGRALS=SBD_UHF_INTERLEAVED``).
    ``IUHF=0`` and ``QCSC_INTEGRALS=RESTRICTED`` are accepted. ``MS2`` must be 0: the walker
    uses one determinant set for both spins.
    """
    header = _read_fcidump_header(path)
    if "IUHF" in header:
        value = header["IUHF"]
        try:
            restricted = int(value) == 0
        except ValueError:
            restricted = False
        if not restricted:
            raise ValueError(
                f"{path}: IUHF={value} is a MOLPRO-style UHF FCIDUMP. The RHF reference needs a "
                "restricted spatial-orbital FCIDUMP (no IUHF, or IUHF=0)."
            )
    if "QCSC_INTEGRALS" in header and header["QCSC_INTEGRALS"] != "RESTRICTED":
        raise ValueError(
            f"{path}: QCSC_INTEGRALS={header['QCSC_INTEGRALS']} is not a restricted FCIDUMP. "
            "The RHF reference needs a restricted spatial-orbital FCIDUMP (no QCSC_INTEGRALS, "
            "or QCSC_INTEGRALS=RESTRICTED)."
        )
    if header.get("MS2", "0") not in ("0", "0.0"):
        raise ValueError(
            f"{path}: MS2={header['MS2']}. RHF-SQD solves closed-shell problems (MS2=0) only; "
            "use uhf_sqd for open shells."
        )


def hf_occupancy(norb: int, nelec: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Per-spin occupancies of the aufbau Hartree-Fock determinant: 1 for the lowest
    ``n_alpha`` / ``n_beta`` orbitals, 0 otherwise."""
    occ_a = np.zeros(norb, dtype=np.float64)
    occ_b = np.zeros(norb, dtype=np.float64)
    occ_a[: nelec[0]] = 1.0
    occ_b[: nelec[1]] = 1.0
    return occ_a, occ_b


@task(
    persist_result=True,
    result_serializer="compressed/json",
    name="compute_rhf_reference",
    # One stored result per task run: the inputs name the FCIDUMP by path, so a result reused by
    # input could belong to an FCIDUMP that has since changed.
    result_storage_key="rhf-reference/{task_run.id}",
)
def compute_rhf_reference_from_fcidump(
    fcidump_file: str,
    *,
    ccsd_max_cycle: int = 200,
) -> RHFElectronicProperties:
    """Closed-shell RHF reference and integrals from an FCIDUMP.

    The FCIDUMP is restricted and spatial, with all orbitals active and ``MS2=0``; its constant
    term becomes ``nuclear_repulsion_energy``. Other FCIDUMPs raise ``ValueError`` before any
    integral is read (see :func:`check_closed_shell_fcidump`).

    Args:
        fcidump_file: Location of the FCIDUMP file.
        ccsd_max_cycle: CCSD cycle limit (the source's ``SEED_CCSD_MAX_CYCLE``).

    Returns:
        RHFElectronicProperties object.
    """
    # PySCF doesn't use the standard Python logging and Prefect cannot capture it.
    # The logs are directly written in the stdout or in a file.
    # To forward the logs to the Prefect logging sytem,
    # we set an in-memory buffer to the PySCF logging system and read from there.
    buf = io.StringIO()

    check_closed_shell_fcidump(fcidump_file)
    data = tools.fcidump.read(fcidump_file)
    norb = data["NORB"]

    mf = tools.fcidump.to_scf(fcidump_file)
    mf.mol.verbose = 4
    mf.mol.stdout = buf

    # Run HF calculation with Newton method.
    # HF convergence is important, as we assume
    # the FCIdump file is created with a converged result.
    mf = scf.newton(mf)
    mf.symmetry = False
    dm0 = np.zeros((norb, norb))
    for i in range(mf.mol.nelectron // 2):
        dm0[i, i] = 2.0
    mf.kernel(dm0=dm0)

    # Apply unitary transform with obtained MO coefficient.
    # The FCIdump file already gives you these integrals in MO basis,
    # but the HF calculation may give you correction to these integrals.
    # For example, phase may change with this unitary transform.
    h1 = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    h2 = ao2mo.full(mf._eri, mf.mo_coeff, compact=False).reshape(norb, norb, norb, norb)

    num_elec_a, num_elec_b = mf.mol.nelec

    # CCSD amplitudes seed the LUCJ ansatz.
    mycc = cc.CCSD(mf)
    mycc.max_cycle = int(ccsd_max_cycle)
    mycc.diis_space = 12
    mycc.kernel()

    # Get PySCF logs dumped into in-memory buffer
    _get_logger().info(buf.getvalue())

    return RHFElectronicProperties(
        one_body_tensor=h1,
        two_body_tensor=h2,
        t2=mycc.t2,
        initial_occupancy=hf_occupancy(norb, (num_elec_a, num_elec_b)),
        nuclear_repulsion_energy=mf.mol.energy_nuc(),
        num_orbitals=norb,
        num_electrons=(num_elec_a, num_elec_b),
        fcidump_sha256=file_sha256(fcidump_file),
        reference_energy=float(mf.e_tot),
    )
