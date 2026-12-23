"""The RHF reference: PySCF RHF of the FCIDUMP, CCSD t2, Hartree-Fock occupancies."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import cc, fci, tools
from rhf_sqd import reference

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    monkeypatch.setattr(reference, "_get_logger", lambda: SimpleNamespace(info=lambda *a: None))


@pytest.mark.parametrize("name", ["fcidump_H2O_STO3G.txt", "fcidump_H6_chain2A_STO3G.txt"])
def test_reference_matches_pyscf(name):
    path = DATA / name
    props = reference.compute_rhf_reference_from_fcidump.fn(str(path))
    mf = tools.fcidump.to_scf(str(path))
    mf.verbose = 0
    mf.kernel()
    assert props.reference_energy == pytest.approx(mf.e_tot, abs=1e-8)
    norb, (na, nb) = props.num_orbitals, props.num_electrons
    assert na == nb and props.nuclear_repulsion_energy == pytest.approx(mf.energy_nuc())
    # The FCI energy of the transformed integrals is the FCIDUMP's.
    e_fci = fci.direct_spin1.kernel(props.one_body_tensor, props.two_body_tensor, norb, (na, nb))[0]
    e_ref = fci.FCI(mf).kernel()[0] - mf.energy_nuc()
    assert e_fci == pytest.approx(e_ref, abs=1e-8)
    hf = [1.0] * na + [0.0] * (norb - na)
    for occ in props.initial_occupancy:
        np.testing.assert_array_equal(occ, hf)
    assert props.t2.shape == (na, na, norb - na, norb - na)
    np.testing.assert_allclose(props.t2, props.t2.transpose(1, 0, 3, 2), atol=1e-10)
    assert props.fcidump_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()


def test_ccsd_max_cycle_is_passed(monkeypatch):
    cycles = []
    real = cc.CCSD

    def spy(mf):
        solver = real(mf)
        cycles.append(solver)
        return solver

    monkeypatch.setattr(reference.cc, "CCSD", spy)
    reference.compute_rhf_reference_from_fcidump.fn(
        str(DATA / "fcidump_H2O_STO3G.txt"), ccsd_max_cycle=7
    )
    assert cycles[0].max_cycle == 7 and cycles[0].diis_space == 12


def header_with(tmp_path, extra):
    text = (DATA / "fcidump_H2O_STO3G.txt").read_text()
    lines = text.splitlines()
    lines[0] = lines[0].rstrip() + extra
    path = tmp_path / "fcidump.txt"
    path.write_text("\n".join(lines) + "\n")
    return str(path)


@pytest.mark.parametrize(
    "extra, message",
    [
        ("IUHF=1,", "MOLPRO-style UHF"),
        ("QCSC_INTEGRALS=SBD_UHF_INTERLEAVED,", "not a restricted FCIDUMP"),
    ],
)
def test_uhf_layouts_are_refused(tmp_path, extra, message):
    with pytest.raises(ValueError, match=message):
        reference.compute_rhf_reference_from_fcidump.fn(header_with(tmp_path, extra))


def test_an_open_shell_fcidump_is_refused(tmp_path):
    text = (DATA / "fcidump_H2O_STO3G.txt").read_text().replace("MS2=0", "MS2=2", 1)
    path = tmp_path / "open.txt"
    path.write_text(text)
    with pytest.raises(ValueError, match="closed-shell"):
        reference.compute_rhf_reference_from_fcidump.fn(str(path))


def test_restricted_markers_are_accepted(tmp_path):
    path = header_with(tmp_path, "IUHF=0,QCSC_INTEGRALS=RESTRICTED,")
    reference.check_closed_shell_fcidump(path)
