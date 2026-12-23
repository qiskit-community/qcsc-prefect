"""Block creation: restricted SBD blocks with RHF-SQD's names and the source's Davidson
defaults, and source Blocks."""

from __future__ import annotations

from pathlib import Path

import pytest
import qcsc_prefect_sbd
from qcsc_prefect.integrations.qiskit.sources import QuantumSourceBlock
from rhf_sqd import create_blocks

EXAMPLE = Path(__file__).resolve().parents[1] / "rhf_sqd_blocks.example.toml"


@pytest.fixture
def saved(monkeypatch):
    # Saved QuantumSourceBlocks by name, as Prefect keeps them: another workflow's source exists.
    calls = {"sbd": [], "sources": [], "store": {"quantum-source": "qrmi"}}

    # The real function's required settings, so that a missing one fails the same way.
    def fake_create_sbd_blocks(*, hpc_target, root_dir, sbd_executable, **kwargs):
        calls["sbd"].append(
            dict(hpc_target=hpc_target, root_dir=root_dir, sbd_executable=sbd_executable, **kwargs)
        )
        return {"solver_block_name": kwargs.get("solver_block_name")}

    monkeypatch.setattr(qcsc_prefect_sbd, "create_sbd_blocks", fake_create_sbd_blocks)

    def save(self, name, overwrite=False):
        if name in calls["store"] and not overwrite:
            raise ValueError("You are attempting to save values with a name that is already in use")
        calls["store"][name] = self.config.kind
        calls["sources"].append((name, self.config.kind))

    monkeypatch.setattr(QuantumSourceBlock, "save", save)
    return calls


def test_the_example_creates_restricted_blocks_with_rhf_names_and_source_defaults(saved):
    names = create_blocks.create_blocks(create_blocks.load_config(EXAMPLE))
    (kwargs,) = saved["sbd"]
    assert kwargs["integrals"] == "restricted"
    assert (kwargs["block"], kwargs["iteration"], kwargs["tolerance"]) == (4, 1, 1e-2)
    assert (kwargs["carryover_ratio"], kwargs["carryover_type"]) == (0.1, 0)
    assert kwargs["solver_block_name"] == "sbd-rhf-solver"
    assert kwargs["command_block_name"] == "cmd-sbd-rhf-solver"
    assert kwargs["execution_profile_block_name"] == "exec-sbd-rhf-slurm"
    assert kwargs["hpc_profile_block_name"] == "hpc-slurm-sbd-rhf"
    assert kwargs["executable_key"] == "sbd_rhf_solver"
    assert kwargs["metrics_artifact_key"] == "slurm-sbd-rhf-metrics"
    assert names["quantum_sources"] == {"rhf-sqd-random": "random"}
    assert ("rhf-sqd-random", "random") in saved["sources"]
    assert saved["store"]["quantum-source"] == "qrmi"  # another workflow's source is untouched


def test_explicit_settings_and_names_override_the_defaults(saved):
    create_blocks.create_blocks(
        {
            "solver": {
                "hpc_target": "local",
                "root_dir": "/w",
                "sbd_executable": "/x/diag",
                "block": 30,
                "solver_block_name": "mine",
            }
        }
    )
    (kwargs,) = saved["sbd"]
    assert kwargs["block"] == 30 and kwargs["solver_block_name"] == "mine"
    assert kwargs["hpc_profile_block_name"] == "hpc-local-sbd-rhf"


def test_unrestricted_integrals_and_unknown_sections_are_refused(saved):
    with pytest.raises(ValueError, match="restricted integrals"):
        create_blocks.create_blocks(
            {
                "solver": {
                    "hpc_target": "local",
                    "root_dir": "/w",
                    "sbd_executable": "/x",
                    "integrals": "unrestricted",
                }
            }
        )
    with pytest.raises(ValueError, match="Unknown sections"):
        create_blocks.create_blocks({"solvers": {}})
    assert saved["sbd"] == []


def test_an_empty_solver_table_is_validated_not_skipped(saved):
    with pytest.raises(TypeError):
        create_blocks.create_blocks({"solver": {}})


def test_an_existing_source_block_is_replaced_only_on_request(saved):
    source = {"config": {"kind": "random"}}
    with pytest.raises(ValueError, match="already exists"):
        create_blocks.create_blocks({"quantum_sources": {"quantum-source": source}})
    create_blocks.create_blocks(
        {"quantum_sources": {"quantum-source": {**source, "overwrite": True}}}
    )
    assert saved["store"]["quantum-source"] == "random"


def test_the_cli_prints_the_names(saved, tmp_path, capsys):
    path = tmp_path / "sources.toml"
    path.write_text('[quantum_sources.rhf-sqd-random]\nconfig = { kind = "random" }\n')
    create_blocks.main([str(path)])
    assert '"rhf-sqd-random": "random"' in capsys.readouterr().out
    assert saved["sbd"] == []
