"""The QRMI compile hooks: configuration and the hook's import name."""

from __future__ import annotations

import pytest
from qiskit import QuantumCircuit
from rhf_sqd import transpilation
from rhf_sqd.flow_params import CircuitParameters


def test_config_comes_from_circuit_parameters_and_is_validated():
    config = transpilation.transpile_config(CircuitParameters())
    assert config == {
        "optimization_level": 3,
        "sabre_max_iterations": 8,
        "sabre_swap_trials": 10,
        "sabre_layout_trials": 1024,
    }
    with pytest.raises(ValueError):
        transpilation.transpile(QuantumCircuit(1), None, {**config, "extra": 1})


def test_the_hook_is_importable_by_its_name():
    module, function = transpilation.TRANSPILER.split(":")
    assert module == "rhf_sqd.transpilation" and function == "transpile"
