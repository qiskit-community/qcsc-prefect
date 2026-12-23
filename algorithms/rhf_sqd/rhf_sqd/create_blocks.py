"""Create the Prefect blocks of the RHF-SQD workflow from a TOML or JSON file.

Both sections are optional; only the sections present are processed. A file with only
``[quantum_sources]`` creates or updates source Blocks and leaves the SBD blocks as they are.

``[solver]`` holds keyword arguments of ``qcsc_prefect_sbd.create_sbd_blocks``. When present,
even empty, it is passed on and validated as such (an empty table lacks the required settings).
``integrals`` is always ``"restricted"``. Block names left out take RHF-SQD's own defaults
(``DEFAULT_NAMES``: ``sbd-rhf-solver``, ``hpc-<target>-sbd-rhf`` and so on), so that the blocks
never replace the restricted ``create_sbd_blocks`` defaults (``sbd-solver`` and so on) that other
workflows may use. Davidson settings left out take the defaults of the source's
``create_blocks.py``, listed in ``SOLVER_DEFAULTS``. They are loose and do not converge to the
exact energy of the subspace; see the README.

``[quantum_sources.<name>]`` tables are saved as ``QuantumSourceBlock`` documents of that name,
for example ``[quantum_sources.rhf-sqd-random] config = { kind = "random" }``. An existing
Block of the same name (which another workflow may use) is replaced only with
``overwrite = true`` in its table; otherwise creation stops before saving it.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path
from typing import Any

SOLVER_DEFAULTS = {
    "block": 4,
    "iteration": 1,
    "tolerance": 1e-2,
    "carryover_ratio": 0.1,
    "carryover_type": 0,
}


def default_names(hpc_target: str) -> dict[str, str]:
    """RHF-SQD's default block names, executable key and metrics key for ``hpc_target``."""
    return {
        "command_block_name": "cmd-sbd-rhf-solver",
        "execution_profile_block_name": f"exec-sbd-rhf-{hpc_target}",
        "hpc_profile_block_name": f"hpc-{hpc_target}-sbd-rhf",
        "solver_block_name": "sbd-rhf-solver",
        "executable_key": "sbd_rhf_solver",
        "metrics_artifact_key": f"{hpc_target}-sbd-rhf-metrics",
    }


def load_config(path: Path) -> dict[str, Any]:
    text = path.read_text()
    if path.suffix == ".json":
        return json.loads(text)
    return tomllib.loads(text)


def create_blocks(config: dict[str, Any]) -> dict[str, Any]:
    """Save the solver blocks and the quantum source blocks of the sections present.

    Returns the names of the saved blocks: the ``create_sbd_blocks`` names when ``[solver]`` is
    present, and ``quantum_sources`` (name -> kind) in every case.
    """
    from qcsc_prefect.integrations.qiskit.sources import QuantumSourceBlock
    from qcsc_prefect_sbd import create_sbd_blocks

    unknown = set(config) - {"solver", "quantum_sources"}
    if unknown:
        raise ValueError(f"Unknown sections: {', '.join(sorted(unknown))}")
    names: dict[str, Any] = {}
    if "solver" in config:  # an empty [solver] table is present, not omitted
        solver = dict(config["solver"])
        if solver.get("integrals", "restricted") != "restricted":
            raise ValueError("RHF-SQD solver blocks read restricted integrals; remove 'integrals'.")
        solver["integrals"] = "restricted"
        defaults = default_names(solver["hpc_target"]) if "hpc_target" in solver else {}
        names = create_sbd_blocks(**{**SOLVER_DEFAULTS, **defaults, **solver})

    sources = {}
    for name, settings in config.get("quantum_sources", {}).items():
        settings = dict(settings)
        overwrite = settings.pop("overwrite", False)
        if not isinstance(overwrite, bool):
            raise ValueError(f"quantum_sources.{name}.overwrite must be true or false")
        block = QuantumSourceBlock.model_validate(settings)
        try:
            block.save(name, overwrite=overwrite)
        except ValueError as exc:
            if overwrite:
                raise
            raise ValueError(
                f"A QuantumSourceBlock named {name!r} already exists and may be used by another "
                f"workflow. Use another name, refer to it by name from the flow, or set "
                f"overwrite = true in [quantum_sources.{name}] to replace it."
            ) from exc
        sources[name] = block.config.kind
    return {**names, "quantum_sources": sources}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path, help="TOML or JSON file")
    args = parser.parse_args(argv)
    json.dump(create_blocks(load_config(args.config)), sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
