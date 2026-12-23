"""Spin-balanced LUCJ ansatz for the RHF reference.

Ported from the source flow (``riken_sqd_de``), RHF path: the spin-unbalanced (UHF) branch is
not present. ``MODULE_RNG`` and the order of its draws are the source's; the noise of the
randomized walkers is symmetrized (see :func:`_pair_symmetric_noise`).
"""

import ffsim
import numpy as np
from prefect import task
from qiskit.circuit import ClassicalRegister, QuantumCircuit, QuantumRegister

from .np_type_extension import NpStrict1DArrayF64, NpStrict2DArrayF64, NpStrict4DArrayF64
from .reference import RHFElectronicProperties

MODULE_RNG = np.random.default_rng(seed=4520)


def _pair_symmetric_noise(shape: tuple[int, ...], scale: float) -> np.ndarray:
    """Uniform noise with the pair symmetry of restricted t2, ``r[i, j, a, b] == r[j, i, b, a]``.

    ffsim's ``UCJOpSpinBalanced.from_t_amplitudes`` refuses t2 amplitudes without that symmetry.
    The source added ``scale * (u - 0.5)`` for one uniform draw ``u``, which ffsim now refuses;
    here ``u`` is symmetrized first, so the expression and the draws are otherwise the source's.
    """
    u = MODULE_RNG.random(shape)
    return scale * (0.5 * (u + u.transpose(1, 0, 3, 2)) - 0.5)


@task
def initialize_ucj_parameters(
    elec_props: RHFElectronicProperties,
    aa_indices: list[tuple[int, int]],
    ab_indices: list[tuple[int, int]],
    num_walkers: int,
    randomization_factor: float,
    n_lucj_layers: int,
    ucj_optimize: bool = True,
) -> NpStrict2DArrayF64:
    """LUCJ parameters of the initial DE population.

    The first walker takes the CCSD t2 amplitudes; the others take them plus pair-symmetric
    uniform noise of width ``randomization_factor``.
    """
    global MODULE_RNG

    def _t2_to_ucj_parameters(t2: NpStrict4DArrayF64) -> NpStrict1DArrayF64:
        # optimize=True performs the "compressed double factorization": the kept DF terms are
        # re-optimized to best approximate the full UCCSD generator. This spreads the prepared
        # state over many more configurations, a more diverse sample set for SQD.
        # ucj_optimize=False keeps the bare truncated factorization.
        optimize_kwargs = {"optimize": True, "options": {"maxiter": 50}} if ucj_optimize else {}
        tmp_operator = ffsim.UCJOpSpinBalanced.from_t_amplitudes(
            t2=t2,
            n_reps=n_lucj_layers + 1,
            interaction_pairs=(aa_indices, ab_indices),
            **optimize_kwargs,
        )
        truncated_ucj_op = ffsim.UCJOpSpinBalanced(
            diag_coulomb_mats=tmp_operator.diag_coulomb_mats[:-1],
            orbital_rotations=tmp_operator.orbital_rotations[:-1],
            final_orbital_rotation=tmp_operator.orbital_rotations[-1],
        )
        return truncated_ucj_op.to_parameters(interaction_pairs=(aa_indices, ab_indices))

    # First walker is the bare CCSD parameters
    initial_params = [_t2_to_ucj_parameters(t2=elec_props.t2)]

    # The rest of walkers are randomized parameters
    for _ in range(num_walkers - 1):
        rand_values = _pair_symmetric_noise(elec_props.t2.shape, randomization_factor)
        initial_params.append(_t2_to_ucj_parameters(t2=elec_props.t2 + rand_values))
    return initial_params


@task
def create_lucj_circuit(
    ucj_parameter: NpStrict1DArrayF64,
    elec_props: RHFElectronicProperties,
    aa_indices: list[tuple[int, int]],
    ab_indices: list[tuple[int, int]],
    n_lucj_layers: int,
    use_reset_mitigation: bool,
) -> QuantumCircuit:
    qreg = QuantumRegister(2 * elec_props.num_orbitals, name="q")
    creg_test = ClassicalRegister(2 * elec_props.num_orbitals, name="test")
    creg_meas = ClassicalRegister(2 * elec_props.num_orbitals, name="meas")

    regs = [qreg, creg_meas]
    if use_reset_mitigation:
        regs.append(creg_test)

    circ = QuantumCircuit(*regs)
    if use_reset_mitigation:
        circ.measure(qreg, creg_test)
        circ.barrier()
    circ.append(
        ffsim.qiskit.PrepareHartreeFockJW(
            norb=elec_props.num_orbitals,
            nelec=elec_props.num_electrons,
        ),
        qargs=qreg,
    )
    ucj_op = ffsim.UCJOpSpinBalanced.from_parameters(
        params=ucj_parameter,
        norb=elec_props.num_orbitals,
        n_reps=n_lucj_layers,
        interaction_pairs=(aa_indices, ab_indices),
        with_final_orbital_rotation=True,
    )
    circ.append(
        ffsim.qiskit.UCJOpSpinBalancedJW(ucj_op=ucj_op),
        qargs=qreg,
    )
    circ.measure(qreg, creg_meas)
    return circ
