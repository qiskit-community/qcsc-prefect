"""The RHF-SQD walker: sample, recover configurations, subsample one closed-shell set, solve.

Ported from the source flow (``riken_sqd_de``), RHF path.
The recovery loop (``n_recovery_steps``), the K-batch scheme (``n_batches``), the closed-shell
subsampling (one determinant set for both spins) and carryover, the telemetry and the stored SQD
arrays are the source's. Sampling goes through a QuantumSource; the solver is
``qcsc_prefect_sbd.SBDSolverJob`` with restricted integrals.
Not present (not ported yet):
saved sample pools, checkpoints, shot batching, DD/twirling, the error-aware layout and the
other device options, the HCI and recombination boosters, orbital optimization and the
end-of-walker summary plot.
"""

import asyncio
import itertools
from datetime import datetime, timezone
from time import perf_counter
from typing import Any

import numpy as np
from prefect import get_run_logger, task
from qcsc_prefect_sbd import SBDResult, SBDSolverJob
from qiskit.primitives.containers import BitArray
from qiskit_addon_sqd.configuration_recovery import (
    post_select_by_hamming_weight,
)
from qiskit_addon_sqd.configuration_recovery import (
    recover_configurations as _recover_configurations,
)
from qiskit_addon_sqd.counts import bit_array_to_arrays

from .data_io import save_ndarray
from .flow_params import CircuitParameters, SamplerParameters
from .lucj import create_lucj_circuit
from .np_type_extension import (
    NpStrict1DArrayF64,
    NpStrict1DArrayLL,
    NpStrict2DArrayBool,
)
from .reference import RHFElectronicProperties
from .sampling import load_quantum_source, walker_seed

# Convert Addon function into Prefect Task
recover_configurations = task(_recover_configurations)

MODULE_RNG = np.random.default_rng(seed=1333)


def _spin_halves_as_ints(bitstrings: np.ndarray, norb: int) -> tuple[np.ndarray, np.ndarray]:
    """Split (beta-left, alpha-right) bool bitstrings into per-spin integer strings.

    Layout matches subsample_close_shell / recover_configurations: bits [:norb] are beta,
    bits [norb:] are alpha; bit 0 is the most-significant in the printed string.
    """
    weights = (1 << np.arange(norb - 1, -1, -1)).astype(np.int64)
    beta = (bitstrings[:, :norb].astype(np.int64) * weights).sum(axis=1)
    alpha = (bitstrings[:, norb:].astype(np.int64) * weights).sum(axis=1)
    return alpha, beta


def _compute_excitation_counts(ci_strings: np.ndarray, num_elec: int) -> dict[str, int]:
    """Compute excitation-level counts from Hartree-Fock.

    Returns dict with keys: HF, S, D, T, Q, high5 (>=5 excitations), max_exc, n_total, n_unique.
    """
    ci = np.asarray(ci_strings, dtype=np.int64).reshape(-1)
    if ci.size == 0:
        return {
            "HF": 0,
            "S": 0,
            "D": 0,
            "T": 0,
            "Q": 0,
            "high5": 0,
            "max_exc": 0,
            "n_total": 0,
            "n_unique": 0,
        }
    hf = (1 << num_elec) - 1
    exc = np.array([bin(int(x) ^ hf).count("1") // 2 for x in ci])
    return {
        "HF": int(np.sum(exc == 0)),
        "S": int(np.sum(exc == 1)),
        "D": int(np.sum(exc == 2)),
        "T": int(np.sum(exc == 3)),
        "Q": int(np.sum(exc == 4)),
        "high5": int(np.sum(exc >= 5)),
        "max_exc": int(exc.max()),
        "n_total": int(ci.size),
        "n_unique": len(set(ci.tolist())),
    }


def _excitation_summary(ci_strings: np.ndarray, num_elec: int) -> str:
    """Summarize a determinant list by excitation level from Hartree-Fock.

    The Hamiltonian only couples HF to single/double excitations (Slater-Condon), so a subspace
    dominated by high (>2) excitations cannot lower the energy below HF. Returns a compact
    histogram.
    """
    counts = _compute_excitation_counts(ci_strings, num_elec)
    if counts["n_total"] == 0:
        return "empty"
    n_sd = counts["S"] + counts["D"]  # singles+doubles (the terms that couple to HF)
    n_high = counts["n_total"] - counts["HF"] - n_sd  # >2 (triples and above)
    return (
        f"n={counts['n_total']} unique={counts['n_unique']} HF={counts['HF']} "
        f"S={counts['S']} D={counts['D']} T={counts['T']} singles+doubles={n_sd} "
        f"higher(>2)={n_high} max_exc={counts['max_exc']}"
    )


@task(
    task_run_name="run_sqd_#{trial_index:02d}-{walker_index}",
)
def walker_sqd(
    trial_index: int,
    walker_index: int,
    ucj_parameter: NpStrict1DArrayF64,
    circuit_params: CircuitParameters,
    elec_props: RHFElectronicProperties,
    aa_indices: list[tuple[int, int]],
    ab_indices: list[tuple[int, int]],
    carryover: NpStrict2DArrayBool,
    sqd_dim: int,
    solver_block_name: str,
    quantum_source: str,
    random_seed: int,
    n_recovery_steps: int = 1,
    n_batches: int = 1,
    seed_cisd: int = 0,
    seed_budget_frac: float = 1.0,
    recomb_boost: bool = False,
    recomb_max_parents: int = 250,
    sampler_params: SamplerParameters | None = None,
) -> tuple[tuple[float, NpStrict2DArrayBool, SBDResult], dict[str, Any]]:
    """One DE walker: sample -> configuration recovery loop -> subsample -> SBD solve.

    Returns ``((energy, carryover, result), telemetry)``: the lowest total energy over the
    recovery steps and batches, the carryover determinants of that solve (one set, used for both
    spins), and its ``SBDResult``, whose occupancies seed the next trial.

    ``seed_cisd``, ``seed_budget_frac``, ``recomb_boost`` and ``recomb_max_parents`` keep the
    source's subsampling keywords at their defaults; the flow does not expose them.
    """
    logger = get_run_logger()
    davidson_solver = SBDSolverJob.load(solver_block_name)

    telemetry = {
        "trial_index": trial_index,
        "walker_index": walker_index,
    }

    sampler_params = sampler_params or SamplerParameters()
    source = load_quantum_source(
        quantum_source,
        circuit_params=circuit_params,
        num_orbitals=elec_props.num_orbitals,
        random_seed=random_seed,
        trial_index=trial_index,
        walker_index=walker_index,
    )

    circuit = None
    if source.requires_circuit:
        circuit = create_lucj_circuit(
            ucj_parameter=ucj_parameter,
            elec_props=elec_props,
            aa_indices=aa_indices,
            ab_indices=ab_indices,
            n_lucj_layers=circuit_params.n_lucj_layers,
            use_reset_mitigation=circuit_params.use_reset_mitigation,
        )

    shots = int(sampler_params.shots)
    logger.info("Sampling from %s (shots=%s).", source.backend_name, shots)
    sampling_start = perf_counter()
    try:
        pub_result = source.sample(circuit, shots=shots)
    except Exception:
        logger.exception("Sampling failed on backend %s.", source.backend_name)
        raise
    logger.info(
        "Completed sampling on %s in %.2fs.",
        source.backend_name,
        perf_counter() - sampling_start,
    )

    if source.requires_circuit:
        # Measured on a device: reset mitigation, as in the source.
        meas_bits = pub_result[0].data.meas
        if circuit_params.use_reset_mitigation:
            test_bits = pub_result[0].data.test
            kept = meas_bits.get_bitstrings(test_bits.bitcount() == 0)
            reset_fallback = len(kept) == 0
            if reset_fallback:
                # The reset-test register rejected every shot. This is expected on mock/simulator
                # backends that do not model the reset ancilla; on real hardware it would mean a
                # wholly failed submission. Either way it must not crash the flow
                # (BitArray.from_samples([]) raises), so fall back to the unmitigated shots.
                logger.warning(
                    "Reset mitigation kept 0/%d shots on %s; falling back to unmitigated shots.",
                    meas_bits.num_shots,
                    source.backend_name,
                )
                bit_array = meas_bits
            else:
                bit_array = BitArray.from_samples(kept, num_bits=meas_bits.num_bits)
        else:
            bit_array = meas_bits
        telemetry.update(
            shot_retention_rate=(
                float(bit_array.num_shots / meas_bits.num_shots) if meas_bits.num_shots else 0.0
            ),
        )
        if circuit_params.use_reset_mitigation:
            # Not in the source: shot_retention_rate is 1.0 both when every shot passed and when
            # every shot was rejected (fallback), so record which case it was.
            telemetry.update(
                reset_test_passed_shots=len(kept),
                reset_mitigation_fallback=reset_fallback,
            )
    else:
        bit_array = pub_result[0].data.meas

    logger.debug("Starting configuration recovery and diagonalization.")
    raw_bitstrings, raw_probs = bit_array_to_arrays(bit_array)
    norb = elec_props.num_orbitals
    num_elec_a, num_elec_b = elec_props.num_electrons

    # SQD self-consistency configuration-recovery loop.
    #
    # Canonical SQD iterates: recover configurations using the current average orbital
    # occupancies -> postselect -> subsample -> exactly diagonalize the subspace -> read updated
    # occupancies from the solver -> recover again. Recovery always re-uses the SAME raw quantum
    # samples (no re-sampling of the device); only the occupancies, and hence the recovered/
    # subsampled subspace, evolve. We keep the best (lowest-energy) pass.
    #
    # avg_occ starts from elec_props.initial_occupancy (per spin): the Hartree-Fock 1/0
    # occupancies in trial 0, the previous trial's best SQD occupancies afterwards (see
    # main.carry_sqd_occupancy). It is refreshed each pass from the solver's
    # orbital_occupancies.
    avg_occ = elec_props.initial_occupancy

    # Per-walker random generator, so that concurrent walkers draw independent subspaces and do
    # not race on a module-global generator. Its seed is the random source's seed.
    walker_rng = np.random.default_rng(seed=walker_seed(random_seed, trial_index, walker_index))

    best_energy: float | None = None
    best_carryover: NpStrict2DArrayBool | None = None
    best_sbd_result: SBDResult | None = None
    best_report_s3: str | None = None
    best_num_post = 0
    best_net_dim = 0

    # Per-recovery-step trajectory for offline analysis. telemetry otherwise keeps only the
    # single best pass. Purely diagnostic; appended once per pass and never read back inside the
    # loop.
    recovery_trace: list[dict] = []
    # Previous step's carryover set (as a set of row-bytes) for the carryover-acquisition metric
    # |chi_co,g \ chi_co,g-1|: the number of NEW carryover determinants introduced at step g
    # (arXiv:2405.05068 / arXiv:2512.05484 Fig. 4b).
    prev_carryover_keys: set[bytes] | None = None

    # One-time diagnostics on the raw quantum samples (before any recovery).
    logger.info(
        "[diag] raw samples: %d bitstrings, %d unique (norb=%d, nelec=(%d,%d))",
        raw_bitstrings.shape[0],
        len({row.tobytes() for row in raw_bitstrings}),
        norb,
        num_elec_a,
        num_elec_b,
    )

    for recovery_step in range(n_recovery_steps):
        # [diag] occupancies feeding this recovery pass (per spin); fractional values are what
        # configuration recovery needs to bias toward correlated configs.
        occ_a_arr, occ_b_arr = np.asarray(avg_occ[0]), np.asarray(avg_occ[1])
        n_frac = int(np.sum((occ_a_arr > 0.01) & (occ_a_arr < 0.99))) + int(
            np.sum((occ_b_arr > 0.01) & (occ_b_arr < 0.99))
        )
        logger.info(
            "[diag] recovery %d/%d input occ: sum_a=%.3f sum_b=%.3f fractional=%d",
            recovery_step + 1,
            n_recovery_steps,
            float(occ_a_arr.sum()),
            float(occ_b_arr.sum()),
            n_frac,
        )

        bitstrings, probs = recover_configurations(
            bitstring_matrix=raw_bitstrings,
            probabilities=raw_probs,
            avg_occupancies=avg_occ,
            num_elec_a=num_elec_a,
            num_elec_b=num_elec_b,
            rand_seed=walker_rng,
        )
        bitstrings_post, probs_post = postselect_bitstrings(
            bitstring_matrix=bitstrings,
            probabilities=probs,
            hamming_right=num_elec_a,
            hamming_left=num_elec_b,
        )
        # [diag] how many configs survive Hamming-weight post-selection.
        logger.info(
            "[diag] recovery %d/%d post-select: %d / %d configs survived (%d unique)",
            recovery_step + 1,
            n_recovery_steps,
            bitstrings_post.shape[0],
            bitstrings.shape[0],
            len({row.tobytes() for row in bitstrings_post}) if bitstrings_post.shape[0] else 0,
        )

        # [diag] every post-selected config must sit in the (num_elec_a, num_elec_b) sector. The
        # bitstring layout is (beta-left [:norb], alpha-right [norb:]).
        if bitstrings_post.shape[0]:
            beta_pop = bitstrings_post[:, :norb].sum(axis=1)
            alpha_pop = bitstrings_post[:, norb:].sum(axis=1)
            sector_ok = bool(np.all(alpha_pop == num_elec_a) and np.all(beta_pop == num_elec_b))
            if not sector_ok:
                logger.warning(
                    "[diag] recovery %d/%d post-select LEAKED wrong (Na,Nb) sector: "
                    "alpha in %s, beta in %s (expected %d, %d)",
                    recovery_step + 1,
                    n_recovery_steps,
                    sorted(set(alpha_pop.tolist())),
                    sorted(set(beta_pop.tolist())),
                    num_elec_a,
                    num_elec_b,
                )

        if bitstrings_post.shape[0]:
            _alpha_i, _beta_i = _spin_halves_as_ints(bitstrings_post, norb)
            _hf_a = (1 << num_elec_a) - 1
            _hf_b = (1 << num_elec_b) - 1
            _tot = np.array(
                [
                    bin(int(a) ^ _hf_a).count("1") // 2 + bin(int(b) ^ _hf_b).count("1") // 2
                    for a, b in zip(_alpha_i, _beta_i)
                ]
            )
            _p = np.asarray(probs_post, dtype=np.float64)
            _psum = float(_p.sum())
            _p = _p / _psum if _psum > 0 else _p
            logger.info(
                "[exc-pop] recovery %d/%d prob-weighted population: "
                "HF=%.4f {1-2}=%.4f {3}=%.4f {4}=%.4f {>4}=%.4f",
                recovery_step + 1,
                n_recovery_steps,
                float(_p[_tot == 0].sum()),
                float(_p[(_tot >= 1) & (_tot <= 2)].sum()),
                float(_p[_tot == 3].sum()),
                float(_p[_tot == 4].sum()),
                float(_p[_tot > 4].sum()),
            )
            logger.info(
                "[exc-cnt] recovery %d/%d post-select config counts: "
                "HF=%d {1-2}=%d {3}=%d {4}=%d {>4}=%d  total=%d",
                recovery_step + 1,
                n_recovery_steps,
                int((_tot == 0).sum()),
                int(((_tot >= 1) & (_tot <= 2)).sum()),
                int((_tot == 3).sum()),
                int((_tot == 4).sum()),
                int((_tot > 4).sum()),
                int(_tot.size),
            )

        # K-batch SQD (arXiv:2405.05068): draw n_batches independent subspaces from the SAME
        # recovered distribution, diagonalize each, then take the MINIMUM energy as the variational
        # estimate and the MEAN occupancy across batches to feed the next recovery pass.
        batch_energy: float | None = None  # min over batches (the variational estimate)
        batch_carryover = None  # carryover of the best (lowest-energy) batch
        batch_sbd_result = None  # SBDResult of the best batch
        batch_net_dim = 0
        batch_save_kwargs: dict = {}
        batch_energies: list[float] = []  # every batch's total energy, for a min/mean/std summary
        occ_a_accum = np.zeros(norb, dtype=np.float64)
        occ_b_accum = np.zeros(norb, dtype=np.float64)

        for batch in range(n_batches):
            ci_strings = subsample_close_shell(
                bitstring_matrix=bitstrings_post,
                probabilities=probs_post,
                carryover=carryover,
                subspace_dim=sqd_dim,
                norb=norb,
                num_elec_a=num_elec_a,
                rng=walker_rng,
                seed_cisd=seed_cisd,
                seed_budget_frac=seed_budget_frac,
                recomb_boost=recomb_boost,
                recomb_max_parents=recomb_max_parents,
            )
            if batch == 0:
                # [diag] excitation profile of batch 0 (a subspace dominated by >2 excitations
                # cannot couple to HF and the energy stays at SCF).
                logger.info(
                    "[diag] recovery %d/%d dets: %s",
                    recovery_step + 1,
                    n_recovery_steps,
                    _excitation_summary(ci_strings, num_elec_a),
                )
            sbd_result = asyncio.run(
                davidson_solver.run(
                    ci_strings=(ci_strings, ci_strings),
                    one_body_tensor=elec_props.one_body_tensor,
                    two_body_tensor=elec_props.two_body_tensor,
                    norb=norb,
                    nelec=elec_props.num_electrons,
                )
            )
            this_carryover = sbd_result.carryover_bitstrings
            this_net_dim = int(len(ci_strings) ** 2)
            this_save_kwargs = dict(alphadets=ci_strings)

            this_energy = sbd_result.energy + elec_props.nuclear_repulsion_energy
            batch_energies.append(float(this_energy))
            # Accumulate occupancies (averaged over batches -> next recovery pass).
            occ_a_accum += np.asarray(sbd_result.orbital_occupancies[0], dtype=np.float64)
            occ_b_accum += np.asarray(sbd_result.orbital_occupancies[1], dtype=np.float64)
            logger.info(
                "[diag] recovery %d/%d batch %d/%d: energy = %.6f (net dim = %d)",
                recovery_step + 1,
                n_recovery_steps,
                batch + 1,
                n_batches,
                this_energy,
                this_net_dim,
            )
            # Keep the lowest-energy batch as this step's variational estimate.
            if batch_energy is None or this_energy < batch_energy:
                batch_energy = this_energy
                batch_carryover = this_carryover
                batch_sbd_result = sbd_result
                batch_net_dim = this_net_dim
                batch_save_kwargs = this_save_kwargs

        # [diag] report BOTH the reported (min) energy and the across-batch spread.
        if batch_energies:
            _be = np.asarray(batch_energies, dtype=np.float64)
            logger.info(
                "[diag] recovery %d/%d batch energies: min=%.6f mean=%.6f max=%.6f std=%.6f "
                "spread=%.1f mHa (n=%d)",
                recovery_step + 1,
                n_recovery_steps,
                float(_be.min()),
                float(_be.mean()),
                float(_be.max()),
                float(_be.std()),
                float((_be.max() - _be.min()) * 1000.0),
                _be.size,
            )

        energy = batch_energy
        step_carryover = batch_carryover
        step_sbd_result = batch_sbd_result
        net_dim = batch_net_dim
        save_kwargs = batch_save_kwargs
        # Mean occupancy across batches -> the occupancies that steer the NEXT recovery pass.
        step_occ_a = occ_a_accum / n_batches
        step_occ_b = occ_b_accum / n_batches

        # [diag] per-orbital spin density (n_alpha - n_beta) of the diagonalized state; its sum
        # is 2*Sz = Na - Nb.
        spin_density = step_occ_a - step_occ_b
        logger.info(
            "[diag] recovery %d/%d spin density (n_a-n_b): sum=%.3f (=2Sz=%d) per-orb=%s",
            recovery_step + 1,
            n_recovery_steps,
            float(spin_density.sum()),
            num_elec_a - num_elec_b,
            np.array2string(spin_density, precision=3, max_line_width=200),
        )

        logger.info(
            "Recovery step %d/%d: best energy = %.6f over %d batch(es) (net subspace dim = %d)",
            recovery_step + 1,
            n_recovery_steps,
            energy,
            n_batches,
            net_dim,
        )

        report_s3 = save_ndarray(
            file_prefix="sqd_data",
            ucj_parameter=ucj_parameter,
            raw_bitstrings=raw_bitstrings,
            recovered_bitstrings=bitstrings,
            avg_occupancy=step_occ_a,
            avg_occupancy_b=step_occ_b,
            carryover=step_carryover,
            **save_kwargs,
        )

        # Keep the best (lowest-energy) pass.
        if best_energy is None or energy < best_energy:
            best_energy = energy
            best_carryover = step_carryover
            best_sbd_result = step_sbd_result
            best_report_s3 = report_s3
            best_num_post = len(bitstrings_post)
            best_net_dim = net_dim

        _be = np.asarray(batch_energies, dtype=np.float64) if batch_energies else np.empty(0)

        # Carryover-acquisition metric |chi_co,g \ chi_co,g-1|: how many carryover determinants at
        # this step are NEW vs the previous step's carryover set.
        if step_carryover is not None and len(step_carryover):
            cur_keys = {np.asarray(row, dtype=bool).tobytes() for row in step_carryover}
        else:
            cur_keys = set()
        carryover_total = len(cur_keys)
        if prev_carryover_keys is None:
            carryover_acquisition = carryover_total  # step 0: all carryover is "new"
        else:
            carryover_acquisition = len(cur_keys - prev_carryover_keys)
        prev_carryover_keys = cur_keys

        # Excitation counts (S/D/T/Q/higher) of the best batch's determinants; beta = alpha.
        exc_a = _compute_excitation_counts(save_kwargs.get("alphadets", np.array([])), num_elec_a)

        recovery_trace.append(
            {
                "step": int(recovery_step),
                "energy": float(energy),
                "net_dim": int(net_dim),
                "n_post": int(len(bitstrings_post)),
                "sum_2Sz": float(spin_density.sum()),
                "useful_frac": float(net_dim / sqd_dim) if sqd_dim else 0.0,
                "batch_min": float(_be.min()) if _be.size else float(energy),
                "batch_mean": float(_be.mean()) if _be.size else float(energy),
                "batch_std": float(_be.std()) if _be.size else 0.0,
                "carryover_total": int(carryover_total),
                "carryover_acquisition": int(carryover_acquisition),
                "occ_a": step_occ_a.tolist(),
                "occ_b": step_occ_b.tolist(),
                "exc_a": exc_a,
                "exc_b": exc_a,
            }
        )
        logger.info(
            "[diag] recovery %d/%d carryover: total=%d acquisition(new vs prev)=%d",
            recovery_step + 1,
            n_recovery_steps,
            carryover_total,
            carryover_acquisition,
        )

        # Feed the batch-averaged occupancies into the next recovery pass (self-consistency).
        avg_occ = (step_occ_a, step_occ_b)

        # Feed the best batch's carryover determinants forward too, so that with
        # carryover_type > 0 the high-weight determinants found in step N stay in step N+1.
        if step_carryover is not None:
            carryover = step_carryover

    logger.debug("Completed configuration recovery loop.")

    telemetry.update(
        num_post_determinants=best_num_post,
        net_subspace_dim=best_net_dim,
        energy=float(best_energy),
        n_recovery_steps=n_recovery_steps,
        n_batches=n_batches,
        # The source's telemetry keys, at their values in this scope.
        seed_cisd=seed_cisd,
        recomb_boost=recomb_boost,
        sqd_data=str(best_report_s3),
        recovery_trace=recovery_trace,
        last_updated=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    )

    return ((best_energy, best_carryover, best_sbd_result), telemetry)


@task
def postselect_bitstrings(
    bitstring_matrix: NpStrict2DArrayBool,
    probabilities: NpStrict1DArrayF64,
    *,
    hamming_right: int,
    hamming_left: int,
) -> tuple[NpStrict2DArrayBool, NpStrict1DArrayF64]:
    mask_postsel = post_select_by_hamming_weight(
        bitstring_matrix,
        hamming_right=hamming_right,
        hamming_left=hamming_left,
    )
    bs_mat_postsel = bitstring_matrix[mask_postsel]
    probs_postsel = probabilities[mask_postsel]
    probs_postsel = np.abs(probs_postsel) / np.sum(np.abs(probs_postsel))

    return bs_mat_postsel, probs_postsel


def _safe_run_logger():
    """Prefect run logger when inside a task/flow context, else None (e.g. unit tests)."""
    try:
        return get_run_logger()
    except Exception:
        return None


_CISD_CACHE: dict[tuple[int, int, int], NpStrict1DArrayLL] = {}


def _cisd_strings(norb: int, num_elec: int, level: int) -> NpStrict1DArrayLL:
    """Classically generated low-order excitations of the Hartree-Fock string (QSCI+SD seed).

    Returns the sorted unique CI-string integers, without the HF string itself, to be forced
    into the subspace. The HF string has its lowest ``num_elec`` bits set, so the occupied bit
    positions are ``0 .. num_elec-1`` and the virtual ones ``num_elec .. norb-1``. ``level`` 0
    gives none, 1 singles, 2 doubles and 3 singles and doubles. Results are cached per
    ``(norb, num_elec, level)``.
    """
    if level <= 0:
        return np.empty(0, dtype=np.longlong)
    key = (int(norb), int(num_elec), int(level))
    cached = _CISD_CACHE.get(key)
    if cached is not None:
        return cached

    hf = (1 << num_elec) - 1
    occ = list(range(num_elec))
    virt = list(range(num_elec, norb))
    out: list[int] = []

    if level in (1, 3):  # singles: clear one occupied bit, set one virtual bit
        for i in occ:
            base = hf & ~(1 << i)
            for a in virt:
                out.append(base | (1 << a))
    if level in (2, 3):  # doubles: clear two occupied bits, set two virtual bits
        for i, j in itertools.combinations(occ, 2):
            base = hf & ~(1 << i) & ~(1 << j)
            for a, b in itertools.combinations(virt, 2):
                out.append(base | (1 << a) | (1 << b))

    arr = np.array(sorted(set(out)), dtype=np.longlong) if out else np.empty(0, dtype=np.longlong)
    arr = arr[arr != hf]  # HF is forced at index 0 by the caller; never duplicate it
    _CISD_CACHE[key] = arr
    return arr


def _merge_with_seed(
    hartreefock: int,
    ci_strs_carryover: NpStrict1DArrayLL,
    seed_strings: NpStrict1DArrayLL,
    subspace_dim: int,
    norb: int,
    num_elec: int,
    seed_cisd: int,
    new_strings_fn,
    logger=None,
    seed_budget_frac: float = 1.0,
) -> NpStrict1DArrayLL:
    """Assemble the CI list ``[HF, carryover, seed, sampled]`` within the subspace budget.

    The forced determinants (HF + carryover + CISD seed) take priority within the budget
    ``floor(sqrt(subspace_dim))``; the seed is capped to fit, and to at most
    ``seed_budget_frac`` of the slots after HF and carryover. ``new_strings_fn(budget)``
    returns up to ``budget`` sampled determinants not already forced.
    """
    seed_strings = np.asarray(seed_strings, dtype=np.longlong)
    # Dedup seed against carryover and HF so slots are not double-counted.
    if seed_strings.size:
        drop = np.isin(seed_strings, ci_strs_carryover) | (seed_strings == hartreefock)
        seed_strings = seed_strings[~drop]

    total_budget = (
        int(np.sqrt(subspace_dim)) - len(ci_strs_carryover) - 1
    )  # slots after HF+carryover
    total_budget = max(total_budget, 0)

    frac = min(max(seed_budget_frac, 0.0), 1.0)
    seed_cap = int(total_budget * frac) if frac < 1.0 else total_budget
    n_seed_forced = min(len(seed_strings), seed_cap)
    seed_kept = seed_strings[:n_seed_forced]
    remaining = total_budget - n_seed_forced
    new_strings = new_strings_fn(remaining) if remaining > 0 else np.empty(0, dtype=np.longlong)

    if logger is not None and seed_cisd:
        logger.info(
            "[diag] seed CISD level=%d frac=%.2f: forced %d/%d seed dets/spin "
            "(budget=%d, sampled_higher=%d)",
            seed_cisd,
            frac,
            n_seed_forced,
            len(seed_strings),
            total_budget,
            len(new_strings),
        )
    return np.concatenate(
        ([hartreefock], ci_strs_carryover, seed_kept, new_strings), dtype=np.longlong
    )


@task
def subsample_close_shell(
    bitstring_matrix: NpStrict2DArrayBool,
    probabilities: NpStrict1DArrayF64,
    carryover: NpStrict2DArrayBool,
    subspace_dim: int,
    norb: int,
    num_elec_a: int,
    rng: np.random.Generator | None = None,
    seed_cisd: int = 0,
    seed_budget_frac: float = 1.0,
    recomb_boost: bool = False,
    recomb_max_parents: int = 250,
) -> NpStrict1DArrayLL:
    """Build one CI string list for both spins from bitstrings (closed shell).

    The alpha (right, ``[:, norb:]``) and beta (left, ``[:, :norb]``) halves of each bitstring are
    pooled, each with half of its probability, and deduplicated. The list starts with the
    Hartree-Fock string, followed by the carryover determinants and up to
    ``floor(sqrt(subspace_dim))`` strings in all, the rest drawn without replacement by
    probability.
    """
    # Use an explicit per-walker Generator when provided so concurrent walkers draw independent
    # subspaces. Falls back to MODULE_RNG only for callers that pass nothing.
    if rng is None:
        rng = MODULE_RNG

    num_configs = bitstring_matrix.shape[0]
    num_carryover = carryover.shape[0]

    # The Hartree-Fock string, e.g. '0000011111', must be at index 0 (required by SBD).
    hartreefock = (1 << num_elec_a) - 1

    # Assume longlong is 64 bit integer. Bit at index > 64 overflows.
    assert norb < 64

    ci_strs_a = np.zeros(num_configs, dtype=np.longlong)
    ci_strs_b = np.zeros(num_configs, dtype=np.longlong)
    ci_strs_carryover = np.zeros(num_carryover, dtype=np.longlong)

    # For performance, accumulate the left and right CI strings together, column-wise, across the
    # two halves of the input bitstring matrix.
    for i in range(norb):
        ci_strs_b[:] += bitstring_matrix[:, i] * 2 ** (norb - 1 - i)
        ci_strs_a[:] += bitstring_matrix[:, norb + i] * 2 ** (norb - 1 - i)
        ci_strs_carryover[:] += carryover[:, i] * 2 ** (norb - 1 - i)
    mixed_ci_strings = np.concatenate((ci_strs_a, ci_strs_b))

    # Reduce duplicated elements from CI strings and accumulate probabilities.
    ci_strs_unique, ci_probs_unique = _deduplicate_and_accumurate_probs(
        ci_strings=mixed_ci_strings,
        probabilities=np.tile(probabilities, 2) / 2.0,
    )

    # Remove HF string to make sure it appears at index 0
    non_hf_mask = ci_strs_unique != hartreefock
    ci_strs_carryover = ci_strs_carryover[ci_strs_carryover != hartreefock]

    # Classically-seeded low-excitation determinants (QSCI+SD); empty when seed_cisd == 0.
    seed_strings = _cisd_strings(norb, num_elec_a, seed_cisd)
    if recomb_boost:
        # The source's same-spin recombination booster (FE4S4_RECOMB_BOOST) is not ported yet.
        raise NotImplementedError("recomb_boost is not available in this port")

    def _draw_new(budget: int) -> NpStrict1DArrayLL:
        # Sampled strings not already in carryover or the seed.
        forced = (
            np.concatenate((ci_strs_carryover, seed_strings))
            if seed_strings.size
            else ci_strs_carryover
        )
        non_co_mask = ~np.isin(ci_strs_unique, forced)
        mask = non_hf_mask & non_co_mask
        cands = ci_strs_unique[mask]
        probs = ci_probs_unique[mask]
        if len(cands) > budget:
            return rng.choice(cands, size=budget, replace=False, p=probs / probs.sum())
        return cands

    return _merge_with_seed(
        hartreefock=hartreefock,
        ci_strs_carryover=ci_strs_carryover,
        seed_strings=seed_strings,
        subspace_dim=subspace_dim,
        norb=norb,
        num_elec=num_elec_a,
        seed_cisd=seed_cisd,
        new_strings_fn=_draw_new,
        logger=_safe_run_logger(),
        seed_budget_frac=seed_budget_frac,
    )


def _deduplicate_and_accumurate_probs(
    ci_strings: NpStrict1DArrayLL,
    probabilities: NpStrict1DArrayF64,
) -> tuple[NpStrict1DArrayLL, NpStrict1DArrayF64]:
    ci_strs_unique, ci_strs_inv = np.unique(
        ci_strings,
        return_inverse=True,
    )
    ci_probs_unique = np.bincount(
        ci_strs_inv,
        weights=probabilities,
        minlength=len(ci_strs_unique),
    )
    return ci_strs_unique, ci_probs_unique
