"""The closed-shell walker: subsampling, the recovery loop, K-batches, DE selection, LUCJ."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from rhf_sqd import lucj, main, sqd
from rhf_sqd_helpers import (
    NELEC,
    NORB,
    FakeSolver,
    all_strings,
    ints_to_rows,
    prepare_walker,
    rows_to_ints,
    run_walker,
)

HF = (1 << NELEC) - 1


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    logger = SimpleNamespace(
        **{k: (lambda *a, **kw: None) for k in ("info", "debug", "exception", "warning")}
    )
    monkeypatch.setattr(main, "get_run_logger", lambda: logger)


def bitstrings_of(pairs, norb=NORB):
    """(alpha, beta) int pairs -> (beta-left, alpha-right) bool rows."""
    rows = [
        np.concatenate([ints_to_rows([b], norb)[0], ints_to_rows([a], norb)[0]]) for a, b in pairs
    ]
    return np.array(rows, dtype=bool)


def subsample(bitstrings, probs, carryover, sqd_dim, seed=0):
    return sqd.subsample_close_shell.fn(
        bitstring_matrix=bitstrings,
        probabilities=np.asarray(probs, dtype=float),
        carryover=carryover,
        subspace_dim=sqd_dim,
        norb=NORB,
        num_elec_a=NELEC,
        rng=np.random.default_rng(seed),
    )


def test_subsample_pools_both_spins_and_starts_with_hartree_fock():
    strings = all_strings(NORB, NELEC)
    a, b = strings[3], strings[7]
    ci = subsample(bitstrings_of([(a, b)]), [1.0], np.zeros((0, NORB), bool), sqd_dim=100)
    assert ci[0] == HF
    assert sorted(ci[1:].tolist()) == sorted([a, b])
    assert len(set(ci.tolist())) == len(ci)


def test_subsample_keeps_carryover_and_respects_the_budget():
    strings = [s for s in all_strings(NORB, NELEC) if s != HF]
    pairs = list(zip(strings[:10], strings[10:]))
    carried = strings[-2:]
    ci = subsample(bitstrings_of(pairs), np.ones(len(pairs)), ints_to_rows(carried, NORB), 36)
    # floor(sqrt(36)) = 6 strings: HF, the 2 carried, 3 drawn.
    assert len(ci) == 6 and ci[0] == HF
    assert ci[1:3].tolist() == carried
    assert len(set(ci.tolist())) == 6


def test_subsample_draws_with_the_generator():
    strings = [s for s in all_strings(NORB, NELEC) if s != HF]
    pairs = list(zip(strings[:9], strings[9:18]))
    empty = np.zeros((0, NORB), bool)
    first = subsample(bitstrings_of(pairs), np.ones(9), empty, 25, seed=3)
    again = subsample(bitstrings_of(pairs), np.ones(9), empty, 25, seed=3)
    np.testing.assert_array_equal(first, again)


def test_recombination_booster_is_not_available():
    with pytest.raises(NotImplementedError, match="recomb_boost"):
        sqd.subsample_close_shell.fn(
            bitstring_matrix=bitstrings_of([(HF, HF)]),
            probabilities=np.ones(1),
            carryover=np.zeros((0, NORB), bool),
            subspace_dim=16,
            norb=NORB,
            num_elec_a=NELEC,
            recomb_boost=True,
        )


def test_walker_solves_one_set_for_both_spins_with_restricted_integrals(monkeypatch):
    solver = FakeSolver()
    prepare_walker(monkeypatch, solver=solver)
    (energy, carryover, result), telemetry = run_walker(n_steps=2)
    assert len(solver.calls) == 2
    for call in solver.calls:
        assert call.alpha == call.beta and call.alpha[0] == HF
        assert set(call.kwargs) == {"one_body_tensor", "two_body_tensor"}
        assert all(bin(x).count("1") == NELEC for x in call.alpha)
    # Total energy = solver energy + constant; the lowest pass is kept.
    assert energy == pytest.approx(-1.02 + 0.5)
    assert result.energy == pytest.approx(-1.02)
    assert telemetry["energy"] == energy
    assert [step["step"] for step in telemetry["recovery_trace"]] == [0, 1]
    assert telemetry["recovery_trace"][0]["exc_a"] == telemetry["recovery_trace"][0]["exc_b"]


def test_walker_feeds_carryover_and_occupancies_forward(monkeypatch):
    solver = FakeSolver(n_co=3)
    prepare_walker(monkeypatch, solver=solver)
    run_walker(n_steps=2)
    first, second = solver.calls
    carried = [x for x in sorted(first.alpha) if x != HF][:3]
    assert second.alpha[1:4] == carried


def test_walker_starts_from_the_given_carryover(monkeypatch):
    solver = FakeSolver()
    prepare_walker(monkeypatch, solver=solver)
    carried = [s for s in all_strings(NORB, NELEC) if s != HF][-2:]
    run_walker(carryover=ints_to_rows(carried, NORB))
    assert solver.calls[0].alpha[1:3] == carried


def test_walker_k_batches_solve_each_batch_and_keep_the_lowest(monkeypatch):
    solver = FakeSolver(energies=[-1.0, -3.0, -2.0])
    saved = []
    prepare_walker(monkeypatch, solver=solver, saved=saved)
    (energy, carryover, result), telemetry = run_walker(n_batches=3)
    assert len(solver.calls) == 3
    assert energy == pytest.approx(-3.0 + 0.5) and result.energy == -3.0
    np.testing.assert_array_equal(carryover, result.carryover_bitstrings)
    # The stored arrays hold the determinants of the lowest batch.
    ((prefix, arrays),) = saved
    assert prefix == "sqd_data"
    assert arrays["alphadets"].tolist() == solver.calls[1].alpha
    assert "betadets" not in arrays
    assert telemetry["recovery_trace"][0]["batch_min"] == pytest.approx(-2.5)


def test_walker_with_a_random_source_saves_no_sample_pool(monkeypatch):
    saved = []
    prepare_walker(monkeypatch, solver=FakeSolver(), saved=saved)
    _, telemetry = run_walker()
    assert [prefix for prefix, _ in saved] == ["sqd_data"]
    assert "raw_samples_path" not in telemetry


def state(energies, populations, carryover=None, best_index=None):
    return main.OptimizerState(
        energies=np.asarray(energies, dtype=float),
        populations=np.asarray(populations, dtype=float),
        carryover=np.zeros((0, NORB), bool) if carryover is None else carryover,
        best_index=best_index,
    )


def test_selection_stores_the_best_walkers_carryover():
    rows = [ints_to_rows([7 << i], NORB) for i in range(3)]
    new = main.selection.fn(
        trial_populations=[np.full(2, i, float) for i in range(3)],
        trial_energies=np.array([-1.0, -3.0, -2.0]),
        trial_carryovers=rows,
        current_state=state(np.zeros(3), np.full((3, 2), np.nan)),
    )
    assert new.best_index == 1
    assert rows_to_ints(new.carryover) == [7 << 1]
    np.testing.assert_array_equal(new.energies, [-1.0, -3.0, -2.0])


def test_selection_keeps_the_carryover_without_improvement():
    kept = ints_to_rows([HF], NORB)
    current = state([-5.0, -4.0], [[0.0], [1.0]], carryover=kept, best_index=0)
    new = main.selection.fn(
        trial_populations=[np.array([2.0]), np.array([3.0])],
        trial_energies=np.array([-4.5, -4.2]),
        trial_carryovers=[ints_to_rows([56], NORB)] * 2,
        current_state=current,
    )
    assert new.best_index == 0 and rows_to_ints(new.carryover) == [HF]
    # Walker 1 improved its own energy; walker 0 did not.
    np.testing.assert_array_equal(new.populations, [[0.0], [3.0]])


def test_selection_accepts_a_first_positive_energy():
    new = main.selection.fn(
        trial_populations=[np.array([1.0])],
        trial_energies=np.array([2.5]),
        trial_carryovers=[np.zeros((0, NORB), bool)],
        current_state=state([0.0], [[np.nan]]),
    )
    assert new.energies[0] == 2.5 and new.best_energy() == 2.5


def test_carry_sqd_occupancy_takes_the_best_results_occupancies(monkeypatch):
    props = SimpleNamespace(
        initial_occupancy=None, model_copy=lambda update: SimpleNamespace(**update)
    )
    result = SimpleNamespace(orbital_occupancies=(np.array([0.9, 0.1]), np.array([0.8, 0.2])))
    carried = main.carry_sqd_occupancy(props, result)
    np.testing.assert_array_equal(carried.initial_occupancy[1], [0.8, 0.2])
    assert main.carry_sqd_occupancy(props, None) is props


@pytest.fixture
def h2o_props():
    from pathlib import Path

    from rhf_sqd import reference

    path = Path(__file__).resolve().parents[1] / "data/fcidump_H2O_STO3G.txt"
    return reference.compute_rhf_reference_from_fcidump.fn(str(path))


def test_initialize_ucj_parameters_is_spin_balanced_and_seeded(h2o_props, monkeypatch):
    norb = h2o_props.num_orbitals
    aa = [(p, p + 1) for p in range(norb - 1)]
    ab = main._build_ab_indices(norb, 4)
    monkeypatch.setattr(lucj, "MODULE_RNG", np.random.default_rng(4520))
    params = lucj.initialize_ucj_parameters.fn(
        elec_props=h2o_props,
        aa_indices=aa,
        ab_indices=ab,
        num_walkers=3,
        randomization_factor=0.2,
        n_lucj_layers=1,
        ucj_optimize=False,
    )
    width = main.OptimizerState.from_parameters(3, norb, len(aa), len(ab), 1).populations.shape[1]
    assert [p.shape for p in params] == [(width,)] * 3
    assert not np.allclose(params[0], params[1])
    monkeypatch.setattr(lucj, "MODULE_RNG", np.random.default_rng(4520))
    again = lucj.initialize_ucj_parameters.fn(
        elec_props=h2o_props,
        aa_indices=aa,
        ab_indices=ab,
        num_walkers=3,
        randomization_factor=0.2,
        n_lucj_layers=1,
        ucj_optimize=False,
    )
    for a, b in zip(params, again, strict=True):
        np.testing.assert_array_equal(a, b)


def test_lucj_circuit_measures_both_spins(h2o_props):
    norb = h2o_props.num_orbitals
    aa = [(p, p + 1) for p in range(norb - 1)]
    ab = main._build_ab_indices(norb, 4)
    width = main.OptimizerState.from_parameters(1, norb, len(aa), len(ab), 1).populations.shape[1]
    circuit = lucj.create_lucj_circuit.fn(
        ucj_parameter=np.zeros(width),
        elec_props=h2o_props,
        aa_indices=aa,
        ab_indices=ab,
        n_lucj_layers=1,
        use_reset_mitigation=True,
    )
    assert circuit.num_qubits == 2 * norb
    assert {creg.name: creg.size for creg in circuit.cregs} == {"meas": 2 * norb, "test": 2 * norb}


def test_the_walker_works_on_a_real_reference(monkeypatch, h2o_props):
    solver = FakeSolver()
    prepare_walker(monkeypatch, solver=solver)
    norb, (na, _) = h2o_props.num_orbitals, h2o_props.num_electrons
    run_walker(ep=h2o_props, carryover=np.zeros((0, norb), bool), sqd_dim=400)
    (call,) = solver.calls
    assert call.alpha[0] == (1 << na) - 1 and len(call.alpha) <= 20
    np.testing.assert_array_equal(call.kwargs["one_body_tensor"], h2o_props.one_body_tensor)


def test_noise_has_the_pair_symmetry_and_one_draw_per_walker(monkeypatch):
    monkeypatch.setattr(lucj, "MODULE_RNG", np.random.default_rng(7))
    r = lucj._pair_symmetric_noise((2, 2, 3, 3), 0.2)
    np.testing.assert_allclose(r, r.transpose(1, 0, 3, 2))
    assert np.abs(r).max() <= 0.1
    u = np.random.default_rng(7).random((2, 2, 3, 3))
    np.testing.assert_array_equal(r, 0.2 * (0.5 * (u + u.transpose(1, 0, 3, 2)) - 0.5))
