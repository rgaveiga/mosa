"""Tests for parallel optimization runs."""

import json
import warnings

import numpy as np
import pytest

from mosa import Anneal
from mosa._error import MOSAError


@pytest.fixture(autouse=True)
def isolate_archive_file(tmp_path, monkeypatch):
    """Keep archive persistence isolated from the working tree."""

    monkeypatch.chdir(tmp_path)


def schaffer(X: float) -> tuple:
    """Module-level objective function that can be sent to worker processes."""

    return X**2, (X - 2.0) ** 2


def make_optimizer(nruns: int, seed: int | None = 7) -> Anneal:
    optimizer = Anneal()
    optimizer.set_population(X=(-1.0, 3.0))
    optimizer.initial_temperature = 1.0
    optimizer.number_of_temperatures = 5
    optimizer.number_of_iterations = 100
    optimizer.restart = False
    optimizer.seed = seed
    optimizer.number_of_parallel_runs = nruns

    return optimizer


def run_in_threads(optimizer: Anneal) -> None:
    with pytest.warns(UserWarning, match="performed in threads"):
        optimizer.evolve(lambda X: schaffer(X))


def is_nondominated(f: list) -> bool:
    f_arr = np.asarray(f, dtype=float)

    for i in range(len(f_arr)):
        others = np.delete(f_arr, i, axis=0)
        dominated = np.all(others <= f_arr[i], axis=1) & np.any(
            others < f_arr[i], axis=1
        )

        if np.any(dominated):
            return False

    return True


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "2"])
def test_number_of_parallel_runs_rejects_invalid_values(value) -> None:
    optimizer = Anneal()

    with pytest.raises(MOSAError, match="parallel runs"):
        optimizer.number_of_parallel_runs = value


def test_number_of_parallel_runs_defaults_to_one() -> None:
    assert Anneal().number_of_parallel_runs == 1


def test_single_run_does_not_create_run_archives(tmp_path) -> None:
    optimizer = make_optimizer(1)

    optimizer.evolve(schaffer)

    assert (tmp_path / "archive.json").exists()
    assert not list(tmp_path.glob("archive_run*.json"))


def test_parallel_runs_merge_run_archives_into_pareto_front(tmp_path) -> None:
    optimizer = make_optimizer(3)

    run_in_threads(optimizer)

    run_archives = []

    for i in range(1, 4):
        run_file = tmp_path / f"archive_run{i}.json"
        assert run_file.exists()
        run_archives.append(json.loads(run_file.read_text(encoding="utf-8")))

    assert run_archives[0] != run_archives[1] != run_archives[2]

    merged = optimizer.copyx()
    saved = json.loads((tmp_path / "archive.json").read_text(encoding="utf-8"))

    assert saved == merged
    assert merged == optimizer.mergex(run_archives)
    assert is_nondominated(merged["f"])


def test_parallel_runs_are_reproducible_with_seed(tmp_path) -> None:
    first = make_optimizer(2, seed=11)
    run_in_threads(first)

    second = make_optimizer(2, seed=11)
    run_in_threads(second)

    third = make_optimizer(2, seed=12)
    run_in_threads(third)

    assert first.copyx() == second.copyx()
    assert first.copyx() != third.copyx()


def test_parallel_runs_use_processes_for_module_level_function(tmp_path) -> None:
    optimizer = make_optimizer(2)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        optimizer.evolve(schaffer)

    threaded = make_optimizer(2)
    run_in_threads(threaded)

    assert optimizer.sizex() > 0
    assert is_nondominated(optimizer.copyx()["f"])
    assert optimizer.copyx() == threaded.copyx()


def test_parallel_runs_restart_from_main_archive(tmp_path) -> None:
    initial = {"x": [{"X": 1.0}], "f": [[1.0, 1.0]]}
    (tmp_path / "archive.json").write_text(json.dumps(initial), encoding="utf-8")
    optimizer = make_optimizer(2)
    optimizer.restart = True

    run_in_threads(optimizer)

    for i in (1, 2):
        run_archive = json.loads(
            (tmp_path / f"archive_run{i}.json").read_text(encoding="utf-8")
        )
        assert {"X": 1.0} in run_archive["x"]

    assert {"X": 1.0} in optimizer.copyx()["x"]


def test_parallel_runs_without_restart_ignore_existing_archive(tmp_path) -> None:
    stale = {"x": [{"X": 1.0}], "f": [[1.0, 1.0]]}
    (tmp_path / "archive.json").write_text(json.dumps(stale), encoding="utf-8")
    optimizer = make_optimizer(2)
    optimizer.archive = stale

    run_in_threads(optimizer)

    assert {"X": 1.0} not in optimizer.copyx()["x"]


def test_parallel_runs_concatenate_accepted_objective_values() -> None:
    optimizer = make_optimizer(2)
    optimizer.track_optimization_progress = True

    run_in_threads(optimizer)

    expected = []

    for i, seed_sequence in enumerate(np.random.SeedSequence(7).spawn(2), start=1):
        single = make_optimizer(1, seed=int(seed_sequence.generate_state(1)[0]))
        single.track_optimization_progress = True
        single.archive_file = f"single{i}.json"
        single.evolve(schaffer)
        expected.extend(single.accepted_objective_values)

    assert len(expected) > 0
    assert optimizer.accepted_objective_values == expected


def test_subsequent_parallel_evolve_continues_random_streams() -> None:
    optimizer = make_optimizer(2)
    optimizer.track_optimization_progress = True

    run_in_threads(optimizer)
    run_in_threads(optimizer)

    singles = []

    for i, seed_sequence in enumerate(np.random.SeedSequence(7).spawn(2), start=1):
        single = make_optimizer(1, seed=int(seed_sequence.generate_state(1)[0]))
        single.track_optimization_progress = True
        single.archive_file = f"single{i}.json"
        singles.append(single)

    expected = []

    for _ in range(2):
        for single in singles:
            single._f = []
            single.evolve(schaffer)
            expected.extend(single.accepted_objective_values)

    first_call = len(expected) // 2
    assert expected[:first_call] != expected[first_call:]
    assert optimizer.accepted_objective_values == expected


def test_changing_seed_resets_parallel_random_streams() -> None:
    optimizer = make_optimizer(2)
    optimizer.track_optimization_progress = True
    run_in_threads(optimizer)
    first = list(optimizer.accepted_objective_values)

    optimizer.seed = 7
    optimizer._f = []
    run_in_threads(optimizer)

    assert optimizer.accepted_objective_values == first
