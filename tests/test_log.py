"""Tests for the log files written by Anneal.evolve()."""

import pytest

from mosa import Anneal

from .log_file import read_log

SCREEN_OUTPUT = "Running...\nDone! Check log file.\n"


@pytest.fixture(autouse=True)
def isolate_log_files(tmp_path, monkeypatch):
    """Keep log and archive files isolated from the working tree."""

    monkeypatch.chdir(tmp_path)


def objective(X: float) -> tuple:
    """Module-level objective function that can be sent to worker processes."""

    return X**2, (X - 2.0) ** 2


def make_optimizer(nruns: int = 1) -> Anneal:
    optimizer = Anneal()
    optimizer.set_population(X=(-1.0, 3.0))
    optimizer.initial_temperature = 1.0
    optimizer.number_of_temperatures = 3
    optimizer.number_of_iterations = 20
    optimizer.restart = False
    optimizer.seed = 5
    optimizer.number_of_parallel_runs = nruns

    return optimizer


def test_creating_an_optimizer_prints_nothing(capsys) -> None:
    Anneal()

    assert capsys.readouterr().out == ""


def test_verbose_property_was_removed() -> None:
    assert not hasattr(Anneal(), "verbose")


def test_single_run_prints_only_status_and_logs_verbose_output(
    tmp_path, capsys
) -> None:
    optimizer = make_optimizer()

    optimizer.evolve(objective)

    assert capsys.readouterr().out == SCREEN_OUTPUT
    assert not list(tmp_path.glob("log?*"))

    log = read_log()
    assert "MULTI-OBJECTIVE SIMULATED ANNEALING (MOSA)" in log
    assert "--- BEGIN: Evolving a solution ---" in log
    assert log.count("TEMPERATURE: ") == 3
    assert "Number of accepted moves:" in log
    assert "Total number of iterations: 60" in log
    assert log.rstrip().endswith("--- THE END ---")


def test_log_file_is_overwritten_by_each_run() -> None:
    optimizer = make_optimizer()

    optimizer.evolve(objective)
    optimizer.evolve(objective)

    assert read_log().count("--- BEGIN: Evolving a solution ---") == 1


def test_parallel_runs_write_one_log_per_run(tmp_path, capsys) -> None:
    optimizer = make_optimizer(3)

    with pytest.warns(UserWarning, match="performed in threads"):
        optimizer.evolve(lambda X: objective(X))

    assert capsys.readouterr().out == SCREEN_OUTPUT
    assert sorted(path.name for path in tmp_path.glob("log*")) == [
        "log1",
        "log2",
        "log3",
    ]

    seeds = set()

    for i in (1, 2, 3):
        log = read_log(f"log{i}")
        assert "--- BEGIN: Evolving 3 parallel runs ---" in log
        assert "optimizations in threads" in log
        assert f"Parallel run {i} of 3 (seed: " in log
        assert log.count("--- BEGIN: Evolving a solution ---") == 1
        assert log.count("TEMPERATURE: ") == 3
        assert f"Number of solutions in the merged archive: {optimizer.sizex()}" in log
        assert "Merged archive saved in file archive.json." in log
        seeds.add(log.split(f"Parallel run {i} of 3 (seed: ")[1].split(")")[0])

    assert len(seeds) == 3
    assert not (tmp_path / "archive.json.bak").exists()


def test_parallel_runs_in_processes_write_logs(tmp_path, capsys) -> None:
    optimizer = make_optimizer(2)

    optimizer.evolve(objective)

    assert capsys.readouterr().out == SCREEN_OUTPUT

    for i in (1, 2):
        log = read_log(f"log{i}")
        assert "optimizations in separate processes" in log
        assert log.count("TEMPERATURE: ") == 3
