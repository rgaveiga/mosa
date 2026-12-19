"""Tests for the log files written by Anneal.evolve()."""

import re

import pytest

from mosa import Anneal, __version__

from .log_file import read_log

SCREEN_OUTPUT = "Running... Check log file.\nDone!\n"
PARALLEL_SCREEN_OUTPUT = "Running... Check log files.\nDone!\n"
ELAPSED_TIME = re.compile(r"\nElapsed time: \d+\.\d{6} s\n")


def without_elapsed_time(log: str) -> str:
    """Removes the elapsed time lines, which differ between identical runs."""

    return ELAPSED_TIME.sub("\n", log)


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


def test_creating_an_optimizer_prints_the_banner(capsys) -> None:
    Anneal()

    out = capsys.readouterr().out
    assert f"MULTI-OBJECTIVE SIMULATED ANNEALING (MOSA) {__version__}" in out


def test_verbose_property_was_removed() -> None:
    assert not hasattr(Anneal(), "verbose")


def test_single_run_prints_only_status_and_logs_verbose_output(
    tmp_path, capsys
) -> None:
    optimizer = make_optimizer()
    capsys.readouterr()

    optimizer.evolve(objective)

    assert capsys.readouterr().out == SCREEN_OUTPUT
    assert not list(tmp_path.glob("log?*"))

    log = read_log()
    assert "MULTI-OBJECTIVE SIMULATED ANNEALING (MOSA)" not in log
    assert log.startswith("--- BEGIN: Evolving a solution ---\n\nRandom seed: 5\n")
    assert log.count("TEMPERATURE: ") == 3
    assert "Number of accepted moves:" in log
    assert "Total number of iterations: 60" in log
    assert re.search(r"--- THE END ---\n\nElapsed time: \d+\.\d{6} s\n$", log)


def test_log_file_is_overwritten_without_restart() -> None:
    optimizer = make_optimizer()

    optimizer.evolve(objective)
    optimizer.evolve(objective)

    assert read_log().count("--- BEGIN: Evolving a solution ---") == 1


def test_log_file_is_appended_with_restart() -> None:
    optimizer = make_optimizer()
    optimizer.evolve(objective)

    optimizer.restart = True
    optimizer.evolve(objective)

    log = read_log()
    assert log.count("--- BEGIN: Evolving a solution ---") == 2
    assert log.count("Elapsed time: ") == 2
    assert re.search(
        r"--- THE END ---\n\nElapsed time: [^\n]+\n\n--- BEGIN: Evolving a solution ---",
        log,
    )


def test_unseeded_run_logs_the_seed_it_used() -> None:
    optimizer = make_optimizer()
    optimizer.seed = None

    optimizer.evolve(objective)
    first = read_log()
    seed = int(first.split("Random seed: ")[1].split("\n")[0])

    replay = make_optimizer()
    replay.seed = seed
    replay.evolve(objective)

    assert without_elapsed_time(read_log()) == without_elapsed_time(first)


def test_parallel_logs_are_appended_with_restart(tmp_path) -> None:
    optimizer = make_optimizer(2)
    optimizer.evolve(objective)

    optimizer.restart = True
    optimizer.evolve(objective)

    for i in (1, 2):
        log = read_log(f"log{i}")
        assert log.count("--- BEGIN: Evolving 2 parallel runs ---") == 2
        assert log.count("--- BEGIN: Evolving a solution ---") == 2
        assert log.count("Elapsed time: ") == 2


def test_parallel_runs_write_one_log_per_run(tmp_path, capsys) -> None:
    optimizer = make_optimizer(3)
    capsys.readouterr()

    with pytest.warns(UserWarning, match="performed in threads"):
        optimizer.evolve(lambda X: objective(X))

    assert capsys.readouterr().out == PARALLEL_SCREEN_OUTPUT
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
        assert f"Parallel run {i} of 3\n" in log
        assert log.count("--- BEGIN: Evolving a solution ---") == 1
        assert log.count("TEMPERATURE: ") == 3
        assert f"Number of solutions in the merged archive: {optimizer.sizex()}" in log
        assert "Merged archive saved in file archive.json." in log
        assert ELAPSED_TIME.search(log.split("Merged archive saved")[1])
        seeds.add(log.split("Random seed: ")[1].split("\n")[0])

    assert len(seeds) == 3
    assert not (tmp_path / "archive.json.bak").exists()


def test_parallel_runs_in_processes_write_logs(tmp_path, capsys) -> None:
    optimizer = make_optimizer(2)
    capsys.readouterr()

    optimizer.evolve(objective)

    assert capsys.readouterr().out == PARALLEL_SCREEN_OUTPUT

    for i in (1, 2):
        log = read_log(f"log{i}")
        assert "optimizations in separate processes" in log
        assert log.count("TEMPERATURE: ") == 3
