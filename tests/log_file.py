"""Helper to read the log file written by Anneal.evolve()."""

from pathlib import Path


def read_log(name: str = "log") -> str:
    """Returns the contents of a log file in the current directory."""

    return Path(name).read_text(encoding="utf-8")
