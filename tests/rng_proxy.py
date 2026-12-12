"""Helper to replace selected methods of an optimizer's random number generator."""

from typing import Any, Callable

import numpy as np


class RNGProxy:
    """Delegates to a NumPy generator, except for the overridden methods.

    NumPy `Generator` methods cannot be monkeypatched, so tests install this
    proxy as `Anneal._rng` to control or record random draws.
    """

    def __init__(self, rng: np.random.Generator, **overrides: Callable) -> None:
        self.rng = rng
        self.__dict__.update(overrides)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.rng, name)
