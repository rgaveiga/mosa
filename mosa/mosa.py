"""This module defines the `Anneal` class, which implements the MOSA algorithm."""

import io
import json
import multiprocessing
import os
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from copy import deepcopy
from math import exp, floor, inf, isclose, isfinite, isinf, isnan, log10
from numbers import Real
from typing import Any, Sequence, TextIO

import numpy as np
from . import __version__
from ._error import MOSAError
from ._support import (
    Archive,
    Number,
    ObjectiveFunction,
    ObjectiveValues,
    ObjectiveWeightValues,
    Population,
    PopulationGroup,
    Solution,
    _GroupState,
    _adaptative_selection_probabilities,
    _adaptative_selection_reward,
    _categorical_equivalence,  # noqa: F401 - re-exported for compatibility
    corana_step_length,
    _dominance_masks_kernel,
    _is_numeric_population,  # noqa: F401 - re-exported for compatibility
    _non_dominated_mask_kernel,
    _normalize_selection_weights,
    _selection_probability_floor,
    _semantic_key,
    _values_equal,
)


_GROUP_PARAMS = frozenset(
    {
        "number_of_elements",
        "maximum_number_of_elements",
        "distinct_elements",
        "mc_step_size",
        "mc_step_increment",
        "change_value_move",
        "insert_or_delete_move",
        "swap_move",
        "sort_elements",
        "group_selection_weights",
    }
)


def _evolve_run(
    optimizer: "Anneal", func: ObjectiveFunction, log_file: str, append: bool
) -> tuple[Archive, list[Number | ObjectiveValues], np.random.Generator]:
    """@private
    Performs one of the parallel runs, writing its messages to a log file, and
    returns its archive, accepted objective values and random number generator,
    whose state is kept so that the next call to evolve() continues from it.
    """

    optimizer._Anneal__evolve_logged(  # type: ignore[attr-defined]
        func, log_file, append
    )

    return optimizer.copyx(), optimizer.accepted_objective_values, optimizer._rng


class Anneal:
    """This class implements the MOSA algorithm."""

    def __init__(self) -> None:
        """@private
        Initializes object attributes.
        """

        self._seed: int | None = None
        self._rngseed: int = self.__new_rng_seed(self._seed)
        self._rng = np.random.default_rng(self._rngseed)
        self._initemp: float | None = None
        self._initempset: bool = False
        self._autohightemp: bool = True
        self._nhightempsearch: int = 100
        self._hightempaccthresh: float = 0.8
        self._decrease: float = 0.9
        self._ntemp: int = 10
        self._population: Population = {}
        self._inix: dict | None = None
        self._groupstates: dict[str, _GroupState] = {}
        self._changemove: dict[str, Number] = {}
        self._swapmove: dict[str, Number] = {}
        self._insordelmove: dict[str, Number] = {}
        self._xnel: dict[str, int] = {}
        self._maxnel: dict[str, int] = {}
        self._xdistinct: dict[str, bool] = {}
        self._xincrement: dict[str, Number] = {}
        self._xstep: dict[str, Number] = {}
        self._adaptxstep: bool = False
        self._adaptsel: bool = False
        self._xsort: dict[str, bool] = {}
        self._xselalpha: float = 0.2
        self._xselweight: dict[str, Number] = {}
        self._archivex: list[Solution] = []
        self._archivefarr: np.ndarray = np.empty((0, 0), dtype=float)
        self._archivefcap: int = 0
        self._xcache: bool = False
        self._xcachesize: int = 10000
        self._cache: Archive = {"x": [], "f": []}
        self._archive_lookup: dict[Any, int] = {}
        self._cache_lookup: dict[Any, tuple[Solution, ObjectiveValues]] = {}
        self._nreused: int = 0
        self._temp: list[float] = []
        self._weight: ObjectiveWeightValues = []
        self._niter: int = 1000
        self._archivefile: str = "archive.json"
        self._archivesaveint: int = 10
        self._archivesize: int = 1000
        self._maxarchivereject: int = 1000
        self._alpha: float = 0.0
        self._restart: bool = True
        self._trackoptprogress: bool = False
        self._f: list[Number | ObjectiveValues] = []
        self._log: TextIO | None = None
        self._logheader: list[str] = []
        self._nparallel: int = 1
        self._parallelrngs: list[tuple[int, np.random.Generator]] | None = None

        print("--------------------------------------------------")
        print(f" MULTI-OBJECTIVE SIMULATED ANNEALING (MOSA) {__version__}  ")
        print("--------------------------------------------------")

    def set_population(self, **groups: PopulationGroup) -> None:
        """
        Sets the population.

        ### Parameters

        `**groups`: series of key-value pairs where each key corresponds to a
        group in the solution and contains the data that can be used to achieve
        an optimized solution to the problem.
        """

        if len(groups) > 0:
            for key, value in groups.items():
                self._population[key] = value
        else:
            raise MOSAError("No keyword was provided!")

    def set_group_params(self, group: str, **params: Any) -> None:
        """
        Sets the optimization parameters for the specified group in the solution.

        ### Parameters

        `group`: group in the solution.

        `**params`: names of the optimization parameters with respective values.

        They can be any of the alternatives below:

        - `number_of_elements`

        - `maximum_number_of_elements`

        - `distinct_elements`

        - `mc_step_size`

        - `mc_step_increment`

        - `change_value_move`

        - `insert_or_delete_move`

        - `swap_move`

        - `sort_elements`

        - `group_selection_weights`
        """

        if len(params) == 0:
            raise MOSAError("No keyword was provided!")

        for param, value in params.items():
            if param not in _GROUP_PARAMS:
                raise MOSAError("Optimization parameter does not exist!")

            setattr(self, param, {group: value})

    def set_opt_param(self, param: str, **groups: Any) -> None:
        """
        Sets the values of the optimization parameter for the specified solution
        groups.

        ### Parameters

        `param`: name of the optimization parameter.

        It must be one of the alternatives below:

        - `number_of_elements`

        - `maximum_number_of_elements`

        - `distinct_elements`

        - `mc_step_size`

        - `mc_step_increment`

        - `change_value_move`

        - `insert_or_delete_move`

        - `swap_move`

        - `sort_elements`

        - `group_selection_weights`

        `**groups`: series of key-value pairs where each key corresponds to a
        group in the solution to the problem.
        """

        if len(groups) == 0:
            raise MOSAError("No keyword was provided!")

        if param not in _GROUP_PARAMS:
            raise MOSAError("Optimization parameter does not exist!")

        setattr(self, param, groups)

    def evolve(self, func: ObjectiveFunction) -> None:
        """
        Performs the optimization of the objective function.

        ### Parameters

        `func`: objective function.

        Continuous groups with multiple elements are passed as NumPy arrays.
        Discrete groups with multiple elements are passed as Python lists, and
        single-element groups are passed as scalar values.

        If `number_of_parallel_runs` is greater than one, independent runs are
        performed in parallel and their archives are merged into a single
        archive containing only non-dominated solutions.

        The optimization messages are written to a log file in the current
        directory: 'log' for a single run, or 'log1', 'log2', etc. for parallel
        runs. If `restart` is `True`, the messages are appended to the existing
        log file(s); otherwise, the log file(s) are overwritten. The wall-clock
        time spent by `evolve()` is written at the end of each log file. Only
        'Running... Check log file(s).' and 'Done!' are printed on the screen.
        """

        if not callable(func):
            raise MOSAError("A Python function must be provided!")

        start = time.perf_counter()

        if self._nparallel > 1:
            print("Running... Check log files.")
            self.__evolve_parallel(func)
            log_files = [f"log{i}" for i in range(1, self._nparallel + 1)]
        else:
            print("Running... Check log file.")
            self.__evolve_logged(func, "log", self._restart)
            log_files = ["log"]

        elapsed = time.perf_counter() - start

        for log_file in log_files:
            with open(log_file, "a", encoding="utf-8") as stream:
                stream.write(f"\nElapsed time: {elapsed:.6f} s\n")

        print("Done!")

    def __evolve_logged(
        self, func: ObjectiveFunction, log_file: str, append: bool
    ) -> None:
        """
        Performs a single optimization run, writing its messages to a log file.

        ### Parameters

        `func`: objective function.

        `log_file`: name of the log file.

        `append`: if `True`, the messages are appended to the log file;
        otherwise, the log file is overwritten.
        """

        separate = (
            append and os.path.isfile(log_file) and os.path.getsize(log_file) > 0
        )

        with open(log_file, "a" if append else "w", encoding="utf-8") as stream:
            self._log = stream

            try:
                if separate:
                    self.__log()

                for message in self._logheader:
                    self.__log(message)

                self.__evolve(func)
            finally:
                self._log = None

    @staticmethod
    def __new_rng_seed(seed: int | None) -> int:
        """
        Returns the seed of the random number generator. If `seed` is `None`,
        a seed is drawn from fresh OS entropy, so that it can be written to the
        log file and the run can be reproduced.

        ### Parameters

        `seed`: seed set by the user, or `None`.

        ### Returns

        The seed to be used by the random number generator.
        """

        if seed is None:
            return int(np.random.SeedSequence().generate_state(1)[0])

        return seed

    def __log(self, message: str = "") -> None:
        """
        Writes a message to the log file of the current run or, outside a run,
        prints it on the screen.

        ### Parameters

        `message`: message to be written.
        """

        if self._log is None:
            print(message)
        else:
            self._log.write(f"{message}\n")

    def __evolve(self, func: ObjectiveFunction) -> None:
        """
        Performs a single optimization run of the objective function.

        ### Parameters

        `func`: objective function.
        """

        self.__log("--- BEGIN: Evolving a solution ---\n")
        self.__log(f"Random seed: {self._rngseed}")
        self.__log("------")

        automatic_high_temperature = self._autohightemp and not self._initempset
        from_archive: bool = False
        from_initial_solution: bool = False
        from_saved_state: bool = False
        updated: int = 0
        nupdated: int = 0
        naccept: int = 0
        number_of_temperatures: int = 0
        total_number_of_iterations: int = 0
        total_number_of_accepted_iterations: int = 0
        narchivereject: int = 0
        fcurr: ObjectiveValues = []
        ftmp: ObjectiveValues = []
        weight: ObjectiveWeightValues = []
        lstep: dict[str, int] = {}
        population: Population = {}
        xcurr: Solution = {}
        xtmp: Solution = {}
        xstep: dict[str, Number] = {}
        xstep_bounds: dict[str, tuple[float, float]] = {}
        xincrement: dict[str, float] = {}
        xincrement_count: dict[str, int] = {}
        xincrement_warned: set[str] = set()
        corana_attempts: dict[str, int] = {}
        corana_accepts: dict[str, int] = {}
        xsampling: dict[str, int] = {}
        xbounds: dict[str, list[Number]] = {}
        changemove: dict[str, float] = {}
        swapmove: dict[str, float] = {}
        insordelmove: dict[str, float] = {}
        xdistinct: dict[str, bool] = {}
        xnel: dict[str, int] = {}
        maxnel: dict[str, Number] = {}
        xsort: dict[str, bool] = {}
        totlength: float = 0.0
        sellength: dict[str, float] = {}
        selweights: dict[str, float] = {}
        display_sel_prob: tuple[float, ...] = ()
        adapt_quality: dict[str, float] = {}
        adapt_max_deltas = np.empty(0, dtype=float)
        minselprob: float = 0.0
        groups: list[str] = []
        MAX_FAILED: int = 10
        MIN_STEP_LENGTH: int = 10

        def print_final_statistics() -> None:
            acceptance_ratio = (
                total_number_of_accepted_iterations / total_number_of_iterations
                if total_number_of_iterations > 0
                else 0.0
            )
            self.__log(f"Number of temperatures: {number_of_temperatures}")
            self.__log(f"Total number of iterations: {total_number_of_iterations}")
            self.__log(f"Total acceptance ratio: {acceptance_ratio:.6f}")

        def update_increment_count(group: str) -> None:
            interval_count = 2.0 * float(xstep[group]) / xincrement[group]
            rounded_count = round(interval_count)
            includes_upper = isclose(
                interval_count, rounded_count, rel_tol=1e-12, abs_tol=1e-12
            )
            if includes_upper:
                interval_count = rounded_count
            else:
                interval_count = floor(interval_count)
                if group not in xincrement_warned:
                    warnings.warn(
                        f"The interval from -{xstep[group]} to {xstep[group]} is not "
                        f"divisible by step increment {xincrement[group]} for group "
                        f"'{group}'; the upper limit {xstep[group]} will not be included.",
                        UserWarning,
                        stacklevel=2,
                    )
                    xincrement_warned.add(group)

            xincrement_count[group] = int(interval_count) + 1

        if self._restart:
            if len(self._archivex) == 0:
                self.__log(
                    f"Trying to load the archive from file {self._archivefile}..."
                )

                if not self.__load_archive_file(self._archivefile):
                    self.__log(
                        f"File {self._archivefile} not found or invalid! "
                        "Initializing an empty archive..."
                    )
                    self.__set_archive_data([], [])
                else:
                    self.__log(f"File {self._archivefile} found!")

            if len(self._archivex) > 0 and self._population:
                self.__log("Restarting from a previous run...")

                xcurr = deepcopy(self._archivex[-1])
                fcurr = (
                    self._archivefarr[len(self._archivex) - 1].astype(float).tolist()
                )
                population = {
                    group: tuple(values) if isinstance(values, tuple) else list(values)
                    for group, values in self._population.items()
                }
                from_archive = True
        else:
            self.__log("Initializing an empty archive...")

            self.__set_archive_data([], [])

        self.__log("Done!")

        if population and xcurr:
            if set(population.keys()) == set(xcurr.keys()):
                from_saved_state = True
            else:
                raise MOSAError("Solution and population must have the same groups!")
        else:
            if self._restart and len(self._archivex) > 0 and not self._population:
                raise MOSAError(
                    "A population must be configured to restart from the archive!"
                )

            if self._population:
                if self._inix is not None:
                    xcurr = deepcopy(self._inix)
                    from_initial_solution = True
                else:
                    xcurr = {}
                fcurr = []
                population = deepcopy(self._population)
            else:
                raise MOSAError("A population must be provided!")

        groups = list(population.keys())

        if self._adaptsel:
            minselprob = _selection_probability_floor(len(groups))
            iniprob = _normalize_selection_weights(
                [self._xselweight.get(group, 1.0) for group in groups],
                minselprob,
            )
            selweights = dict(zip(groups, iniprob.tolist()))
            self._xselweight.update(selweights)
        else:
            selweights = {
                group: float(self._xselweight.get(group, 1.0)) for group in groups
            }

        selection_weight_total = sum(selweights.values())
        display_sel_prob = tuple(
            selweights[group] / selection_weight_total for group in groups
        )
        group_messages: dict[str, list[str]] = {group: [] for group in groups}

        def display_group(group: str, message: str) -> None:
            group_messages[group].append(message)

        for group in groups:
            display_group(group, f"    {group}:")

            if group in self._xnel.keys() and self._xnel[group] > 0:
                xnel[group] = self._xnel[group]
            else:
                xnel[group] = 1

            display_group(group, f"        Number of elements: {xnel[group]}")

            if isinstance(population[group], tuple):
                display_group(group, "        Sample space: continuous")

                if len(population[group]) <= 1:
                    raise MOSAError(f"Two numbers are expected in group {group}!")

                xsampling[group] = 1
                xbounds[group] = list(population[group])

                if xbounds[group][1] < xbounds[group][0]:
                    xbounds[group][0], xbounds[group][1] = (
                        xbounds[group][1],
                        xbounds[group][0],
                    )
                elif xbounds[group][1] == xbounds[group][0]:
                    raise MOSAError(
                        f"Second element in group {group} must be larger than the first one!"
                    )

                display_group(
                    group,
                    f"        Boundaries: ({xbounds[group][0]},{xbounds[group][1]})",
                )
            elif isinstance(population[group], list):
                display_group(group, "        Sample space: discrete")
                display_group(
                    group, f"        Size of population group: {len(population[group])}"
                )

                if (
                    len(population[group]) <= 1
                    and not from_saved_state
                    and not from_initial_solution
                ):
                    raise MOSAError(
                        "Number of elements in the population group must be greater than one!"
                    )

                xsampling[group] = 0

                if group in self._xdistinct.keys():
                    xdistinct[group] = bool(self._xdistinct[group])
                else:
                    xdistinct[group] = False

                display_group(group, f"        Distinct elements: {xdistinct[group]}")
            else:
                raise MOSAError(f"Wrong format of group {group}!")

            totlength += selweights[group]
            selection_probability = selweights[group] / selection_weight_total
            display_group(
                group, f"        Selection probability: {selection_probability:.6f}"
            )

            sellength[group] = totlength

            if group in self._changemove.keys() and self._changemove[group] >= 0.0:
                changemove[group] = float(self._changemove[group])
            else:
                changemove[group] = 1.0

            if group in self._swapmove.keys() and self._swapmove[group] > 0.0:
                swapmove[group] = float(self._swapmove[group])
            else:
                swapmove[group] = 0.0

            if group in self._insordelmove.keys() and self._insordelmove[group] > 0.0:
                insordelmove[group] = float(self._insordelmove[group])

                if group in self._maxnel.keys() and self._maxnel[group] >= xnel[group]:
                    maxnel[group] = int(self._maxnel[group])

                    if maxnel[group] <= 1:
                        maxnel[group] = 2
                else:
                    maxnel[group] = inf
            else:
                insordelmove[group] = 0.0

            trial_move_weight = (
                changemove[group] + swapmove[group] + insordelmove[group]
            )
            if trial_move_weight > 0.0:
                display_group(group, "        Trial move probabilities:")
                if changemove[group] > 0.0:
                    display_group(
                        group,
                        f"            Change value: "
                        f"{changemove[group] / trial_move_weight}",
                    )
                if swapmove[group] > 0.0:
                    display_group(
                        group,
                        f"            Swap: {swapmove[group] / trial_move_weight}",
                    )
                if insordelmove[group] > 0.0:
                    display_group(
                        group,
                        f"            Insert or delete: "
                        f"{insordelmove[group] / trial_move_weight}",
                    )
                    display_group(
                        group, f"        Maximum number of elements: {maxnel[group]}"
                    )

            if swapmove[group] == 0.0 and group in self._xsort.keys():
                xsort[group] = bool(self._xsort[group])
            else:
                xsort[group] = False

            display_group(group, f"        Sort values: {xsort[group]}")

            if xsampling[group] == 1:
                boundary_range = float(xbounds[group][1] - xbounds[group][0])
                minimum_xstep = boundary_range / 1000.0
                maximum_xstep = boundary_range / 2.0
                xstep_bounds[group] = (minimum_xstep, maximum_xstep)

                if group in self._xstep:
                    xstep[group] = float(self._xstep[group])

                    if xstep[group] < minimum_xstep:
                        display_group(
                            group,
                            f"        WARNING: Monte Carlo step size for continuous "
                            f"group '{group}' is below the minimum {minimum_xstep}.",
                        )
                        xstep[group] = minimum_xstep
                    elif xstep[group] > maximum_xstep:
                        display_group(
                            group,
                            f"        WARNING: Monte Carlo step size for continuous "
                            f"group '{group}' is above the maximum {maximum_xstep}.",
                        )
                        xstep[group] = maximum_xstep
                else:
                    xstep[group] = boundary_range / 10.0

                self._xstep[group] = xstep[group]
            elif group in self._xstep:
                xstep[group] = int(self._xstep[group])
            elif changemove[group] > 0.0:
                xstep[group] = int(len(population[group]) / 2)
            else:
                xstep[group] = 0

            if xsampling[group] == 1:
                display_group(group, f"        Maximum step size: {xstep[group]}")

                if group in self._xincrement:
                    try:
                        configured_increment = float(self._xincrement[group])
                    except (TypeError, ValueError, OverflowError) as error:
                        raise MOSAError(
                            f"Step increment for group '{group}' must be a positive number!"
                        ) from error

                    if (
                        not isfinite(configured_increment)
                        or configured_increment <= 0.0
                    ):
                        raise MOSAError(
                            f"Step increment for group '{group}' must be a positive number!"
                        )

                    xincrement[group] = configured_increment
                    update_increment_count(group)
                    display_group(group, f"        Step increment: {xincrement[group]}")

                if self._xcache and group not in self._xincrement:
                    display_group(
                        group,
                        "        WARNING: The solution cache is enabled, but no Monte "
                        "Carlo step increment was set for continuous group "
                        f"'{group}'. This may prevent effective use of the cache.",
                    )
            elif (
                xsampling[group] == 0
                and (changemove[group] + insordelmove[group]) > 0.0
            ):
                if xstep[group] > len(population[group]) / 2 or xstep[group] <= 0:
                    xstep[group] = int(len(population[group]) / 2)

                if xstep[group] >= MIN_STEP_LENGTH:
                    display_group(group, f"        Maximum step size: {xstep[group]}")
                else:
                    display_group(
                        group, "        Elements selected at random from the population"
                    )

            if (
                xsampling[group] == 0
                and (changemove[group] + insordelmove[group]) > 0.0
            ):
                if len(population[group]) == 1:
                    lstep[group] = 0
                else:
                    lstep[group] = self._rng.choice(len(population[group]))

            if xnel[group] == 1 and insordelmove[group] == 0.0:
                changemove[group] = 1.0
                swapmove[group] = 0.0

            if len(population[group]) == 0 and insordelmove[group] == 0:
                changemove[group] = 0.0
                swapmove[group] = 1.0

        self._groupstates = {}

        for group in groups:
            try:
                self._groupstates[group] = _GroupState.create(
                    population[group],
                    xnel[group],
                    (
                        xcurr[group]
                        if from_saved_state or from_initial_solution
                        else None
                    ),
                )
            except (TypeError, ValueError, OverflowError) as error:
                if from_saved_state or from_initial_solution:
                    raise MOSAError(
                        f"Saved solution group '{group}' has an incompatible format!"
                    ) from error

                raise

        if from_archive or from_initial_solution:
            for group in groups:
                self.__restore_archive_group_state(
                    group,
                    self._groupstates[group],
                    xdistinct.get(group, False),
                )

        if from_saved_state or from_initial_solution:
            xcurr = {
                group: self._groupstates[group].decode_objective_solution()
                for group in groups
            }

        if from_archive:
            self.__log("Initial solution loaded from the archive...")
        else:
            if from_initial_solution:
                self.__log("Starting from the following initial solution:")

                for group, value in self._inix.items():
                    self.__log(f"    {group} = {value}")
            else:
                self.__log("Initializing with a random solution from scratch...")

                for group in groups:
                    state = self._groupstates[group]

                    if xnel[group] == 1:
                        if xsampling[group] == 0:
                            m = self._rng.choice(len(state.population))
                            state.solution = np.asarray(
                                [state.population[m]], dtype=state.population.dtype
                            )

                            if xdistinct[group]:
                                state.population = np.delete(state.population, m)
                        else:
                            state.solution = np.asarray(
                                [
                                    self._rng.uniform(
                                        xbounds[group][0], xbounds[group][1]
                                    )
                                ],
                                dtype=np.float64,
                            )
                    else:
                        values: list[Any] = []

                        for _ in range(xnel[group]):
                            if xsampling[group] == 0:
                                m = self._rng.choice(len(state.population))
                                values.append(state.population[m])

                                if xdistinct[group]:
                                    state.population = np.delete(state.population, m)
                            else:
                                values.append(
                                    self._rng.uniform(
                                        xbounds[group][0], xbounds[group][1]
                                    )
                                )

                        state.solution = np.asarray(
                            values,
                            dtype=(
                                np.float64
                                if state.continuous
                                else state.population.dtype
                            ),
                        )

                        if xsort[group]:
                            state.solution.sort()

                    xcurr[group] = state.decode_objective_solution()

            if automatic_high_temperature:
                fcurr = self.__finite_objective_values(func(**xcurr)) or []
            else:
                fcurr = self.__evaluate_solution(func, xcurr)

            if fcurr:
                updated = self.__updatearchive(xcurr, fcurr)

            if self._trackoptprogress and fcurr:
                if len(fcurr) == 1:
                    self._f.append(fcurr[0])
                else:
                    self._f.append(fcurr)

        self.__log("Done!")
        self.__log("------")

        if automatic_high_temperature:
            self.__log("Estimating initial high-temperature...")

            self._initemp = self.__estimate_initial_high_temperature(
                func, population, xnel, xdistinct, xsort, len(fcurr) or None
            )

            if not fcurr:
                xcurr = deepcopy(self._archivex[-1])
                fcurr = (
                    self._archivefarr[len(self._archivex) - 1].astype(float).tolist()
                )
                for group in groups:
                    state = _GroupState.create(
                        population[group], xnel[group], xcurr[group]
                    )
                    self.__restore_archive_group_state(
                        group, state, xdistinct.get(group, False)
                    )
                    self._groupstates[group] = state
                if self._trackoptprogress:
                    self._f.append(fcurr[0] if len(fcurr) == 1 else fcurr)

            self.__log("Done!")
            self.__log("------")

        if len(fcurr) == len(self._weight):
            weight = self._weight.copy()
        else:
            weight = [1.0] * len(fcurr)

        self.__validate_calibration_weights(weight)

        self.__log("Groups in the solution:\n======================\n")
        for group in groups:
            for message in group_messages[group]:
                self.__log(message)
        self.__log("------")
        self.__log(
            f"Objective weights: {[float(objective_weight) for objective_weight in weight]}"
        )
        self.__log("------")

        if self._initemp is None:
            raise MOSAError(
                "An initial temperature must be provided or calibrated automatically!"
            )

        self._temp = [self._initemp * self._decrease**i for i in range(self._ntemp)]

        if self._adaptsel:
            adapt_quality = {group: 0.0 for group in groups}
            adapt_max_deltas = np.zeros(len(fcurr), dtype=float)

        archive_dirty = updated == 1 or automatic_high_temperature
        self._nreused = 0

        for temperature_index, temp in enumerate(self._temp, start=1):
            number_of_temperatures += 1
            collect_calibration = automatic_high_temperature and temperature_index == 1
            reduced_delta_samples: list[list[float]] = []
            self.__log(f"TEMPERATURE: {temp:.6f}")
            curr_sel_prob = tuple(
                selweights[selected_group] / totlength for selected_group in groups
            )
            if curr_sel_prob != display_sel_prob:
                self.__log("    Group selection probabilities:")
                for selected_group, selection_probability in zip(groups, curr_sel_prob):
                    self.__log(
                        f"        {selected_group}: " f"{selection_probability:.6f}"
                    )
                display_sel_prob = curr_sel_prob

            nupdated = 0
            naccept = 0
            if self._adaptxstep:
                corana_attempts = {
                    group: 0
                    for group in groups
                    if xsampling[group] == 1 and group not in xincrement
                }
                corana_accepts = corana_attempts.copy()

            for j in range(self._niter):
                total_number_of_iterations += 1
                selstep = chosen = old = new = None
                population_update: tuple[str, int | None, Any] | None = None

                r = self._rng.uniform(0.0, totlength)

                for group in groups:
                    if r < sellength[group]:
                        break

                r = self._rng.uniform(
                    0.0, (changemove[group] + swapmove[group] + insordelmove[group])
                )

                state = self._groupstates[group]
                candidate = (
                    state.solution[0] if state.scalar_output else state.solution.copy()
                )
                encoded_population = state.population

                if r < changemove[group] or r >= (changemove[group] + swapmove[group]):
                    if xnel[group] > 1:
                        old = self._rng.choice(len(candidate))

                    if xsampling[group] == 0 and len(encoded_population) > 0:
                        for _ in range(MAX_FAILED):
                            if len(encoded_population) == 1:
                                new = 0
                            elif xstep[group] >= MIN_STEP_LENGTH:
                                selstep = int(
                                    round(
                                        self._rng.triangular(
                                            -xstep[group], 0, xstep[group]
                                        ),
                                        0,
                                    )
                                )
                                new = lstep[group] + selstep

                                if new >= len(encoded_population):
                                    new -= len(encoded_population)
                                elif new < 0:
                                    new += len(encoded_population)
                            else:
                                new = self._rng.choice(len(encoded_population))

                            if r >= changemove[group] or xdistinct[group]:
                                break
                            else:
                                if xnel[group] == 1:
                                    if not state.equal(
                                        candidate, encoded_population[new]
                                    ):
                                        break
                                else:
                                    if not state.equal(
                                        candidate[old], encoded_population[new]
                                    ):
                                        break
                        else:
                            new = None

                if xsampling[group] == 0 and r < changemove[group] and new is None:
                    if insordelmove[group] > 0.0:
                        r = changemove[group] + swapmove[group]
                    elif swapmove[group] > 0.0 and xnel[group] > 1:
                        r = changemove[group]
                    else:
                        self.__log(
                            "    WARNING: It was not possible to find an element "
                            f"in group '{group}' in the population to update the "
                            f"solution at iteration {j}."
                        )

                        continue

                if r < changemove[group]:
                    if xsampling[group] == 0:
                        if xdistinct[group]:
                            if xnel[group] == 1:
                                population_update = (
                                    "replace",
                                    new,
                                    candidate,
                                )
                                candidate = encoded_population[new]
                            else:
                                population_update = (
                                    "replace",
                                    new,
                                    candidate[old],
                                )
                                candidate[old] = encoded_population[new]
                        else:
                            if xnel[group] == 1:
                                candidate = encoded_population[new]
                            else:
                                candidate[old] = encoded_population[new]
                    else:
                        if group in xincrement_count:
                            mc_step_increment = -float(xstep[group]) + (
                                self._rng.choice(xincrement_count[group])
                                * xincrement[group]
                            )
                        else:
                            mc_step_increment = self._rng.uniform(
                                -xstep[group], xstep[group]
                            )

                        if xnel[group] == 1:
                            candidate += mc_step_increment
                            if (
                                candidate > xbounds[group][1]
                                or candidate < xbounds[group][0]
                            ):
                                candidate = xbounds[group][0] + (
                                    (candidate - xbounds[group][0])
                                    % (xbounds[group][1] - xbounds[group][0])
                                )
                        else:
                            candidate[old] += mc_step_increment
                            if (
                                candidate[old] > xbounds[group][1]
                                or candidate[old] < xbounds[group][0]
                            ):
                                candidate[old] = xbounds[group][0] + (
                                    (candidate[old] - xbounds[group][0])
                                    % (xbounds[group][1] - xbounds[group][0])
                                )

                    if xsort[group] and xnel[group] > 1:
                        candidate.sort()
                elif r < (changemove[group] + swapmove[group]):
                    for _ in range(int(len(candidate) / 2)):
                        chosen = self._rng.choice(len(candidate), 2, False)

                        if not state.equal(candidate[chosen[0]], candidate[chosen[1]]):
                            candidate[chosen[0]], candidate[chosen[1]] = (
                                candidate[chosen[1]],
                                candidate[chosen[0]],
                            )

                            break
                    else:
                        self.__log(
                            f"    WARNING: Failed {int(len(candidate)/2)} times to "
                            f"find different elements in group '{group}' for "
                            f"swapping at iteration {j}."
                        )

                        continue
                else:
                    if len(candidate) == 1:
                        r = 0.0
                    elif (
                        xsampling[group] == 0 and len(encoded_population) == 0
                    ) or len(candidate) >= maxnel[group]:
                        r = 1.0
                    else:
                        r = self._rng.uniform(0.0, 1.0)

                    if r < 0.5:
                        if xsampling[group] == 0:
                            candidate = np.append(candidate, encoded_population[new])

                            if xdistinct[group]:
                                population_update = ("remove", new, None)
                        else:
                            candidate = np.append(
                                candidate,
                                self._rng.uniform(xbounds[group][0], xbounds[group][1]),
                            )

                        if xsort[group]:
                            candidate.sort()
                    else:
                        if xsampling[group] == 0 and xdistinct[group]:
                            population_update = ("append", None, candidate[old])

                        candidate = np.delete(candidate, old)

                xtmp = xcurr.copy()
                xtmp[group] = (
                    state.decode_value(candidate)
                    if state.scalar_output
                    else state.decode_objective(candidate)
                )
                continuous_change = (
                    self._adaptxstep
                    and xsampling[group] == 1
                    and group not in xincrement
                    and r < changemove[group]
                )
                if continuous_change:
                    corana_attempts[group] += 1

                ftmp = self.__evaluate_solution(func, xtmp)

                if collect_calibration:
                    self.__raise_for_infinite_calibration_objectives(ftmp)

                reduced_delta, gamma = self.__trial_acceptance(
                    fcurr,
                    ftmp,
                    weight,
                    temp,
                    collect_reduced_delta=collect_calibration,
                )
                if collect_calibration:
                    assert reduced_delta is not None
                    reduced_delta_samples.append(reduced_delta)

                if gamma == 1.0 or self._rng.uniform(0.0, 1.0) < gamma:
                    if xsampling[group] == 0 and new is not None:
                        lstep[group] = new

                    if self._adaptsel:
                        reward = _adaptative_selection_reward(
                            fcurr, ftmp, adapt_max_deltas
                        )
                        previous_quality = adapt_quality[group]
                        adapt_quality[group] = previous_quality + (
                            self._xselalpha * (reward - previous_quality)
                        )

                    fcurr = ftmp
                    xcurr = xtmp
                    if state.scalar_output:
                        state.solution[0] = candidate
                    else:
                        state.solution = candidate

                    if population_update is not None:
                        action, index, value = population_update

                        if action == "replace":
                            assert index is not None
                            state.population[index] = value
                        elif action == "remove":
                            assert index is not None
                            state.population = np.delete(state.population, index)
                        else:
                            state.population = np.append(state.population, value)

                    naccept += 1
                    total_number_of_accepted_iterations += 1
                    if continuous_change:
                        corana_accepts[group] += 1
                    updated = self.__updatearchive(xcurr, fcurr)
                    nupdated += updated
                    archive_dirty = archive_dirty or updated == 1

                    if updated == 1:
                        narchivereject = 0
                    else:
                        narchivereject += 1
                else:
                    narchivereject += 1

                if self._trackoptprogress:
                    if len(fcurr) == 1:
                        self._f.append(fcurr[0])
                    else:
                        self._f.append(fcurr)

                if narchivereject >= self._maxarchivereject:
                    self.__log(
                        f"    Insertion in the archive consecutively rejected {self._maxarchivereject} times!"
                    )
                    self.__log(f"    Stoping at iteration {j}...")

                    self.__log("------")
                    print_final_statistics()
                    self.__log("\n--- THE END ---")

                    if archive_dirty:
                        self.savex()

                    self.__remove_json_backup(self._archivefile)
                    return

            if collect_calibration:
                if reduced_delta_samples:
                    expected_acceptance = self.__expected_acceptance(
                        reduced_delta_samples, temp
                    )
                    if (
                        expected_acceptance < self._hightempaccthresh
                        and self._ntemp >= 2
                    ):
                        high_temperature = self.__estimate_high_temperature(
                            temp,
                            reduced_delta_samples,
                            self._hightempaccthresh,
                        )
                        self._temp[1:] = [
                            high_temperature * self._decrease**i
                            for i in range(self._ntemp - 1)
                        ]
                        self.__log(
                            "    Estimated high temperature: " f"{high_temperature:.6e}"
                        )
                        self.__log(
                            "    Temperature scale factor: "
                            f"{high_temperature / temp:.6f}"
                        )
                    elif expected_acceptance < self._hightempaccthresh:
                        self.__log(
                            "    A higher calibrated stage cannot be executed "
                            "because only one temperature is configured."
                        )
                else:
                    self.__log(
                        "    Automatic high-temperature calibration could not "
                        "estimate acceptance because no trial move was evaluated "
                        "at the initial temperature."
                    )

            if self._adaptxstep:
                for continuous_group, attempted_moves in corana_attempts.items():
                    adjusted_xstep = corana_step_length(
                        float(xstep[continuous_group]),
                        corana_accepts[continuous_group],
                        attempted_moves,
                    )
                    minimum_xstep, maximum_xstep = xstep_bounds[continuous_group]
                    xstep[continuous_group] = min(
                        max(adjusted_xstep, minimum_xstep), maximum_xstep
                    )

            if self._adaptsel:
                selection_temperature = (
                    self._temp[temperature_index]
                    if temperature_index < len(self._temp)
                    else temp
                )
                probabilities = _adaptative_selection_probabilities(
                    [adapt_quality[group] for group in groups],
                    selection_temperature,
                    minselprob,
                )
                selweights = dict(zip(groups, probabilities.tolist()))
                self._xselweight.update(selweights)
                totlength = 0.0
                for selected_group in groups:
                    totlength += selweights[selected_group]
                    sellength[selected_group] = totlength

            final_temperature = temperature_index == len(self._temp)
            archive_save_due = final_temperature or (
                self._archivesaveint > 0
                and (
                    temperature_index == 1
                    or temperature_index % self._archivesaveint == 0
                )
            )

            if naccept > 0:
                self.__log(f"    Number of accepted moves: {naccept}.")
                self.__log(
                    f"    Fraction of accepted moves: {naccept/self._niter:.6f}."
                )

                if nupdated > 0:
                    self.__log(f"    Number of archive updates: {nupdated}.")
                    self.__log(
                        f"    Fraction of archive updates in accepted moves: {nupdated/naccept:.6f}."
                    )
                else:
                    self.__log("    No archive update.")
            else:
                self.__log("    No move accepted.")

            if self._xcache:
                self.__log(
                    "    Fraction of moves retrieved from cache or archive: "
                    f"{self._nreused/self._niter:.6f}."
                )

            self.__log("------")

            self._nreused = 0

            if archive_dirty and archive_save_due:
                self.savex()
                archive_dirty = False

        print_final_statistics()
        self.__log("\n--- THE END ---")
        self.__remove_json_backup(self._archivefile)

    def __evolve_parallel(self, func: ObjectiveFunction) -> None:
        """
        Performs independent optimization runs in parallel and merges their
        archives.

        Each run uses its own random seed, spawned from `seed`, and its own
        archive file, whose name is the main archive file name with the suffix
        '_run<i>'. When `restart` is `True`, all runs start from the main
        archive. The merged archive is saved in the main archive file.

        The random number generators of the runs are kept between calls, so
        that each subsequent call continues their random streams, as in a
        single run. They are recreated if `seed` or the number of parallel runs
        changes.

        The messages of the i-th run are written to the log file 'log<i>',
        appended to its previous contents when `restart` is `True`.

        ### Parameters

        `func`: objective function.
        """

        if not self._population:
            raise MOSAError("A population must be provided!")

        header = [f"--- BEGIN: Evolving {self._nparallel} parallel runs ---\n"]

        if not self._restart:
            header.append("Initializing an empty archive...")
            self.__set_archive_data([], [])
        elif len(self._archivex) == 0:
            header.append(
                f"Trying to load the archive from file {self._archivefile}..."
            )

            if self.__load_archive_file(self._archivefile):
                header.append(f"File {self._archivefile} found!")
            else:
                header.append(
                    f"File {self._archivefile} not found or invalid! "
                    "Initializing an empty archive..."
                )

        root, extension = os.path.splitext(self._archivefile)

        if self._parallelrngs is None or len(self._parallelrngs) != self._nparallel:
            # The generators of the runs are created on the first call and kept
            # afterwards, so that each subsequent call continues their streams.
            seeds = [
                int(seed_sequence.generate_state(1)[0])
                for seed_sequence in np.random.SeedSequence(self._rngseed).spawn(
                    self._nparallel
                )
            ]
            self._parallelrngs = [(seed, np.random.default_rng(seed)) for seed in seeds]

        parallelrngs = self._parallelrngs
        self._parallelrngs = None
        runs: list[Anneal] = []

        try:
            template = deepcopy(self)
        finally:
            self._parallelrngs = parallelrngs

        for i, (seed, rng) in enumerate(parallelrngs, start=1):
            run = deepcopy(template)
            run._nparallel = 1
            run._seed = seed
            run._rngseed = seed
            run._rng = deepcopy(rng)
            run._archivefile = f"{root}_run{i}{extension}"
            run._restart = len(self._archivex) > 0
            run._f = []
            runs.append(run)

        if self.__can_run_in_processes((runs[0], func)):
            executor_class: type = ProcessPoolExecutor
            header.append(
                f"Running {self._nparallel} optimizations in separate processes..."
            )
        else:
            executor_class = ThreadPoolExecutor
            header.append(
                f"Running {self._nparallel} optimizations in threads, because the "
                "objective function cannot be sent to other processes..."
            )
            warnings.warn(
                "The objective function cannot be sent to other processes (e.g., "
                "it is a lambda, a nested function, or was defined interactively). "
                "Parallel runs will be performed in threads instead.",
                UserWarning,
                stacklevel=3,
            )

        log_files = [f"log{i}" for i in range(1, self._nparallel + 1)]

        for i, run in enumerate(runs, start=1):
            run._logheader = header + [
                f"Parallel run {i} of {self._nparallel}",
                "------",
            ]

        with executor_class(max_workers=self._nparallel) as executor:
            results = list(
                executor.map(
                    _evolve_run,
                    runs,
                    [func] * len(runs),
                    log_files,
                    [self._restart] * len(runs),
                )
            )

        self._parallelrngs = [
            (seed, rng) for (seed, _), (_, _, rng) in zip(parallelrngs, results)
        ]
        archives = [archive for archive, _, _ in results if len(archive["x"]) > 0]

        for _, accepted_values, _ in results:
            self._f.extend(accepted_values)

        if len(archives) > 1:
            merged = self.mergex(archives)
        elif len(archives) == 1:
            merged = self.prune_dominated(archives[0])
        else:
            merged = {"x": [], "f": []}

        self.__set_archive_data(merged["x"], merged["f"])

        if len(merged["x"]) > 0:
            self.savex()
            self.__remove_json_backup(self._archivefile)

        summary = (
            f"\nMerging the archives of {self._nparallel} parallel runs...\n"
            f"Number of solutions in the merged archive: {len(merged['x'])}\n"
        )

        if len(merged["x"]) > 0:
            summary += f"Merged archive saved in file {self._archivefile}.\n"

        for log_file in log_files:
            with open(log_file, "a", encoding="utf-8") as stream:
                stream.write(summary)

    @staticmethod
    def __can_run_in_processes(payload: Any) -> bool:
        """
        Checks whether the optimizer and the objective function can be sent to
        worker processes.

        ### Parameters

        `payload`: objects to be sent to the worker processes.

        ### Returns

        `True`, if the payload can be used in worker processes, or `False`, if not.
        """

        start_method = (
            multiprocessing.get_start_method(allow_none=True)
            or multiprocessing.get_all_start_methods()[0]
        )
        interactive_main = start_method != "fork" and not hasattr(
            sys.modules.get("__main__"), "__file__"
        )
        references_main = False

        class _MainReferencePickler(pickle.Pickler):
            def persistent_id(self, obj: Any) -> None:
                nonlocal references_main

                if (isinstance(obj, type) or callable(obj)) and getattr(
                    obj, "__module__", None
                ) == "__main__":
                    references_main = True

                return None

        try:
            _MainReferencePickler(io.BytesIO()).dump(payload)
        except Exception:
            return False

        return not (interactive_main and references_main)

    def prune_dominated(self, xset: Archive | None = None) -> Archive:
        """
        Returns a subset of the full or reduced solution archive containing only
        non-dominated solutions.

        ### Parameters

        `xset`: full or reduced solution archive.

        The default is {}, meaning the full solution archive.

        ### Returns

        Solution archive with non-dominated solutions.
        """

        xset = self.__checkarchive(xset)

        if len(xset["x"]) <= 1:
            return xset

        tmpdict: dict[str, list] = {"x": [], "f": []}

        x = xset["x"]
        f = xset["f"]
        f_arr = np.asarray(f, dtype=float)
        keep_mask = self.__non_dominated_mask(f_arr)

        tmpdict["x"] = [v for i, v in enumerate(x) if keep_mask[i]]
        tmpdict["f"] = [v for i, v in enumerate(f) if keep_mask[i]]

        return tmpdict

    def setx(self, x: dict, f: tuple | list | float | None = None) -> None:
        """
        Sets a user-provided initial solution.

        If objective values are supplied in `f`, the solution is saved in a new
        archive. Otherwise, it is kept in memory and used by `evolve()` when an
        initial solution cannot be loaded from an archive.

        ### Parameters

        `x`: solution whose keys must match the configured population groups.

        `f`: optional objective value or values associated with the solution.

        The default is `None`, meaning that no archive is created and the
        objective values are calculated by `evolve()`.
        """

        print("WARNING: An improperly defined solution may cause unexpected errors.")

        if not self._population:
            raise MOSAError("A population must be provided!")

        if not isinstance(x, dict):
            raise MOSAError("The solution 'x' must be a dictionary!")

        if set(x) != set(self._population):
            raise MOSAError(
                "Each key in 'x' must correspond to a key in the population!"
            )

        if f is None:
            self._inix = deepcopy(x)
            return

        if not isinstance(f, (tuple, list, float)):
            raise MOSAError("'f' must be a tuple, list, or float!")

        if self._archivex or os.path.exists(self._archivefile):
            raise MOSAError("An archive already exists!")

        objective_values = list(f) if isinstance(f, (tuple, list)) else [f]
        self.__set_archive_data([deepcopy(x)], [objective_values])
        self.savex()

    def savex(self, xset: Archive | None = None, archive_file: str = "") -> None:
        """
        Saves the solution archive into a text file in JSON format.

        ### Parameters

        `xset`: full or reduced solution archive.

        The default is {}, meaning the full solution archive.

        `archive_file`: name of the archive file.

        The default is an empty string, which means the main archive file.
        """

        xset = self.__checkarchive(xset)

        if isinstance(archive_file, str):
            archive_file = archive_file.strip()

            if len(archive_file) == 0:
                archive_file = self._archivefile
        else:
            raise MOSAError("The name of the archive file must be a string!")

        self.__write_json_atomic(xset, archive_file)

    def loadx(self, archive_file: str = "") -> None:
        """
        Loads solutions from a JSON file into the solution archive.

        ### Parameters

        `archive_file`: name of the archive file.

        The default is an empty string, which means the main archive file will
        be used.
        """

        if isinstance(archive_file, str):
            archive_file = archive_file.strip()

            if len(archive_file) == 0:
                archive_file = self._archivefile
        else:
            raise MOSAError("Name of the archive file must be a string!")

        if not self.__load_archive_file(archive_file):
            print(f"File {archive_file} not found or invalid!")

    def trimx(
        self,
        xset: Archive | None = None,
        thresholds: Sequence[Number | None] | np.ndarray | None = None,
    ) -> Archive:
        """
        Extracts solutions where the objective values are less than or equal to
        the thresholds.

        ### Parameters

        `xset`: full or reduced solution archive.

        The default is {}, meaning the full solution archive.

        `thresholds`: maximum values of the objective functions.

        The default is an empty list.

        ### Returns

        Solution archive with only the selected solutions.
        """

        xset = self.__checkarchive(xset)

        tmpdict: Archive = {"x": [], "f": []}

        x = xset["x"]
        f = xset["f"]
        f_arr = np.array(f)

        threshold_values = [] if thresholds is None else list(thresholds)

        for i, value in enumerate(threshold_values):
            if value is None:
                threshold_values[i] = np.inf

        threshold_array = np.asarray(threshold_values)
        included = np.flatnonzero(np.all(f_arr <= threshold_array, axis=-1))

        if len(included) > 0:
            included_indices = included.tolist()
            tmpdict["x"] = [x[i] for i in included_indices]
            tmpdict["f"] = [f[i] for i in included_indices]
        else:
            raise RuntimeError("No solution remained in the reduced archive!")

        return tmpdict

    def reducex(
        self, xset: Archive | None = None, index: int = 0, nel: int = 5
    ) -> Archive:
        """
        Reduces and sorts in ascending order the archive according to the selected
        objective function.

        ### Parameters

        `xset`: full or reduced solution archive.

        The default is {}, meaning the full solution archive.

        `index`: index of the objective function.

        The default is 0.

        `nel`: number of solutions stored in the reduced solution archive.

        The default is 5.

        ### Returns

        Reduced solution archive.
        """

        xset = self.__checkarchive(xset)

        tmpdict: Archive = {"x": [], "f": []}

        x = xset["x"]
        f = xset["f"]

        if nel > len(f):
            nel = len(f)

        indexlist = sorted(range(len(f)), key=lambda i: f[i][index])[:nel]

        tmpdict["x"] = [x[i] for i in indexlist]
        tmpdict["f"] = [f[i] for i in indexlist]

        return tmpdict

    def bestx(
        self,
        xset: Archive | None = None,
        weights: Sequence[Number] | np.ndarray | None = None,
    ) -> Archive:
        """
        Selects the best solution in the archive by applying the TOPSIS method
        to the objective values.

        ### Parameters

        `xset`: full or reduced solution archive.

        The default is {}, meaning the full solution archive.

        `weights`: weights of the objective functions.

        The default is an empty list, which means the same weight (1.0) for all
        objective functions.

        ### Returns

        Solution archive containing only the best solution.
        """

        xset = self.__checkarchive(xset)

        if len(xset["x"]) == 1:
            return xset

        tmpdict: Archive = {"x": [], "f": []}

        x = xset["x"]
        f = xset["f"]
        f_arr = np.asarray(f, dtype=float)

        if f_arr.ndim != 2:
            raise MOSAError(
                "The objective values in the solution archive must define a 2D array!"
            )

        if weights is None or len(weights) == 0:
            weights = np.ones(f_arr.shape[1], dtype=float)
        else:
            if len(weights) != f_arr.shape[1]:
                raise MOSAError(
                    "The number of weights must be equal to the number of objective functions!"
                )

            weights = np.asarray(weights, dtype=float)

            if np.any(weights < 0.0):
                raise MOSAError("The weights must be non-negative!")

            if weights.sum() == 0.0:
                raise MOSAError("The sum of the weights must be greater than zero!")

        weights = weights / weights.sum()

        col_norms = np.linalg.norm(f_arr, axis=0)
        col_norms[col_norms == 0.0] = 1.0

        weighted = (f_arr / col_norms) * weights

        ideal_positive = weighted.min(axis=0)
        ideal_negative = weighted.max(axis=0)

        dist_positive = np.sqrt(((weighted - ideal_positive) ** 2).sum(axis=1))
        dist_negative = np.sqrt(((weighted - ideal_negative) ** 2).sum(axis=1))

        denominator = dist_positive + dist_negative

        with np.errstate(invalid="ignore", divide="ignore"):
            closeness = np.where(denominator == 0.0, 0.0, dist_negative / denominator)

        ibest = int(np.argmax(closeness))

        tmpdict["x"].append(x[ibest])
        tmpdict["f"].append(f[ibest])

        return tmpdict

    def mergex(self, xset_list: list[Archive] | tuple[Archive, ...]) -> Archive:
        """
        Merges two or more solution archives into a single solution archive,
        removing dominated solutions.

        ### Parameters

        `xset_list`: solution archives to be merged.

        ### Returns

        Merged solution archives containing only non-dominated solutions.
        """

        tmpdict: Archive = {"x": [], "f": []}

        if len(xset_list) < 2:
            raise MOSAError("Nothing to be done!")

        for xset in xset_list:
            xset = self.__checkarchive(xset)

            tmpdict["x"] += xset["x"]
            tmpdict["f"] += xset["f"]

        return self.prune_dominated(tmpdict)

    def copyx(self, xset: Archive | None = None) -> Archive:
        """
        Returns a copy of the solution archive.

        ### Parameters

        `xset`: full or reduced solution archive.

        The default is {}, meaning the full solution archive.

        ### Returns

        Copy of the solution archive.
        """

        xset = self.__checkarchive(xset)

        return deepcopy(xset)

    def printx(self, xset: Archive | None = None) -> None:
        """
        Prints the solutions in the solution archive in human readable format.

        ### Parameters

        `xset`: full or reduced solution archive.

        The default is {}, meaning the full solution archive.
        """

        xset = self.__checkarchive(xset)

        for i in range(len(xset["x"])):
            s = str(xset["x"][i]).translate(str.maketrans("", "", "{}'\""))

            print(f"{i}) {s} ===> {xset['f'][i]}")

    def sizex(self, xset: Archive | None = None) -> int:
        """
        Returns the number of solutions stored in the archive.

        ### Parameters

        `xset`: full or reduced solution archive.

        ### Returns

        Number of solutions stored in the archive.
        """

        xset = self.__checkarchive(xset)

        return len(xset["x"])

    def plot_front(
        self,
        xset: Archive | None = None,
        index1: int = 0,
        index2: int = 1,
        index3: int | None = None,
        file: str | None = None,
        label: Sequence[str] = (),
    ) -> None:
        """
        Plots 2D or 3D scatter plots of selected objective values.

        ### Parameters

        `xset`: full or reduced solution archive.

        The default is {}, meaning the full solution archive.

        `index1`: index of the objective function displayed along x-axis.

        The default is 0.

        `index2`: index of the objective function displayed along y-axis.

        The default is 1.

        `index3`: index of the objective function displayed along z-axis.

        The default is `None`, which means a 2D plot will be created.

        `file`: name of the image file where the plot will be saved.

        The default is `None`, which means that no figure will be created.

        `label`: axis labels in objective order, provided as a list or tuple.

        The default is an empty tuple, which uses `f0`, `f1`, ... as labels.
        """

        try:
            import matplotlib.pyplot as plt
        except:
            raise MOSAError("Matplotlib is not available in your system!")

        xset = self.__checkarchive(xset)

        nobj = len(xset["f"][0])
        if not isinstance(label, (list, tuple)):
            raise MOSAError("Axis labels must be provided in a list or tuple!")

        if len(label) not in (0, nobj):
            raise MOSAError(
                "The number of axis labels must be zero or equal to the number "
                "of objective functions!"
            )

        axis_labels = list(label) if len(label) > 0 else [f"f{i}" for i in range(nobj)]
        indices = [index1, index2]

        if index3 is not None:
            indices.append(index3)

        if any(index < 0 or index >= nobj for index in indices):
            raise MOSAError("Index out of range!")

        if len(set(indices)) != len(indices):
            raise MOSAError("Objective function indices must be different!")

        f: list[list[Number]] = [[] for _ in indices]

        for objective_values in xset["f"]:
            for axis, index in enumerate(indices):
                f[axis].append(objective_values[index])

        fig = plt.figure()

        if index3 is None:
            ax = fig.add_subplot()
            ax.set_xlabel(axis_labels[index1])
            ax.set_ylabel(axis_labels[index2])
            ax.grid()
            ax.scatter(f[0], f[1])
        else:
            ax = fig.add_subplot(projection="3d")
            ax.set_xlabel(axis_labels[index1])
            ax.set_ylabel(axis_labels[index2])
            ax.set_zlabel(axis_labels[index3])
            ax.grid()
            ax.scatter(f[0], f[1], f[2])

        if file is not None and len(file) > 0:
            fig.savefig(file)

        plt.show()

    def get_stats(self, xset: Archive | None = None) -> dict[str, list[float]]:
        """
        Retrieves the minimum, maximum, average and standard deviation values of
        the objectives.

        ### Parameters

        `xset`: full or reduced solution archive.

        The default is {}, meaning the full solution archive.

        ### Returns

        Minimum, maximum, average and standard deviation values of the objectives.
        """

        xset = self.__checkarchive(xset)

        f_arr = np.array(xset["f"])
        fmin = f_arr.min(axis=0)
        fmax = f_arr.max(axis=0)
        favg = f_arr.mean(axis=0)
        fstd = f_arr.std(axis=0)

        return {
            "Min": fmin.astype(float).tolist(),
            "Max": fmax.astype(float).tolist(),
            "Avg": favg.astype(float).tolist(),
            "Std": fstd.astype(float).tolist(),
        }

    @staticmethod
    def __finite_objective_values(
        result: Any, expected_count: int | None = None
    ) -> list[float] | None:
        """Return finite objective values, or None for an invalid result."""

        if isinstance(result, (str, bytes)):
            return None
        try:
            raw_values = list(result)
            if any(
                not isinstance(value, Real) or isinstance(value, bool)
                for value in raw_values
            ):
                return None
            values = [float(value) for value in raw_values]
        except (TypeError, ValueError, OverflowError):
            return None
        if (
            not values
            or not all(isfinite(value) for value in values)
            or (expected_count is not None and len(values) != expected_count)
        ):
            return None
        return values

    def __estimate_initial_high_temperature(
        self,
        func: ObjectiveFunction,
        population: Population,
        xnel: dict[str, int],
        xdistinct: dict[str, bool],
        xsort: dict[str, bool],
        expected_count: int | None = None,
    ) -> float:
        """Estimate objective temperatures from successive random solutions.

        Discard random solutions with non-finite objective values. Use
        consecutive valid evaluations to compute each objective's mean
        absolute difference, rounding halves up before estimating its scale.
        Store objective weights relative to the first estimated temperature and
        return that first temperature for the annealing schedule.
        """

        sample_states = {
            group: _GroupState.create(values, xnel[group])
            for group, values in population.items()
        }
        previous: list[float] | None = None
        delta_sums: list[float] = []
        number_of_deltas = 0
        discarded_invalid_solutions = 0

        for _ in range(self._nhightempsearch):
            solution: Solution = {}
            for group, state in sample_states.items():
                count = xnel[group]
                if state.continuous:
                    lower, upper = sorted(state.population[:2])
                    state.solution = np.asarray(
                        [self._rng.uniform(lower, upper) for _ in range(count)],
                        dtype=np.float64,
                    )
                elif count == 1:
                    state.solution = np.asarray(
                        [state.population[self._rng.choice(len(state.population))]],
                        dtype=state.population.dtype,
                    )
                else:
                    indices = self._rng.choice(
                        len(state.population),
                        size=count,
                        replace=not xdistinct.get(group, False),
                    )
                    state.solution = state.population[indices].copy()
                if xsort[group]:
                    state.solution.sort()
                solution[group] = state.decode_objective_solution()

            result = func(**solution)
            try:
                objective_values = list(result)
            except TypeError:
                objective_values = []

            if any(
                isinstance(value, Real)
                and not isinstance(value, bool)
                and not isfinite(float(value))
                for value in objective_values
            ):
                discarded_invalid_solutions += 1

            values = self.__finite_objective_values(
                objective_values,
                len(previous) if previous is not None else expected_count,
            )
            if values is None:
                continue

            self.__updatearchive(solution, values)
            if previous is not None:
                for index, value in enumerate(values):
                    delta_sums[index] += abs(value - previous[index])
                number_of_deltas += 1
            else:
                delta_sums = [0.0] * len(values)
            previous = values

        if 2 * discarded_invalid_solutions > self._nhightempsearch:
            raise MOSAError(
                "Automatic high-temperature calibration discarded "
                f"{discarded_invalid_solutions} of {self._nhightempsearch} random "
                "solutions because of non-finite objective values. Define "
                "initial_temperature manually."
            )

        if previous is None:
            raise MOSAError(
                "Automatic high-temperature calibration found no valid "
                "objective values!"
            )

        mean_deltas = (
            [floor(total / number_of_deltas + 0.5) for total in delta_sums]
            if number_of_deltas
            else [0.0] * len(previous)
        )
        temperatures = [
            self.__estimate_initial_temperature([delta]) for delta in mean_deltas
        ]
        weights = [1.0] + [
            temperature / temperatures[0] for temperature in temperatures[1:]
        ]
        self.__validate_calibration_weights(weights)
        self._weight = weights
        return temperatures[0]

    def __estimate_initial_temperature(
        self, objective_values: ObjectiveValues
    ) -> float:
        """Round the mean objective scale and select its next power of ten.

        Round halves up. A rounded scale of zero yields a temperature of 1.0.
        """
        if not objective_values:
            raise MOSAError(
                "Initial objective values must be a non-empty sequence of finite numbers!"
            )

        try:
            values = [float(value) for value in objective_values]
        except (TypeError, ValueError, OverflowError) as error:
            raise MOSAError(
                "Initial objective values must be a non-empty sequence of finite numbers!"
            ) from error

        self.__raise_for_infinite_calibration_objectives(values)

        if not all(isfinite(value) for value in values):
            raise MOSAError(
                "Initial objective values must be a non-empty sequence of finite numbers!"
            )

        objective_scale = sum(abs(value) for value in values) / len(values)
        if not isfinite(objective_scale):
            raise MOSAError("Initial objective scale must be finite!")

        rounded_scale = floor(objective_scale + 0.5)
        if rounded_scale == 0:
            temperature = 1.0
        else:
            try:
                temperature = 10.0 ** (floor(log10(rounded_scale)) + 1)
            except (OverflowError, ValueError) as error:
                raise MOSAError(
                    "Automatic initial temperature must be finite and greater than zero!"
                ) from error

        if not isfinite(temperature) or temperature <= 0.0:
            raise MOSAError(
                "Automatic initial temperature must be finite and greater than zero!"
            )
        return float(temperature)

    @staticmethod
    def __raise_for_infinite_calibration_objectives(
        objective_values: ObjectiveValues,
    ) -> None:
        try:
            has_infinite_value = any(isinf(float(value)) for value in objective_values)
        except (TypeError, ValueError, OverflowError):
            return

        if has_infinite_value:
            raise MOSAError(
                "Automatic high-temperature calibration cannot use infinite "
                "objective values! Define initial temperature manually."
            )

    @staticmethod
    def __validate_calibration_weights(weights: ObjectiveWeightValues) -> None:
        try:
            valid = all(
                not isinstance(weight, bool)
                and isfinite(float(weight))
                and float(weight) > 0.0
                for weight in weights
            )
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not weights or not valid:
            raise MOSAError(
                "Objective weights used for automatic high-temperature calibration "
                "must be finite numbers greater than zero!"
            )

    def __reduced_objective_deltas(
        self,
        current_values: ObjectiveValues,
        trial_values: ObjectiveValues,
        weights: ObjectiveWeightValues,
    ) -> list[float]:
        if not (
            len(current_values) == len(trial_values) == len(weights)
            and len(trial_values) > 0
        ):
            raise MOSAError(
                "Current objectives, trial objectives, and weights must have "
                "the same non-zero length!"
            )
        self.__validate_calibration_weights(weights)

        try:
            current = [float(value) for value in current_values]
            trial = [float(value) for value in trial_values]
        except (TypeError, ValueError, OverflowError) as error:
            raise MOSAError("Objective values must be numbers!") from error

        reduced_delta: list[float] = []
        for current_value, trial_value, weight in zip(current, trial, weights):
            if isnan(trial_value) or trial_value == inf:
                # NaN and +inf are invalid or maximally bad trial objectives for a
                # minimization problem. Mapping either to +inf makes the complete
                # proposal's acceptance probability zero.
                delta = inf
            elif trial_value == -inf:
                # -inf is the best possible value in a minimization problem, so its
                # individual Metropolis probability is exp(0) == 1.
                delta = 0.0
            elif isnan(current_value) or current_value == inf:
                # A finite trial improves upon an invalid or +inf current value.
                delta = 0.0
            elif current_value == -inf:
                # Moving from -inf to a finite value is a maximal worsening.
                delta = inf
            else:
                delta = max((trial_value - current_value) / float(weight), 0.0)
            reduced_delta.append(delta)

        if any(isnan(delta) or delta < 0.0 for delta in reduced_delta):
            raise MOSAError(
                "Reduced objective deltas must be non-negative numbers other than NaN!"
            )
        return reduced_delta

    def __trial_acceptance(
        self,
        current_values: ObjectiveValues,
        trial_values: ObjectiveValues,
        weights: ObjectiveWeightValues,
        temperature: float,
        *,
        collect_reduced_delta: bool,
    ) -> tuple[list[float] | None, float]:
        """Compute trial deltas and acceptance in one pass inside evolve."""

        if not (
            len(current_values) == len(trial_values) == len(weights)
            and len(trial_values) > 0
        ):
            raise MOSAError(
                "Current objectives, trial objectives, and weights must have "
                "the same non-zero length!"
            )

        reduced_delta: list[float] | None = [] if collect_reduced_delta else None
        gamma_product = 1.0
        maximum_probability = 0.0
        invalid_delta = False

        try:
            for current_value, trial_value, weight in zip(
                current_values, trial_values, weights
            ):
                current = float(current_value)
                trial = float(trial_value)

                if isnan(trial) or trial == inf:
                    delta = inf
                elif trial == -inf:
                    delta = 0.0
                elif isnan(current) or current == inf:
                    delta = 0.0
                elif current == -inf:
                    delta = inf
                else:
                    delta = max((trial - current) / float(weight), 0.0)

                if reduced_delta is not None:
                    reduced_delta.append(delta)

                if not isfinite(delta):
                    invalid_delta = True
                elif not invalid_delta:
                    probability = exp(-delta / temperature)
                    gamma_product *= probability
                    if probability > maximum_probability:
                        maximum_probability = probability
        except (TypeError, ValueError, OverflowError) as error:
            raise MOSAError("Objective values must be numbers!") from error

        if invalid_delta:
            return reduced_delta, 0.0

        gamma = (1.0 - self._alpha) * gamma_product + (
            self._alpha * maximum_probability
        )
        return reduced_delta, min(max(float(gamma), 0.0), 1.0)

    def __acceptance_probability_from_reduced_delta(
        self, reduced_delta: Sequence[float], temperature: float
    ) -> float:
        if not isinstance(temperature, Real) or isinstance(temperature, bool):
            raise MOSAError("Temperature must be a finite number greater than zero!")
        temperature = float(temperature)
        if not isfinite(temperature) or temperature <= 0.0:
            raise MOSAError("Temperature must be a finite number greater than zero!")
        if not reduced_delta:
            raise MOSAError("At least one reduced objective delta is required!")

        try:
            deltas = [float(delta) for delta in reduced_delta]
        except (TypeError, ValueError, OverflowError) as error:
            raise MOSAError("Reduced objective deltas must be numbers!") from error
        if any(not isfinite(delta) for delta in deltas):
            return 0.0
        if not all(delta >= 0.0 for delta in deltas):
            raise MOSAError("Finite reduced objective deltas must be non-negative!")

        probabilities = [exp(-delta / temperature) for delta in deltas]
        gamma_product = 1.0
        for probability in probabilities:
            gamma_product *= probability
        gamma = (1.0 - self._alpha) * gamma_product + self._alpha * max(probabilities)
        if not isfinite(gamma):
            raise MOSAError("MOSA acceptance probability must be finite!")
        return min(max(float(gamma), 0.0), 1.0)

    def __expected_acceptance(
        self, samples: Sequence[Sequence[float]], temperature: float
    ) -> float:
        if not samples:
            raise MOSAError(
                "At least one calibration sample is required to estimate acceptance!"
            )
        return sum(
            self.__acceptance_probability_from_reduced_delta(sample, temperature)
            for sample in samples
        ) / len(samples)

    @staticmethod
    def __calibration_sample_statistics(
        samples: Sequence[Sequence[float]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Precompute temperature-independent calibration sample statistics."""

        sums = np.empty(len(samples), dtype=float)
        minima = np.empty(len(samples), dtype=float)
        valid = np.ones(len(samples), dtype=bool)

        for index, sample in enumerate(samples):
            if not sample:
                raise MOSAError("At least one reduced objective delta is required!")
            try:
                deltas = np.asarray(sample, dtype=float)
            except (TypeError, ValueError, OverflowError) as error:
                raise MOSAError("Reduced objective deltas must be numbers!") from error

            if np.any(deltas < 0.0):
                raise MOSAError("Finite reduced objective deltas must be non-negative!")
            if not np.all(np.isfinite(deltas)):
                valid[index] = False
                sums[index] = 0.0
                minima[index] = 0.0
            else:
                sums[index] = float(deltas.sum())
                minima[index] = float(deltas.min())

        return sums, minima, valid

    def __expected_acceptance_from_statistics(
        self,
        sums: np.ndarray,
        minima: np.ndarray,
        valid: np.ndarray,
        temperature: float,
    ) -> float:
        """Evaluate all calibration samples with vectorized NumPy operations."""

        if not isinstance(temperature, Real) or isinstance(temperature, bool):
            raise MOSAError("Temperature must be a finite number greater than zero!")
        temperature = float(temperature)
        if not isfinite(temperature) or temperature <= 0.0:
            raise MOSAError("Temperature must be a finite number greater than zero!")

        probabilities = np.zeros(sums.size, dtype=float)
        probabilities[valid] = (1.0 - self._alpha) * np.exp(
            -sums[valid] / temperature
        ) + self._alpha * np.exp(-minima[valid] / temperature)
        return float(probabilities.mean())

    def __estimate_high_temperature(
        self,
        initial_temperature: float,
        samples: Sequence[Sequence[float]],
        target_acceptance: float,
    ) -> float:
        if not samples:
            raise MOSAError(
                "At least one calibration sample is required to estimate acceptance!"
            )
        statistics = self.__calibration_sample_statistics(samples)

        def expected(temperature: float) -> float:
            return self.__expected_acceptance_from_statistics(*statistics, temperature)

        if expected(initial_temperature) >= target_acceptance:
            return float(initial_temperature)

        low = float(initial_temperature)
        high = 2.0 * low
        for _ in range(60):
            if not isfinite(high):
                break
            if expected(high) >= target_acceptance:
                break
            low = high
            high *= 2.0
        else:
            raise MOSAError(
                "Unable to bracket a temperature satisfying the target acceptance!"
            )

        if not isfinite(high) or expected(high) < target_acceptance:
            raise MOSAError(
                "Unable to bracket a temperature satisfying the target acceptance!"
            )

        for _ in range(100):
            if (high - low) / high <= 1e-6:
                break
            middle = 0.5 * (low + high)
            if expected(middle) >= target_acceptance:
                high = middle
            else:
                low = middle
        return high

    def __updatearchive(self, x: Solution, f: ObjectiveValues) -> int:
        """
        Appends a solution to the archive if it is not dominated by other existing
        solutions.

        ### Parameters

        `x`: solution.

        `f`: objective values.

        ### Returns

        1, if the archive is updated, or 0, if not.
        """

        archive_len = len(self._archivex)
        f_arr = np.asarray(f, dtype=float)

        if archive_len == 0:
            updated = True
        else:
            archive_arr = self._archivefarr[:archive_len]
            archive_dominates, candidate_dominates = self.__dominance_masks(
                archive_arr, f_arr
            )
            dominated_by_archive = np.any(archive_dominates)

            if dominated_by_archive:
                updated = False
            else:
                dominated_rows = np.flatnonzero(candidate_dominates)

                if archive_len < self._archivesize or dominated_rows.size > 0:
                    updated = True
                else:
                    updated = False

                if updated and dominated_rows.size > 0:
                    removed_solutions = [
                        (
                            self._archivex[int(row)],
                            archive_arr[int(row)].astype(float).tolist(),
                        )
                        for row in dominated_rows
                    ]

                    keep_mask = np.ones(archive_len, dtype=bool)
                    keep_mask[dominated_rows] = False
                    self._archivex = [
                        value for i, value in enumerate(self._archivex) if keep_mask[i]
                    ]
                    kept_count = int(np.count_nonzero(keep_mask))

                    if kept_count > 0:
                        self._archivefarr[:kept_count] = archive_arr[keep_mask]

                    archive_len = kept_count
                    self.__rebuild_archive_lookup()

                    for removed_x, removed_f in removed_solutions:
                        self.__cache_solution(removed_x, removed_f)

        if updated:
            stored_x = self.__serializable_solution(x)
            self.__ensure_archive_capacity(archive_len + 1, len(f_arr))
            self._archivex.append(stored_x)
            self._archivefarr[archive_len] = f_arr
            solution_key = _semantic_key(stored_x)
            if solution_key is not None:
                self._archive_lookup[solution_key] = archive_len
            self.__remove_cached_solution(stored_x)

        return int(updated)

    def __evaluate_solution(
        self, func: ObjectiveFunction, x: Solution
    ) -> ObjectiveValues:
        """Return previously computed objectives or evaluate and cache the solution."""

        if self._xcache:
            stored_x = self.__serializable_solution(x)
            solution_key = _semantic_key(stored_x)
            archive_index = (
                self._archive_lookup.get(solution_key)
                if solution_key is not None
                else self.__solution_index(self._archivex, stored_x)
            )

            if archive_index is not None:
                self._nreused += 1
                return self._archivefarr[archive_index].astype(float).tolist()

            if solution_key is not None:
                cached = self._cache_lookup.get(solution_key)
                if cached is not None:
                    self._nreused += 1
                    return list(cached[1])
            else:
                cache_index = self.__solution_index(self._cache["x"], stored_x)
                if cache_index is not None:
                    self._nreused += 1
                    return list(self._cache["f"][cache_index])

        objective_values = list(func(**x))
        if self._xcache:
            self.__cache_solution(stored_x, objective_values)
        return objective_values

    def __serializable_solution(self, x: Solution) -> Solution:
        """Copy a solution and convert continuous vectors to JSON-compatible lists."""

        stored_x = x.copy()
        for group, state in self._groupstates.items():
            if state.continuous and not state.scalar_output and group in stored_x:
                value = stored_x[group]
                if isinstance(value, np.ndarray):
                    stored_x[group] = value.tolist()

        return stored_x

    @staticmethod
    def __solution_index(solutions: list[Solution], x: Solution) -> int | None:
        """Find a semantically equal solution in a list."""

        for index, solution in enumerate(solutions):
            if Anneal.__solution_values_equal(solution, x):
                return index

        return None

    @staticmethod
    def __solution_values_equal(left: Any, right: Any) -> bool:
        """Compare nested solution values, including unhashable NumPy categories."""

        left_key = _semantic_key(left)
        right_key = _semantic_key(right)

        if left_key is not None and right_key is not None:
            return left_key == right_key

        if isinstance(left, dict) and isinstance(right, dict):
            return left.keys() == right.keys() and all(
                Anneal.__solution_values_equal(left[key], right[key]) for key in left
            )

        if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
            return len(left) == len(right) and all(
                Anneal.__solution_values_equal(left_item, right_item)
                for left_item, right_item in zip(left, right)
            )

        return _values_equal(left, right)

    def __cache_solution(self, x: Solution, f: ObjectiveValues) -> None:
        """Store one unique non-archive solution, evicting the oldest if needed."""

        if not self._xcache:
            return

        solution_key = _semantic_key(x)
        if solution_key is not None:
            if solution_key in self._archive_lookup:
                return
            if solution_key in self._cache_lookup:
                return
        else:
            if self.__solution_index(self._archivex, x) is not None:
                return

            if self.__solution_index(self._cache["x"], x) is not None:
                return

        if len(self._cache["x"]) >= self._xcachesize:
            evicted = self._cache["x"].pop(0)
            self._cache["f"].pop(0)
            evicted_key = _semantic_key(evicted)
            if evicted_key is not None:
                self._cache_lookup.pop(evicted_key, None)

        cached_x = deepcopy(x)
        cached_f = list(f)
        self._cache["x"].append(cached_x)
        self._cache["f"].append(cached_f)
        if solution_key is not None:
            self._cache_lookup[solution_key] = (cached_x, cached_f)

    def __remove_cached_solution(self, x: Solution) -> None:
        """Remove a solution from the cache after it enters the archive."""

        solution_key = _semantic_key(x)
        cache_index: int | None = None
        if solution_key is not None:
            cached = self._cache_lookup.pop(solution_key, None)
            if cached is not None:
                cached_x = cached[0]
                cache_index = next(
                    (
                        index
                        for index, solution in enumerate(self._cache["x"])
                        if solution is cached_x
                    ),
                    None,
                )
        else:
            cache_index = self.__solution_index(self._cache["x"], x)

        if cache_index is not None:
            self._cache["x"].pop(cache_index)
            self._cache["f"].pop(cache_index)

    def __rebuild_archive_lookup(self) -> None:
        """Rebuild the hash index for semantically hashable archive solutions."""

        self._archive_lookup.clear()
        for index, solution in enumerate(self._archivex):
            solution_key = _semantic_key(solution)
            if solution_key is not None:
                self._archive_lookup[solution_key] = index

    def __rebuild_cache_lookup(self) -> None:
        """Rebuild the hash index for semantically hashable cached solutions."""

        self._cache_lookup.clear()
        for solution, objective_values in zip(self._cache["x"], self._cache["f"]):
            solution_key = _semantic_key(solution)
            if solution_key is not None:
                self._cache_lookup[solution_key] = (solution, objective_values)

    @staticmethod
    def __dominance_masks(
        archive_arr: np.ndarray, f_arr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compare archive objectives with one candidate in compiled code."""

        return _dominance_masks_kernel(archive_arr, f_arr)

    @staticmethod
    def __non_dominated_mask(f_arr: np.ndarray) -> np.ndarray:
        """Return a mask for Pareto-optimal rows in the compiled kernel."""

        return _non_dominated_mask_kernel(f_arr)

    @staticmethod
    def __write_json_atomic(data: Any, destination: str) -> None:
        """Write compact JSON while retaining one recoverable generation."""

        target = os.path.abspath(destination)
        temporary = f"{target}.tmp"
        backup = f"{target}.bak"

        try:
            encoded = json.dumps(data, separators=(",", ":"))

            with open(temporary, "w", encoding="utf-8", newline="\n") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())

            if os.path.exists(target):
                os.replace(target, backup)

            os.replace(temporary, target)
        except Exception:
            if os.path.exists(temporary):
                os.remove(temporary)

            raise

    @staticmethod
    def __remove_json_backup(destination: str) -> None:
        """Remove the recoverable generation after successful optimization."""

        backup = f"{os.path.abspath(destination)}.bak"

        try:
            os.remove(backup)
        except FileNotFoundError:
            pass

    def __load_archive_file(self, archive_file: str) -> bool:
        """Load the primary archive or its last complete backup."""

        for candidate in (archive_file, f"{archive_file}.bak"):
            try:
                with open(candidate, "r", encoding="utf-8") as stream:
                    archive = json.load(stream)

                if not isinstance(archive, dict) or not {
                    "x",
                    "f",
                }.issubset(archive):
                    raise MOSAError("Archive does not contain 'x' and 'f'!")

                archive = self.__checkarchive(archive)
                self.__set_archive_data(archive["x"], archive["f"])
            except (FileNotFoundError, OSError, TypeError, ValueError, MOSAError):
                continue

            if candidate != archive_file:
                self.__log(f"Recovered archive from backup file {candidate}.")

            return True

        return False

    @staticmethod
    def __restore_archive_group_state(
        group: str, state: _GroupState, distinct: bool
    ) -> None:
        """Validate an archived solution and rebuild its available population."""

        if state.solution.size == 0:
            raise MOSAError(f"Archived solution group '{group}' is empty!")

        if state.solution.ndim != 1:
            raise MOSAError(
                f"Archived solution group '{group}' has an incompatible format!"
            )

        if state.continuous:
            lower = min(float(state.population[0]), float(state.population[1]))
            upper = max(float(state.population[0]), float(state.population[1]))

            if np.any(state.solution < lower) or np.any(state.solution > upper):
                raise MOSAError(
                    f"Archived solution group '{group}' is outside its boundaries!"
                )

            return

        available = state.population.copy()

        for solution_index, selected in enumerate(state.solution):
            match_index = None

            for population_index, candidate in enumerate(available):
                if state.equal(selected, candidate):
                    match_index = population_index
                    break

            if match_index is None:
                raise MOSAError(
                    f"Archived solution group '{group}' is incompatible with its "
                    "configured population!"
                )

            state.solution[solution_index] = available[match_index]

            if distinct:
                available = np.delete(available, match_index)

        if distinct:
            state.population = available

    def __checkarchive(self, xset: Archive | None = None) -> Archive:
        """
        Performs checks on the archive.

        ### Parameters

        `xset`: full or reduced solution archive.

        ### Returns

        Solution archive.
        """

        if not xset:
            return self.__archive_dict()

        if not ("x" in xset and "f" in xset):
            raise MOSAError("'x' and 'f' must be present in the archive!")

        if not (isinstance(xset["x"], list) and isinstance(xset["f"], list)):
            raise MOSAError("'x' and 'f' must be Python lists!")

        if len(xset["x"]) == 0:
            raise MOSAError("Archive is empty!")

        if len(xset["x"]) != len(xset["f"]):
            raise MOSAError("'x' and 'f' must have the same number of elements!")

        return xset

    def __archive_dict(self) -> Archive:
        """@private"""

        return {
            "x": self._archivex.copy(),
            "f": self._archivefarr[: len(self._archivex)].astype(float).tolist(),
        }

    def __set_archive_data(
        self, x_values: list[Solution], f_values: list[ObjectiveValues]
    ) -> None:
        """@private"""

        self._archivex = list(x_values)
        self.__rebuild_archive_lookup()

        if len(f_values) == 0:
            self._archivefarr = np.empty((0, 0), dtype=float)
            self._archivefcap = 0
        else:
            archive_f_arr = np.asarray(f_values, dtype=float)

            if archive_f_arr.ndim == 1:
                archive_f_arr = archive_f_arr.reshape(1, -1)

            self._archivefarr = archive_f_arr.copy()
            self._archivefcap = self._archivefarr.shape[0]

        for solution in self._archivex:
            self.__remove_cached_solution(solution)

    def __ensure_archive_capacity(self, rows: int, nf: int) -> None:
        """@private"""

        if self._archivefcap >= rows and self._archivefarr.shape[1] == nf:
            return

        if self._archivefcap == 0 or self._archivefarr.shape[1] != nf:
            new_capacity = max(rows, 1)
            new_archive_f_arr = np.empty((new_capacity, nf), dtype=float)
        else:
            new_capacity = max(rows, self._archivefcap * 2)
            new_archive_f_arr = np.empty((new_capacity, nf), dtype=float)
            active_rows = len(self._archivex)

            if active_rows > 0:
                new_archive_f_arr[:active_rows] = self._archivefarr[:active_rows]

        self._archivefarr = new_archive_f_arr
        self._archivefcap = new_capacity

    @property
    def seed(self) -> int | None:
        """
        Seed used by this Anneal instance's random number generator.

        If `None` (the default), a seed is drawn from OS entropy and written to
        the log file. With parallel runs, the seeds of the runs are spawned from
        it. Subsequent calls to `evolve` continue the random stream(s) from
        where the previous call stopped.
        """

        return self._seed

    @seed.setter
    def seed(self, val: int | None) -> None:
        if val is None or (
            isinstance(val, (int, np.integer)) and not isinstance(val, bool)
        ):
            self._seed = None if val is None else int(val)
            self._rngseed = self.__new_rng_seed(self._seed)
            self._rng = np.random.default_rng(self._rngseed)
            self._parallelrngs = None
        else:
            raise MOSAError("Seed must be an integer or None!")

    @property
    def population(self) -> Population:
        """
        Population where each group represents the data that can be used to achieve
        an optimized solution to the problem.
        """

        return self._population

    @population.setter
    def population(self, val: Population) -> None:
        if isinstance(val, dict) and val:
            self._population = val
        else:
            raise MOSAError("Population must be a non-empty dictionary!")

    @property
    def archive(self) -> Archive:
        """
        Solution archive.

        > [!WARNING]
        > The archive should not be changed manually.
        """

        return self.__archive_dict()

    @archive.setter
    def archive(self, val: Archive) -> None:
        if isinstance(val, dict) and val:
            if not ("x" in val.keys() and "f" in val.keys()):
                raise MOSAError("'x' and 'f' must be present in the archive!")
            else:
                if not (isinstance(val["x"], list) and isinstance(val["f"], list)):
                    raise MOSAError("'x' and 'f' must be Python lists!")
        else:
            raise MOSAError("The archive must be a non-empty dictionary!")

        self.__set_archive_data(val["x"], val["f"])

    @property
    def restart(self) -> bool:
        """
        Restarts from the last retained solution when an archive is available.

        The configured population rebuilds the available search space.

        The default is `True`.
        """

        return self._restart

    @restart.setter
    def restart(self, val: bool) -> None:
        if isinstance(val, bool):
            self._restart = val
        else:
            raise MOSAError("Restart must be a boolean!")

    @property
    def objective_weights(self) -> ObjectiveWeightValues:
        """
        Divisor scales for objective changes in the acceptance probability.

        The default is [], which means the same weight (1.0) for all objectives.
        Automatic high-temperature calibration replaces configured values with
        weights relative to the first objective's estimated temperature.
        """

        return self._weight

    @objective_weights.setter
    def objective_weights(self, val: ObjectiveWeightValues) -> None:
        if isinstance(val, list):
            self._weight = val
        else:
            raise MOSAError("The weights must be provided in a list!")

    @property
    def initial_temperature(self) -> float | None:
        """
        Initial temperature.

        The default is `None`, which enables automatic high-temperature
        calibration. The automatic value is the temperature estimated for the
        first objective. Explicitly assigning this property takes precedence
        over automatic calibration, even when `auto_high_temperature` is `True`.
        """

        return self._initemp

    @initial_temperature.setter
    def initial_temperature(self, val: Number) -> None:
        if isinstance(val, (int, float)) and val > 0.0:
            self._initemp = float(val)
            self._initempset = True
        else:
            raise MOSAError("Initial temperature must be a number greater than zero!")

    @property
    def auto_high_temperature(self) -> bool:
        """
        Enables automatic calibration of the high-temperature stage.

        The default is `True` because `initial_temperature` defaults to `None`.
        When enabled and `initial_temperature` has not been explicitly assigned,
        a temperature is estimated separately for each objective from consecutive
        valid random evaluations. The first objective's estimate starts the
        schedule, and the estimates relative to it become objective weights. A
        later stage may raise the remaining schedule to meet the acceptance target.

        If `initial_temperature` has been explicitly assigned by the user, setting
        this property to `True` is ignored.
        """

        return self._autohightemp

    @auto_high_temperature.setter
    def auto_high_temperature(self, val: bool) -> None:
        if isinstance(val, bool):
            self._autohightemp = val or self._initemp is None
        else:
            raise MOSAError("Automatic high-temperature calibration must be a boolean!")

    @property
    def number_of_runs_high_temperature_estimate(self) -> int:
        """
        Number of random objective evaluations used to estimate the initial
        high temperature.

        The default is 100.
        """

        return self._nhightempsearch

    @number_of_runs_high_temperature_estimate.setter
    def number_of_runs_high_temperature_estimate(self, val: int) -> None:
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            self._nhightempsearch = val
        else:
            raise MOSAError(
                "Number of runs for high-temperature estimation must be an "
                "integer greater than zero!"
            )

    @property
    def high_temperature_acceptance_threshold(self) -> float:
        """
        Target expected mean MOSA acceptance probability during automatic
        high-temperature calibration.

        The default is 0.8 and the valid range is strictly between zero and one.
        """

        return self._hightempaccthresh

    @high_temperature_acceptance_threshold.setter
    def high_temperature_acceptance_threshold(self, val: Number) -> None:
        valid = isinstance(val, Real) and not isinstance(val, bool)
        if valid:
            value = float(val)
            valid = isfinite(value) and 0.0 < value < 1.0
        if not valid:
            raise MOSAError(
                "High-temperature acceptance threshold must be a finite number "
                "greater than zero and less than one!"
            )
        self._hightempaccthresh = value

    @property
    def temperature_decrease_factor(self) -> float:
        """
        Decrease factor of the temperature.

        The default is 0.9.
        """

        return self._decrease

    @temperature_decrease_factor.setter
    def temperature_decrease_factor(self, val: float) -> None:
        if isinstance(val, float) and val > 0.0 and val < 1.0:
            self._decrease = val
        else:
            raise MOSAError(
                "Decrease factor must be a number greater than zero and less than one!"
            )

    @property
    def number_of_temperatures(self) -> int:
        """
        Number of temperatures.

        The default is 10.
        """

        return self._ntemp

    @number_of_temperatures.setter
    def number_of_temperatures(self, val: int) -> None:
        if isinstance(val, int) and val > 0:
            self._ntemp = val
        else:
            raise MOSAError(
                "Number of annealing temperatures must be an integer greater than zero!"
            )

    @property
    def number_of_iterations(self) -> int:
        """
        Number of Monte Carlo iterations per temperature.

        The default is 1,000.
        """

        return self._niter

    @number_of_iterations.setter
    def number_of_iterations(self, val: int) -> None:
        if isinstance(val, int) and val > 0:
            self._niter = val
        else:
            raise MOSAError(
                "Number of iterations must be an integer greater than zero!"
            )

    @property
    def archive_size(self) -> int:
        """
        Maximum number of solutions in the archive.

        The default is 1,000.
        """

        return self._archivesize

    @archive_size.setter
    def archive_size(self, val: int) -> None:
        if isinstance(val, int) and val > 0:
            self._archivesize = val
        else:
            raise MOSAError("The archive size must be an integer greater than zero!")

    @property
    def solution_cache(self) -> bool:
        """
        Enable the solution cache.

        The cache should ideally be enabled only for objective functions that are
        very computationally expensive. The default is `False`.
        """

        return self._xcache

    @solution_cache.setter
    def solution_cache(self, val: bool) -> None:
        if isinstance(val, bool):
            self._xcache = val
        else:
            raise MOSAError("Solution cache must be a boolean!")

    @property
    def solution_cache_size(self) -> int:
        """
        Maximum number of solutions in the solution cache.

        The default is 10,000.
        """

        return self._xcachesize

    @solution_cache_size.setter
    def solution_cache_size(self, val: int) -> None:
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            self._xcachesize = val
            overflow = len(self._cache["x"]) - val

            if overflow > 0:
                del self._cache["x"][:overflow]
                del self._cache["f"][:overflow]
                self.__rebuild_cache_lookup()
        else:
            raise MOSAError(
                "The solution cache size must be an integer greater than zero!"
            )

    @property
    def archive_file(self) -> str:
        """
        Name of the archive file.

        The default is 'archive.json'.
        """

        return self._archivefile

    @archive_file.setter
    def archive_file(self, val: str) -> None:
        if isinstance(val, str) and len(val.strip()) > 0:
            self._archivefile = val.strip()
        else:
            raise MOSAError("A file name must be provided!")

    @property
    def archive_save_interval(self) -> int:
        """
        Number of completed temperatures between automatic archive writes.

        The default is 10. Set it to 0 to write only when evolution finishes.
        Positive intervals also persist after the first completed temperature.
        The archive is written only when it has changed since the previous save.
        """

        return self._archivesaveint

    @archive_save_interval.setter
    def archive_save_interval(self, val: int) -> None:
        if isinstance(val, int) and val >= 0:
            self._archivesaveint = val
        else:
            raise MOSAError("Archive save interval must be a non-negative integer!")

    @property
    def maximum_archive_rejections(self) -> int:
        """
        Maximum number of consecutive times a solution insertion into the archive
        can be rejected.

        The default is 1,000.
        """

        return self._maxarchivereject

    @maximum_archive_rejections.setter
    def maximum_archive_rejections(self, val: int) -> None:
        if isinstance(val, int) and val > 0:
            self._maxarchivereject = val
        else:
            raise MOSAError(
                "Maximum archive rejections must be an integer greater than zero!"
            )

    @property
    def alpha(self) -> float:
        """
        Alpha parameter.

        The default is 0.0.
        """

        return self._alpha

    @alpha.setter
    def alpha(self, val: float) -> None:
        if isinstance(val, float) and val >= 0.0 and val <= 1.0:
            self._alpha = val
        else:
            raise MOSAError("Alpha must be a number between zero and one!")

    @property
    def number_of_elements(self) -> dict[str, int]:
        """
        Number of elements for each group in the solution.

        The default is {}, which means one element for all groups in the solutions.
        """

        return self._xnel

    @number_of_elements.setter
    def number_of_elements(self, val: dict[str, int]) -> None:
        if isinstance(val, dict):
            for key, value in val.items():
                if isinstance(value, int) and value > 0:
                    self._xnel[key] = value
                else:
                    raise MOSAError(
                        f"Group '{key}' must be an integer greater than zero!"
                    )
        else:
            raise MOSAError("Number of elements must be provided as a dictionary!")

    @property
    def maximum_number_of_elements(self) -> dict[str, int]:
        """
        Maximum number of elements for each group in the solution, if the number of elements
        is variable.

        The default is {}, which means an unlimited number of elements.
        """

        return self._maxnel

    @maximum_number_of_elements.setter
    def maximum_number_of_elements(self, val: dict[str, int]) -> None:
        if isinstance(val, dict):
            for key, value in val.items():
                if isinstance(value, int) and value >= 2:
                    self._maxnel[key] = value
                else:
                    raise MOSAError(
                        f"Group '{key}' must be an integer greater than or equal to 2!"
                    )
        else:
            raise MOSAError(
                "Maximum number of elements must be provided as a dictionary!"
            )

    @property
    def distinct_elements(self) -> dict[str, bool]:
        """
        Determines that an element cannot be repeated in a group in the solution.

        The default is {}, which means that repetitions are allowed.
        """

        return self._xdistinct

    @distinct_elements.setter
    def distinct_elements(self, val: dict[str, bool]) -> None:
        if isinstance(val, dict):
            for key, value in val.items():
                if isinstance(value, bool):
                    self._xdistinct[key] = value
                else:
                    raise MOSAError(f"Group '{key}' must be a boolean!")
        else:
            raise MOSAError(
                "Whether or not to repeat elements in the group in the solution must be provided as a dictionary!"
            )

    @property
    def adaptative_mc_step(self) -> bool:
        """
        Whether Corana's adaptative maximum step-length algorithm is enabled.

        The default is `False`. Only continuous groups without a configured step
        increment are affected.
        """

        return self._adaptxstep

    @adaptative_mc_step.setter
    def adaptative_mc_step(self, val: bool) -> None:
        if isinstance(val, bool):
            self._adaptxstep = val
        else:
            raise MOSAError("Corana usage must be a boolean!")

    @property
    def adaptative_selection(self) -> bool:
        """
        Enable adaptative selection of solution groups.

        When enabled, accepted moves assign each selected group a reward equal
        to the mean normalized variation across all objectives. At the end of
        each temperature, an exponential moving average of these rewards is
        converted into selection probabilities using a Boltzmann distribution.
        Every group retains a minimum selection probability of 1% whenever that
        floor is feasible.

        The default is `False`.
        """

        return self._adaptsel

    @adaptative_selection.setter
    def adaptative_selection(self, val: bool) -> None:
        if isinstance(val, bool):
            self._adaptsel = val
        else:
            raise MOSAError("Adaptative group selection usage must be a boolean!")

    @property
    def mc_step_size(self) -> dict[str, Number]:
        """
        Monte Carlo maximum step size for each group in the solution.

        The default is {}, which means one tenth of the boundary range for a
        continuous search space and half the number of elements in a population
        group for a discrete search space. Continuous step sizes are limited to
        values ​​between one-thousandth and half the amplitude of the boundary interval.
        """

        return self._xstep

    @mc_step_size.setter
    def mc_step_size(self, val: dict[str, Number]) -> None:
        if isinstance(val, dict):
            for key, value in val.items():
                if isinstance(value, (int, float)):
                    self._xstep[key] = value
                else:
                    raise MOSAError(f"Group '{key}' must be a number!")
        else:
            raise MOSAError("Monte Carlo step sizes must be provided as a dictionary!")

    @property
    def mc_step_increment(self) -> dict[str, Number]:
        """
        Increment used to discretize continuous solution changes.

        The default is {}, which samples each continuous change uniformly between
        the negative and positive Monte Carlo maximum step size.
        """

        return self._xincrement

    @mc_step_increment.setter
    def mc_step_increment(self, val: dict[str, Number]) -> None:
        if isinstance(val, dict):
            for key, value in val.items():
                if (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and isfinite(value)
                    and value > 0.0
                ):
                    self._xincrement[key] = value
                else:
                    raise MOSAError(
                        f"Step increment for group '{key}' must be a positive number!"
                    )
        else:
            raise MOSAError("Step increments must be provided as a dictionary!")

    @property
    def change_value_move(self) -> dict[str, Number]:
        """
        Weight (non-normalized probability) to select a trial move where the value
        of a randomly selected element in a group in the solution will be modified
        as follows:

        - Discrete search space: values between the solution and the population
        are exchanged.

        - Continuous search space: the value of the solution element is randomly
        incremented/decremented.

        The default is {}, which means the weight to select this trial move is
        equal to 1.0.
        """

        return self._changemove

    @change_value_move.setter
    def change_value_move(self, val: dict[str, Number]) -> None:
        if isinstance(val, dict):
            for key, value in val.items():
                if isinstance(value, (float, int)) and value >= 0.0:
                    self._changemove[key] = value
                else:
                    raise MOSAError(f"Group '{key}' must be a positive number!")
        else:
            raise MOSAError("Weights of trial moves must be provided as a dictionary!")

    @property
    def insert_or_delete_move(self) -> dict[str, Number]:
        """
        Weight (non-normalized probability) to select a trial move where an element
        will be inserted into or deleted from a group in the solution.

        The default is {}, which means this trial move is not allowed, i.e., the
        weight is equal to zero.
        """

        return self._insordelmove

    @insert_or_delete_move.setter
    def insert_or_delete_move(self, val: dict[str, Number]) -> None:
        if isinstance(val, dict):
            for key, value in val.items():
                if isinstance(value, (float, int)) and value >= 0.0:
                    self._insordelmove[key] = value
                else:
                    raise MOSAError(f"Group '{key}' must be a positive number!")
        else:
            raise MOSAError("Weights of trial moves must be provided as a dictionary!")

    @property
    def swap_move(self) -> dict[str, Number]:
        """
        Weight (non-normalized probability) to select a trial move where elements
        will be swaped in the solution.

        The default is {}, which means this trial move is not allowed, i.e., the
        weight is equal to zero.
        """

        return self._swapmove

    @swap_move.setter
    def swap_move(self, val: dict[str, Number]) -> None:
        if isinstance(val, dict):
            for key, value in val.items():
                if isinstance(value, (float, int)) and value >= 0.0:
                    self._swapmove[key] = value
                else:
                    raise MOSAError(f"Group '{key}' must be a positive number!")
        else:
            raise MOSAError("Weights of trial moves must be provided as a dictionary!")

    @property
    def sort_elements(self) -> dict[str, bool]:
        """
        Elements in a group in the solution will be sorted in ascending order.

        The default is {}, which means no sorting at all.
        """

        return self._xsort

    @sort_elements.setter
    def sort_elements(self, val: dict[str, bool]) -> None:
        if isinstance(val, dict):
            for key, value in val.items():
                if isinstance(value, bool):
                    self._xsort[key] = value
                else:
                    raise MOSAError(f"Group '{key}' must be a boolean!")
        else:
            raise MOSAError("Sort group elements must be provided as a dictionary!")

    @property
    def group_selection_weights(self) -> dict[str, Number]:
        """
        Selection weight for each group in the solution in a Monte Carlo iteration.

        The default value is {}, which means that all groups have the same selection
        weight, i.e., the same probability of being selected. When
        `adaptative_selection` is enabled, configured weights are used as initial
        probabilities and this dictionary is updated after every temperature.
        """

        return self._xselweight

    @group_selection_weights.setter
    def group_selection_weights(self, val: dict[str, Number]) -> None:
        if isinstance(val, dict):
            for key, value in val.items():
                if isinstance(value, (int, float)):
                    self._xselweight[key] = value
                else:
                    raise MOSAError(f"Group '{key}' must be a number!")
        else:
            raise MOSAError("Group selection weights must be provided as a dictionary!")

    @property
    def group_selection_alpha(self) -> float:
        """
        EMA smoothing factor used by adaptative group selection.

        The value must be between zero and one. Higher values give more
        importance to recent accepted moves. The default is 0.2.
        """

        return self._xselalpha

    @group_selection_alpha.setter
    def group_selection_alpha(self, val: Number) -> None:
        if (
            isinstance(val, (int, float))
            and not isinstance(val, bool)
            and isfinite(val)
            and 0.0 <= val <= 1.0
        ):
            self._xselalpha = float(val)
        else:
            raise MOSAError(
                "Group selection alpha must be a number between zero and one!"
            )

    @property
    def track_optimization_progress(self) -> bool:
        """
        Tracks the optimization progress by saving the accepted objetive values
        into a Python list.

        The default is `False`.
        """

        return self._trackoptprogress

    @track_optimization_progress.setter
    def track_optimization_progress(self, val: bool) -> None:
        if isinstance(val, bool):
            self._trackoptprogress = val
        else:
            raise MOSAError("Tracking or not optimization progress must be a boolean!")

    @property
    def number_of_parallel_runs(self) -> int:
        """
        Number of independent optimization runs performed in parallel by
        `evolve()`.

        Each run starts from a different seed, spawned from `seed`, and saves
        its own archive in a file named after `archive_file` with the suffix
        '_run<i>' (e.g., 'archive_run1.json'). At the end, the archives are
        merged, dominated solutions are removed, and the result is stored in
        the main archive and saved in `archive_file`.

        Runs are performed in separate processes when the objective function
        can be sent to them, which requires it to be defined at module level in
        an importable module (scripts using the 'spawn' start method must also
        protect the entry point with `if __name__ == "__main__":`). Otherwise,
        for example with lambdas, nested functions, or functions defined in a
        Jupyter notebook on Windows or macOS, the runs are performed in threads
        and a warning is issued.

        The default is 1, meaning a single, sequential run.
        """

        return self._nparallel

    @number_of_parallel_runs.setter
    def number_of_parallel_runs(self, val: int) -> None:
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            self._nparallel = val
        else:
            raise MOSAError(
                "Number of parallel runs must be an integer greater than zero!"
            )

    @property
    def accepted_objective_values(self) -> list[Number | ObjectiveValues]:
        """
        Accepted objective values over Monte Carlo iterations.

        With parallel runs, the values of each run are appended in run order.
        """

        return self._f
