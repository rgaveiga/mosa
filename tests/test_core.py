"""Regression tests that reproduce the example notebook optimizations."""

from math import pi, sqrt

import pytest
from numpy import arange, asarray, cos, ndarray, random

import mosa


@pytest.fixture(autouse=True)
def isolate_optimizer_files(tmp_path, monkeypatch):
    """Keep optimizer persistence isolated from the working tree."""

    monkeypatch.chdir(tmp_path)


def test_alloy_optimization_topsis_result() -> None:
    """The alloy final TOPSIS selection remains stable for fixed seeds."""

    random.seed(0)
    component = asarray(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
    k = arange(component.shape[0]) + 1
    x = 0.5 * k + 12.6 + random.uniform(0.0, 5.0, component.shape[0])
    cost = random.uniform(5.0, 500.0, component.shape[0])

    def fobj(Component: list, Concentration: float) -> tuple:
        first, second = Component
        x1 = float(x[component == first][0])
        cost1 = float(cost[component == first][0])
        x2 = float(x[component == second][0])
        cost2 = float(cost[component == second][0])

        concentration_x = x1 * (1.0 - Concentration) + x2 * Concentration
        concentration_cost = cost1 * (1.0 - Concentration) + cost2 * Concentration

        return -concentration_x, concentration_cost

    optimizer = mosa.Anneal()
    optimizer.set_population(Component=component.tolist(), Concentration=(0.0, 0.1))
    optimizer.initial_temperature = 1.0
    optimizer.number_of_temperatures = 100
    optimizer.number_of_iterations = 200
    optimizer.objective_weights = [
        x.max() - x.min(),
        cost.max() - cost.min(),
    ]
    optimizer.archive_size = 1000
    optimizer.maximum_archive_rejections = 1000
    optimizer.set_opt_param("number_of_elements", Component=2, Concentration=1)
    optimizer.set_opt_param("group_selection_weights", Component=1.0, Concentration=4.0)
    optimizer.set_opt_param("distinct_elements", Component=True)
    optimizer.set_opt_param("change_value_move", Component=1.0, Concentration=1.0)
    optimizer.set_opt_param("swap_move", Component=1.0)
    optimizer.set_opt_param("mc_step_size", Concentration=0.05)
    optimizer.adaptative_selection = True
    optimizer.verbose = True
    optimizer.restart = False

    archives = []
    for seed in (1, 2, 3):
        optimizer.seed = seed
        optimizer.archive_file = f"archive{seed}.json"
        optimizer.evolve(fobj)
        archives.append(optimizer.copyx())

    merged = optimizer.mergex(archives)
    trimmed = optimizer.trimx(xset=merged, thresholds=(-27.0, None))
    result = optimizer.bestx(xset=trimmed)

    assert result["x"][0]["Component"] == ["V", "R"]
    assert result["x"][0]["Concentration"] == pytest.approx(0.09969653925129661)
    assert result["f"][0] == pytest.approx([-27.413079612319205, 65.42814621291662])


def test_rastrigin_last_solution() -> None:
    """The final Rastrigin solution remains stable for a fixed seed."""

    def fobj(X: ndarray) -> tuple:
        f = 20.0 + (X**2).sum() - 10.0 * cos(2.0 * pi * X).sum()
        return (f,)

    optimizer = mosa.Anneal()
    optimizer.seed = 0
    optimizer.set_population(X=(-5.12, 5.12))
    optimizer.archive_size = 100
    optimizer.maximum_archive_rejections = 10000
    optimizer.initial_temperature = 10.0
    optimizer.number_of_iterations = 100
    optimizer.number_of_temperatures = 100
    optimizer.temperature_decrease_factor = 0.9
    optimizer.set_group_params(
        "X", number_of_elements=2, mc_step_size=1.0, mc_step_increment=0.0001
    )
    optimizer.evolve(fobj)

    result = optimizer.copyx()

    assert result["x"][0]["X"] == pytest.approx(
        [-0.00021232182828601065, 0.0016159489420519701]
    )
    assert result["f"][0] == pytest.approx([0.0005269986673788196])


def test_rosenbrock_last_solution() -> None:
    """The final Rosenbrock solution remains stable for a fixed seed."""

    def fobj(X: ndarray) -> tuple:
        f = 100 * ((X[1:] - X[:-1] ** 2) ** 2 + (1 - X[:-1]) ** 2).sum()
        return (f,)

    optimizer = mosa.Anneal()
    optimizer.seed = 0
    optimizer.set_population(X=(-100, 100))
    optimizer.archive_size = 100
    optimizer.maximum_archive_rejections = 10000
    optimizer.initial_temperature = 100.0
    optimizer.number_of_iterations = 100
    optimizer.number_of_temperatures = 1000
    optimizer.temperature_decrease_factor = 0.9
    optimizer.adaptative_mc_step = True
    optimizer.set_group_params("X", number_of_elements=3, mc_step_size=1.0)
    optimizer.evolve(fobj)

    result = optimizer.copyx()

    assert result["x"][0]["X"] == pytest.approx(
        [0.9998881231956791, 0.9997580776891245, 0.9995238414974086]
    )
    assert result["f"][0] == pytest.approx([7.143156072734464e-06])


def test_thief_in_the_treasure_room_topsis_result() -> None:
    """The treasure-room final TOPSIS selection remains stable for a fixed seed."""

    random.seed(0)
    weight = random.uniform(0.5, 5.0, 1000)
    weight.sort()
    value = weight * random.uniform(100.0, 300.0, 1000)

    def fobj(Items):
        return -sum(value[Items]), sum(weight[Items])

    optimizer = mosa.Anneal()
    optimizer.seed = 0
    optimizer.set_population(Items=list(range(1000)))
    optimizer.initial_temperature = 1.0
    optimizer.number_of_temperatures = 100
    optimizer.number_of_iterations = 2000
    optimizer.objective_weights = [
        value.max() - value.min(),
        weight.max() - weight.min(),
    ]
    optimizer.archive_size = 1000
    optimizer.maximum_archive_rejections = 1000
    optimizer.verbose = True
    optimizer.set_opt_param("distinct_elements", Items=True)
    optimizer.set_opt_param("sort_elements", Items=True)
    optimizer.set_opt_param("mc_step_size", Items=50)
    optimizer.set_opt_param("change_value_move", Items=0.7)
    optimizer.set_opt_param("insert_or_delete_move", Items=0.3)
    optimizer.set_opt_param("number_of_elements", Items=5)
    optimizer.set_opt_param("maximum_number_of_elements", Items=20)
    optimizer.solution_cache = True
    optimizer.evolve(fobj)

    trimmed = optimizer.trimx(thresholds=(None, 20))
    result = optimizer.bestx(xset=trimmed, weights=(1.0, 0.25))

    assert result["x"][0]["Items"] == [291, 325, 584, 588, 717, 782]
    assert result["f"][0] == pytest.approx([-5050.492367997386, 17.621969424183657])


def test_travelling_salesman_last_solution() -> None:
    """The final Fruitland route and its objective remain stable for a fixed seed."""

    random.seed(0)
    list_of_cities = [
        "Apple City",
        "Banana City",
        "Strawberry City",
        "BlueBerry City",
        "Pineapple City",
        "Blackberry City",
        "Kiwi City",
        "Cherry City",
        "Star Fruit City",
        "Passion Fruit City",
        "Avocado City",
        "Pomegranate City",
        "Orange City",
        "Lemon City",
        "Tangerine City",
        "Pear City",
        "Tomato City",
    ]
    cities = {"Airport": (0.0, 0.0)}
    for city in list_of_cities:
        cities[city] = (random.uniform(0.0, 20.0), random.uniform(0.0, 20.0))

    def fobj(Stops: list) -> tuple:
        coords1 = cities["Airport"]
        coords2 = cities[Stops[0]]
        total_dist = sqrt(
            (coords2[0] - coords1[0]) ** 2 + (coords2[1] - coords1[1]) ** 2
        )

        for i in range(1, len(Stops)):
            coords1 = cities[Stops[i - 1]]
            coords2 = cities[Stops[i]]
            total_dist += sqrt(
                (coords2[0] - coords1[0]) ** 2 + (coords2[1] - coords1[1]) ** 2
            )

        coords1 = cities[Stops[-1]]
        coords2 = cities["Airport"]
        total_dist += sqrt(
            (coords2[0] - coords1[0]) ** 2 + (coords2[1] - coords1[1]) ** 2
        )
        return (total_dist,)

    optimizer = mosa.Anneal()
    optimizer.seed = 0
    optimizer.set_population(Stops=list_of_cities)
    optimizer.initial_temperature = 10.0
    optimizer.number_of_temperatures = 100
    optimizer.number_of_iterations = 1000
    optimizer.archive_size = 100
    optimizer.maximum_archive_rejections = 50000
    optimizer.set_group_params(
        "Stops",
        number_of_elements=len(list_of_cities),
        distinct_elements=True,
        change_value_move=0.0,
        swap_move=1.0,
    )
    optimizer.evolve(fobj)

    result = optimizer.copyx()

    assert result["x"][0]["Stops"] == [
        "Tomato City",
        "Strawberry City",
        "Apple City",
        "Pomegranate City",
        "Pear City",
        "Orange City",
        "Star Fruit City",
        "Lemon City",
        "BlueBerry City",
        "Kiwi City",
        "Passion Fruit City",
        "Avocado City",
        "Pineapple City",
        "Blackberry City",
        "Banana City",
        "Tangerine City",
        "Cherry City",
    ]
    assert result["f"][0] == pytest.approx([87.21490402249134])
