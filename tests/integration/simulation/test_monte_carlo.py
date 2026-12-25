# pylint: disable=unused-argument
import json
import os
import warnings
from unittest.mock import patch

import matplotlib as plt
import numpy as np
import pytest

from rocketpy.rocket.components import Components
from rocketpy.simulation import MonteCarlo

plt.rcParams.update({"figure.max_open_warning": 0})


def _post_test_file_cleanup():
    """Clean monte carlo files after test session if they exist."""
    files_to_cleanup = [
        "monte_carlo_class_example.kml",
        "test_histogram_apogee.png",
        "test_multi_apogee.png",
        "test_multi_x_impact.png",
    ]
    for filepath in files_to_cleanup:
        if os.path.exists(filepath):
            os.remove(filepath)


@pytest.mark.slow
@pytest.mark.parametrize("parallel", [False, True])
def test_monte_carlo_simulate(monte_carlo_calisto, parallel):
    """Tests the simulate method of the MonteCarlo class.

    Parameters
    ----------
    monte_carlo_calisto : MonteCarlo
        The MonteCarlo object, this is a pytest fixture.
    """
    try:
        # NOTE: this is really slow, it runs 10 flight simulations
        monte_carlo_calisto.simulate(
            number_of_simulations=10, append=False, parallel=parallel
        )

        assert monte_carlo_calisto.num_of_loaded_sims == 10
        assert monte_carlo_calisto.number_of_simulations == 10
        assert str(monte_carlo_calisto.filename.name) == "monte_carlo_test"
        assert str(monte_carlo_calisto.error_file.name) == "monte_carlo_test.errors.txt"
        assert (
            str(monte_carlo_calisto.output_file.name) == "monte_carlo_test.outputs.txt"
        )
        assert np.isclose(
            monte_carlo_calisto.processed_results["apogee"][0], 4711, rtol=0.2
        )
        assert np.isclose(
            monte_carlo_calisto.processed_results["impact_velocity"][0],
            -5.234,
            rtol=0.2,
        )
    finally:
        _post_test_file_cleanup()


def test_monte_carlo_set_inputs_log(monte_carlo_calisto):
    """Tests the set_inputs_log method of the MonteCarlo class.

    Parameters
    ----------
    monte_carlo_calisto : MonteCarlo
        The MonteCarlo object, this is a pytest fixture.
    """
    try:
        monte_carlo_calisto.input_file = "tests/fixtures/monte_carlo/example.inputs.txt"
        monte_carlo_calisto.set_inputs_log()
        assert len(monte_carlo_calisto.inputs_log) == 100
        assert all(isinstance(item, dict) for item in monte_carlo_calisto.inputs_log)
        assert all(
            "gravity" in item and "elevation" in item
            for item in monte_carlo_calisto.inputs_log
        )
    finally:
        _post_test_file_cleanup()


def test_monte_carlo_set_outputs_log(monte_carlo_calisto):
    """Tests the set_outputs_log method of the MonteCarlo class.

    Parameters
    ----------
    monte_carlo_calisto : MonteCarlo
        The MonteCarlo object, this is a pytest fixture.
    """
    try:
        monte_carlo_calisto.output_file = (
            "tests/fixtures/monte_carlo/example.outputs.txt"
        )
        monte_carlo_calisto.set_outputs_log()
        assert len(monte_carlo_calisto.outputs_log) == 100
        assert all(isinstance(item, dict) for item in monte_carlo_calisto.outputs_log)
        assert all(
            "apogee" in item and "impact_velocity" in item
            for item in monte_carlo_calisto.outputs_log
        )
    finally:
        _post_test_file_cleanup()


# def test_monte_carlo_set_errors_log(monte_carlo_calisto):
#     monte_carlo_calisto.error_file = "tests/fixtures/monte_carlo/example.errors.txt"
#     monte_carlo_calisto.set_errors_log()
#     assert


def test_monte_carlo_prints(monte_carlo_calisto):
    """Tests the prints methods of the MonteCarlo class."""
    try:
        monte_carlo_calisto.info()
        monte_carlo_calisto.compare_info(monte_carlo_calisto)
    finally:
        _post_test_file_cleanup()


@patch("matplotlib.pyplot.show")
def test_monte_carlo_plots(mock_show, monte_carlo_calisto_pre_loaded):
    """Tests the plots methods of the MonteCarlo class."""
    try:
        assert monte_carlo_calisto_pre_loaded.all_info() is None
        assert (
            monte_carlo_calisto_pre_loaded.compare_plots(monte_carlo_calisto_pre_loaded)
            is None
        )
        assert (
            monte_carlo_calisto_pre_loaded.compare_ellipses(
                monte_carlo_calisto_pre_loaded
            )
            is None
        )
    finally:
        _post_test_file_cleanup()


def test_monte_carlo_plots_all_save(monte_carlo_calisto_pre_loaded):
    """Tests the plots.all method with save functionality.

    Parameters
    ----------
    monte_carlo_calisto_pre_loaded : MonteCarlo
        The MonteCarlo object, this is a pytest fixture.
    """
    try:
        # Test saving with a single key
        monte_carlo_calisto_pre_loaded.plots.all(
            keys="apogee", filename="test_histogram.png"
        )
        assert os.path.exists("test_histogram_apogee.png")

        # Test saving with multiple keys
        monte_carlo_calisto_pre_loaded.plots.all(
            keys=["apogee", "x_impact"], filename="test_multi.png"
        )
        assert os.path.exists("test_multi_apogee.png")
        assert os.path.exists("test_multi_x_impact.png")
    finally:
        _post_test_file_cleanup()


@pytest.mark.parametrize(
    ("ellipse_type", "expected_names", "expected_colors", "unexpected_name"),
    [
        (
            "all",
            [f"Impact Ellipse {i}" for i in range(1, 4)]
            + [f"Apogee Ellipse {i}" for i in range(1, 4)],
            ["ffff0000"] * 3 + ["ff00ff00"] * 3,
            None,
        ),
        (
            "impact",
            [f"Impact Ellipse {i}" for i in range(1, 4)],
            ["ffff0000"] * 3,
            "Apogee Ellipse",
        ),
        (
            "apogee",
            [f"Apogee Ellipse {i}" for i in range(1, 4)],
            ["ff00ff00"] * 3,
            "Impact Ellipse",
        ),
    ],
)
def test_monte_carlo_export_ellipses_to_kml(
    tmp_path,
    ellipse_type,
    expected_names,
    expected_colors,
    unexpected_name,
):
    """Exports only the requested ellipses with their own names and colors."""
    # Arrange
    filename = tmp_path / f"monte_carlo_{ellipse_type}.kml"
    monte_carlo = MonteCarlo.__new__(MonteCarlo)
    monte_carlo.results = {
        "apogee_x": [8, 8, 12, 12],
        "apogee_y": [19, 21, 19, 21],
        "x_impact": [-8, -8, -2, -2],
        "y_impact": [2.5, 5.5, 2.5, 5.5],
    }

    # Act
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = monte_carlo.export_ellipses_to_kml(
            filename=str(filename),
            origin_lat=32.990254,
            origin_lon=-106.974998,
            type=ellipse_type,
        )

    # Assert
    assert result is None
    kml_text = filename.read_text(encoding="utf-8")
    for name in expected_names:
        assert f"<name>{name}</name>" in kml_text
    for color in set(expected_colors):
        assert kml_text.count(f"<color>{color}</color>") == expected_colors.count(
            color
        )
    if unexpected_name is not None:
        assert unexpected_name not in kml_text


@pytest.mark.parametrize(
    ("ellipse_type", "missing_key", "expected_message"),
    [
        ("apogee", "apogee_x", "No apogee data found. Ellipse export failed."),
        ("impact", "x_impact", "No impact data found. Ellipse export failed."),
    ],
)
def test_monte_carlo_export_ellipses_to_kml_missing_data(
    tmp_path,
    ellipse_type,
    missing_key,
    expected_message,
):
    """Reports missing ellipse data as an export failure and writes no file."""
    # Arrange
    filename = tmp_path / f"missing_{ellipse_type}.kml"
    monte_carlo = MonteCarlo.__new__(MonteCarlo)
    results = {
        "apogee_x": [8, 8, 12, 12],
        "apogee_y": [19, 21, 19, 21],
        "x_impact": [-8, -8, -2, -2],
        "y_impact": [2.5, 5.5, 2.5, 5.5],
    }
    monte_carlo.results = {
        key: value for key, value in results.items() if key != missing_key
    }

    # Act / Assert
    with pytest.raises(KeyError, match=expected_message):
        monte_carlo.export_ellipses_to_kml(
            filename=str(filename),
            origin_lat=32.990254,
            origin_lon=-106.974998,
            type=ellipse_type,
        )

    assert not filename.exists()


@pytest.mark.slow
def test_monte_carlo_callback(monte_carlo_calisto):
    """Tests the data_collector argument of the MonteCarlo class.

    Parameters
    ----------
    monte_carlo_calisto : MonteCarlo
        The MonteCarlo object, this is a pytest fixture.
    """
    try:
        # define valid data collector
        valid_data_collector = {
            "name": lambda flight: flight.name,
            "density_t0": lambda flight: flight.env.density(0),
        }

        monte_carlo_calisto.data_collector = valid_data_collector
        # NOTE: this is really slow, it runs 10 flight simulations
        monte_carlo_calisto.simulate(number_of_simulations=10, append=False)

        # tests if print works when we have None in summary
        monte_carlo_calisto.info()

        ## tests if an error is raised for invalid data_collector definitions
        # invalid type
        def invalid_data_collector(flight):
            return flight.name

        with pytest.raises(ValueError):
            monte_carlo_calisto._check_data_collector(invalid_data_collector)

        # invalid key overwrite
        invalid_data_collector = {"apogee": lambda flight: flight.apogee}
        with pytest.raises(ValueError):
            monte_carlo_calisto._check_data_collector(invalid_data_collector)

        # invalid callback definition
        invalid_data_collector = {"name": "Calisto"}  # callbacks must be callables!
        with pytest.raises(ValueError):
            monte_carlo_calisto._check_data_collector(invalid_data_collector)

        # invalid logic (division by zero)
        invalid_data_collector = {
            "density_t0": lambda flight: flight.env.density(0) / "0",
        }
        monte_carlo_calisto.data_collector = invalid_data_collector
        # NOTE: this is really slow, it runs 10 flight simulations
        with pytest.raises(ValueError):
            monte_carlo_calisto.simulate(number_of_simulations=10, append=False)
    finally:
        _post_test_file_cleanup()


@pytest.mark.slow
def test_monte_carlo_simulate_convergence(monte_carlo_calisto):
    """Tests the simulate_convergence method of the MonteCarlo class.

    Parameters
    ----------
    monte_carlo_calisto : MonteCarlo
        The MonteCarlo object, this is a pytest fixture.
    """
    try:
        ci_history = monte_carlo_calisto.simulate_convergence(
            target_attribute="apogee",
            target_confidence=0.95,
            tolerance=5.0,
            max_simulations=20,
            batch_size=5,
            parallel=False,
        )

        assert isinstance(ci_history, list)
        assert all(isinstance(width, float) for width in ci_history)
        assert len(ci_history) >= 1
        assert monte_carlo_calisto.num_of_loaded_sims <= 20
    finally:
        _post_test_file_cleanup()


@pytest.mark.slow
def test_monte_carlo_simulate_free_form_fins(
    stochastic_environment,
    stochastic_calisto,
    stochastic_free_form_fins,
    stochastic_flight,
    tmp_path,
):
    """A free-form fin set must survive a whole Monte Carlo run: it has to be
    sampled, flown, and written to the inputs file as an outline rather than as
    a single point (see #953)."""

    stochastic_calisto.aerodynamic_surfaces = Components()
    stochastic_calisto.add_free_form_fins(
        stochastic_free_form_fins, position=(-1.04956, 0.001)
    )

    filename = str(tmp_path / "monte_carlo_free_form_fins")
    monte_carlo = MonteCarlo(
        filename=filename,
        environment=stochastic_environment,
        rocket=stochastic_calisto,
        flight=stochastic_flight,
    )
    monte_carlo.simulate(number_of_simulations=2, append=False)

    assert monte_carlo.num_of_loaded_sims == 2

    nominal = np.asarray(stochastic_free_form_fins.obj.shape_points, dtype=float)
    with open(filename + ".inputs.txt", encoding="utf-8") as file:
        lines = file.read().splitlines()
    assert len(lines) == 2
    for line in lines:
        surfaces = json.loads(line)["aerodynamic_surfaces"]
        outlines = [s["shape_points"] for s in surfaces if "shape_points" in s]
        assert len(outlines) == 1
        sampled = np.asarray(outlines[0], dtype=float)
        assert sampled.shape == nominal.shape
        assert not np.allclose(sampled, nominal)
