# pylint: disable=unused-argument
import json
from pathlib import Path
from unittest.mock import patch

import matplotlib as plt
import numpy as np
import pytest

from rocketpy.rocket.components import Components
from rocketpy.simulation import Flight, MonteCarlo
from rocketpy.stochastic import (
    StochasticEnvironment,
    StochasticFlight,
    StochasticHybridMotor,
    StochasticRocket,
)

plt.rcParams.update({"figure.max_open_warning": 0})

FIXTURES = Path(__file__).parents[2] / "fixtures" / "monte_carlo"


@pytest.mark.slow
@pytest.mark.parametrize("parallel", [False, True])
def test_monte_carlo_simulate(monte_carlo_calisto, parallel):
    """Tests the simulate method of the MonteCarlo class.

    Parameters
    ----------
    monte_carlo_calisto : MonteCarlo
        The MonteCarlo object, this is a pytest fixture.
    """
    # NOTE: this is really slow, it runs 10 flight simulations
    monte_carlo_calisto.simulate(
        number_of_simulations=10, append=False, parallel=parallel
    )

    assert monte_carlo_calisto.num_of_loaded_sims == 10
    assert monte_carlo_calisto.number_of_simulations == 10
    assert str(monte_carlo_calisto.filename.name) == "monte_carlo_test"
    assert str(monte_carlo_calisto.error_file.name) == "monte_carlo_test.errors.txt"
    assert str(monte_carlo_calisto.output_file.name) == "monte_carlo_test.outputs.txt"
    assert np.isclose(
        monte_carlo_calisto.processed_results["apogee"][0], 4711, rtol=0.2
    )
    assert np.isclose(
        monte_carlo_calisto.processed_results["impact_velocity"][0],
        -5.234,
        rtol=0.2,
    )


def test_monte_carlo_simulate_hybrid_motor(
    example_plain_env,
    calisto_hybrid_modded,
    hybrid_motor,
    calisto_nose_cone,
    calisto_trapezoidal_fins,
    tmp_path,
):
    """Flies a rocket with a stochastic hybrid motor, and checks that each
    simulation logs the tank position it drew and flies its own motor."""
    calisto_hybrid_modded.add_surfaces(
        [calisto_nose_cone, calisto_trapezoidal_fins], [1.160, -1.168]
    )
    rocket = StochasticRocket(calisto_hybrid_modded)
    rocket.add_motor(
        StochasticHybridMotor(hybrid_motor, dry_mass=0.2, tank_position=0.01),
        position=0.001,
    )
    rocket.add_nose(calisto_nose_cone)
    rocket.add_trapezoidal_fins(calisto_trapezoidal_fins)
    flight = Flight(
        rocket=calisto_hybrid_modded,
        environment=example_plain_env,
        rail_length=5.2,
        terminate_on_apogee=True,
    )
    monte_carlo = MonteCarlo(
        filename=str(tmp_path / "hybrid"),
        environment=StochasticEnvironment(example_plain_env),
        rocket=rocket,
        flight=StochasticFlight(flight),
    )

    monte_carlo.simulate(number_of_simulations=3, random_seed=42)

    positions = [log["motors"][0]["tank_0_position"] for log in monte_carlo.inputs_log]
    assert monte_carlo.num_of_loaded_sims == 3
    assert not monte_carlo.errors_log
    assert len(set(positions)) == 3
    assert positions == pytest.approx([0.3] * 3, abs=0.06)
    assert len(set(monte_carlo.results["apogee"])) == 3


def test_monte_carlo_set_inputs_log(monte_carlo_calisto):
    """Tests the set_inputs_log method of the MonteCarlo class.

    Parameters
    ----------
    monte_carlo_calisto : MonteCarlo
        The MonteCarlo object, this is a pytest fixture.
    """
    monte_carlo_calisto.input_file = str(FIXTURES / "example.inputs.txt")
    monte_carlo_calisto.set_inputs_log()
    assert len(monte_carlo_calisto.inputs_log) == 100
    assert all(isinstance(item, dict) for item in monte_carlo_calisto.inputs_log)
    assert all(
        "gravity" in item and "elevation" in item
        for item in monte_carlo_calisto.inputs_log
    )


def test_monte_carlo_set_outputs_log(monte_carlo_calisto):
    """Tests the set_outputs_log method of the MonteCarlo class.

    Parameters
    ----------
    monte_carlo_calisto : MonteCarlo
        The MonteCarlo object, this is a pytest fixture.
    """
    monte_carlo_calisto.output_file = str(FIXTURES / "example.outputs.txt")
    monte_carlo_calisto.set_outputs_log()
    assert len(monte_carlo_calisto.outputs_log) == 100
    assert all(isinstance(item, dict) for item in monte_carlo_calisto.outputs_log)
    assert all(
        "apogee" in item and "impact_velocity" in item
        for item in monte_carlo_calisto.outputs_log
    )


# def test_monte_carlo_set_errors_log(monte_carlo_calisto):
#     monte_carlo_calisto.error_file = "tests/fixtures/monte_carlo/example.errors.txt"
#     monte_carlo_calisto.set_errors_log()
#     assert


def test_monte_carlo_prints(monte_carlo_calisto):
    """Tests the prints methods of the MonteCarlo class."""
    monte_carlo_calisto.info()
    monte_carlo_calisto.compare_info(monte_carlo_calisto)


@patch("matplotlib.pyplot.show")
def test_monte_carlo_plots(mock_show, monte_carlo_calisto_pre_loaded):
    """Tests the plots methods of the MonteCarlo class."""
    assert monte_carlo_calisto_pre_loaded.all_info() is None
    assert (
        monte_carlo_calisto_pre_loaded.compare_plots(monte_carlo_calisto_pre_loaded)
        is None
    )
    assert (
        monte_carlo_calisto_pre_loaded.compare_ellipses(monte_carlo_calisto_pre_loaded)
        is None
    )


def test_monte_carlo_plots_all_save(monte_carlo_calisto_pre_loaded, tmp_path):
    """Tests the plots.all method with save functionality.

    Parameters
    ----------
    monte_carlo_calisto_pre_loaded : MonteCarlo
        The MonteCarlo object, this is a pytest fixture.
    tmp_path : pathlib.Path
        Directory to save into, this is a pytest fixture.
    """
    # Test saving with a single key
    monte_carlo_calisto_pre_loaded.plots.all(
        keys="apogee", filename=str(tmp_path / "test_histogram.png")
    )
    assert (tmp_path / "test_histogram_apogee.png").exists()

    # Test saving with multiple keys
    monte_carlo_calisto_pre_loaded.plots.all(
        keys=["apogee", "x_impact"], filename=str(tmp_path / "test_multi.png")
    )
    assert (tmp_path / "test_multi_apogee.png").exists()
    assert (tmp_path / "test_multi_x_impact.png").exists()


def test_monte_carlo_export_ellipses_to_kml(monte_carlo_calisto_pre_loaded, tmp_path):
    """Tests the export_ellipses_to_kml method of the MonteCarlo class.

    Parameters
    ----------
    monte_carlo_calisto_pre_loaded : MonteCarlo
        The MonteCarlo object, this is a pytest fixture.
    tmp_path : pathlib.Path
        Directory to save into, this is a pytest fixture.
    """
    assert (
        monte_carlo_calisto_pre_loaded.export_ellipses_to_kml(
            filename=str(tmp_path / "monte_carlo_class_example.kml"),
            origin_lat=32.990254,
            origin_lon=-106.974998,
            type="all",
        )
        is None
    )
    assert (tmp_path / "monte_carlo_class_example.kml").exists()


def test_monte_carlo_export_ellipses_to_kml_default_origin(
    monte_carlo_calisto_pre_loaded, tmp_path
):
    """Tests export_ellipses_to_kml defaulting to the nominal environment origin."""
    filename = tmp_path / "monte_carlo_default_origin.kml"
    assert (
        monte_carlo_calisto_pre_loaded.export_ellipses_to_kml(
            filename=str(filename),
            type="all",
        )
        is None
    )
    env = monte_carlo_calisto_pre_loaded.environment.obj
    content = filename.read_text(encoding="utf-8")
    assert f"{env.longitude},{env.latitude}" in content


def test_monte_carlo_export_ellipses_to_kml_default_origin_uses_nominal_values(
    monte_carlo_calisto_pre_loaded, tmp_path
):
    """Tests default origin ignores stochastic draws mutated onto environment.obj."""
    base_env = monte_carlo_calisto_pre_loaded.environment.obj
    nominal_lat = base_env.latitude
    nominal_lon = base_env.longitude
    stoch_env = StochasticEnvironment(
        base_env,
        latitude=(nominal_lat, 1.0),
        longitude=(nominal_lon, 1.0),
    )
    stoch_env._set_stochastic(0)
    stoch_env.create_object()
    assert stoch_env.obj.latitude != nominal_lat
    assert stoch_env.obj.longitude != nominal_lon

    monte_carlo_calisto_pre_loaded.environment = stoch_env
    filename = tmp_path / "monte_carlo_stochastic_origin.kml"
    assert (
        monte_carlo_calisto_pre_loaded.export_ellipses_to_kml(
            filename=str(filename),
            type="all",
        )
        is None
    )
    content = filename.read_text(encoding="utf-8")
    assert f"{nominal_lon},{nominal_lat}" in content
    assert f"{stoch_env.obj.longitude},{stoch_env.obj.latitude}" not in content


@pytest.mark.parametrize(
    ("origin_lat", "origin_lon"),
    [
        (32.990254, None),
        (None, -106.974998),
    ],
)
def test_monte_carlo_export_ellipses_to_kml_partial_origin_raises(
    monte_carlo_calisto_pre_loaded, tmp_path, origin_lat, origin_lon
):
    """Tests that passing only one of origin_lat/origin_lon raises ValueError."""
    filename = tmp_path / "should_not_exist.kml"
    with pytest.raises(ValueError, match="origin_lat and origin_lon"):
        monte_carlo_calisto_pre_loaded.export_ellipses_to_kml(
            filename=str(filename),
            origin_lat=origin_lat,
            origin_lon=origin_lon,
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


@pytest.mark.slow
def test_monte_carlo_simulate_convergence(monte_carlo_calisto):
    """Tests the simulate_convergence method of the MonteCarlo class.

    Parameters
    ----------
    monte_carlo_calisto : MonteCarlo
        The MonteCarlo object, this is a pytest fixture.
    """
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
