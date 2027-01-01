"""Tests for the FlightComparator class.

This module tests the FlightComparator class which compares RocketPy Flight
simulations against external data sources such as flight logs, OpenRocket
simulations, and RASAero simulations.
"""

import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from rocketpy import Function
from rocketpy.simulation.flight_comparator import FlightComparator
from rocketpy.simulation.flight_data_importer import FlightDataImporter


# Test FlightComparator initialization
def test_flight_comparator_init(flight_calisto):
    """Test FlightComparator initialization.

    Parameters
    ----------
    flight_calisto : rocketpy.Flight
        Flight object to be tested. See conftest.py for more info.
    """
    comparator = FlightComparator(flight_calisto)

    assert comparator.flight == flight_calisto
    assert isinstance(comparator.data_sources, dict)
    assert len(comparator.data_sources) == 0


# Test add_data method with different input formats
def test_add_data_with_function(flight_calisto):
    """Test adding external data using RocketPy Function objects.

    Parameters
    ----------
    flight_calisto : rocketpy.Flight
        Flight object to be tested. See conftest.py for more info.
    """
    comparator = FlightComparator(flight_calisto)

    # Create mock Function object
    time_data = np.linspace(0, flight_calisto.t_final, 100)
    altitude_data = flight_calisto.z(time_data) + np.random.normal(0, 5, 100)

    alt_function = Function(
        np.column_stack((time_data, altitude_data)),
        inputs="Time (s)",
        outputs="Altitude (m)",
        interpolation="linear",
    )

    comparator.add_data("Mock Data", {"z": alt_function})

    assert "Mock Data" in comparator.data_sources
    assert "z" in comparator.data_sources["Mock Data"]
    assert isinstance(comparator.data_sources["Mock Data"]["z"], Function)


def test_add_data_with_tuple(flight_calisto):
    """Test adding external data using (time, data) tuples.

    Parameters
    ----------
    flight_calisto : rocketpy.Flight
        Flight object to be tested. See conftest.py for more info.
    """
    comparator = FlightComparator(flight_calisto)

    # Create mock data as tuples
    time_data = np.linspace(0, flight_calisto.t_final, 100)
    altitude_data = flight_calisto.z(time_data) + np.random.normal(0, 5, 100)
    velocity_data = flight_calisto.vz(time_data) + np.random.normal(0, 1, 100)

    comparator.add_data(
        "External Simulator",
        {"z": (time_data, altitude_data), "vz": (time_data, velocity_data)},
    )

    assert "External Simulator" in comparator.data_sources
    assert "z" in comparator.data_sources["External Simulator"]
    assert "vz" in comparator.data_sources["External Simulator"]
    assert isinstance(comparator.data_sources["External Simulator"]["z"], Function)


def test_add_data_overwrite_warning(flight_calisto):
    """Test that adding data with same label raises warning.

    Parameters
    ----------
    flight_calisto : rocketpy.Flight
        Flight object to be tested. See conftest.py for more info.
    """
    comparator = FlightComparator(flight_calisto)

    time_data = np.linspace(0, flight_calisto.t_final, 100)
    altitude_data = flight_calisto.z(time_data)

    comparator.add_data("Test", {"z": (time_data, altitude_data)})

    with pytest.warns(UserWarning, match="already exists"):
        comparator.add_data("Test", {"z": (time_data, altitude_data)})


def test_add_data_empty_dict_raises_error(flight_calisto):
    """Test that empty data_dict raises ValueError.

    Parameters
    ----------
    flight_calisto : rocketpy.Flight
        Flight object to be tested. See conftest.py for more info.
    """
    comparator = FlightComparator(flight_calisto)

    with pytest.raises(ValueError, match="cannot be empty"):
        comparator.add_data("Empty", {})


def test_add_data_invalid_format_warning(flight_calisto):
    """Test that invalid data format raises warning and skips variable.

    Parameters
    ----------
    flight_calisto : rocketpy.Flight
        Flight object to be tested. See conftest.py for more info.
    """
    comparator = FlightComparator(flight_calisto)

    with pytest.warns(UserWarning, match="Format not recognized"):
        comparator.add_data("Invalid", {"z": "invalid_string", "vz": 12345})

    # Should have added the source but with no valid variables
    assert "Invalid" in comparator.data_sources
    assert len(comparator.data_sources["Invalid"]) == 0


# Test compare method
def test_compare_basic(flight_calisto):
    """Test basic comparison plot generation.

    Parameters
    ----------
    flight_calisto : rocketpy.Flight
        Flight object to be tested. See conftest.py for more info.
    """
    comparator = FlightComparator(flight_calisto)

    # Add mock external data
    time_data = np.linspace(0, flight_calisto.t_final, 100)
    altitude_data = flight_calisto.z(time_data) + 10  # 10m offset

    comparator.add_data("OpenRocket", {"z": (time_data, altitude_data)})

    # This should generate plots and print metrics without error
    comparator.compare("z")


def test_compare_with_time_range(flight_calisto):
    """Test comparison with time_range parameter.

    Parameters
    ----------
    flight_calisto : rocketpy.Flight
        Flight object to be tested. See conftest.py for more info.
    """
    comparator = FlightComparator(flight_calisto)

    time_data = np.linspace(0, flight_calisto.t_final, 100)
    altitude_data = flight_calisto.z(time_data)

    comparator.add_data("Test", {"z": (time_data, altitude_data)})

    # Compare only first 5 seconds
    comparator.compare("z", time_range=(0, 5))


def test_compare_missing_attribute_warning(flight_calisto):
    """Test that comparing non-existent attribute raises warning.

    Parameters
    ----------
    flight_calisto : rocketpy.Flight
        Flight object to be tested. See conftest.py for more info.
    """
    comparator = FlightComparator(flight_calisto)

    with pytest.warns(UserWarning, match="not found in the RocketPy Flight"):
        comparator.compare("nonexistent_attribute")


def test_compare_no_external_data_warning(flight_calisto):
    """Test warning when no external sources have the requested variable.

    Parameters
    ----------
    flight_calisto : rocketpy.Flight
        Flight object to be tested. See conftest.py for more info.
    """
    comparator = FlightComparator(flight_calisto)

    # Add data but without 'z' variable
    time_data = np.linspace(0, flight_calisto.t_final, 100)
    velocity_data = flight_calisto.vz(time_data)

    comparator.add_data("Test", {"vz": (time_data, velocity_data)})

    with pytest.warns(UserWarning, match="No external sources have data"):
        comparator.compare("z")


@pytest.mark.parametrize("filename", [None, "test_comparison.png"])
def test_compare_save_file(flight_calisto, filename):
    """Test comparison plot saving functionality.

    Parameters
    ----------
    flight_calisto : rocketpy.Flight
        Flight object to be tested. See conftest.py for more info.
    filename : str or None
        Filename to save plot to, or None to show plot.
    """
    comparator = FlightComparator(flight_calisto)

    time_data = np.linspace(0, flight_calisto.t_final, 100)
    altitude_data = flight_calisto.z(time_data)

    comparator.add_data("Test", {"z": (time_data, altitude_data)})
    comparator.compare("z", filename=filename)

    if filename:
        assert os.path.exists(filename)
        os.remove(filename)


# Test compare_key_events method
def test_compare_key_events_basic(flight_calisto):
    """Test compare_key_events returns proper dict.

    Parameters
    ----------
    flight_calisto : rocketpy.Flight
        Flight object to be tested. See conftest.py for more info.
    """
    comparator = FlightComparator(flight_calisto)

    # Add mock data with slight offset
    time_data = np.linspace(0, flight_calisto.t_final, 100)
    altitude_data = flight_calisto.z(time_data) + 5
    velocity_data = flight_calisto.vz(time_data)

    comparator.add_data(
        "Simulator",
        {"altitude": (time_data, altitude_data), "vz": (time_data, velocity_data)},
    )

    results = comparator.compare_key_events()

    # Check it's a dict
    assert isinstance(results, dict)

    # Check metrics exist
    assert "Apogee Altitude (m)" in results
    assert "Apogee Time (s)" in results
    assert "Max Velocity (m/s)" in results
    assert "Impact Velocity (m/s)" in results
    apogee_alt = results["Apogee Altitude (m)"]
    # Check RocketPy values exist
    assert "RocketPy" in apogee_alt

    # Check external source data exists
    assert "Simulator" in apogee_alt
    assert set(apogee_alt["Simulator"].keys()) == {
        "value",
        "error",
        "error_percentage",
    }


def test_compare_key_events_multiple_sources(flight_calisto):
    """Test compare_key_events with multiple data sources.

    Parameters
    ----------
    flight_calisto : rocketpy.Flight
        Flight object to be tested. See conftest.py for more info.
    """
    comparator = FlightComparator(flight_calisto)

    time_data = np.linspace(0, flight_calisto.t_final, 100)

    # Add two different simulators
    comparator.add_data(
        "OpenRocket", {"z": (time_data, flight_calisto.z(time_data) + 10)}
    )

    comparator.add_data("RASAero", {"z": (time_data, flight_calisto.z(time_data) - 5)})

    results = comparator.compare_key_events()
    apogee_alt = results["Apogee Altitude (m)"]
    # Check both sources are in the results
    assert "OpenRocket" in apogee_alt
    assert "RASAero" in apogee_alt

    # Check data structure for each source
    for src in ("OpenRocket", "RASAero"):
        assert "value" in apogee_alt[src]
        assert "error" in apogee_alt[src]
        assert "error_percentage" in apogee_alt[src]


# Test summary method
def test_summary(flight_calisto, capsys):
    """Test summary method prints correct information.

    Parameters
    ----------
    flight_calisto : rocketpy.Flight
        Flight object to be tested. See conftest.py for more info.
    capsys :
        Pytest fixture to capture stdout/stderr.
    """
    comparator = FlightComparator(flight_calisto)

    time_data = np.linspace(0, flight_calisto.t_final, 100)
    comparator.add_data("Test", {"z": (time_data, flight_calisto.z(time_data))})

    comparator.summary()

    captured = capsys.readouterr()
    assert "FLIGHT COMPARISON SUMMARY" in captured.out
    assert "RocketPy Simulation:" in captured.out
    assert "External Data Sources:" in captured.out
    assert "Test" in captured.out


# Test all method
def test_all_plots(flight_calisto):
    """Test that all() method generates plots for common variables.

    Parameters
    ----------
    flight_calisto : rocketpy.Flight
        Flight object to be tested. See conftest.py for more info.
    """
    comparator = FlightComparator(flight_calisto)

    time_data = np.linspace(0, flight_calisto.t_final, 100)

    # Add multiple variables
    comparator.add_data(
        "Simulator",
        {
            "z": (time_data, flight_calisto.z(time_data)),
            "vz": (time_data, flight_calisto.vz(time_data)),
        },
    )

    # This should run without error
    comparator.all()


def test_all_no_common_variables(flight_calisto, capsys):
    """Test all() when no common variables exist.

    Parameters
    ----------
    flight_calisto : rocketpy.Flight
        Flight object to be tested. See conftest.py for more info.
    capsys :
        Pytest fixture to capture stdout/stderr.
    """
    comparator = FlightComparator(flight_calisto)

    # Don't add any data
    comparator.all()

    captured = capsys.readouterr()
    assert "No common variables found" in captured.out


# Test trajectories_2d method
@pytest.mark.parametrize("plane", ["xy", "xz", "yz"])
def test_trajectories_2d_planes(flight_calisto, plane):
    """Test 2D trajectory plotting in different planes.

    Parameters
    ----------
    flight_calisto : rocketpy.Flight
        Flight object to be tested. See conftest.py for more info.
    plane : str
        Plane to plot trajectory in ('xy', 'xz', or 'yz').
    """
    comparator = FlightComparator(flight_calisto)

    time_data = np.linspace(0, flight_calisto.t_final, 100)

    # Add trajectory data
    comparator.add_data(
        "External",
        {
            "x": (time_data, flight_calisto.x(time_data)),
            "y": (time_data, flight_calisto.y(time_data)),
            "z": (time_data, flight_calisto.z(time_data)),
        },
    )

    # Should run without error
    comparator.trajectories_2d(plane=plane)


def test_trajectories_2d_invalid_plane(flight_calisto):
    """Test that invalid plane raises ValueError.

    Parameters
    ----------
    flight_calisto : rocketpy.Flight
        Flight object to be tested. See conftest.py for more info.
    """
    comparator = FlightComparator(flight_calisto)

    with pytest.raises(ValueError, match="plane must be"):
        comparator.trajectories_2d(plane="invalid")


def test_trajectories_2d_missing_data_warning(flight_calisto):
    """Test warning when external data missing required axes.

    Parameters
    ----------
    flight_calisto : rocketpy.Flight
        Flight object to be tested. See conftest.py for more info.
    """
    comparator = FlightComparator(flight_calisto)

    time_data = np.linspace(0, flight_calisto.t_final, 100)

    # Add only 'z', missing 'x', should give a warning
    comparator.add_data("Incomplete", {"z": (time_data, flight_calisto.z(time_data))})

    with pytest.warns(UserWarning, match="No external sources have both"):
        comparator.trajectories_2d(plane="xz")


@pytest.mark.parametrize("filename", [None, "test_trajectory.png"])
def test_trajectories_2d_save(flight_calisto, filename):
    """Test trajectory plot saving.

    Parameters
    ----------
    flight_calisto : rocketpy.Flight
        Flight object to be tested. See conftest.py for more info.
    filename : str or None
        Filename to save plot to, or None to show plot.
    """
    comparator = FlightComparator(flight_calisto)

    time_data = np.linspace(0, flight_calisto.t_final, 100)

    comparator.add_data(
        "Test",
        {
            "x": (time_data, flight_calisto.x(time_data)),
            "z": (time_data, flight_calisto.z(time_data)),
        },
    )

    comparator.trajectories_2d(plane="xz", filename=filename)

    if filename:
        assert os.path.exists(filename)
        os.remove(filename)


def test_add_data_with_flight_object(flight_calisto):
    """Test adding external data by passing a Flight instance directly.

    Parameters
    ----------
    flight_calisto : rocketpy.Flight
        Flight object to be tested. See conftest.py for more info.
    """
    comparator = FlightComparator(flight_calisto)

    # Use the same Flight as an external "simulator" just to exercise the path
    comparator.add_data("Baseline Flight", flight_calisto)

    assert "Baseline Flight" in comparator.data_sources
    source = comparator.data_sources["Baseline Flight"]

    # Standard variables should be registered when present
    assert "z" in source
    assert "vz" in source
    assert "altitude" in source
    assert isinstance(source["z"], Function)


def test_compare_with_time_range_valid(flight_calisto):
    """Test compare() with a valid time_range."""
    comparator = FlightComparator(flight_calisto)

    t = np.linspace(0, flight_calisto.t_final, 100)
    comparator.add_data("Sim", {"z": (t, flight_calisto.z(t))})

    # Should run without error for a proper sub-range
    comparator.compare("z", time_range=(0.1, flight_calisto.t_final - 0.1))


@pytest.mark.parametrize(
    "time_range,exc_type",
    [
        (("a", "b"), TypeError),
        ((1.0, 1.0), ValueError),
        ((-0.1, 1.0), ValueError),
        ((0.0, 1e9), ValueError),
        ("not_a_tuple", TypeError),
    ],
)
def test_compare_with_invalid_time_range(flight_calisto, time_range, exc_type):
    """Test that invalid time_range raises appropriate errors."""
    comparator = FlightComparator(flight_calisto)

    t = np.linspace(0, flight_calisto.t_final, 100)
    comparator.add_data("Sim", {"z": (t, flight_calisto.z(t))})

    with pytest.raises(exc_type):
        comparator.compare("z", time_range=time_range)


def test_add_data_with_flight_data_importer(flight_calisto_robust, tmp_path):
    """Test adding external data by passing a FlightDataImporter instance."""
    comparator = FlightComparator(flight_calisto_robust)

    # Minimal CSV with time and z
    csv_path = tmp_path / "importer_log.csv"
    time_data = np.linspace(0, flight_calisto_robust.t_final, 20)
    z_data = flight_calisto_robust.z(time_data) + 3.0

    lines = ["time,z\n"]
    for t, z in zip(time_data, z_data):
        lines.append(f"{t},{z}\n")
    csv_path.write_text("".join(lines), encoding="utf-8")

    importer = FlightDataImporter(
        paths=str(csv_path),
        columns_map={"time": "time", "z": "z"},
        units=None,
    )

    comparator.add_data("Imported", importer)

    assert "Imported" in comparator.data_sources
    source = comparator.data_sources["Imported"]

    # z should be registered, and altitude derived from it
    assert "z" in source
    assert isinstance(source["z"], Function)
    # altitude is above ground level, while z is above sea level
    elevation = flight_calisto_robust.env.elevation
    assert source["altitude"](time_data) == pytest.approx(z_data - elevation)


def _source_from_flight(flight, _):
    return flight


def _source_from_importer(variables):
    def build(flight, tmp_path):
        csv_path = tmp_path / "log.csv"
        columns = [flight.time] + [getattr(flight, v)(flight.time) for v in variables]
        header = ",".join(("time", *variables))
        np.savetxt(
            csv_path, np.transpose(columns), delimiter=",", header=header, comments=""
        )
        return FlightDataImporter(
            paths=str(csv_path), columns_map={v: v for v in ("time", *variables)}
        )

    return build


def _source_from_dict(variables):
    def build(flight, _):
        return {v: (flight.time, getattr(flight, v)(flight.time)) for v in variables}

    return build


@pytest.mark.parametrize(
    "build_source, compared",
    [
        (_source_from_flight, ("altitude", "z")),
        (_source_from_importer(["z"]), ("altitude", "z")),
        (_source_from_importer(["altitude"]), ("altitude",)),
        (_source_from_importer(["altitude", "z"]), ("altitude", "z")),
        (_source_from_dict(["altitude"]), ("altitude",)),
        (_source_from_dict(["z"]), ("altitude", "z")),
        (_source_from_dict(["altitude", "z"]), ("altitude", "z")),
    ],
    ids=[
        "flight",
        "importer_z",
        "importer_altitude",
        "importer_both",
        "dict_altitude",
        "dict_z",
        "dict_both",
    ],
)
def test_same_flight_above_sea_level_has_no_altitude_error(
    flight_calisto_robust, tmp_path, build_source, compared
):
    """Test that a flight matches its own data when launched above sea level."""
    flight = flight_calisto_robust  # launched 1400 m above sea level
    comparator = FlightComparator(flight)

    comparator.add_data("Same flight", build_source(flight, tmp_path))

    source = comparator.data_sources["Same flight"]
    t_grid = np.linspace(0, flight.t_final, 200)
    for variable in compared:
        expected = getattr(flight, variable)(t_grid)
        assert source[variable](t_grid) == pytest.approx(expected, abs=5)

    apogee = comparator.compare_key_events()["Apogee Altitude (m)"]
    assert apogee["RocketPy"] == pytest.approx(flight.apogee)
    assert apogee["Same flight"]["value"] == pytest.approx(flight.apogee, abs=5)


def test_compare_key_events_flight_like_object_without_env():
    """Test that a Flight-like reference with no environment is still accepted."""
    flight = SimpleNamespace(
        t_final=2, apogee=100, apogee_time=1, max_speed=50, impact_velocity=-40
    )
    comparator = FlightComparator(flight)
    comparator.add_data("Log", {"altitude": ([0, 1, 2], [0, 100, 0])})

    apogee = comparator.compare_key_events()["Apogee Altitude (m)"]

    assert apogee["Log"]["value"] == pytest.approx(100, abs=1)


def _impact_velocity_of(data, **kwargs):
    """Compare a source to a flight that lands at 5 m/s after 10 s."""
    flight = SimpleNamespace(
        t_final=10, apogee=100, apogee_time=4, max_speed=50, impact_velocity=-5
    )
    comparator = FlightComparator(flight)
    comparator.add_data("Log", data, **kwargs)
    return comparator.compare_key_events()["Impact Velocity (m/s)"]


@pytest.mark.parametrize(
    "variable, last_value, approximation", [("vz", -5, False), ("speed", 5, True)]
)
@pytest.mark.parametrize("t_last", [8, 10, 12])
def test_impact_velocity_is_read_at_the_last_sample(
    variable, last_value, approximation, t_last
):
    """A source that lands at the same speed used to get an error of -200 %, and
    was read at the end of the reference flight instead of its own.
    """
    impact = _impact_velocity_of(
        {
            variable: Function(
                [(0, 0), (4, 50), (t_last, last_value)], extrapolation="zero"
            )
        }
    )

    assert impact["RocketPy"] == 5
    assert impact["Log"] == {
        "value": pytest.approx(5),
        "error": pytest.approx(0),
        "error_percentage": pytest.approx(0),
        "approximation": approximation,
    }


def test_impact_velocity_ignores_the_horizontal_velocity():
    """The impact velocity of the reference is vertical, so vz comes first."""
    impact = _impact_velocity_of(
        {"speed": ([0, 10], [0, 13]), "vz": ([0, 10], [0, -5])}
    )

    assert impact["Log"]["value"] == pytest.approx(5)


def test_impact_velocity_of_a_source_without_samples():
    """A callable has no last sample, so it is read when the reference lands."""
    impact = _impact_velocity_of({"vz": Function(lambda t: -0.6 * t)})

    assert impact["Log"]["value"] == pytest.approx(6)


# Comes down at 6 m/s, slows down in the filter near the ground, then lies there
_LOG_WITH_GROUND_SAMPLES = {
    "altitude": ([0, 4, 20, 21, 22, 30], [0, 1000, 9, -1, 1, 1]),
    "vz": ([0, 4, 20, 21, 22, 30], [0, 0, -6, -2.5, 0.8, 0.8]),
}


def test_impact_velocity_of_a_log_that_keeps_recording_on_the_ground():
    """It used to be the 0.8 m/s of the last sample."""
    impact = _impact_velocity_of(_LOG_WITH_GROUND_SAMPLES)

    assert impact["Log"]["value"] == pytest.approx(6)


def test_impact_velocity_of_a_source_that_ends_at_the_ground():
    """A simulation stops at the ground, so its last sample is the impact."""
    impact = _impact_velocity_of(
        {
            "altitude": ([0, 4, 20, 21], [0, 1000, 9, 0]),
            "vz": ([0, 4, 20, 21], [0, 0, -9, -10]),
        }
    )

    assert impact["Log"]["value"] == pytest.approx(10)


def test_impact_velocity_at_a_given_time():
    """A log that ends in corrupt samples needs the impact time."""
    data = {
        "altitude": ([0, 4, 20, 21], [0, 1000, 50, 1e4]),
        "vz": ([0, 4, 20, 21], [0, 0, -6, 7e3]),
    }

    assert _impact_velocity_of(data)["Log"]["value"] == pytest.approx(7e3)
    impact = _impact_velocity_of(data, impact_time=20)
    assert impact["Log"]["value"] == pytest.approx(6)


@pytest.mark.parametrize("kwargs", [{}, {"impact_time": 150}])
def test_impact_velocity_of_a_single_sample(kwargs):
    """It used to raise an IndexError."""
    impact = _impact_velocity_of({"vz": ([150], [-6])}, **kwargs)

    assert impact["Log"]["value"] == pytest.approx(6)


def test_approximation_marker_keeps_the_columns_aligned(capsys):
    """The marker used to push the rest of the row by one character."""
    flight = SimpleNamespace(
        t_final=10, apogee=100, apogee_time=4, max_speed=50, impact_velocity=-5
    )
    comparator = FlightComparator(flight)
    comparator.add_data("Log", {"speed": ([0, 10], [0, 6])})

    comparator.summary()

    lines = capsys.readouterr().out.splitlines()
    assert "  - Impact velocity: 5.00 m/s" in lines
    header = next(line for line in lines if line.startswith("Metric"))
    row = next(line for line in lines if line.startswith("Impact Velocity"))
    assert row[header.index("Log ") :].startswith("6.00*")
    assert row[header.index("Log Error") :].startswith("1.00")


@pytest.mark.parametrize(
    "unusable", [{"vz": ([0, 1], [np.nan, np.nan])}, {"vz": [1, 2, 3]}]
)
@pytest.mark.filterwarnings("ignore:Skipping")
def test_unusable_data_does_not_erase_the_stored_data(flight_calisto, unusable):
    """It used to store an empty source under the same label."""
    comparator = FlightComparator(flight_calisto)
    comparator.add_data("Log", {"z": ([0, 1], [0, 10])}, impact_time=1)

    with pytest.warns(UserWarning, match="keeps what it already holds"):
        comparator.add_data("Log", unusable)

    assert "z" in comparator.data_sources["Log"]
    assert comparator.impact_times["Log"] == 1


def test_an_unsupported_object_does_not_erase_the_stored_data(flight_calisto):
    """It used to store an empty source under the same label."""
    comparator = FlightComparator(flight_calisto)
    comparator.add_data("Log", {"z": ([0, 1], [0, 10])})

    with pytest.warns(UserWarning, match="not recognized"):
        comparator.add_data("Log", "not a data source")

    assert "z" in comparator.data_sources["Log"]


def test_apogee_error_percentage_is_relative_to_ground_level(flight_calisto_robust):
    """Test that the launch site elevation does not shrink the apogee error."""
    flight = flight_calisto_robust  # launched 1400 m above sea level
    comparator = FlightComparator(flight)
    altitude = 0.9 * flight.altitude(flight.time)
    comparator.add_data("Log", {"altitude": (flight.time, altitude)})

    apogee = comparator.compare_key_events()["Apogee Altitude (m)"]

    assert apogee["Log"]["error_percentage"] == pytest.approx(-10, abs=0.1)


@pytest.mark.parametrize("plane", ["xy", "xz", "yz"])
def test_trajectories_2d_marks_the_launch_point(flight_calisto_robust, plane):
    """Test that the launch point is drawn where the trajectory starts."""
    flight = flight_calisto_robust  # launched 1400 m above sea level
    comparator = FlightComparator(flight)
    comparator.add_data("Same flight", flight)

    with patch("rocketpy.simulation.flight_comparator.show_or_save_fig") as show:
        comparator.trajectories_2d(plane=plane)

    launch_point = (
        show.call_args.args[0].axes[0].collections[0].get_offsets()[0].tolist()
    )
    start = [getattr(flight, axis)(0) for axis in plane]
    assert launch_point == pytest.approx(start, abs=5)
