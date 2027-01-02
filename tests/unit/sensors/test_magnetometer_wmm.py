"""The Magnetometer's use of the World Magnetic Model: the epoch it is
evaluated at and the window its coefficients are valid for."""

import warnings

import pytest

from rocketpy import Environment, Flight, Magnetometer
from rocketpy.mathutils.vector_matrix import Vector


def _environment(date):
    return Environment(date=date, latitude=28, longitude=-121, elevation=0)


def _measure(magnetometer, environment, height=0.0):
    """One reading of a sensor at the center of dry mass of a rocket standing
    still at ``height`` meters, with the body axes along the inertial axes."""
    magnetometer.measure(
        time=0.0,
        u=[0.0, 0.0, height, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        u_dot=[0.0] * 13,
        relative_position=Vector([0, 0, 0]),
        environment=environment,
    )


def _window_warnings(record):
    return [w for w in record if "World Magnetic Model" in str(w.message)]


@pytest.mark.parametrize(
    "date, year",
    [
        ((2025, 1, 1, 0), 2025.0),
        ((2027, 7, 2, 12), 2027.5),
        ((2024, 12, 31, 0), 2024 + 365 / 366),
    ],
    ids=["start of a year", "middle of a year", "last day of a leap year"],
)
def test_the_epoch_is_the_decimal_year_of_the_environment_date(date, year):
    """As in NOAA's WMM software, the 1st of January at 0 h is the start of
    the year, and the time of day counts."""
    assert Magnetometer._resolve_year(_environment(date)) == pytest.approx(
        year, abs=1e-9
    )


@pytest.mark.parametrize(
    "date",
    [(2024, 12, 31, 0), (2030, 1, 1, 0), (2015, 6, 1, 0)],
    ids=["day before the window", "day after the window", "years before it"],
)
def test_a_date_outside_the_wmm_validity_window_warns(date):
    magnetometer = Magnetometer(sampling_rate=100)

    with pytest.warns(UserWarning, match="World Magnetic Model") as record:
        _measure(magnetometer, _environment(date))

    assert "2025 to 2030" in str(_window_warnings(record)[0].message)


@pytest.mark.parametrize(
    "date",
    [(2025, 1, 1, 0), (2029, 12, 31, 23)],
    ids=["first day of the window", "last day of the window"],
)
def test_a_date_inside_the_wmm_validity_window_does_not_warn(date):
    magnetometer = Magnetometer(sampling_rate=100)
    environment = _environment(date)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _measure(magnetometer, environment)


def test_the_window_warning_is_given_once_per_flight(calisto):
    """A flight takes many readings, all at the same date."""
    magnetometer = Magnetometer(sampling_rate=50)
    calisto.add_sensor(magnetometer, position=0)
    environment = _environment((2020, 1, 1, 0))

    for _ in range(2):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            Flight(calisto, environment, rail_length=5.2, max_time=1)

        assert len(magnetometer.measured_data) > 1
        assert len(_window_warnings(record)) == 1
