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


# Test values published by NOAA with the WMM2025 coefficients
# (WMM2025COF/WMM2025_TestValues.txt): decimal year, height in km, geodetic
# latitude and longitude in degrees, and the north (X), east (Y) and down (Z)
# components in nT.
NOAA_WMM2025_TEST_VALUES = [
    (2025.0, 28, 89, -121, -255.388723, -1482.460628, 56194.288771),
    (2025.5, 6, -36, -137, 23781.930678, 8786.698927, -32577.518648),
    (2026.5, 14, 0, 80, 39431.415992, -2133.456168, -12188.838466),
    (2027.5, 0, -13, -59, 21365.849306, -6732.560620, -6112.313520),
    (2028.5, 59, 32, 163, 28217.104175, 75.200106, 26405.862611),
    (2029.5, 33, 17, 5, 34021.976056, 531.446418, 8341.137769),
]

# The dates those decimal years stand for. 2028 is a leap year, so its middle
# falls at 0 h rather than 12 h.
DATES = {
    2025.0: (2025, 1, 1, 0),
    2025.5: (2025, 7, 2, 12),
    2026.5: (2026, 7, 2, 12),
    2027.5: (2027, 7, 2, 12),
    2028.5: (2028, 7, 2, 0),
    2029.5: (2029, 7, 2, 12),
}


@pytest.mark.parametrize(
    "year, height, latitude, longitude, north, east, down",
    NOAA_WMM2025_TEST_VALUES,
    ids=[
        f"{row[0]}, {row[2]} deg N, {row[3]} deg E" for row in NOAA_WMM2025_TEST_VALUES
    ],
)
def test_the_field_matches_the_noaa_wmm2025_test_values(
    year, height, latitude, longitude, north, east, down
):
    """With the body and sensor axes along the inertial (east, north, up)
    axes, an ideal sensor reads the WMM field as [east, north, -down].

    The sensor matches the published values to less than 0.001 nT. The 0.01 nT
    tolerance still catches an epoch off by one day, which moves the field by
    0.05 nT or more at these points."""
    magnetometer = Magnetometer(sampling_rate=100)
    environment = Environment(
        date=DATES[year], latitude=latitude, longitude=longitude, elevation=0
    )

    _measure(magnetometer, environment, height=height * 1000)

    assert magnetometer.year == pytest.approx(year, abs=1e-9)
    assert magnetometer.measurement == pytest.approx(
        [east * 1e-9, north * 1e-9, -down * 1e-9], abs=0.01e-9
    )
