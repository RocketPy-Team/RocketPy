"""Unit tests for the shared flight-data metrics of issue #1260."""

import numpy as np
import pytest

from tests.acceptance.flight_metrics import (
    Metric,
    altitude_curve_error,
    apogee,
    apogee_relative_error,
    descent_time_error,
    landing_distance_error,
    max_acceleration_relative_error,
    max_vertical_speed_relative_error,
    mean_descent_speed_relative_error,
    time_to_apogee_error,
)


def test_apogee_returns_the_maximum_and_its_time():
    time = np.array([0.0, 1.0, 2.0, 3.0])
    altitude = np.array([0.0, 15.0, 10.0, 3.0])

    apogee_time, apogee_altitude = apogee(time, altitude)

    assert apogee_time == pytest.approx(1.0)
    assert apogee_altitude == pytest.approx(15.0)


def test_apogee_rejects_time_that_is_not_increasing():
    with pytest.raises(ValueError, match="strictly increasing"):
        apogee(np.array([0.0, 2.0, 1.0]), np.array([0.0, 1.0, 2.0]))


def test_m1_relative_error_of_apogee():
    metric = apogee_relative_error(3017.0, 3000.0)

    assert metric.name == "M1 apogee AGL"
    assert metric.simulated == pytest.approx(3017.0)
    assert metric.measured == pytest.approx(3000.0)
    assert metric.error == pytest.approx(17.0 / 3000.0)


def test_m2_time_to_apogee_subtracts_each_liftoff_and_keeps_seconds():
    metric = time_to_apogee_error(
        simulated_liftoff_time=0.0,
        simulated_apogee_time=24.2,
        measured_liftoff_time=2.0,
        measured_apogee_time=26.7,
    )

    assert metric.simulated == pytest.approx(24.2)
    assert metric.measured == pytest.approx(24.7)
    assert metric.error == pytest.approx(0.5)
    assert metric.error_unit == " s"


def test_m2_rejects_apogee_before_liftoff():
    with pytest.raises(ValueError, match="after the liftoff time"):
        time_to_apogee_error(1.0, 0.5, 0.0, 24.0)


def test_m3_rmse_of_two_linear_curves_over_the_shared_ascent():
    # Simulated altitude is 10% above the measured one.  Both curves run from
    # liftoff (t=0) to apogee at t=10 s, so the grid is the whole ascent.
    grid = np.linspace(0.0, 10.0, 501)
    simulated_altitude = 100.0 * grid
    measured_altitude = 90.0 * grid

    metric = altitude_curve_error(
        simulated_time=grid,
        simulated_altitude=simulated_altitude,
        measured_time=grid,
        measured_altitude=measured_altitude,
        step=0.05,
    )

    # RMSE of the 10*t difference on the comparison grid (0 to 10 s every
    # 0.05 s, final time included), divided by the measured apogee of 900 m.
    comparison_grid = np.append(np.arange(0.0, 10.0, 0.05), 10.0)
    expected_rmse = np.sqrt(np.mean((10.0 * comparison_grid) ** 2))
    assert expected_rmse == pytest.approx(10.0 * 10.0 / np.sqrt(3.0), rel=2e-3)
    assert metric.error == pytest.approx(expected_rmse / 900.0)
    assert metric.simulated == pytest.approx(1000.0)
    assert metric.measured == pytest.approx(900.0)
    assert "RMSE=" in metric.note
    assert "201 samples" in metric.note


def test_m3_liftoff_times_are_subtracted_from_both_series():
    simulated_time = np.linspace(0.0, 10.0, 501)
    measured_time = simulated_time + 4.0
    simulated_altitude = 100.0 * simulated_time
    measured_altitude = 100.0 * simulated_time

    metric = altitude_curve_error(
        simulated_time=simulated_time,
        simulated_altitude=simulated_altitude,
        measured_time=measured_time,
        measured_altitude=measured_altitude,
        simulated_liftoff_time=0.0,
        measured_liftoff_time=4.0,
        step=0.05,
    )

    assert metric.error == pytest.approx(0.0, abs=1e-12)


def test_m3_stops_at_the_earlier_apogee():
    # The measured curve reaches apogee at 5 s and then descends, so the
    # comparison must cover only the first 5 s, where both curves agree.
    simulated_time = np.linspace(0.0, 10.0, 501)
    measured_time = np.linspace(0.0, 10.0, 501)
    simulated_altitude = 10.0 * simulated_time + 100.0
    measured_altitude = 10.0 * simulated_time + 100.0
    measured_altitude[measured_time > 5.0] = 150.0 - 10.0 * (
        measured_time[measured_time > 5.0] - 5.0
    )

    metric = altitude_curve_error(
        simulated_time=simulated_time,
        simulated_altitude=simulated_altitude,
        measured_time=measured_time,
        measured_altitude=measured_altitude,
        step=0.05,
    )

    assert "ascent 0 to 5 s" in metric.note
    assert metric.error == pytest.approx(0.0, abs=1e-12)


def test_m3_rejects_series_that_do_not_cover_liftoff():
    with pytest.raises(ValueError, match="cover the liftoff time"):
        altitude_curve_error(
            simulated_time=np.array([0.0, 1.0, 2.0]),
            simulated_altitude=np.array([0.0, 1.0, 2.0]),
            measured_time=np.array([1.0, 2.0, 3.0]),
            measured_altitude=np.array([0.0, 1.0, 2.0]),
            simulated_liftoff_time=0.0,
            measured_liftoff_time=5.0,
        )


def test_m4_relative_error_of_maximum_vertical_speed():
    metric = max_vertical_speed_relative_error(250.0, 245.0)

    assert metric.name == "M4 maximum vertical speed"
    assert metric.error == pytest.approx(5.0 / 245.0)
    assert metric.unit == " m/s"


def test_m5_relative_error_of_maximum_acceleration():
    metric = max_acceleration_relative_error(60.0, 55.0)

    assert metric.name == "M5 maximum acceleration during the burn"
    assert metric.error == pytest.approx(5.0 / 55.0)
    assert metric.unit == " m/s^2"


def test_m6_descent_time_error_in_seconds():
    metric = descent_time_error(
        simulated_apogee_time=28.8,
        simulated_end_time=120.0,
        measured_apogee_time=30.0,
        measured_end_time=125.0,
    )

    assert metric.simulated == pytest.approx(91.2)
    assert metric.measured == pytest.approx(95.0)
    assert metric.error == pytest.approx(3.8)
    assert metric.error_unit == " s"


def test_m6_mean_descent_speed_relative_error():
    metric = mean_descent_speed_relative_error(18.0, 20.0)

    assert metric.name == "M6 mean descent speed"
    assert metric.error == pytest.approx(0.1)


def test_m7_landing_distance_is_the_distance_between_the_two_points():
    metric = landing_distance_error(0.0, 0.0, 0.0, 0.001)

    # 0.001 degrees of longitude on the equator.
    expected = 6371000.0 * np.radians(0.001)
    assert metric.error == pytest.approx(expected, rel=1e-6)
    assert metric.error_unit == " m"
    assert "(0.000000, 0.000000)" in str(metric)
    assert "(0.000000, 0.001000)" in str(metric)


def test_m7_landing_distance_is_zero_for_the_same_point():
    metric = landing_distance_error(-26.9, -48.5, -26.9, -48.5)

    assert metric.error == pytest.approx(0.0, abs=1e-9)


def test_check_passes_on_the_limit_and_fails_above_it():
    metric = Metric("M1 apogee AGL", 102.0, 100.0, 0.02, unit=" m")

    metric.check(0.02)

    with pytest.raises(AssertionError) as error:
        metric.check(0.01)
    message = str(error.value)
    assert "M1 apogee AGL" in message
    assert "simulated=102 m" in message
    assert "measured=100 m" in message
    assert "error=0.02" in message
    assert "limit=0.01" in message
