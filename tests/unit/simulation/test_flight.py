import json
import os
import warnings
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import matplotlib as plt
import numpy as np
import pytest
import scipy
from scipy import optimize
from scipy.integrate import LSODA

from rocketpy import Components, Environment, Flight, Function, Rocket
from rocketpy.simulation import FlightDataExporter
from rocketpy.simulation import flight as flight_module

plt.rcParams.update({"figure.max_open_warning": 0})

# Helper functions


def setup_rocket_with_given_static_margin(rocket, static_margin):
    """Takes any rocket, removes its aerodynamic surfaces and adds a set of
    nose, fins and tail specially designed to have a given static margin.
    The rocket is modified in place.

    Parameters
    ----------
    rocket : Rocket
        Rocket to be modified
    static_margin : float
        Static margin that the given rocket shall have

    Returns
    -------
    rocket : Rocket
        Rocket with the given static margin.
    """

    def compute_static_margin_error_given_distance(position, static_margin, rocket):
        """Computes the error between the static margin of a rocket and a given
        static margin. This function is used by the scipy.optimize.root_scalar
        function to find the position of the aerodynamic surfaces that will
        result in the given static margin.

        Parameters
        ----------
        position : float
            Position of the trapezoidal fins
        static_margin : float
            Static margin that the given rocket shall have
        rocket : rocketpy.Rocket
            Rocket to be modified. Only the trapezoidal fins will be modified.

        Returns
        -------
        error : float
            Error between the static margin of the rocket and the given static
            margin.
        """
        rocket.aerodynamic_surfaces = Components()
        rocket.add_nose(length=0.5, kind="vonKarman", position=1.0 + 0.5)
        rocket.add_trapezoidal_fins(
            4,
            span=0.100,
            root_chord=0.100,
            tip_chord=0.100,
            position=position,
        )
        rocket.add_tail(
            top_radius=0.0635,
            bottom_radius=0.0435,
            length=0.060,
            position=-1.194656,
        )
        return rocket.static_margin(0) - static_margin

    _ = optimize.root_scalar(
        compute_static_margin_error_given_distance,
        bracket=[-2.0, 2.0],
        method="brentq",
        args=(static_margin, rocket),
    )

    return rocket


# Tests


def _make_impact_event_state():
    flight = object.__new__(Flight)
    flight.env = SimpleNamespace(elevation=0)
    flight.solution = [
        [10.0, 0, 0, 1, 0, 0, -1],
        [11.0, 0, 0, -1, 0, 0, -1],
    ]
    flight.flight_phases = SimpleNamespace(
        flush_after=MagicMock(), add_phase=MagicMock()
    )

    solver = SimpleNamespace(
        step_size=1.0,
        dense_output=lambda: lambda _: np.array([2, 3, 0, 4, 5, -6]),
        status="running",
    )
    time_nodes = SimpleNamespace(flush_after=MagicMock(), add_node=MagicMock())
    phase = SimpleNamespace(solver=solver, time_nodes=time_nodes)
    return flight, phase


@pytest.mark.parametrize(
    "roots, match",
    [
        ([-1 + 0j, 2 + 0j], "No valid roots found"),
        ([0.25 + 0j, 0.75 + 0j], "Multiple roots found"),
    ],
)
def test_handle_impact_event_reports_invalid_root_counts(roots, match):
    flight, phase = _make_impact_event_state()

    with patch(
        "rocketpy.simulation.flight.find_roots_cubic_function", return_value=roots
    ):
        with pytest.raises(ValueError, match=match):
            flight._Flight__handle_impact_event(phase, phase_index=1, node_index=2)


def test_handle_impact_event_uses_single_valid_root():
    flight, phase = _make_impact_event_state()

    with patch(
        "rocketpy.simulation.flight.find_roots_cubic_function",
        return_value=[0.5 + 0j],
    ):
        handled = flight._Flight__handle_impact_event(
            phase, phase_index=1, node_index=2
        )

    assert handled is True
    assert flight.t == flight.t_final == pytest.approx(10.5)
    assert flight.impact_velocity == -6
    assert phase.solver.status == "finished"
    flight.flight_phases.flush_after.assert_called_once_with(1)
    flight.flight_phases.add_phase.assert_called_once_with(10.5)
    phase.time_nodes.flush_after.assert_called_once_with(2)
    phase.time_nodes.add_node.assert_called_once_with(10.5, [], [], [])


def test_get_solution_at_time(flight_calisto):
    """Test the get_solution_at_time method of the Flight class. This test
    simply calls the method at the initial and final time and checks if the
    returned values are correct. Also, checking for valid return instance.

    Parameters
    ----------
    flight_calisto : rocketpy.Flight
        Flight object to be tested. See the conftest.py file for more info
        regarding this pytest fixture.
    """
    assert isinstance(flight_calisto.get_solution_at_time(0), np.ndarray)
    assert isinstance(
        flight_calisto.get_solution_at_time(flight_calisto.t_final), np.ndarray
    )

    assert np.allclose(
        flight_calisto.get_solution_at_time(0),
        np.array([0, 0, 0, 0, 0, 0, 0, 0.99904822, -0.04361939, 0, 0, 0, 0, 0]),
        rtol=1e-05,
        atol=1e-08,
    )
    assert np.allclose(
        flight_calisto.get_solution_at_time(flight_calisto.t_final),
        np.array(
            [
                48.43719482805657,
                -14.836008075478597,
                985.9858934483618,
                -3.4415459237894554e-05,
                0.0007572309307800201,
                11.21695000766671,
                -341.1460775169661,
                0.9990482215818578,
                -0.043619387365336,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ]
        ),
        rtol=1e-02,
        atol=5e-03,
    )


def test_get_controller_observed_variables(flight_calisto_air_brakes):
    """Tests whether the method Flight.get_controller_observed_variables is
    working as intended."""
    obs_vars = flight_calisto_air_brakes.get_controller_observed_variables()
    assert isinstance(obs_vars, list)
    assert len(obs_vars) == 0


def test_initial_solution_from_flight_sets_initial_time(
    calisto_with_sensors, example_plain_env
):
    """A Flight continued from another Flight object must record ``t_initial``.
    It is needed to post-process the initial state, so a rocket carrying sensors
    or controllers used to raise ``AttributeError`` on this path.

    Arrange: fly a rocket that carries sensors.
    Act: start a second flight from the first Flight object.
    Assert: ``t_initial`` is the time the previous flight ended at.
    """
    # Arrange
    first = Flight(
        rocket=calisto_with_sensors,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
        terminate_on_apogee=True,
    )

    # Act
    second = Flight(
        rocket=calisto_with_sensors,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
        initial_solution=first,
        max_time=first.t_final + 1,
    )

    # Assert
    assert second.t_initial == first.solution[-1][0]


def test_initial_stability_margin(flight_calisto_custom_wind):
    """Test the initial_stability_margin method of the Flight class.

    Parameters
    ----------
    flight_calisto_custom_wind : rocketpy.Flight
    """
    res = flight_calisto_custom_wind.initial_stability_margin
    assert isinstance(res, float)
    assert res == flight_calisto_custom_wind.stability_margin(0)
    assert np.isclose(res, 2.05, atol=0.1)


def test_out_of_rail_stability_margin(flight_calisto_custom_wind):
    """Test the out_of_rail_stability_margin method of the Flight class.

    Parameters
    ----------
    flight_calisto_custom_wind : rocketpy.Flight
    """
    res = flight_calisto_custom_wind.out_of_rail_stability_margin
    assert isinstance(res, float)
    assert res == flight_calisto_custom_wind.stability_margin(
        flight_calisto_custom_wind.out_of_rail_time
    )
    assert np.isclose(res, 2.14, atol=0.1)


def test_export_sensor_data(flight_calisto_with_sensors):
    """Test the export of sensor data.

    Parameters
    ----------
    flight_calisto_with_sensors : Flight
        Pytest fixture for the flight of the calisto rocket with an ideal accelerometer and a gyroscope.
    """
    FlightDataExporter(flight_calisto_with_sensors).export_sensor_data(
        "test_sensor_data.json"
    )
    # read the json and parse as dict
    filename = "test_sensor_data.json"
    with open(filename, "r") as f:
        data = f.read()
        sensor_data = json.loads(data)
    # convert list of tuples into list of lists to compare with the json
    flight_calisto_with_sensors.sensors[0].measured_data[0] = [
        list(measurement)
        for measurement in flight_calisto_with_sensors.sensors[0].measured_data[0]
    ]
    flight_calisto_with_sensors.sensors[1].measured_data[1] = [
        list(measurement)
        for measurement in flight_calisto_with_sensors.sensors[1].measured_data[1]
    ]
    flight_calisto_with_sensors.sensors[2].measured_data = [
        list(measurement)
        for measurement in flight_calisto_with_sensors.sensors[2].measured_data
    ]
    assert (
        sensor_data["Accelerometer"][0]
        == flight_calisto_with_sensors.sensors[0].measured_data[0]
    )
    assert (
        sensor_data["Accelerometer"][1]
        == flight_calisto_with_sensors.sensors[1].measured_data[1]
    )
    assert (
        sensor_data["Gyroscope"] == flight_calisto_with_sensors.sensors[2].measured_data
    )
    os.remove(filename)


@pytest.mark.parametrize(
    "flight_time, expected_values",
    [
        ("t_initial", (0.25886, -0.649623, 0)),
        ("out_of_rail_time", (0.792028, -1.987634, 0)),
        ("apogee_time", (-0.669152, -0.694259, -2.115675e-14)),
        ("t_final", (0, 0, 0)),
    ],
)
def test_aerodynamic_moments(flight_calisto_custom_wind, flight_time, expected_values):
    """Tests if the aerodynamic moments in some particular points of the
    trajectory is correct. The expected values were NOT calculated by hand, it
    was just copied from the test results. The results are not expected to
    change, unless the code is changed for bug fixes or accuracy improvements.

    Parameters
    ----------
    flight_calisto_custom_wind : rocketpy.Flight
        Flight object to be tested. See the conftest.py file for more info.
    flight_time : str
        The name of the attribute of the flight object that contains the time
        of the point to be tested.
    expected_values : tuple
        The expected values of the aerodynamic moments vector at the point to
        be tested.
    """
    expected_attr, expected_moment = flight_time, expected_values

    test = flight_calisto_custom_wind
    t = getattr(test, expected_attr)
    atol = 5e-3

    assert pytest.approx(expected_moment, abs=atol) == (
        test.M1(t),
        test.M2(t),
        test.M3(t),
    ), f"Assertion error for moment vector at {expected_attr}."


@pytest.mark.parametrize(
    "flight_time, expected_values",
    [
        ("t_initial", (1.654150, 0.659142, -0.067103)),
        ("out_of_rail_time", (5.052628, 2.013361, -1.75370)),
        ("apogee_time", (2.154305, -2.076229, -0.848628)),
        ("t_final", (-0.019802, 0.012030, 159.051604)),
    ],
)
def test_aerodynamic_forces(flight_calisto_custom_wind, flight_time, expected_values):
    """Tests if the aerodynamic forces in some particular points of the
    trajectory is correct. The expected values were NOT calculated by hand, it
    was just copied from the test results. The results are not expected to
    change, unless the code is changed for bug fixes or accuracy improvements.

    Parameters
    ----------
    flight_calisto_custom_wind : rocketpy.Flight
        Flight object to be tested. See the conftest.py file for more info.
    flight_time : str
        The name of the attribute of the flight object that contains the time
        of the point to be tested.
    expected_values : tuple
        The expected values of the aerodynamic forces vector at the point to be
        tested.
    """
    expected_attr, expected_forces = flight_time, expected_values

    test = flight_calisto_custom_wind
    t = getattr(test, expected_attr)
    atol = 5e-3

    assert pytest.approx(expected_forces, abs=atol) == (
        test.R1(t),
        test.R2(t),
        test.R3(t),
    ), f"Assertion error for aerodynamic forces vector at {expected_attr}."


@pytest.mark.parametrize(
    "flight_time, expected_values",
    [
        ("t_initial", (0, 0, 0)),
        ("out_of_rail_time", (0, 2.248540, 25.700928)),
        (
            "apogee_time",
            (-11.328713, 17.626676, -0.000173),
        ),
        ("t_final", (5, 2, -5.660155)),
    ],
)
def test_velocities(flight_calisto_custom_wind, flight_time, expected_values):
    """Tests if the velocity in some particular points of the trajectory is
    correct. The expected values were NOT calculated by hand, it was just
    copied from the test results. The results are not expected to change,
    unless the code is changed for bug fixes or accuracy improvements.

    Parameters
    ----------
    flight_calisto_custom_wind : rocketpy.Flight
        Flight object to be tested. See the conftest.py file for more info.
    flight_time : str
        The name of the attribute of the flight object that contains the time
        of the point to be tested.
    expected_values : tuple
        The expected values of the velocity vector at the point to be tested.
    """
    expected_attr, expected_vel = flight_time, expected_values

    test = flight_calisto_custom_wind
    t = getattr(test, expected_attr)
    atol = 5e-3

    assert pytest.approx(expected_vel, abs=atol) == (
        test.vx(t),
        test.vy(t),
        test.vz(t),
    ), f"Assertion error for velocity vector at {expected_attr}."


@pytest.mark.parametrize(
    "flight_time, expected_values",
    [
        ("t_initial", (0, 0, 0)),
        ("out_of_rail_time", (0, 7.8067, 89.2315)),
        ("apogee_time", (0.073233, -0.062635, -9.614299)),
        ("t_final", (0, 0, 0.0019548)),
    ],
)
def test_accelerations(flight_calisto_custom_wind, flight_time, expected_values):
    """Tests if the acceleration in some particular points of the trajectory is
    correct. The expected values were NOT calculated by hand, it was just
    copied from the test results. The results are not expected to change,
    unless the code is changed for bug fixes or accuracy improvements.

    Parameters
    ----------
    flight_calisto_custom_wind : rocketpy.Flight
        Flight object to be tested. See the conftest.py file for more info.
    flight_time : str
        The name of the attribute of the flight object that contains the time
        of the point to be tested.
    expected_values : tuple
        The expected values of the acceleration vector at the point to be
        tested.
    """
    expected_attr, expected_acc = flight_time, expected_values

    test = flight_calisto_custom_wind
    t = getattr(test, expected_attr)
    atol = 5e-3

    assert pytest.approx(expected_acc, abs=atol) == (
        test.ax(t),
        test.ay(t),
        test.az(t),
    ), f"Assertion error for acceleration vector at {expected_attr}."


def test_rail_buttons_forces(flight_calisto_custom_wind):
    """Test the rail buttons forces. This tests if the rail buttons forces are
    close to the expected values. However, the expected values were NOT
    calculated by hand, it was just copied from the test results. The results
    are not expected to change, unless the code is changed for bug fixes or
    accuracy improvements.

    Parameters
    ----------
    flight_calisto_custom_wind : rocketpy.Flight
        Flight object to be tested. See the conftest.py file for more info
        regarding this pytest fixture.
    """
    test = flight_calisto_custom_wind
    atol = 5e-3
    assert pytest.approx(1.795539, abs=atol) == test.max_rail_button1_normal_force
    assert pytest.approx(0.715483, abs=atol) == test.max_rail_button1_shear_force
    assert pytest.approx(5.135214, abs=atol) == test.max_rail_button2_normal_force
    assert pytest.approx(15.020664, abs=atol) == test.max_rail_button2_shear_force


def test_max_values(flight_calisto_robust):
    """Test the max values of the flight. This tests if the max values are
    close to the expected values. However, the expected values were NOT
    calculated by hand, it was just copied from the test results. This is
    because the expected values are not easy to calculate by hand, and the
    results are not expected to change. If the results change, the test will
    fail, and the expected values must be updated. If the values are updated,
    always double check if the results are really correct. Acceptable reasons
    for changes in the results are: 1) changes in the code that improve the
    accuracy of the simulation, 2) a bug was found and fixed. Keep in mind that
    other tests may be more accurate than this one, for example, the acceptance
    tests, which are based on the results of real flights.

    Parameters
    ----------
    flight_calisto_robust : rocketpy.Flight
        Flight object to be tested. See the conftest.py file for more info
        regarding this pytest fixture.
    """
    test = flight_calisto_robust
    rtol = 5e-3
    assert pytest.approx(105.1599, rel=rtol) == test.max_acceleration_power_on
    assert pytest.approx(105.1599, rel=rtol) == test.max_acceleration
    assert pytest.approx(0.85999, rel=rtol) == test.max_mach_number
    assert pytest.approx(285.94948, rel=rtol) == test.max_speed


def test_potential_energy_increases_with_altitude(flight_calisto):
    """Test that the potential energy grows as the rocket climbs. Between
    burn out and apogee the mass is constant, so the change in potential
    energy must match m * g * dz.

    Parameters
    ----------
    flight_calisto : rocketpy.Flight
        Flight object to be tested. See the conftest.py file for more info
        regarding this pytest fixture.
    """
    test = flight_calisto
    burn_out_time = test.rocket.motor.burn_out_time
    apogee_time = test.apogee_time
    mass = test.rocket.total_mass(apogee_time)
    delta_z = test.z(apogee_time) - test.z(burn_out_time)
    initial_potential_energy = test.potential_energy(burn_out_time)
    final_potential_energy = test.potential_energy(apogee_time)
    delta_potential_energy = final_potential_energy - initial_potential_energy
    expected_delta = mass * test.env.standard_g * delta_z

    assert delta_z > 0
    assert pytest.approx(expected_delta, rel=1e-2) == delta_potential_energy


def test_potential_energy_reference_and_total_energy(flight_calisto):
    """Test that the potential energy is zero at sea level and positive
    above it, and that the total energy is the kinetic plus the potential
    energy.

    Parameters
    ----------
    flight_calisto : rocketpy.Flight
        Flight object to be tested. See the conftest.py file for more info
        regarding this pytest fixture.
    """
    test = flight_calisto
    apogee_time = test.apogee_time

    assert test.z(test.t_initial) == pytest.approx(0)
    assert test.potential_energy(test.t_initial) == pytest.approx(0, abs=1e-6)
    assert test.potential_energy(apogee_time) > 0
    assert test.total_energy(apogee_time) == pytest.approx(
        test.kinetic_energy(apogee_time) + test.potential_energy(apogee_time)
    )


def _drag_free_ballistic_flight(
    gravity=None, initial_altitude=100.0, initial_speed=200.0
):
    """Build a zero-drag, constant-mass Flight that coasts from an initial
    vertical speed until apogee.

    Aerodynamics, thrust and rail constraints are removed so the only force
    doing work is gravity. That isolates ``Flight.potential_energy`` against
    the ``Environment.gravity`` model used by the integrator.

    Parameters
    ----------
    gravity : int, float, callable, optional
        Passed to ``Environment(gravity=...)``. ``None`` keeps the default
        Somigliana model.
    initial_altitude : float, optional
        Geometric height above sea level at t = 0, in meters.
    initial_speed : float, optional
        Upward inertial speed at t = 0, in meters per second.

    Returns
    -------
    rocketpy.Flight
        Completed trajectory terminated at apogee.
    """
    environment = Environment(gravity=gravity)
    rocket = Rocket(
        radius=0.0635,
        mass=10.0,
        inertia=(1, 1, 0.1),
        power_off_drag=0,
        power_on_drag=0,
        center_of_mass_without_motor=0,
    )
    initial_solution = [
        0,
        0,
        0,
        initial_altitude,
        0,
        0,
        initial_speed,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
    ]
    return Flight(
        rocket=rocket,
        environment=environment,
        rail_length=1,
        inclination=90,
        heading=0,
        initial_solution=initial_solution,
        terminate_on_apogee=True,
        max_time=60,
    )


def test_potential_energy_matches_constant_gravity_mg_dz():
    """With user-defined constant gravity, the potential difference over an
    altitude change equals ``m * g * dz``. The sign stays the develop
    convention: potential increases as the rocket climbs.

    The hard-coded inverse-square ``mu`` on develop is not 9.81, so this
    assertion fails there (issue #1216).
    """
    gravity = 9.81
    flight = _drag_free_ballistic_flight(gravity=gravity)
    mass = flight.rocket.total_mass(flight.apogee_time)
    delta_z = flight.z(flight.apogee_time) - flight.z(flight.t_initial)
    delta_potential = flight.potential_energy(
        flight.apogee_time
    ) - flight.potential_energy(flight.t_initial)
    expected_delta = mass * gravity * delta_z

    assert delta_z > 0
    assert delta_potential > 0
    assert delta_potential == pytest.approx(expected_delta, rel=1e-6)


def test_total_energy_conserved_drag_free_default_gravity():
    """On a drag-free coast with default Somigliana gravity, total energy
    must not drift with the ~0.18% / ~367 J mismatch of the old inverse-
    square ``mu`` formula (issue #1216).

    The remaining residual is integrator truncation. The relative
    tolerance of ``1e-4`` is about 20 times tighter than the ~1.8e-3
    drift measured on develop for this trajectory, and still well above
    the ~1e-6 Runge-Kutta residual of a consistent potential.
    """
    flight = _drag_free_ballistic_flight()
    t_initial = flight.t_initial
    t_apogee = flight.apogee_time
    delta_potential = flight.potential_energy(t_apogee) - flight.potential_energy(
        t_initial
    )
    energy_drift = flight.total_energy(t_apogee) - flight.total_energy(t_initial)

    assert delta_potential > 0
    # Documented against the issue: ~0.18% of m*g*dz, ~367 J on this coast.
    assert abs(energy_drift) == pytest.approx(0, abs=1e-4 * delta_potential)


def test_potential_energy_matches_altitude_dependent_gravity_integral():
    """Altitude-dependent user gravity must be integrated, not replaced by
    a hard-coded inverse-square law. The potential difference is
    ``m * ∫_{z0}^{z1} g(h) dh``, still positive as altitude increases.
    """

    def gravity(height):
        return 9.81 - height / 1e5

    flight = _drag_free_ballistic_flight(gravity=gravity)
    mass = flight.rocket.total_mass(flight.apogee_time)
    z_initial = flight.z(flight.t_initial)
    z_apogee = flight.z(flight.apogee_time)
    expected_delta = mass * (
        9.81 * (z_apogee - z_initial) - (z_apogee**2 - z_initial**2) / 2e5
    )
    delta_potential = flight.potential_energy(
        flight.apogee_time
    ) - flight.potential_energy(flight.t_initial)

    assert z_apogee > z_initial
    assert delta_potential > 0
    assert delta_potential == pytest.approx(expected_delta, rel=1e-5)


def test_potential_energy_with_callable_gravity_assigned_on_environment():
    """Users can replace ``env.gravity`` with a non-discretized Function
    after construction. Potential energy must still integrate that model.
    """
    flight = _drag_free_ballistic_flight(gravity=9.81)
    flight.env.gravity = Function(lambda height: 9.81 - height / 1e5)

    assert not flight.env.gravity.is_array_source()

    mass = flight.rocket.total_mass(flight.apogee_time)
    z_initial = flight.z(flight.t_initial)
    z_apogee = flight.z(flight.apogee_time)
    expected_delta = mass * (
        9.81 * (z_apogee - z_initial) - (z_apogee**2 - z_initial**2) / 2e5
    )
    delta_potential = flight.potential_energy(
        flight.apogee_time
    ) - flight.potential_energy(flight.t_initial)

    assert z_apogee > z_initial
    assert delta_potential > 0
    assert delta_potential == pytest.approx(expected_delta, rel=1e-4)
    assert not flight.env.gravity.is_array_source()


def test_potential_energy_extrapolates_gravity_above_sampled_domain():
    """A short gravity table must keep using constant extrapolation of
    ``g`` above its last sample, matching the potential implied by
    ``F_z = -m g(z)``.
    """
    flight = _drag_free_ballistic_flight(gravity=9.81)
    flight.env.gravity = Function(
        [(0, 9.81), (1000, 9.80)],
        interpolation="linear",
        extrapolation="constant",
    )
    mass = flight.rocket.total_mass(flight.apogee_time)
    z_initial = flight.z(flight.t_initial)
    z_apogee = flight.z(flight.apogee_time)
    expected_delta = mass * (
        9.81 * (1000 - z_initial)
        - (1000**2 - z_initial**2) / 2e5
        + 9.80 * (z_apogee - 1000)
    )
    delta_potential = flight.potential_energy(
        flight.apogee_time
    ) - flight.potential_energy(flight.t_initial)

    assert z_apogee > 1000
    assert delta_potential == pytest.approx(expected_delta, rel=1e-6)


@pytest.mark.parametrize("callable_gravity", [False, True], ids=["array", "callable"])
def test_gravity_integral_is_nan_at_a_nan_altitude(callable_gravity):
    """``potential_energy`` integrates the gravity up to each altitude, so a
    NaN altitude must give NaN rather than a finite (often zero) value, for
    both kinds of gravity.
    """
    gravity = Environment(gravity=9.81).gravity
    if callable_gravity:
        gravity = Function(lambda height: 9.81)

    assert np.isnan(gravity.integral(0, np.nan))
    assert gravity.integral(0, 100.0) == pytest.approx(9.81 * 100.0)


@pytest.mark.parametrize(
    "flight_time_attr",
    ["t_initial", "out_of_rail_time", "apogee_time", "t_final"],
)
def test_axial_acceleration(flight_calisto_custom_wind, flight_time_attr):
    """Tests the axial_acceleration property by manually calculating the
    dot product of the acceleration vector and the attitude vector at
    specific time steps.

    Parameters
    ----------
    flight_calisto_custom_wind : rocketpy.Flight
        Flight object to be tested.
    flight_time_attr : str
        The name of the attribute of the flight object that contains the time
        of the point to be tested.
    """
    flight = flight_calisto_custom_wind
    t = getattr(flight, flight_time_attr)

    calculated_axial_acc = flight.axial_acceleration(t)

    expected_axial_acc = (
        flight.ax(t) * flight.attitude_vector_x(t)
        + flight.ay(t) * flight.attitude_vector_y(t)
        + flight.az(t) * flight.attitude_vector_z(t)
    )

    assert pytest.approx(expected_axial_acc, abs=1e-9) == calculated_axial_acc


def test_effective_rail_length(flight_calisto_robust, flight_calisto_nose_to_tail):
    """Tests the effective rail length of the flight simulation. The expected
    values are calculated by hand, and should be valid as long as the rail
    length and the position of the buttons and nozzle do not change in the
    fixtures. If the fixtures change, this test must be updated. It is important
    to keep

    Parameters
    ----------
    flight_calisto_robust : rocketpy.Flight
        Flight object to be tested. See the conftest.py file for more info
        regarding this pytest fixture.
    flight_calisto_nose_to_tail : rocketpy.Flight
        Flight object to be tested. The difference here is that the rocket is
        defined with the "nose_to_tail" orientation instead of the
        "tail_to_nose" orientation. See the conftest.py file for more info
        regarding this pytest fixture.
    """
    test1 = flight_calisto_robust
    test2 = flight_calisto_nose_to_tail
    atol = 1e-8

    rail_length = 5.2
    upper_button_position = 0.082
    lower_button_position = -0.618
    nozzle_position = -1.373

    effective_1rl = rail_length - abs(upper_button_position - nozzle_position)
    effective_2rl = rail_length - abs(lower_button_position - nozzle_position)

    # test 1: Rocket with "tail_to_nose" orientation
    assert pytest.approx(test1.effective_1rl, abs=atol) == effective_1rl
    assert pytest.approx(test1.effective_2rl, abs=atol) == effective_2rl
    # test 2: Rocket with "nose_to_tail" orientation
    assert pytest.approx(test2.effective_1rl, abs=atol) == effective_1rl
    assert pytest.approx(test2.effective_2rl, abs=atol) == effective_2rl


def test_surface_wind(flight_calisto_custom_wind):
    """Tests the surface wind of the flight simulation. The expected values
    are provided by the definition of the 'light_calisto_custom_wind' fixture.
    If the fixture changes, this test must be updated.

    Parameters
    ----------
    flight_calisto_custom_wind : rocketpy.Flight
        Flight object to be tested. See the conftest.py file for more info
        regarding this pytest fixture.
    """
    test = flight_calisto_custom_wind
    atol = 1e-8
    assert pytest.approx(2.0, abs=atol) == test.frontal_surface_wind
    assert pytest.approx(-5.0, abs=atol) == test.lateral_surface_wind


@pytest.mark.skip(reason="legacy tests")
@pytest.mark.parametrize(
    "rail_length, out_of_rail_time",
    [
        (0.52, 0.5180212542878443),
        (5.2, 5.180378138072207),
        (50.2, 50.00897551720473),
        (100000, 100003.35594050681),
    ],
)
def test_rail_length(calisto_robust, example_plain_env, rail_length, out_of_rail_time):
    """Tests the rail length parameter of the Flight class. This test simply
    simulate the flight using different rail lengths and checks if the expected
    out of rail altitude is achieved. Four different rail lengths are
    tested: 0.001, 1, 10, and 100000 meters. This provides a good test range.
    Currently, if a rail length of 0 is used, the simulation will fail in a
    ZeroDivisionError, which is not being tested here.

    Parameters
    ----------
    calisto_robust : rocketpy.Rocket
        The rocket to be simulated. In this case, the fixture rocket is used.
        See the conftest.py file for more information.
    example_plain_env : rocketpy.Environment
        The environment to be simulated. In this case, the fixture environment
        is used. See the conftest.py file for more information.
    rail_length : float, int
        The length of the rail in meters. It must be a positive number. See the
        Flight class documentation for more information.
    out_of_rail_time : float, int
        The expected time at which the rocket leaves the rail in seconds.
    """
    test_flight = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=rail_length,
        inclination=85,
        heading=0,
        terminate_on_apogee=True,
    )
    assert abs(test_flight.z(test_flight.out_of_rail_time) - out_of_rail_time) < 1e-6


@patch("matplotlib.pyplot.show")
def test_lat_lon_conversion_robust(mock_show, example_spaceport_env, calisto_robust):  # pylint: disable=unused-argument
    test_flight = Flight(
        rocket=calisto_robust,
        environment=example_spaceport_env,
        rail_length=5.2,
        inclination=85,
        heading=45,
    )

    # Check for initial and final lat/lon coordinates based on launch pad coordinates
    assert abs(test_flight.latitude(0)) - abs(test_flight.env.latitude) < 1e-6
    assert abs(test_flight.longitude(0)) - abs(test_flight.env.longitude) < 1e-6
    assert test_flight.latitude(test_flight.t_final) > test_flight.env.latitude
    assert test_flight.longitude(test_flight.t_final) > test_flight.env.longitude


@patch("matplotlib.pyplot.show")
def test_lat_lon_conversion_from_origin(mock_show, example_plain_env, calisto_robust):  # pylint: disable=unused-argument
    "additional tests to capture incorrect behaviors during lat/lon conversions"

    test_flight = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
    )

    assert abs(test_flight.longitude(test_flight.t_final)) < 1e-4
    assert test_flight.latitude(test_flight.t_final) > 0


@pytest.mark.parametrize("wind_u, wind_v", [(0, 10), (0, -10), (10, 0), (-10, 0)])
@pytest.mark.parametrize(
    "static_margin, max_time",
    [(-0.1, 2), (-0.01, 5), (0, 5), (0.01, 20), (0.1, 20), (1.0, 20)],
)
def test_stability_static_margins(
    wind_u, wind_v, static_margin, max_time, example_plain_env, dummy_empty_motor
):
    """Test stability margins for a constant velocity flight, 100 m/s, wind a
    lateral wind speed of 10 m/s. Rocket has infinite mass to prevent side motion.
    Check if a restoring moment exists depending on static margins.

    Parameters
    ----------
    wind_u : float
        Wind speed in the x direction
    wind_v : float
        Wind speed in the y direction
    static_margin : float
        Static margin to be tested
    max_time : float
        Maximum time to be simulated
    example_plain_env : rocketpy.Environment
        This is a fixture.
    dummy_empty_motor : rocketpy.SolidMotor
        This is a fixture.
    """

    # Create an environment with ZERO gravity to keep the rocket's speed constant
    example_plain_env.set_atmospheric_model(
        type="custom_atmosphere",
        wind_u=wind_u,
        wind_v=wind_v,
        pressure=101325,
        temperature=300,
    )
    # Make sure that the free_stream_mach will always be 0, so that the rocket
    # behaves as the STATIC (free_stream_mach=0) margin predicts
    example_plain_env.speed_of_sound = Function(1e16)

    # create a rocket with zero drag and huge mass to keep the rocket's speed constant
    dummy_rocket = Rocket(
        radius=0.0635,
        mass=1e16,
        inertia=(1, 1, 0.034),
        power_off_drag=0,
        power_on_drag=0,
        center_of_mass_without_motor=0,
    )
    dummy_rocket.set_rail_buttons(0.082, -0.618)
    dummy_rocket.add_motor(dummy_empty_motor, position=-1.373)

    setup_rocket_with_given_static_margin(dummy_rocket, static_margin)

    # Simulate
    init_pos = [0, 0, 100]  # Start at 100 m of altitude
    init_vel = [0, 0, 100]  # Start at 100 m/s
    init_att = [1, 0, 0, 0]  # Inclination of 90 deg and heading of 0 deg
    init_angvel = [0, 0, 0]
    initial_solution = [0] + init_pos + init_vel + init_att + init_angvel
    test_flight = Flight(
        rocket=dummy_rocket,
        rail_length=1,
        environment=example_plain_env,
        initial_solution=initial_solution,
        max_time=max_time,
        max_time_step=1e-2,
        verbose=False,
    )

    # Check stability according to static margin
    if wind_u == 0:
        moments = test_flight.M1.get_source()[:, 1]
        wind_sign = np.sign(wind_v)
    else:  # wind_v == 0
        moments = test_flight.M2.get_source()[:, 1]
        wind_sign = -np.sign(wind_u)

    if static_margin > 0:
        assert np.max(moments) * np.min(moments) < 0
    elif static_margin < 0:
        assert np.all(moments / wind_sign <= 0)
    else:  # static_margin == 0
        assert np.all(np.abs(moments) <= 1e-10)


def test_max_acceleration_power_off_time_with_controllers(
    flight_calisto_air_brakes,
):
    """Test that max_acceleration_power_off_time returns a valid time when
    controllers are present (e.g., air brakes). This is a regression test for
    a bug where the time was always returned as 0.0.

    Parameters
    ----------
    flight_calisto_air_brakes : rocketpy.Flight
        Flight object with air brakes. See the conftest.py file for more info
        regarding this pytest fixture.
    """
    test = flight_calisto_air_brakes
    burn_out_time = test.rocket.motor.burn_out_time

    # The max_acceleration_power_off_time should be at or after motor burn out
    # It should NOT be 0.0, which was the bug behavior
    assert test.max_acceleration_power_off_time > 0, (
        "max_acceleration_power_off_time should not be zero"
    )
    assert test.max_acceleration_power_off_time >= burn_out_time - 0.01, (
        f"max_acceleration_power_off_time ({test.max_acceleration_power_off_time}) "
        f"should be at or after burn_out_time ({burn_out_time})"
    )

    # Also verify max_acceleration_power_off is positive
    assert test.max_acceleration_power_off > 0, (
        "max_acceleration_power_off should be greater than zero"
    )


# ---------------------------------------------------------------------------
# The equations of motion themselves, evaluated on a fixed state
# ---------------------------------------------------------------------------


def _coasting_state(flight, seconds_after_burnout=3.0):
    """Return ``(t, state)`` a few seconds into the coast of a flown flight."""
    t = flight.rocket.motor.burn_out_time + seconds_after_burnout
    return t, list(flight.get_solution_at_time(t)[1:])


def _burning_state(flight, seconds_after_ignition=1.5):
    """Return ``(t, state)`` during the motor burn of a flown flight."""
    t = flight.rocket.motor.burn_start_time + seconds_after_ignition
    return t, list(flight.get_solution_at_time(t)[1:])


def _with_rates(state, w1=0.0, w2=0.0, w3=0.0):
    return [*state[:10], w1, w2, w3]


@pytest.mark.parametrize("derivative", [Flight.u_dot, Flight.u_dot_generalized])
def test_an_angular_rate_is_aerodynamically_damped(flight_calisto_robust, derivative):
    """A rate about any body axis must produce an angular acceleration against it.

    The solid propulsion equations once zeroed the rates before the
    aerodynamics, so no rate was ever damped: a canted fin spun the rocket up
    without bound. This checks each axis on a coasting state, for both sets of
    equations.
    """
    flight = flight_calisto_robust
    t, state = _coasting_state(flight)
    at_rest = derivative(flight, t, state)
    for axis, rate in ((0, 2.0), (1, 2.0), (2, 20.0)):
        slot = 10 + axis
        positive = derivative(flight, t, _with_rates(state, **{f"w{axis + 1}": rate}))
        negative = derivative(flight, t, _with_rates(state, **{f"w{axis + 1}": -rate}))
        assert positive[slot] < at_rest[slot] < negative[slot], f"axis {axis + 1}"
        # damping is close to linear in the rate at these magnitudes
        assert positive[slot] - at_rest[slot] == pytest.approx(
            -(negative[slot] - at_rest[slot]), rel=0.2
        )


def test_solid_propulsion_and_generalized_equations_agree_when_rotating(
    flight_calisto_robust,
):
    """With a pitch rate applied, both models give the same damping moment.

    They differ in how variable mass is handled, not in the aerodynamics, so
    the angular acceleration a rate produces must agree closely.
    """
    flight = flight_calisto_robust
    t, state = _coasting_state(flight)
    pitching = _with_rates(state, w1=2.0)
    solid = Flight.u_dot(flight, t, pitching)
    generalized = Flight.u_dot_generalized(flight, t, pitching)
    assert solid[10] == pytest.approx(generalized[10], rel=0.1)
    assert solid[3:6] == pytest.approx(generalized[3:6], rel=0.05)


def test_solid_propulsion_roll_gives_no_lateral_acceleration_in_the_burn(
    flight_calisto_robust,
):
    """The propellant sits on the rocket axis, so a roll does not move it.

    The solid propulsion equations once wrote the propellant offset along a
    lateral body axis. A roll rate then pushed the rocket sideways while the
    motor burned (about 30 m/s² at 20 rad/s on this rocket).
    """
    flight = flight_calisto_robust
    t, state = _burning_state(flight)
    still = Flight.u_dot(flight, t, _with_rates(state))
    rolling = Flight.u_dot(flight, t, _with_rates(state, w3=20.0))
    assert flight.rocket.motor.propellant_mass(t) > 1
    assert rolling[3:6] == pytest.approx(still[3:6], abs=1e-6)


def test_solid_propulsion_and_generalized_equations_agree_in_the_burn(
    flight_calisto_robust,
):
    """While the motor burns and the rocket rotates, both models must agree.

    The linear acceleration checks the propellant offset terms. The change in
    pitch acceleration caused by a pitch rate checks the damping, which
    includes the rate of change of the inertia. The models still differ in how
    the mass flow is handled, hence the tolerances.
    """
    flight = flight_calisto_robust
    t, state = _burning_state(flight)
    still = _with_rates(state)
    rotating = _with_rates(state, w1=1.5, w2=-1.0, w3=15.0)
    pitching = _with_rates(state, w1=2.0)

    solid = Flight.u_dot(flight, t, rotating)
    generalized = Flight.u_dot_generalized(flight, t, rotating)
    assert solid[3:6] == pytest.approx(generalized[3:6], abs=0.3)

    damping = [
        derivative(flight, t, pitching)[10] - derivative(flight, t, still)[10]
        for derivative in (Flight.u_dot, Flight.u_dot_generalized)
    ]
    assert damping[0] < 0
    assert damping[0] == pytest.approx(damping[1], rel=0.03)


# Parachute triggers while the rocket is still on the rail


def _calisto_with_early_chute(calisto_motorless, cesaroni_m1670, trigger):
    """Calisto on a 5.2 m rail (exit at about 0.363 s) with one early chute."""
    rocket = calisto_motorless
    rocket.add_motor(cesaroni_m1670, position=-1.373)
    rocket.add_nose(length=0.55829, kind="vonKarman", position=1.160)
    rocket.add_trapezoidal_fins(
        4, root_chord=0.120, tip_chord=0.040, span=0.100, position=-1.168
    )
    rocket.set_rail_buttons(0.0818, -0.6182, 45)
    rocket.add_parachute("early", cd_s=1.0, trigger=trigger, sampling_rate=100, lag=0)
    return rocket


def _fly(rocket, env, **kwargs):
    return Flight(
        rocket=rocket,
        environment=env,
        rail_length=5.2,
        inclination=85,
        heading=0,
        terminate_on_apogee=False,
        max_time=600,
        **kwargs,
    )


@pytest.mark.parametrize("time_overshoot", [True, False])
@pytest.mark.parametrize("t_deploy", [0.05, 0.2, 0.3])
def test_time_trigger_before_rail_exit_is_refused(
    calisto_motorless, cesaroni_m1670, example_plain_env, t_deploy, time_overshoot
):
    """Deploying on the rail used to end in 'No valid roots found' or, for
    later times, in a flight that silently lost the parachute."""
    rocket = _calisto_with_early_chute(
        calisto_motorless, cesaroni_m1670, ("time", t_deploy)
    )
    with pytest.raises(
        ValueError,
        match=(
            rf"Parachute 'early' is set to deploy at {t_deploy:g} s, "
            r"before the rocket leaves the rail at 0\.363 s"
        ),
    ):
        _fly(rocket, example_plain_env, time_overshoot=time_overshoot)


def test_callable_trigger_on_the_rail_is_refused(
    calisto_motorless, cesaroni_m1670, example_plain_env
):
    """A callable that fires on the rail is as impossible as a time trigger."""
    rocket = _calisto_with_early_chute(
        calisto_motorless, cesaroni_m1670, lambda p, h, y: y[2] > 0.5
    )
    with pytest.raises(ValueError, match="before the rocket leaves the rail"):
        _fly(rocket, example_plain_env)


@pytest.mark.parametrize("time_overshoot", [True, False])
def test_time_trigger_after_rail_exit_still_deploys(
    calisto_motorless, cesaroni_m1670, example_plain_env, time_overshoot
):
    rocket = _calisto_with_early_chute(calisto_motorless, cesaroni_m1670, ("time", 1.0))
    flight = _fly(rocket, example_plain_env, time_overshoot=time_overshoot)
    assert [(round(t, 6), p.name) for t, p in flight.parachute_events] == [
        (1.0, "early")
    ]


def test_atol_given_as_numpy_array(calisto, example_plain_env):
    """An absolute tolerance per state variable must give the same flight
    whether it is a list or a NumPy array."""
    options = {"rail_length": 5.2, "terminate_on_apogee": True, "max_time": 1}

    from_list = Flight(calisto, example_plain_env, atol=13 * [1e-6], **options)
    from_array = Flight(calisto, example_plain_env, atol=np.full(13, 1e-6), **options)

    np.testing.assert_array_equal(from_array.atol, from_list.atol)
    np.testing.assert_array_equal(from_array.solution, from_list.solution)


@pytest.mark.parametrize(
    "atol",
    [
        0,
        0.0,
        13 * [0],
        np.zeros(13),
        2 * [0] + 11 * [1e-3],
        np.array(2 * [0] + 11 * [1e-3]),
    ],
)
def test_atol_of_zero_for_a_state_that_starts_at_zero_is_refused(
    calisto, example_plain_env, atol
):
    """A state variable that starts at zero, as x and y do at launch, has no
    tolerance at all if its absolute tolerance is zero too. LSODA fails on the
    first step then and RK45 never finishes it."""
    with pytest.raises(ValueError, match="atol"):
        Flight(calisto, example_plain_env, rail_length=5.2, max_time=1, atol=atol)


@pytest.mark.parametrize("ode_solver", ["LSODA", "RK45"])
def test_atol_of_zero_is_accepted_if_no_state_starts_at_zero(
    calisto, example_plain_env, ode_solver
):
    """The relative tolerance is enough for a flight that starts from a state
    without zeros."""
    initial_solution = [0, 10, 10, 500, 1, 1, 80, 0.99, 0.05, 0.05, 0.05]
    initial_solution += [0.01, 0.01, 0.01]

    flight = Flight(
        calisto,
        example_plain_env,
        rail_length=5.2,
        initial_solution=initial_solution,
        max_time=0.5,
        atol=13 * [0],
        ode_solver=ode_solver,
    )

    assert flight.t_final == pytest.approx(0.5)


@pytest.mark.parametrize("atol", [[], 5 * [0]])
def test_atol_of_wrong_length_is_reported_as_such(calisto, example_plain_env, atol):
    """The message must name the length, not the zeros."""
    with pytest.raises(ValueError, match="wrong shape"):
        Flight(calisto, example_plain_env, rail_length=5.2, max_time=1, atol=atol)


def test_lsoda_min_step_probe_matches_the_installed_scipy():
    """SciPy 1.17 and 1.18 drop LSODA's min_step (scipy/scipy#25827)."""
    dropped = scipy.__version__.split(".")[:2] in (["1", "17"], ["1", "18"])

    assert flight_module._lsoda_takes_min_step() == (not dropped)


def test_min_time_step_is_applied_or_reported(calisto, example_plain_env):
    """A minimum step above what the flight needs must not pass in silence:
    either SciPy drops it, or the solver fails on it."""
    with pytest.warns(UserWarning, match=r"min_time_step=0\.05 s"):
        flight = Flight(
            calisto,
            example_plain_env,
            rail_length=5.2,
            terminate_on_apogee=True,
            min_time_step=0.05,
        )

    assert np.all(np.diff([row[0] for row in flight.solution]) > 0)


def test_dropped_min_time_step_is_warned_about_once(
    calisto, example_plain_env, monkeypatch
):
    """A flight has several phases, each with its own solver, but the option is
    only reported once."""
    monkeypatch.setattr(flight_module, "_lsoda_takes_min_step", lambda: False)

    with pytest.warns(UserWarning) as record:
        Flight(
            calisto,
            example_plain_env,
            rail_length=5.2,
            terminate_on_apogee=True,
            min_time_step=1e-6,
        )

    assert sum("has no effect" in str(w.message) for w in record) == 1


@pytest.mark.parametrize(
    "min_time_step, ode_solver", [(0, "LSODA"), (0, "RK45"), (1e-6, "RK45")]
)
def test_no_min_time_step_warning_by_default_or_for_other_solvers(
    calisto, example_plain_env, monkeypatch, min_time_step, ode_solver
):
    """The warning is about LSODA dropping a value the user has set. SciPy has
    its own for the other solvers, which also needs a value to be set."""
    monkeypatch.setattr(flight_module, "_lsoda_takes_min_step", lambda: False)

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        Flight(
            calisto,
            example_plain_env,
            rail_length=5.2,
            max_time=1,
            min_time_step=min_time_step,
            ode_solver=ode_solver,
        )

    messages = [str(w.message) for w in record]
    assert not any("has no effect" in m for m in messages)
    assert any("have no effect" in m for m in messages) == (min_time_step > 0)


@pytest.mark.parametrize("min_time_step", [0, 1e-6])
def test_a_failed_solver_step_ends_the_flight_where_it_failed(
    flight_calisto_robust,
    calisto_robust,
    example_spaceport_env,
    monkeypatch,
    min_time_step,
):
    """The failed step must not be stored, nor the later phases run. Here the
    solver fails while the drogue is still opening. The message blames
    ``min_time_step`` only if it was set."""
    fail_at = flight_calisto_robust.apogee_time + 0.5
    drogue_opens = flight_calisto_robust.parachute_events[0][0] + 1.5

    class FailsAfterApogee(LSODA):
        """LSODA whose steps fail once it is past ``fail_at``."""

        def _step_impl(self):
            if self.t >= fail_at and self.t_old is not None:
                return False, "repeated convergence failures"
            return super()._step_impl()

    monkeypatch.setitem(flight_module.ODE_SOLVER_MAP, "LSODA", FailsAfterApogee)
    monkeypatch.setattr(flight_module, "_lsoda_takes_min_step", lambda: True)

    with pytest.warns(
        UserWarning,
        match=r"solver failed at t=\d+\.\d+ s \(repeated convergence failures\)",
    ) as record:
        flight = Flight(
            calisto_robust,
            example_spaceport_env,
            rail_length=5.2,
            inclination=85,
            heading=0,
            min_time_step=min_time_step,
        )

    times = [row[0] for row in flight.solution]
    warning = next(w for w in record if "solver failed" in str(w.message))
    assert np.all(np.diff(times) > 0)
    assert fail_at <= flight.t_final < drogue_opens
    assert times[-1] == flight.t_final
    assert flight.flight_phases[-1].t == flight.t_final
    assert flight.x(flight.t_final) == pytest.approx(flight.solution[-1][1])
    assert ("likely cause" in str(warning.message)) == (min_time_step > 0)
    assert warning.filename == __file__


def test_a_solver_failing_on_the_first_step_of_the_flight_raises(
    calisto_robust, example_spaceport_env, monkeypatch
):
    """There is no flight to return, so the solver's message must be raised."""

    class AlwaysFails(LSODA):
        """LSODA that never completes a step."""

        def _step_impl(self):
            return False, "repeated convergence failures"

    monkeypatch.setitem(flight_module.ODE_SOLVER_MAP, "LSODA", AlwaysFails)

    with pytest.raises(
        RuntimeError, match=r"first step .*repeated convergence failures"
    ):
        Flight(calisto_robust, example_spaceport_env, rail_length=5.2)


def test_the_lsoda_reason_replaces_its_generic_step_message(
    calisto_robust, example_spaceport_env, monkeypatch
):
    """SciPy returns one message for every LSODA failure, and keeps the reason
    on the integrator."""

    class AlwaysFails(LSODA):
        """LSODA that fails as SciPy does on repeated convergence failures."""

        def _step_impl(self):
            self._lsoda_solver._integrator.istate = -5
            return False, "Unexpected istate in LSODA."

    monkeypatch.setitem(flight_module.ODE_SOLVER_MAP, "LSODA", AlwaysFails)

    with pytest.raises(RuntimeError, match="Repeated convergence failures"):
        Flight(calisto_robust, example_spaceport_env, rail_length=5.2)


def test_missing_lsoda_internals_keep_the_solver_message(
    calisto_robust, example_spaceport_env, monkeypatch
):
    """The reason is read from private SciPy attributes, which may be renamed."""

    class AlwaysFails(LSODA):
        """LSODA without the private solver, as after a SciPy rename."""

        def _step_impl(self):
            del self._lsoda_solver
            return False, "Unexpected istate in LSODA."

    monkeypatch.setitem(flight_module.ODE_SOLVER_MAP, "LSODA", AlwaysFails)

    with pytest.raises(RuntimeError, match="Unexpected istate in LSODA"):
        Flight(calisto_robust, example_spaceport_env, rail_length=5.2)


def test_a_solver_failing_on_the_second_step_of_the_flight_ends_it_there(
    calisto_robust, example_spaceport_env, monkeypatch
):
    """A single good step is enough for a flight, parachute signals included."""

    class FailsSecondStep(LSODA):
        """LSODA that completes a single step."""

        def _step_impl(self):
            if self.t_old is not None:
                return False, "repeated convergence failures"
            return super()._step_impl()

    monkeypatch.setitem(flight_module.ODE_SOLVER_MAP, "LSODA", FailsSecondStep)

    with pytest.warns(UserWarning, match="solver failed"):
        flight = Flight(calisto_robust, example_spaceport_env, rail_length=5.2)

    assert len(flight.solution) == 2
    assert flight.t_final == flight.solution[-1][0] > 0
    assert all(p.clean_pressure_signal for p in calisto_robust.parachutes)


def test_a_solver_failing_on_the_first_step_of_a_phase_ends_the_flight_there(
    calisto_robust, example_spaceport_env, monkeypatch, caplog
):
    """A solver can fail before making any progress on a later phase. The
    flight ends where that phase starts, with no message about phases starting
    together."""

    class FailsFirstStep(LSODA):
        """LSODA whose first step fails, except at the start of the flight."""

        def _step_impl(self):
            if self.t_old is None and self.t > 0:
                return False, "repeated convergence failures"
            return super()._step_impl()

    monkeypatch.setitem(flight_module.ODE_SOLVER_MAP, "LSODA", FailsFirstStep)

    with pytest.warns(
        UserWarning, match=r"solver failed .*repeated convergence failures"
    ):
        flight = Flight(
            calisto_robust,
            example_spaceport_env,
            rail_length=5.2,
            inclination=85,
            heading=0,
        )

    times = [row[0] for row in flight.solution]
    assert np.all(np.diff(times) > 0)
    assert flight.t_final == times[-1] > 0
    assert flight.flight_phases[-1].t == flight.t_final
    assert "starting together" not in caplog.text
