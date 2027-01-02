import json
import os
import warnings
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib as plt
import numpy as np
import pytest
from scipy import optimize
from scipy.integrate import LSODA

from rocketpy import (
    Components,
    Environment,
    Event,
    Flight,
    Function,
    GenericMotor,
    LinearGenericSurface,
    Rocket,
)
from rocketpy.mathutils.vector_matrix import Vector
from rocketpy.rocket._helpers import (
    aerodynamic_damping,
    corrective_and_damping_moments,
    lateral_inertia_and_rate,
)
from rocketpy.simulation import FlightDataExporter
from rocketpy.simulation import flight as flight_module
from rocketpy.simulation.helpers.flight_derivatives import u_dot, u_dot_generalized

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


def test_solution_time_is_monotonically_non_decreasing(flight_calisto_robust):
    """Test that solution timestamps never go backwards across all phase transitions.

    This covers flights with exact-time events and new flight phases (drogue and
    main parachute deployments), which are the scenarios most likely to produce
    out-of-order timestamps at phase boundaries.

    Parameters
    ----------
    flight_calisto_robust : rocketpy.Flight
        Full flight with both drogue and main parachutes enabled.
    """
    times = flight_calisto_robust.solution.time
    backward_steps = np.where(np.diff(times) < 0)[0]
    assert backward_steps.size == 0, (
        f"Solution time goes backward at {backward_steps.size} step(s). "
        f"First occurrence: index {backward_steps[0]}, "
        f"t={times[backward_steps[0]]:.6f} -> t={times[backward_steps[0] + 1]:.6f}"
    )
    # Confirm both parachutes actually fired so the phase transitions were exercised
    assert len(flight_calisto_robust.parachute_events) >= 2, (
        "Expected at least 2 parachute events (drogue + main) but got "
        f"{len(flight_calisto_robust.parachute_events)}"
    )


def test_a_failed_solver_step_ends_the_flight_where_it_failed(
    flight_calisto_robust, calisto_robust, example_spaceport_env, monkeypatch
):
    """A failed solver step leaves the solver where it was. The flight must
    end there, with a warning, instead of storing the failed step as a copy
    of the last row and jumping, with that frozen state, to the next phase.

    Here LSODA fails half a second after apogee, while the drogue is still
    opening (its lag is 1.5 s), as it did in a multistage simulation. Before,
    the flight then skipped the rest of the lag: ~1 s of falling lost, the
    parachute phase started from the old state, and ``flight.x`` failed on
    the repeated time.
    """
    fail_at = flight_calisto_robust.apogee_time + 0.5
    drogue_opens = flight_calisto_robust.parachute_events[0][0] + 1.5

    class FailsAfterApogee(LSODA):
        """LSODA whose steps fail, as on repeated convergence failures,
        once it is past ``fail_at`` and has made a step (as the real one
        did: a failure leaves the solver where its last good step ended)."""

        def _step_impl(self):
            if self.t >= fail_at and self.t_old is not None:
                return False, "repeated convergence failures"
            return super()._step_impl()

    monkeypatch.setitem(flight_module.ODE_SOLVER_MAP, "LSODA", FailsAfterApogee)
    with pytest.warns(
        UserWarning,
        match=r"solver failed at t=\d+\.\d+ s \(repeated convergence failures\)",
    ):
        flight = Flight(
            environment=example_spaceport_env,
            rocket=calisto_robust,
            rail_length=5.2,
            inclination=85,
            heading=0,
        )

    times = flight.solution.time
    assert np.all(np.diff(times) > 0)
    assert fail_at <= flight.t_final < drogue_opens
    assert times[-1] == flight.t_final
    assert flight.x(flight.t_final) == pytest.approx(flight.solution[-1][1])


@pytest.mark.parametrize("starts", ["after apogee", "as the drogue opens"])
def test_a_solver_failing_on_the_first_step_of_a_phase_ends_the_flight_there(
    flight_calisto_robust,
    calisto_robust,
    example_spaceport_env,
    monkeypatch,
    caplog,
    starts,
):
    """A phase's solver can fail on its very first step, before it has made
    any progress. The flight ends at the start of that phase, the last time
    it has a state for, with a warning, and with no message about phases
    starting together: no events collided.

    The solver that fails at once is either the first to start after apogee,
    the one flying the drogue while it opens, or the one starting when the
    drogue is open.
    """
    apogee_time = flight_calisto_robust.apogee_time
    drogue_opens = flight_calisto_robust.parachute_events[0][0] + 1.5
    fails_from = apogee_time if starts == "after apogee" else drogue_opens - 1e-6

    class FailsFirstStep(LSODA):
        """LSODA whose first step fails when it starts past ``fails_from``."""

        def _step_impl(self):
            if self.t_old is None and self.t > fails_from:
                return False, "repeated convergence failures"
            return super()._step_impl()

    monkeypatch.setitem(flight_module.ODE_SOLVER_MAP, "LSODA", FailsFirstStep)
    with pytest.warns(
        UserWarning,
        match=r"solver failed at t=\d+\.\d+ s \(repeated convergence failures\)",
    ):
        flight = Flight(
            environment=example_spaceport_env,
            rocket=calisto_robust,
            rail_length=5.2,
            inclination=85,
            heading=0,
        )

    times = flight.solution.time
    assert np.all(np.diff(times) > 0)
    assert fails_from < flight.t_final
    if starts == "after apogee":
        assert flight.t_final < drogue_opens
    assert times[-1] == flight.t_final
    assert flight.x(flight.t_final) == pytest.approx(flight.solution[-1][1])
    assert flight.flight_phases[-1].t == flight.t_final
    assert "starting together" not in caplog.text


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
    # This rocket has no aerodynamic surfaces, so nothing turns it: it keeps its
    # launch attitude and falls tail first, with the drag braking the fall.
    assert np.allclose(
        flight_calisto.get_solution_at_time(flight_calisto.t_final),
        np.array(
            [
                52.61962020640597,
                -15.5982732,
                1165.22136,
                -2.68709202e-06,
                0.000755621118,
                27.5202515,
                -195.691415,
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
    with pytest.warns(DeprecationWarning):
        obs_vars = flight_calisto_air_brakes.get_controller_observed_variables()
    # Only a controller function written the deprecated positional way has
    # observed variables; this one takes the context, so the list is empty.
    assert obs_vars == []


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
    FlightDataExporter(flight_calisto_with_sensors).sensor_data("test_sensor_data.json")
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
        ("apogee_time", (-0.669470, -0.694266, 0)),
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
        ("t_initial", (1.654150, 0.659142, 0.002172)),
        ("out_of_rail_time", (5.052628, 2.013361, -1.716290)),
        ("apogee_time", (2.154288, -2.077029, -0.823747)),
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
            (-11.329931, 17.627960, -0.000000),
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
        ("apogee_time", (0.072063, -0.061586, -9.613866)),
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


def test_linear_generic_surface_flight_is_stable(
    calisto_linear_generic, example_plain_env
):
    """A Calisto whose fin set is a body-frame LinearGenericSurface flies stably.

    The linear surface builds its forces and moments directly in the body frame
    from the coefficient derivatives (no wind-to-body rotation). With a positive
    normal-force slope placed aft it must give a positive static margin and the
    rocket must reach a finite apogee while staying aligned with the flow (a
    small angle of attack, i.e. no tumbling).
    """
    rocket = calisto_linear_generic
    assert any(
        isinstance(surface, LinearGenericSurface)
        for surface, _ in rocket.aerodynamic_surfaces
    )
    assert rocket.static_margin(0) > 0

    test_flight = Flight(
        environment=example_plain_env,
        rocket=rocket,
        rail_length=5.2,
        inclination=85,
        heading=0,
        terminate_on_apogee=True,
    )

    assert test_flight.apogee_time > test_flight.out_of_rail_time
    assert np.isfinite(test_flight.apogee)
    assert test_flight.apogee > example_plain_env.elevation
    # A stable rocket keeps a small angle of attack throughout the ascent. Only
    # the ascent off the rail is checked: while the rocket is still on the rail
    # its speed is ~0, so the angle of attack is reported as a degenerate 90
    # degrees (arccos of 0) for every launcher, stable or not.
    aoa_source = test_flight.angle_of_attack.get_source()
    ascent = aoa_source[:, 0] > test_flight.out_of_rail_time
    angle_of_attack = aoa_source[ascent, 1]
    assert np.nanmax(np.abs(angle_of_attack)) < 45


@pytest.mark.parametrize(
    "generic_rocket_name, apogee_rel_tol",
    [
        ("calisto_linear_generic", 5e-3),
        ("calisto_generic", 5e-3),
        ("calisto_full_aerodynamics", 1e-2),
    ],
)
def test_generic_surface_calisto_flight_matches_barrowman(
    request, calisto_robust, example_plain_env, generic_rocket_name, apogee_rel_tol
):
    """A Calisto rebuilt from generic surfaces flies the same as the Barrowman
    Calisto.

    The reference ``calisto_robust`` models each surface with the classic
    Barrowman method. The three generic-surface Calistos carry the same
    aerodynamics through different code paths: per-surface
    ``LinearGenericSurface`` (coefficient slopes), per-surface
    ``GenericSurface`` (total coefficients), and a single full-body
    ``LinearGenericSurface`` added with ``add_full_body_aerodynamics`` (the lumped
    stability-derivative set, including the rate damping the distributed
    surfaces produce through their lever arms). Flown from the same launcher in
    still air, each must reach essentially the same apogee and leave the rail at
    the same time and speed. Only the ascent is compared (``terminate_on_apogee``);
    the descent under identical parachutes adds nothing to the comparison.

    The per-surface models reproduce the Barrowman forces almost exactly; the
    lumped full-body model is a point approximation of the distributed
    surfaces, so it is held to a slightly looser apogee tolerance.
    """
    generic_rocket = request.getfixturevalue(generic_rocket_name)

    launch = {
        "environment": example_plain_env,
        "rail_length": 5.2,
        "inclination": 85,
        "heading": 0,
        "terminate_on_apogee": True,
    }
    reference_flight = Flight(rocket=calisto_robust, **launch)
    generic_flight = Flight(rocket=generic_rocket, **launch)

    # Leaving the rail is driven by thrust and the shared drag curve, so every
    # model must agree tightly here.
    assert generic_flight.out_of_rail_time == pytest.approx(
        reference_flight.out_of_rail_time, rel=1e-3
    )
    assert generic_flight.out_of_rail_velocity == pytest.approx(
        reference_flight.out_of_rail_velocity, rel=1e-3
    )
    # Apogee reflects the whole aerodynamic ascent.
    assert generic_flight.apogee == pytest.approx(
        reference_flight.apogee, rel=apogee_rel_tol
    )
    assert generic_flight.apogee_time == pytest.approx(
        reference_flight.apogee_time, rel=apogee_rel_tol
    )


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
    return t, list(flight.solution.at(t).values())[:13]


def _burning_state(flight, seconds_after_ignition=1.5):
    """Return ``(t, state)`` during the motor burn of a flown flight."""
    t = flight.rocket.motor.burn_start_time + seconds_after_ignition
    return t, list(flight.solution.at(t).values())[:13]


def _with_rates(state, w1=0.0, w2=0.0, w3=0.0):
    return [*state[:10], w1, w2, w3]


@pytest.mark.parametrize("derivative", [u_dot, u_dot_generalized])
def test_an_angular_rate_is_aerodynamically_damped(flight_calisto_robust, derivative):
    """A rate about any body axis must produce an angular acceleration against it.

    The solid propulsion equations once zeroed the rates before the
    aerodynamics, so no rate was ever damped: a canted fin spun the rocket up
    without bound. This checks each axis on a coasting state, for both sets of
    equations.
    """
    flight = flight_calisto_robust
    controls = flight._controls
    t, state = _coasting_state(flight)
    at_rest = derivative(flight, t, state, controls)
    for axis, rate in ((0, 2.0), (1, 2.0), (2, 20.0)):
        slot = 10 + axis
        positive = derivative(
            flight, t, _with_rates(state, **{f"w{axis + 1}": rate}), controls
        )
        negative = derivative(
            flight, t, _with_rates(state, **{f"w{axis + 1}": -rate}), controls
        )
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
    solid = u_dot(flight, t, pitching, flight._controls)
    generalized = u_dot_generalized(flight, t, pitching, flight._controls)
    assert solid[10] == pytest.approx(generalized[10], rel=0.1)
    assert solid[3:6] == pytest.approx(generalized[3:6], rel=0.05)


def test_static_margin_yaw_is_the_one_of_the_rocket():
    """The flight gives both planes of the static margin, as it does for the
    stability margin. No simulation is needed to check it."""
    rocket = SimpleNamespace(static_margin="pitch", static_margin_yaw="yaw")
    flight = SimpleNamespace(rocket=rocket)
    assert Flight.static_margin.func(flight) == "pitch"
    assert Flight.static_margin_yaw.func(flight) == "yaw"


def test_yaw_stability_margin_values_follow_the_yaw_curve():
    """The single yaw-plane margins (initial, at rail exit, largest, smallest)
    are read from ``stability_margin_yaw``, as the pitch ones are read from
    ``stability_margin``. No simulation is needed to check it."""
    curve = Function([[0.0, 2.0], [1.0, 3.5], [2.0, 1.2], [3.0, 2.4]], "t", "margin")
    flight = SimpleNamespace(
        stability_margin_yaw=curve, time=[0.0, 1.0, 2.0, 3.0], out_of_rail_time=1.0
    )
    assert Flight.initial_stability_margin_yaw.fget(flight) == pytest.approx(2.0)
    assert Flight.out_of_rail_stability_margin_yaw.fget(flight) == pytest.approx(3.5)

    flight.max_stability_margin_yaw_time = Flight.max_stability_margin_yaw_time.func(
        flight
    )
    flight.min_stability_margin_yaw_time = Flight.min_stability_margin_yaw_time.func(
        flight
    )
    assert flight.max_stability_margin_yaw_time == pytest.approx(1.0)
    assert flight.min_stability_margin_yaw_time == pytest.approx(2.0)
    assert Flight.max_stability_margin_yaw.func(flight) == pytest.approx(3.5)
    assert Flight.min_stability_margin_yaw.func(flight) == pytest.approx(1.2)


# Moments about the center of mass while the motor burns


def _rigid_burning_calisto(
    calisto_motorless, calisto_nose_cone, calisto_tail, calisto_trapezoidal_fins
):
    """Calisto with a full grain whose motor gives a milli-newton of thrust and
    a negligible mass flow: a rigid body whose center of mass sits well behind
    the center of dry mass."""
    from rocketpy import SolidMotor  # pylint: disable=import-outside-toplevel

    motor = SolidMotor(
        thrust_source=1e-3,
        burn_time=1000.0,
        dry_mass=1.815,
        dry_inertia=(0.125, 0.125, 0.002),
        nozzle_radius=33 / 1000,
        grain_number=5,
        grain_density=1815,
        grain_outer_radius=33 / 1000,
        grain_initial_inner_radius=15 / 1000,
        grain_initial_height=120 / 1000,
        grain_separation=5 / 1000,
        grains_center_of_mass_position=0.397,
        center_of_dry_mass_position=0.317,
        nozzle_position=0,
        throat_radius=11 / 1000,
        coordinate_system_orientation="nozzle_to_combustion_chamber",
    )
    rocket = calisto_motorless
    rocket.add_motor(motor, position=-1.255)
    rocket.add_surfaces(calisto_nose_cone, 1.160)
    rocket.add_surfaces(calisto_trapezoidal_fins, -1.168)
    rocket.add_surfaces(calisto_tail, -1.313)
    return rocket


def _center_of_mass_inertia(rocket, t):
    """Position of the center of mass relative to the center of dry mass in
    the body frame, and the inertia tensor about it."""

    r_cm = Vector([0, 0, -rocket.com_to_cdm_function.get_value_opt(t)])
    mass = rocket.total_mass.get_value_opt(t)
    inertia = (
        rocket.get_inertia_tensor_at_time(t)
        - (r_cm.cross_matrix @ -r_cm.cross_matrix) * mass
    )
    return r_cm, inertia


@pytest.mark.parametrize(
    "derivative, tolerance", [(u_dot_generalized, 1e-6), (u_dot, 0.02)]
)
def test_dynamics_take_moments_about_the_center_of_mass(
    calisto_motorless,
    calisto_nose_cone,
    calisto_tail,
    calisto_trapezoidal_fins,
    example_plain_env,
    derivative,
    tolerance,
):
    """With the center of mass behind the center of dry mass, a lateral force
    turns the rocket about the center of mass: ``I_cm w_dot`` must equal the
    aerodynamic moment about the center of dry mass transferred there,
    ``M + R x r_cm``, not the untransferred moment (legacy) nor the transfer
    the other way (generalized, before the fix).
    """

    rocket = _rigid_burning_calisto(
        calisto_motorless, calisto_nose_cone, calisto_tail, calisto_trapezoidal_fins
    )
    flight = Flight(
        rocket=rocket,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=90,
        heading=0,
        max_time=0.05,
    )
    t = 1.0
    r_cm, inertia_cm = _center_of_mass_inertia(rocket, t)
    assert r_cm[2] < -0.1  # the full grain pulls the center of mass aft

    # Vertical, 100 m/s up with 10 m/s sideways: sideslip, no rotation
    state = [0, 0, 1500, 10.0, 0, 100.0, 1, 0, 0, 0, 0, 0, 0]
    out = derivative(flight, t, state, flight._controls, post_processing=True)
    w_dot, forces, moments = Vector(out[3:6]), Vector(out[6:9]), Vector(out[9:12])
    assert abs(moments[1]) > 10  # the fins push back
    about_center_of_mass = moments + (forces ^ r_cm)
    assert list(inertia_cm @ w_dot) == pytest.approx(
        list(about_center_of_mass), rel=tolerance, abs=1e-9
    )
    assert abs(about_center_of_mass[1]) < 0.8 * abs(moments[1])


def test_generalized_dynamics_match_a_rigid_body_when_rotating(
    calisto_motorless,
    calisto_nose_cone,
    calisto_tail,
    calisto_trapezoidal_fins,
    example_plain_env,
):
    """Rotating about all three axes with the center of mass off the center of
    dry mass, the angular acceleration is that of a rigid body about its
    center of mass, ``I_cm w_dot = M_cm - w x (I_cm w)``, and the acceleration
    of the center of dry mass follows from the center of mass' one,
    ``a_O = F / m - w_dot x r_cm - w x (w x r_cm)``."""

    rocket = _rigid_burning_calisto(
        calisto_motorless, calisto_nose_cone, calisto_tail, calisto_trapezoidal_fins
    )
    flight = Flight(
        rocket=rocket,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=90,
        heading=0,
        max_time=0.05,
    )
    t = 1.0
    r_cm, inertia_cm = _center_of_mass_inertia(rocket, t)
    mass = rocket.total_mass.get_value_opt(t)
    w = Vector([0.4, -0.3, 2.0])
    state = [0, 0, 1500, 10.0, -5.0, 100.0, 1, 0, 0, 0, *w]
    out = u_dot_generalized(flight, t, state, flight._controls, post_processing=True)
    a_cdm, w_dot = Vector(out[:3]), Vector(out[3:6])
    forces, moments, thrust = Vector(out[6:9]), Vector(out[9:12]), out[12]

    gravity = Vector([0, 0, -mass * example_plain_env.gravity.get_value_opt(1500)])
    total_force = forces + gravity + Vector([0, 0, thrust])
    moment_cm = moments + (forces ^ r_cm)  # gravity and thrust give none
    expected_w_dot = inertia_cm.inverse @ (moment_cm - (w ^ (inertia_cm @ w)))
    # The milli-newton motor still has a whisper of mass flow, hence the slack
    assert list(w_dot) == pytest.approx(list(expected_w_dot), rel=2e-3, abs=1e-4)

    # The attitude is the identity, so body and inertial components coincide;
    # the integrator also adds the Earth-rotation Coriolis acceleration
    earth = Vector(example_plain_env.earth_rotation_vector)
    expected_a_cdm = (
        total_force / mass
        - (expected_w_dot ^ r_cm)
        - (w ^ (w ^ r_cm))
        - 2 * (earth ^ Vector(state[3:6]))
    )
    assert list(a_cdm) == pytest.approx(list(expected_a_cdm), rel=1e-3, abs=1e-4)


def test_integrator_damping_matches_the_oscillator(flight_calisto_robust):
    """During the burn, the moment the equations of motion set against a pitch
    rate equals the oscillator's ``C2`` (aerodynamic plus jet damping in
    Thomson's form), once the rate is taken about the same point: the state
    rotates about the center of dry mass, ``a`` ahead of the center of mass,
    which adds ``C1 a / V`` of angle-of-attack coupling."""

    flight = flight_calisto_robust
    rocket = flight.rocket
    # A solution time about one second into the burn
    index = int(np.argmin(np.abs(flight.time - 1.0)))
    t = flight.time[index]
    r_cm, inertia_cm = _center_of_mass_inertia(rocket, t)
    speed = 100.0
    state = [0, 0, 1500, 0, 0, speed, 1, 0, 0, 0, 0, 0, 0]

    def pitch_acceleration(rate):
        out = u_dot_generalized(flight, t, [*state[:10], rate, 0, 0], flight._controls)
        return (inertia_cm @ Vector(out[10:13]))[0]

    step = 1e-3
    integrator = -(pitch_acceleration(step) - pitch_acceleration(-step)) / (2 * step)

    density = flight.env.density.get_value_opt(1500)
    mach = speed / flight.env.speed_of_sound.get_value_opt(1500)
    aero = density * speed * aerodynamic_damping(rocket, 0.0, 0.0, mach, t, "pitch")
    inertia, inertia_rate = flight._lateral_inertia(rocket.I_11)
    jet = (
        abs(rocket.total_mass_flow_rate.get_value_opt(t))
        * (rocket.nozzle_position - rocket.center_of_mass.get_value_opt(t)) ** 2
        + inertia_rate[index]
    )
    assert inertia[index] == pytest.approx(inertia_cm[0][0], rel=1e-6)
    assert (
        0
        < jet
        < 0.7
        * abs(rocket.total_mass_flow_rate.get_value_opt(t))
        * (rocket.nozzle_position - rocket.center_of_mass.get_value_opt(t)) ** 2
    )
    # Rotating about the center of dry mass gives every surface an extra
    # angle of attack a w / V, felt through the restoring moment C1
    slope = rocket.total_lift_coeff_der.get_value_opt(mach)
    margin = rocket.stability_margin.get_value_opt(mach, t)
    dynamic_pressure = 0.5 * density * speed**2
    corrective = dynamic_pressure * rocket.area * slope * margin * 2 * rocket.radius
    coupling = corrective * abs(r_cm[2]) / speed
    assert integrator == pytest.approx(aero + jet + coupling, rel=0.01)


def test_disturbance_response_matches_the_rocket_at_the_flight_condition(
    flight_calisto_robust,
):
    """The response at an instant of the flight is the rocket's own response at
    that instant's airspeed, density and Mach number; on the rail there is
    none."""
    flight = flight_calisto_robust
    t = 4.0  # just after burnout
    response = flight.disturbance_response(t)
    speed = flight.free_stream_speed.get_value_opt(t)
    expected = flight.rocket.disturbance_response(
        speed,
        time=t,
        density=flight.density.get_value_opt(t),
        speed_of_sound=speed / flight.mach_number.get_value_opt(t),
        duration=response.x_array[-1],
    )
    assert response.y_array[0] == pytest.approx(5.0)
    # The flight reads the coefficients at its own angle of attack and between
    # its time steps, so the two agree closely, not exactly
    assert response.y_array == pytest.approx(expected.y_array, abs=0.05)
    with pytest.raises(ValueError, match="rail"):
        flight.disturbance_response(0.0)


def test_disturbance_response_refuses_what_it_cannot_answer(flight_calisto_robust):
    """A time after the end of the flight is not read as the last instant, and
    a plane that is neither of the two is not read as pitch."""
    flight = flight_calisto_robust

    with pytest.raises(ValueError, match="after the end of the flight"):
        flight.disturbance_response(flight.t_final + 1.0)
    for plane in ("Yaw", "roll"):
        with pytest.raises(ValueError, match="plane must be 'pitch' or 'yaw'"):
            flight.disturbance_response(4.0, plane=plane)
    for plane in ("pitch", "yaw"):
        assert flight.disturbance_response(4.0, plane=plane).y_array[0] == (
            pytest.approx(5.0)
        )


def _flight_to_apogee(rocket, environment, events=()):
    return Flight(
        rocket=rocket,
        environment=environment,
        rail_length=5.2,
        inclination=85,
        heading=0,
        terminate_on_apogee=True,
        custom_events=list(events),
    )


def _tail_surface(rocket, **kwargs):
    """A lifting surface at the tail of ``rocket``, which adds to its margin."""
    return LinearGenericSurface(
        rocket.area,
        2 * rocket.radius,
        {"cN_alpha": 2.0, "cY_beta": -2.0},
        name="Extra fins",
        **kwargs,
    )


def test_stability_counts_a_surface_from_the_moment_an_event_switches_it_on(
    calisto_robust, example_plain_env
):
    """The margin, natural frequency and damping of each instant are those of
    the rocket with the surfaces active at that instant, as it was flown, and
    reading them leaves the rocket's own values as they were."""
    rocket = calisto_robust
    with_it_on = deepcopy(rocket)
    with_it_on.add_surfaces(_tail_surface(rocket), -1.0)
    extra = _tail_surface(rocket, active=False)
    with pytest.warns(UserWarning, match="are left out"):
        rocket.add_surfaces(extra, -1.0)
        static_margin_before = rocket.static_margin(0)

    switch = Event(
        lambda context: context.event.commands.activate_surface(extra),
        trigger=8.0,
        sampling_rate=100,
        trigger_only_once=True,
    )
    flight = _flight_to_apogee(rocket, example_plain_env, [switch])

    def expected(configuration, index):
        """Margin and natural frequency of ``configuration`` at the state the
        flight was in at one of its instants."""
        t = flight.time[index]
        mach = flight.mach_number.get_value_opt(t)
        corrective, _ = corrective_and_damping_moments(
            configuration,
            0.0,
            0.0,
            mach,
            t,
            flight.free_stream_speed.get_value_opt(t),
            flight.density.get_value_opt(t),
            flight.dynamic_pressure.get_value_opt(t),
            0.0,
        )
        inertia, _ = lateral_inertia_and_rate(configuration, configuration.I_11, t)
        return configuration.stability_margin(mach, t), (corrective / inertia) ** 0.5

    before = int(np.searchsorted(flight.time, 6.0))
    after = int(np.searchsorted(flight.time, 10.0))
    for index, configuration in ((before, rocket), (after, with_it_on)):
        margin, frequency = expected(configuration, index)
        t = flight.time[index]
        assert flight.stability_margin(t) == pytest.approx(margin, rel=1e-9)
        assert flight.stability_margin_yaw(t) == pytest.approx(margin, rel=1e-9)
        assert flight.pitch_natural_frequency(t) == pytest.approx(frequency, rel=1e-9)
    # the extra surface adds to the margin, so the two differ
    assert expected(with_it_on, after)[0] > expected(rocket, after)[0] + 0.3

    # the rocket itself still describes how it starts the flight, and says
    # nothing again about a configuration it already described
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert rocket.static_margin(0) == pytest.approx(static_margin_before)


def test_stability_counts_a_surface_only_in_its_motor_phase(
    calisto_robust, example_plain_env
):
    """A surface active while the motor burns counts in the margin up to
    burnout and not after it, whatever the rocket's ``stability_phase``."""
    rocket = calisto_robust
    rocket.add_surfaces(_tail_surface(rocket, active_during="power_on"), -1.0)
    flight = _flight_to_apogee(rocket, example_plain_env)
    burn_out = rocket.motor.burn_out_time

    for time, phase in ((burn_out - 1.0, "power_on"), (burn_out + 1.0, "power_off")):
        t = flight.time[int(np.searchsorted(flight.time, time))]
        reported = flight.stability_margin(t)
        rocket.stability_phase = phase
        assert reported == pytest.approx(
            rocket.stability_margin(flight.mach_number.get_value_opt(t), t), rel=1e-9
        )
    rocket.stability_phase = "power_on"
    during_burn = rocket.stability_margin(0.3, 1.0)
    rocket.stability_phase = "power_off"
    assert during_burn > rocket.stability_margin(0.3, 1.0) + 0.3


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
    still = u_dot(flight, t, _with_rates(state), flight._controls)
    rolling = u_dot(flight, t, _with_rates(state, w3=20.0), flight._controls)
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

    solid = u_dot(flight, t, rotating, flight._controls)
    generalized = u_dot_generalized(flight, t, rotating, flight._controls)
    assert solid[3:6] == pytest.approx(generalized[3:6], abs=0.3)

    damping = [
        derivative(flight, t, pitching, flight._controls)[10]
        - derivative(flight, t, still, flight._controls)[10]
        for derivative in (u_dot, u_dot_generalized)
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
            r"while the rocket is still on the rail"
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
    with pytest.raises(ValueError, match="while the rocket is still on the rail"):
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


def test_a_flight_starting_in_the_air_has_its_power_off_drag_until_ignition():
    """A flight started already moving, with a motor that ignites 2 s into
    it, flies with its power-off drag until then, whatever its power-on
    drag."""
    env = Environment()

    def rocket(power_on_drag):
        motor = GenericMotor(
            thrust_source=500,
            burn_time=(2.0, 3.0),
            chamber_radius=0.03,
            chamber_height=0.3,
            chamber_position=0.15,
            propellant_initial_mass=0.5,
            nozzle_radius=0.02,
            dry_mass=0.3,
            center_of_dry_mass_position=0.15,
            dry_inertia=(0.01, 0.01, 0.001),
        )
        built = Rocket(
            radius=0.06,
            mass=8.0,
            inertia=(4.0, 4.0, 0.03),
            power_off_drag=0.5,
            power_on_drag=power_on_drag,
            center_of_mass_without_motor=0.0,
        )
        built.add_motor(motor, position=-0.5)
        return built

    # 1000 m up, 150 m/s straight up, nose up
    initial = [0, 0, 0, 1000, 0, 0, 150, 1, 0, 0, 0, 0, 0, 0]
    speeds = [
        Flight(
            rocket(power_on_drag),
            env,
            rail_length=1,
            initial_solution=initial,
            max_time=1.5,
        ).vz(1.5)
        for power_on_drag in (0.5, 5.0)
    ]

    assert speeds[1] == pytest.approx(speeds[0])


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
    with pytest.raises(ValueError, match="atol vector has length"):
        Flight(calisto, example_plain_env, rail_length=5.2, max_time=1, atol=atol)
