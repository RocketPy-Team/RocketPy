from unittest.mock import patch

import matplotlib as plt
import numpy as np
import numpy.testing as npt
import pytest

from rocketpy import AirBrakes, Flight, Function, Rocket, SolidMotor
from rocketpy.simulation.helpers.dynamics import FULL_POST_PROCESS_VARS

plt.rcParams.update({"figure.max_open_warning": 0})


@pytest.mark.parametrize(
    "flight_fixture", ["flight_calisto_robust", "flight_calisto_robust_solid_eom"]
)
@patch("matplotlib.pyplot.show")
# pylint: disable=unused-argument
def test_all_info(mock_show, request, flight_fixture):
    """Test that the flight class is working as intended. This basically calls
    the all_info() method and checks if it returns None. It is not testing if
    the values are correct, but whether the method is working without errors.

    Parameters
    ----------
    mock_show : unittest.mock.MagicMock
        Mock object to replace matplotlib.pyplot.show
    request : _pytest.fixtures.FixtureRequest
        Request object to access the fixture dynamically.
    flight_fixture : str
        Name of the flight fixture to be tested.
    """
    flight = request.getfixturevalue(flight_fixture)
    assert flight.all_info() is None


@pytest.mark.slow
@patch("matplotlib.pyplot.show")
@pytest.mark.parametrize("solver_method", ["RK45", "DOP853", "Radau", "BDF"])
# RK23 is unstable and requires a very low tolerance to work
# pylint: disable=unused-argument
def test_all_info_different_solvers(
    mock_show, calisto_robust, example_spaceport_env, solver_method
):
    """Test that the flight class is working as intended with different solver
    methods. This basically calls the all_info() method and checks if it returns
    None. It is not testing if the values are correct, but whether the method is
    working without errors.

    Parameters
    ----------
    mock_show : unittest.mock.MagicMock
        Mock object to replace matplotlib.pyplot.show
    calisto_robust : rocketpy.Rocket
        Rocket to be simulated. See the conftest.py file for more info.
    example_spaceport_env : rocketpy.Environment
        Environment to be simulated. See the conftest.py file for more info.
    solver_method : str
        The solver method to be used in the simulation.
    """
    test_flight = Flight(
        environment=example_spaceport_env,
        rocket=calisto_robust,
        rail_length=5.2,
        inclination=85,
        heading=0,
        terminate_on_apogee=False,
        ode_solver=solver_method,
    )
    assert test_flight.all_info() is None


@patch("matplotlib.pyplot.show")
def test_hybrid_motor_flight(mock_show, flight_calisto_hybrid_modded):  # pylint: disable=unused-argument
    """Test the flight of a rocket with a hybrid motor. This test only validates
    that a flight simulation can be performed with a hybrid motor; it does not
    validate the results.

    Parameters
    ----------
    mock_show : unittest.mock.MagicMock
        Mock object to replace matplotlib.pyplot.show
    flight_calisto_hybrid_modded : rocketpy.Flight
        Sample Flight to be tested. See the conftest.py file for more info.
    """
    assert flight_calisto_hybrid_modded.all_info() is None


@patch("matplotlib.pyplot.show")
def test_liquid_motor_flight(mock_show, flight_calisto_liquid_modded):  # pylint: disable=unused-argument
    """Test the flight of a rocket with a liquid motor. This test only validates
    that a flight simulation can be performed with a liquid motor; it does not
    validate the results.

    Parameters
    ----------
    mock_show : unittest.mock.MagicMock
        Mock object to replace matplotlib.pyplot.show
    flight_calisto_liquid_modded : rocketpy.Flight
        Sample Flight to be tested. See the conftest.py file for more info.
    """
    assert flight_calisto_liquid_modded.all_info() is None


@pytest.mark.slow
@patch("matplotlib.pyplot.show")
def test_time_overshoot_false(mock_show, calisto_robust, example_spaceport_env):  # pylint: disable=unused-argument
    """Test the time_overshoot parameter of the Flight class. This basically
    calls the all_info() method for a simulation without time_overshoot and
    checks if it returns None. It is not testing if the values are correct,
    just if the flight simulation is not breaking.

    Parameters
    ----------
    calisto_robust : rocketpy.Rocket
        The rocket to be simulated. In this case, the fixture rocket is used.
        See the conftest.py file for more information.
    example_spaceport_env : rocketpy.Environment
        The environment to be simulated. In this case, the fixture environment
        is used. See the conftest.py file for more information.
    """

    test_flight = Flight(
        rocket=calisto_robust,
        environment=example_spaceport_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
        time_overshoot=False,
    )

    assert test_flight.all_info() is None


@patch("matplotlib.pyplot.show")
def test_simpler_parachute_triggers(mock_show, example_plain_env, calisto_robust):  # pylint: disable=unused-argument
    """Tests different types of parachute triggers. This is important to ensure
    the code is working as intended, since the parachute triggers can have very
    different format definitions. It will add 3 parachutes using different
    triggers format and check if the parachute events are being at the correct
    altitude

    Parameters
    ----------
    mock_show : unittest.mock.MagicMock
        Mock object to replace matplotlib.pyplot.show
    example_plain_env : rocketpy.Environment
        Environment to be simulated. See the conftest.py file for more info.
    calisto_robust : rocketpy.Rocket
        Rocket to be simulated. See the conftest.py file for more info.
    """
    calisto_robust.parachutes = []

    _ = calisto_robust.add_parachute(
        "Main",
        cd_s=10.0,
        trigger=400,
        sampling_rate=105,
        lag=0,
    )

    _ = calisto_robust.add_parachute(
        "Drogue2",
        cd_s=5.5,
        trigger=lambda pressure, height, state: height < 800 and state[5] < 0,
        sampling_rate=105,
        lag=0,
    )

    _ = calisto_robust.add_parachute(
        "Drogue",
        cd_s=1.0,
        trigger="apogee",
        sampling_rate=105,
        lag=0,
    )

    test_flight = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=5,
        inclination=85,
        heading=0,
    )

    assert (
        abs(test_flight.z(test_flight.parachute_events[0][0]) - test_flight.apogee) <= 1
    )
    assert (
        abs(
            test_flight.z(test_flight.parachute_events[1][0])
            - (800 + example_plain_env.elevation)
        )
        <= 1
    )
    assert (
        abs(
            test_flight.z(test_flight.parachute_events[2][0])
            - (400 + example_plain_env.elevation)
        )
        <= 1
    )
    assert calisto_robust.all_info() is None
    assert test_flight.all_info() is None


def test_a_parachute_keeps_falling_freely_during_its_lag(
    example_plain_env, calisto_robust
):
    """The lag between a parachute firing and opening is flown, not skipped.

    The rocket must keep falling under the current equations of motion until
    the parachute phase begins: rows are stored during the lag, and the
    vertical speed when the parachute opens is what free fall gives.
    """
    lag = 1.5
    calisto_robust.parachutes.clear()
    calisto_robust.add_parachute(
        "Drogue", cd_s=1.0, trigger="apogee", sampling_rate=105, lag=lag
    )
    flight = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
        max_time=60,
    )

    fired_at = flight.parachute_events[0][0]
    descent = next(p for p in flight.solution.phases if "Drogue" in p.name)
    assert descent.t_start == pytest.approx(fired_at + lag)
    # the lag is flown: rows are stored strictly inside it
    times = flight.time
    assert np.sum((times > fired_at) & (times < fired_at + lag)) > 3
    # and the rocket falls freely through it: vz drops by about g * lag
    g = example_plain_env.gravity(flight.apogee)
    vz_fired = flight.vz(fired_at)
    vz_opened = flight.vz(fired_at + lag)
    assert vz_opened == pytest.approx(vz_fired - g * lag, abs=0.5)


def test_solid_propulsion_equations_damp_rotation(example_plain_env, calisto_robust):
    """The solid-propulsion equations must see the angular rates.

    They once zeroed the rates before the aerodynamics, which removed all
    aerodynamic damping: a pitch rate produced no restoring moment and a
    canted fin spun the rocket up without bound. At a coasting state, a pitch
    rate must produce an angular acceleration that opposes it, and the roll
    rate of a canted-fin flight must match the generalized equations.
    """
    flight = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
        equations_of_motion="solid_propulsion",
        terminate_on_apogee=True,
    )
    assert flight.u_dot_generalized is flight.u_dot

    # a coasting state a few seconds after burnout, with a pitch rate added
    t = flight.rocket.motor.burn_out_time + 3.0
    still = list(flight.solution.at(t).values())[1:14]
    pitching = [*still[:10], 2.0, 0.0, 0.0]
    alpha_still = flight.u_dot(t, still)[10]
    alpha_pitching = flight.u_dot(t, pitching)[10]
    assert alpha_pitching != alpha_still
    assert alpha_pitching < alpha_still  # the moment opposes the rate

    # a rolling flight settles at the same roll rate with either set of equations
    calisto_robust.aerodynamic_surfaces.clear()  # rebuild with canted fins
    calisto_robust.add_nose(length=0.55829, kind="vonkarman", position=1.160)
    calisto_robust.add_tail(
        top_radius=0.0635, bottom_radius=0.0435, length=0.060, position=-1.313
    )
    calisto_robust.add_trapezoidal_fins(
        4,
        span=0.100,
        root_chord=0.120,
        tip_chord=0.040,
        position=-1.168,
        cant_angle=1.5,
    )
    roll = {}
    for equations in ("solid_propulsion", "standard"):
        rolling = Flight(
            rocket=calisto_robust,
            environment=example_plain_env,
            rail_length=5.2,
            inclination=85,
            heading=0,
            equations_of_motion=equations,
            terminate_on_apogee=True,
        )
        roll[equations] = np.max(np.abs(rolling.w3[:, 1]))
    assert roll["solid_propulsion"] == pytest.approx(roll["standard"], rel=0.02)
    assert roll["standard"] < 100  # rad/s; unbounded spin-up would give thousands


def test_flight_with_delayed_burn_leaves_rail(example_plain_env):
    """A motor whose thrust curve starts after t = 0 still lifts the rocket off
    the rail (#411).

    The rocket sits still on the rail until ignition, so the solver's steps
    grow freely and used to step over the whole burn: the rocket never left
    the pad. The solver now stops at ignition and at burnout.
    """
    motor = SolidMotor(
        thrust_source=[(8.0, 1500.0), (9.0, 2000.0), (14.0, 2000.0), (20.0, 0.0)],
        burn_time=(8, 20),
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
    rocket = Rocket(
        radius=127 / 2000,
        mass=14.426,
        inertia=(6.321, 6.321, 0.034),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0,
        coordinate_system_orientation="tail_to_nose",
    )
    rocket.add_motor(motor, position=-1.255)
    rocket.add_nose(length=0.55829, kind="vonKarman", position=1.278)
    rocket.add_trapezoidal_fins(
        n=4, root_chord=0.120, tip_chord=0.060, span=0.110, position=-1.04956
    )
    rocket.set_rail_buttons(0.082, -0.618)

    flight = Flight(
        rocket=rocket,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
        max_time=60,
    )

    assert motor.burn_start_time in flight.time
    assert motor.burn_out_time in flight.time
    # ignition is at t = 8 s: the rocket leaves the rail after it, not never
    assert flight.out_of_rail_time > 8.0
    assert flight.out_of_rail_velocity > 10.0
    assert flight.apogee - example_plain_env.elevation > 1000.0


@pytest.mark.parametrize("options", [{"max_time": 8}, {"rtol": 1e-11}])
def test_flight_leaves_the_rail_whatever_the_first_solver_steps(
    calisto_robust, example_plain_env, options
):
    """A rocket whose thrust starts from zero sits still at first, so the
    solver's steps grow freely: with a short ``max_time`` or a tight ``rtol``
    one step used to go over the whole burn, and the rocket never left the
    pad. The solver now stops at the time of maximum thrust."""
    flight = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
        terminate_on_apogee=True,
        **options,
    )

    assert calisto_robust.motor.max_thrust_time in flight.time
    assert 0 < flight.out_of_rail_time < 1
    assert flight.z(4.0) - example_plain_env.elevation > 500


@patch("matplotlib.pyplot.show")
def test_rolling_flight(  # pylint: disable=unused-argument
    mock_show,
    example_plain_env,
    cesaroni_m1670,
    calisto,
    calisto_nose_cone,
    calisto_tail,
    calisto_main_chute,
    calisto_drogue_chute,
):
    test_rocket = calisto

    test_rocket.set_rail_buttons(0.082, -0.618)
    test_rocket.add_motor(cesaroni_m1670, position=-1.373)
    test_rocket.add_trapezoidal_fins(
        4,
        span=0.100,
        root_chord=0.120,
        tip_chord=0.040,
        position=-1.04956,
        cant_angle=0.5,
    )
    calisto.add_surfaces(calisto_nose_cone, 1.160)
    calisto.add_surfaces(calisto_tail, -1.313)
    calisto.parachutes.append(calisto_main_chute)
    calisto.parachutes.append(calisto_drogue_chute)

    test_flight = Flight(
        rocket=test_rocket,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
    )

    assert test_flight.all_info() is None

    # The canted fins spin the rocket up and their damping balances it, so the
    # roll rate tracks the airspeed during the coast. Without damping it grows
    # past a thousand rad/s.
    times = test_flight.w3[:, 0]
    coast = (times > test_flight.rocket.motor.burn_out_time + 1) & (
        times < test_flight.apogee_time - 3
    )
    roll_rate = np.abs(test_flight.w3[coast, 1])
    assert 1.0 < roll_rate.max() < 100.0
    roll_per_speed = roll_rate / test_flight.speed(times[coast])
    assert roll_per_speed.std() < 0.15 * roll_per_speed.mean()


@patch("matplotlib.pyplot.show")
def test_eccentricity_on_flight(  # pylint: disable=unused-argument
    mock_show,
    example_plain_env,
    cesaroni_m1670,
    calisto,
    calisto_nose_cone,
    calisto_trapezoidal_fins,
    calisto_tail,
):
    test_rocket = calisto

    test_rocket.set_rail_buttons(0.082, -0.618)
    test_rocket.add_motor(cesaroni_m1670, position=-1.373)
    calisto.add_surfaces(calisto_trapezoidal_fins, -1.04956)
    calisto.add_surfaces(calisto_nose_cone, 1.160)
    calisto.add_surfaces(calisto_tail, -1.313)
    calisto.add_cm_eccentricity(x=-0.01, y=-0.01)

    test_flight = Flight(
        rocket=test_rocket,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
        terminate_on_apogee=True,
    )

    assert test_flight.all_info() is None


@patch("matplotlib.pyplot.show")
def test_air_brakes_flight(mock_show, flight_calisto_air_brakes):  # pylint: disable=unused-argument
    """Test the flight of a rocket with air brakes. This test only validates
    that a flight simulation can be performed with air brakes; it does not
    validate the results.

    Parameters
    ----------
    mock_show : unittest.mock.MagicMock
        Mock object to replace matplotlib.pyplot.show
    flight_calisto_air_brakes_clamp_on : rocketpy.Flight
        Flight object to be tested. See the conftest.py file for more info
        regarding this pytest fixture.
    """
    test_flight = flight_calisto_air_brakes
    air_brakes = test_flight.rocket.air_brakes[0]

    assert air_brakes.plots.all() is None
    assert air_brakes.prints.all() is None


@patch("matplotlib.pyplot.show")
def test_air_brakes_flight_with_overshoot(
    mock_show, flight_calisto_air_brakes_time_overshoot
):  # pylint: disable=unused-argument
    """
    Same as test_air_brakes_flight but with time_overshoot=True.
    """
    test_flight = flight_calisto_air_brakes_time_overshoot
    air_brakes = test_flight.rocket.air_brakes[0]
    assert air_brakes.plots.all() is None
    assert air_brakes.prints.all() is None


@patch("matplotlib.pyplot.show")
def test_initial_solution(mock_show, example_plain_env, calisto_robust):  # pylint: disable=unused-argument
    """Tests the initial_solution option of the Flight class. This test simply
    simulates the flight using the initial_solution option and checks if the
    all_info method returns None.

    Parameters
    ----------
    mock_show : unittest.mock.MagicMock
        Mock object to replace matplotlib.pyplot.show
    example_plain_env : rocketpy.Environment
        Environment to be simulated. See the conftest.py file for more info.
    calisto_robust : rocketpy.Rocket
        Rocket to be simulated. See the conftest.py file for more info.
    """
    test_flight = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=5,
        inclination=85,
        heading=0,
        rtol=1e-8,
        atol=1e-6,
        verbose=True,
        initial_solution=[
            0.0,
            0.0,
            0.0,
            1.5e3,
            10,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
    )

    assert test_flight.all_info() is None


def test_the_rail_phase_reports_forces_but_no_angular_acceleration(
    example_plain_env, calisto_robust
):
    """On the rail the rocket cannot rotate, but it still feels thrust and drag.

    The rail phase works its post-process variables out from the free-flight
    equations and replaces only the accelerations, so this pins both halves of
    that: the angular accelerations are exactly zero, and the forces and thrust
    are the real ones.
    """
    flight = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=5,
        inclination=85,
        heading=0,
        terminate_on_apogee=True,
    )
    rail = flight.solution.phase_values(0)
    column = FULL_POST_PROCESS_VARS.index

    assert flight.solution.phases[0].dynamics.name == "rail"
    start, stop = flight.solution.phase_span(0)
    assert len(rail) == stop - start > 1
    # the rail holds the rocket, so it cannot turn
    for name in ("alpha1", "alpha2", "alpha3"):
        assert np.all(rail[:, column(name)] == 0.0), name
    # but it burns, it accelerates upwards, and it feels drag
    assert np.max(rail[:, column("net_thrust")]) > 0
    assert np.max(rail[:, column("az")]) > 0
    assert np.min(rail[:, column("R3")]) < 0


def test_initial_solution_from_a_previous_flight(example_plain_env, calisto_robust):
    """A flight can start where another one ended.

    Passing a Flight rather than a list takes the previous flight's last state,
    canonicalized in case it ended in a phase following fewer than the thirteen
    states of the full flight state.
    """
    first = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=5,
        inclination=85,
        heading=0,
        terminate_on_apogee=True,
    )
    continued = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        # the rail is not used, since the state given is already off it, but
        # it still has to be a real length
        rail_length=5,
        initial_solution=first,
    )

    # the second flight picks up exactly where the first stopped
    assert continued.t_initial == pytest.approx(
        first.solution.raw_row(-1)[0], abs=1e-12
    )
    assert continued.solution[0] == pytest.approx(first.solution[-1], rel=1e-12)
    # and then goes on to descend under its parachutes and land
    assert continued.t_final > continued.t_initial
    assert continued.parachute_events
    assert continued.z(continued.t_final) < continued.z(continued.t_initial)
    # post-process variables are reported for the continued flight too
    assert np.isfinite(continued.az(continued.t_initial))


def test_initial_solution_still_on_the_rail(example_plain_env, calisto_robust):
    """A state inside the rail starts in the rail phase, not in free flight.

    Both other ways of giving an initial state begin out of the rail, so this
    is the one that exercises the rail dynamics being chosen.
    """
    reference = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=5,
        inclination=85,
        heading=0,
        terminate_on_apogee=True,
    )
    on_rail = next(
        row for row in reference.solution if 0 < row[0] < reference.out_of_rail_time
    )

    flight = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=5,
        initial_solution=list(on_rail),
        terminate_on_apogee=True,
    )

    assert flight.initial_dynamics is flight.udot_rail1
    assert flight.out_of_rail_time > flight.t_initial
    # starting partway up the same rail must reach the same apogee
    assert flight.apogee == pytest.approx(reference.apogee, rel=1e-2)


def test_a_row_marked_out_of_rail_starts_off_the_rail_inside_its_length(
    example_plain_env, calisto_robust
):
    """A flight given a row by name with ``"out_of_rail": True`` starts off
    the rail also at a state inside the rail's length. The same state alone
    starts on the rail, as the test above shows."""
    reference = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=5,
        inclination=85,
        heading=0,
        max_time=1,
    )
    # the last state before the rail exit, close to the top of the rail
    on_rail = [
        row for row in reference.solution if row[0] < reference.out_of_rail_time
    ][-1]
    names = ("t", "x", "y", "z", "vx", "vy", "vz", "e0", "e1", "e2", "e3")
    names += ("w1", "w2", "w3")

    flight = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=5,
        initial_solution={**dict(zip(names, on_rail)), "out_of_rail": True},
        max_time=on_rail[0] + 0.5,
    )

    assert flight.t_initial == on_rail[0]
    assert flight.out_of_rail_time == flight.t_initial
    assert flight.tip_off_end_time == flight.t_initial


@patch("matplotlib.pyplot.show")
def test_empty_motor_flight(mock_show, example_plain_env, calisto_motorless):  # pylint: disable=unused-argument
    flight = Flight(
        rocket=calisto_motorless,
        environment=example_plain_env,
        rail_length=5,
        initial_solution=[  # a random flight starting at apogee
            22.945995194368354,
            277.80976806186936,
            353.29457980509113,
            3856.1112773441596,
            12.737953434495966,
            15.524649322067267,
            -0.00011874766384947776,
            -0.06086838708814366,
            0.019695167217632138,
            -0.35099420532705555,
            -0.9338841410225396,
            0.25418555574446716,
            0.03632002739509155,
            2.0747266017020563,
        ],
    )
    assert flight.all_info() is None


def test_freestream_speed_at_apogee(example_plain_env, calisto):
    """
    Asserts that a rocket at apogee has a free stream speed of near 0.0 m/s
    in all directions given that the environment doesn't have any wind. Any
    speed values comes from coriolis effect.
    """
    # NOTE: this rocket doesn't move in x or z direction. There's no wind.
    hard_atol = 1e-12
    soft_rtol = 1e-4
    # stream_velocity_z at apogee is a numerically noisy ~0 quantity: it is a
    # residual of the apogee-time estimation and swings by ~1e-4 across
    # platforms/NumPy versions and atmosphere discretizations. Use a looser
    # absolute tolerance for it (1e-3 m/s is physically negligible for a rocket
    # whose vertical speed peaks above 200 m/s).
    apogee_z_atol = 1e-3
    test_flight = Flight(
        environment=example_plain_env,
        rocket=calisto,
        rail_length=5.2,
        inclination=90,
        heading=0,
        terminate_on_apogee=False,
        atol=13 * [hard_atol],
    )

    # The value moves in its fifth digit with the solver's choice of steps
    npt.assert_allclose(
        test_flight.stream_velocity_x(test_flight.apogee_time),
        0.463944387965394,
        atol=hard_atol,
        rtol=soft_rtol,
    )
    npt.assert_allclose(
        test_flight.stream_velocity_y(test_flight.apogee_time),
        0.0,
        atol=hard_atol,
        rtol=soft_rtol,
    )
    # NOTE: stream_velocity_z has a higher error due to apogee detection estimation
    npt.assert_allclose(
        test_flight.stream_velocity_z(test_flight.apogee_time),
        0.0,
        atol=apogee_z_atol,
        rtol=soft_rtol,
    )
    npt.assert_allclose(
        test_flight.free_stream_speed(test_flight.apogee_time),
        0.4639443879653988,
        atol=hard_atol,
        rtol=soft_rtol,
    )
    npt.assert_allclose(
        test_flight.apogee_freestream_speed,
        0.4639443879653988,
        atol=hard_atol,
        rtol=soft_rtol,
    )


def test_rocket_csys_equivalence(
    flight_calisto_robust, flight_calisto_nose_to_tail_robust
):
    """Test the equivalence of the rocket coordinate systems between two
    different flight simulations.

    Parameters
    ----------
    flight_calisto_robust : rocketpy.Flight
        Flight object to be tested. See the conftest.py file for more info.
    flight_calisto_nose_to_tail_robust : rocketpy.Flight
        Flight object to be tested. See the conftest.py file for more info.
    """
    assert np.isclose(
        flight_calisto_robust.apogee, flight_calisto_nose_to_tail_robust.apogee
    )
    assert np.isclose(
        flight_calisto_robust.apogee_time,
        flight_calisto_nose_to_tail_robust.apogee_time,
    )
    assert np.isclose(
        flight_calisto_robust.x_impact,
        flight_calisto_nose_to_tail_robust.x_impact,
        atol=1e-3,
    )
    assert np.isclose(
        flight_calisto_robust.y_impact,
        flight_calisto_nose_to_tail_robust.y_impact,
    )
    assert np.allclose(
        flight_calisto_robust.initial_solution,
        flight_calisto_nose_to_tail_robust.initial_solution,
    )


def test_air_brakes_with_environment_parameter(
    calisto_robust, controller_function_with_environment, example_plain_env
):
    """Test that air brakes controller can access environment parameter during flight.

    This test verifies that:
    - The 8-parameter controller signature works correctly
    - Environment data is accessible within the controller
    - The flight simulation completes successfully
    - Controller observed variables are properly stored

    This addresses issue #853 where environment had to be accessed via global variables.

    Parameters
    ----------
    calisto_robust : rocketpy.Rocket
        Calisto rocket without air brakes
    controller_function_with_environment : function
        Controller function using the new 8-parameter signature
    example_plain_env : rocketpy.Environment
        Environment object for the simulation
    """
    # Add air brakes with 8-parameter controller
    calisto_robust.parachutes = []  # Remove parachutes for cleaner test
    calisto_robust.add_air_brakes(
        drag_coefficient_curve="data/rockets/calisto/air_brakes_cd.csv",
        controller_function=controller_function_with_environment,
        sampling_rate=10,
        clamp=True,
    )

    # Run flight simulation
    flight = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
        terminate_on_apogee=True,
    )

    # Verify flight completed successfully
    assert flight.t_final > 0
    assert flight.apogee > 0

    # Verify controller was called and observed variables were stored
    # Controller is attached to the rocket, not the air brakes object
    controllers = [c for c in flight.controllers if "AirBrakes" in c.name]
    assert len(controllers) > 0
    controller = controllers[0]
    # A positional controller keeps what it returns, other than None, in its
    # observed_variables, on the wrapper that runs it
    observed_variables = controller.controller_function.observed_variables
    assert len(observed_variables) > 0

    # Verify observed variables contain expected data (time, deployment_level, mach_number)
    for observed in observed_variables:
        assert len(observed) == 3
        time, deployment_level, mach_number = observed
        assert time >= 0
        assert 0 <= deployment_level <= 1  # Should be clamped
        assert mach_number >= 0


def test_air_brakes_serialization_with_environment(
    calisto_robust, controller_function_with_environment, example_plain_env
):
    """Test that rockets with air brakes using environment parameter can be serialized.

    This test specifically addresses issue #853 - serialization of rockets with
    air brakes that use controllers should work without relying on global variables.

    Parameters
    ----------
    calisto_robust : rocketpy.Rocket
        Calisto rocket without air brakes
    controller_function_with_environment : function
        Controller function using the new 8-parameter signature
    example_plain_env : rocketpy.Environment
        Environment object for the simulation
    """
    # Add air brakes with 8-parameter controller
    calisto_robust.parachutes = []
    calisto_robust.add_air_brakes(
        drag_coefficient_curve="data/rockets/calisto/air_brakes_cd.csv",
        controller_function=controller_function_with_environment,
        sampling_rate=10,
        clamp=True,
    )

    # Serialize the rocket
    rocket_dict = calisto_robust.to_dict()

    # Verify serialization succeeded and the air brakes are among the surfaces
    assert any(
        isinstance(surface, AirBrakes)
        for surface, _ in rocket_dict["aerodynamic_surfaces"]
    )

    # Run a flight with the original rocket
    flight_original = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
        terminate_on_apogee=True,
    )

    # Verify flight completed
    assert flight_original.t_final > 0
    assert flight_original.apogee > 0


def test_backward_compatibility_6_parameter_controller(
    calisto_robust, example_plain_env
):
    """Test that the 6-parameter controllers of v1.13 still work (backward
    compatibility).

    Parameters
    ----------
    calisto_robust : rocketpy.Rocket
        Calisto rocket without air brakes
    example_plain_env : rocketpy.Environment
        Environment object for the simulation
    """

    def controller_6_params(  # pylint: disable=unused-argument
        time, sampling_rate, state, state_history, observed_variables, air_brakes
    ):
        """Controller with the shortest supported positional signature."""
        altitude = state[2]
        vz = state[5]

        if time < 3.9:
            return None

        if altitude < 1500:
            air_brakes.deployment_level = 0
        else:
            air_brakes.deployment_level = min(0.5, max(0, vz / 100))
        return None

    # Add air brakes with old-style 6-parameter controller
    calisto_robust.parachutes = []
    calisto_robust.add_air_brakes(
        drag_coefficient_curve="data/rockets/calisto/air_brakes_cd.csv",
        controller_function=controller_6_params,
        sampling_rate=10,
        clamp=True,
    )

    # Run flight simulation
    flight = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
        terminate_on_apogee=True,
    )

    # Verify flight completed successfully
    assert flight.t_final > 0
    assert flight.apogee > 0

    # Verify controller exists
    controllers = [c for c in flight.controllers if "AirBrakes" in c.name]
    assert len(controllers) > 0


def test_7_parameter_controller_with_sensors(calisto_robust, example_plain_env):
    """Test that 7-parameter controllers (with sensors, no environment) work correctly.

    Parameters
    ----------
    calisto_robust : rocketpy.Rocket
        Calisto rocket without air brakes
    example_plain_env : rocketpy.Environment
        Environment object for the simulation
    """

    # Define a 7-parameter controller
    def controller_7_params(  # pylint: disable=unused-argument
        time,
        sampling_rate,
        state,
        state_history,
        observed_variables,
        air_brakes,
        sensors,
    ):
        """Controller with 7 parameters (includes sensors, but not environment)."""
        altitude = state[2]
        vz = state[5]

        if time < 3.9:
            return None

        if altitude < 1500:
            air_brakes.deployment_level = 0
        else:
            # Simple proportional control
            air_brakes.deployment_level = min(0.5, max(0, vz / 100))

        return (time, air_brakes.deployment_level)

    # Add air brakes with 7-parameter controller
    calisto_robust.parachutes = []
    calisto_robust.add_air_brakes(
        drag_coefficient_curve="data/rockets/calisto/air_brakes_cd.csv",
        controller_function=controller_7_params,
        sampling_rate=10,
        clamp=True,
    )

    # Run flight simulation
    flight = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
        terminate_on_apogee=True,
    )

    # Verify flight completed successfully
    assert flight.t_final > 0
    assert flight.apogee > 0


@pytest.mark.parametrize("param_count", [5, 9])
def test_invalid_controller_parameter_count(calisto_robust, param_count):
    """Test that positional controllers with an invalid parameter count raise
    ValueError. Only 6, 7 or 8 positional arguments are supported.

    Parameters
    ----------
    calisto_robust : rocketpy.Rocket
        Calisto rocket without air brakes
    param_count : int
        Number of positional parameters of the invalid controller function.
    """
    arg_names = [
        "time",
        "sampling_rate",
        "state",
        "state_history",
        "observed_variables",
        "air_brakes",
        "sensors",
        "environment",
        "extra_param",
    ][:param_count]
    namespace = {}
    exec(  # pylint: disable=exec-used
        f"def invalid_controller({', '.join(arg_names)}): return None",
        namespace,
    )
    invalid_controller = namespace["invalid_controller"]

    calisto_robust.parachutes = []

    with pytest.raises(ValueError, match="must have 6, 7"):
        calisto_robust.add_air_brakes(
            drag_coefficient_curve="data/rockets/calisto/air_brakes_cd.csv",
            controller_function=invalid_controller,
            sampling_rate=10,
            clamp=True,
        )


@pytest.mark.parametrize("param_count", [6, 7, 8])
def test_deprecated_positional_controller(calisto_robust, param_count):
    """Test that positional controllers with a valid parameter count (6, 7 or
    8) are accepted but emit a DeprecationWarning.

    Parameters
    ----------
    calisto_robust : rocketpy.Rocket
        Calisto rocket without air brakes
    param_count : int
        Number of positional parameters of the controller function.
    """
    arg_names = [
        "time",
        "sampling_rate",
        "state",
        "state_history",
        "observed_variables",
        "air_brakes",
        "sensors",
        "environment",
    ][:param_count]
    namespace = {}
    exec(  # pylint: disable=exec-used
        f"def positional_controller({', '.join(arg_names)}): return None",
        namespace,
    )
    positional_controller = namespace["positional_controller"]

    calisto_robust.parachutes = []

    with pytest.warns(DeprecationWarning, match="positional arguments is"):
        calisto_robust.add_air_brakes(
            drag_coefficient_curve="data/rockets/calisto/air_brakes_cd.csv",
            controller_function=positional_controller,
            sampling_rate=10,
            clamp=True,
        )


def test_context_controller_no_warning(calisto_robust, recwarn):
    """Test that a controller using the recommended ``controller(context)`` signature is
    accepted without raising or emitting a deprecation warning.

    Parameters
    ----------
    calisto_robust : rocketpy.Rocket
        Calisto rocket without air brakes
    recwarn : pytest.WarningsRecorder
        Fixture that records warnings raised during the test.
    """

    def context_controller(context):  # pylint: disable=unused-argument
        return None

    calisto_robust.parachutes = []

    calisto_robust.add_air_brakes(
        drag_coefficient_curve="data/rockets/calisto/air_brakes_cd.csv",
        controller_function=context_controller,
        sampling_rate=10,
        clamp=True,
        position=0.0,
    )

    assert not any(issubclass(w.category, DeprecationWarning) for w in recwarn.list)


def make_controller_test_environment_access(methods_called):
    def _call_env_methods(environment, altitude_asl):
        _ = environment.elevation
        methods_called["elevation"] = True
        _ = environment.wind_velocity_x(altitude_asl)
        methods_called["wind_velocity_x"] = True
        _ = environment.wind_velocity_y(altitude_asl)
        methods_called["wind_velocity_y"] = True
        _ = environment.speed_of_sound(altitude_asl)
        methods_called["speed_of_sound"] = True
        _ = environment.pressure(altitude_asl)
        methods_called["pressure"] = True
        _ = environment.temperature(altitude_asl)
        methods_called["temperature"] = True

    def controller(  # pylint: disable=unused-argument
        time,
        sampling_rate,
        state,
        state_history,
        observed_variables,
        air_brakes,
        sensors,
        environment,
    ):
        """Controller that tests access to various environment methods."""
        altitude_asl = state[2]

        if time < 3.9:
            return None

        try:
            _call_env_methods(environment, altitude_asl)
            air_brakes.deployment_level = 0.3
        except AttributeError as e:
            raise AssertionError(f"Environment method not accessible: {e}") from e

        return (time, air_brakes.deployment_level)

    return controller


def test_environment_methods_accessible_in_controller(
    calisto_robust, example_plain_env
):
    """Test that all environment methods are accessible within the controller.

    This test verifies that the environment object passed to the controller
    provides access to all necessary atmospheric and environmental data.

    Parameters
    ----------
    calisto_robust : rocketpy.Rocket
        Calisto rocket without air brakes
    example_plain_env : rocketpy.Environment
        Environment object for the simulation
    """
    # Track which environment methods were successfully called
    methods_called = {
        "elevation": False,
        "wind_velocity_x": False,
        "wind_velocity_y": False,
        "speed_of_sound": False,
        "pressure": False,
        "temperature": False,
    }

    controller = make_controller_test_environment_access(methods_called)

    # Add air brakes with environment-testing controller
    calisto_robust.parachutes = []
    calisto_robust.add_air_brakes(
        drag_coefficient_curve="data/rockets/calisto/air_brakes_cd.csv",
        controller_function=controller,
        sampling_rate=10,
        clamp=True,
    )

    # Run flight simulation
    flight = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
        terminate_on_apogee=True,
    )

    # Verify flight completed
    assert flight.t_final > 0
    assert flight.all_info() is None

    # Verify all environment methods were successfully called
    assert all(methods_called.values()), f"Not all methods called: {methods_called}"


def test_air_brakes_context_controller(calisto_robust, example_plain_env):
    """Test that an air brakes controller using the recommended controller(context) API works.

    Parameters
    ----------
    calisto_robust : rocketpy.Rocket
        Calisto rocket without air brakes
    example_plain_env : rocketpy.Environment
        Environment object for the simulation
    """

    def controller_function(context):
        time = context.time
        sampling_rate = context.sampling_rate
        state = context.state
        previous_state = context.previous_state
        controls = context.controls
        environment = context.environment

        altitude_agl = context.height_agl
        altitude_asl = state.z
        vx, vy, vz = state.vx, state.vy, state.vz

        wind_x = environment.wind_velocity_x(altitude_asl)
        wind_y = environment.wind_velocity_y(altitude_asl)
        free_stream_speed = ((wind_x - vx) ** 2 + (wind_y - vy) ** 2 + vz**2) ** 0.5
        mach_number = free_stream_speed / environment.speed_of_sound(altitude_asl)

        if time < 3.9:
            return None

        air_brakes = controls["AirBrakes"]
        level = air_brakes.deployment_level
        previous_vz = previous_state.vz if previous_state is not None else vz
        if altitude_agl < 1500:
            air_brakes.deployment_level = 0
        else:
            new_level = level + 0.1 * vz + 0.01 * previous_vz**2
            max_change = 0.2 / sampling_rate
            air_brakes.deployment_level = max(
                level - max_change, min(level + max_change, new_level)
            )

        context.record(mach_number=mach_number)

    calisto_robust.parachutes = []
    calisto_robust.add_air_brakes(
        drag_coefficient_curve="data/rockets/calisto/air_brakes_cd.csv",
        controller_function=controller_function,
        sampling_rate=10,
        clamp=True,
    )

    flight = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
        terminate_on_apogee=True,
    )

    assert flight.t_final > 0
    assert flight.apogee > 0
    # the returned dict is recorded, from burnout on
    mach = flight.records["AirBrakes Controller"].mach_number
    assert mach[0][0] == pytest.approx(3.9, abs=0.1)
    assert max(flight.solution.controls.air_brakes.deployment_level[:, 1]) > 0


def test_the_deprecated_stability_plot_saves_one_file_per_plot(
    flight_calisto_robust, tmp_path
):
    """The old plot is now three, and each one is saved to a file of its own
    instead of over the one before."""
    with pytest.warns(DeprecationWarning, match="stability_and_control_data"):
        flight_calisto_robust.plots.stability_and_control_data(
            filename=str(tmp_path / "stability.png")
        )

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "stability_dynamics.png",
        "stability_frequency.png",
        "stability_margin.png",
    ]


def test_dynamic_stability_prints_no_number_where_there_is_no_oscillation(
    flight_calisto_robust, flight_3dof_no_weathercock, capsys
):
    """A point mass rocket has no attitude to oscillate, so its natural
    frequency and damping ratio are not printed as zeros."""
    flight_calisto_robust.prints.dynamic_stability()
    with_attitude = capsys.readouterr().out
    flight_3dof_no_weathercock.prints.dynamic_stability()
    point_mass = capsys.readouterr().out

    assert "N/A" not in with_attitude
    assert with_attitude.count(" Hz, damping ratio = ") == 4
    assert point_mass.count("natural frequency = N/A, damping ratio = N/A") == 4
    assert "0.00 Hz, damping" not in point_mass


def test_air_brakes_without_a_sampling_rate_run_at_every_step(
    calisto_robust, example_plain_env
):
    """Air brakes added with ``sampling_rate=None``, as v1.13 allowed, are
    deprecated and still have their controller called at every solver step."""
    times = []

    def recording_controller(context):
        times.append(context.time)
        context.controls.air_brakes.deployment_level = 0.5

    calisto_robust.parachutes = []
    with pytest.warns(DeprecationWarning, match="sampling_rate=None"):
        calisto_robust.add_air_brakes(
            drag_coefficient_curve="data/rockets/calisto/air_brakes_cd.csv",
            controller_function=recording_controller,
            sampling_rate=None,
            clamp=True,
        )

    flight = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
        time_overshoot=False,
        terminate_on_apogee=True,
    )

    assert flight.t_final > 0
    # Called many times (once per solver step), far more than any fixed rate
    assert len(times) > 50
    # The brakes were opened, so the flight saw what the controller wrote
    assert flight.controls.air_brakes.deployment_level(flight.t_final) == 0.5


def test_discrete_controller_invoked_once_per_node(calisto_robust, example_plain_env):
    """Regression for PR #949 (remove duplicate controller process).

    A discrete controller must be invoked exactly once per time node. The
    removed duplicate loop invoked it a second time back-to-back with the
    identical simulation time, so no consecutive controller call may share the
    same time value.
    """
    times = []

    def recording_controller(context):
        times.append(context.time)

    calisto_robust.parachutes = []
    calisto_robust.add_air_brakes(
        drag_coefficient_curve="data/rockets/calisto/air_brakes_cd.csv",
        controller_function=recording_controller,
        sampling_rate=10,  # discrete controller
        clamp=True,
    )

    flight = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
        time_overshoot=False,
        terminate_on_apogee=True,
    )

    assert flight.t_final > 0
    assert len(times) > 10
    # The duplicate-process bug produced two consecutive calls at the same time.
    assert all(times[i] != times[i + 1] for i in range(len(times) - 1))
    # No node time is processed more than once over the whole flight.
    assert len(times) == len(set(times))


def test_acceleration_based_parachute_trigger_deploys(
    calisto_robust, example_plain_env
):
    """Integration test for PR #911: a parachute whose trigger consumes the
    acceleration vector (a 4-argument trigger with a ``u_dot`` parameter) must
    deploy during a full flight, exercising the u_dot code path end-to-end."""

    def acc_trigger(p, h, y, u_dot):  # pylint: disable=unused-argument
        # y[5] = vertical velocity; u_dot[5] = vertical acceleration.
        # Deploy once descending with a downward acceleration (just past apogee).
        return y[5] < 0 and u_dot[5] < 0

    calisto_robust.parachutes = []
    chute = calisto_robust.add_parachute(
        name="acc_chute",
        cd_s=10.0,
        trigger=acc_trigger,
        sampling_rate=100,
        lag=0,
    )

    # Do NOT terminate at apogee: the flight must descend for the trigger to fire.
    flight = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
    )

    # The acceleration (u_dot) trigger path was selected for this trigger.
    assert getattr(chute.triggerfunc, "_expects_udot", False)

    # The chute deployed, and did so essentially at apogee (first downward accel).
    assert len(flight.parachute_events) >= 1
    deploy_time, deployed = flight.parachute_events[0]
    assert deployed.name == "acc_chute"
    assert abs(flight.z(deploy_time) - flight.apogee) <= 5


def test_flight_with_fixed_time_parachute_trigger(calisto_robust, example_plain_env):
    """Integration test for #437: ``("time", t_deploy)`` fires near t_deploy."""
    t_deploy = 3.0
    calisto_robust.parachutes = []
    calisto_robust.add_parachute(
        name="timer_chute",
        cd_s=5.0,
        trigger=("time", t_deploy),
        sampling_rate=100,
        lag=0,
    )

    flight = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
    )

    assert len(flight.parachute_events) >= 1
    deploy_time, deployed = flight.parachute_events[0]
    assert deployed.name == "timer_chute"
    # Sampling at 100 Hz; allow one sample interval of slack.
    assert abs(deploy_time - t_deploy) <= 0.02


def test_post_construction_drag_assignment_affects_flight(
    example_plain_env, cesaroni_m1670
):
    """Flight must use drag curves assigned after Rocket construction (#1240)."""

    def build_rocket(cd):
        rocket = Rocket(
            radius=0.0635,
            mass=14.4,
            inertia=(6.32, 6.32, 0.034),
            power_off_drag=cd,
            power_on_drag=cd,
            center_of_mass_without_motor=0,
            coordinate_system_orientation="tail_to_nose",
        )
        rocket.add_motor(cesaroni_m1670, position=-1.255)
        rocket.add_nose(length=0.55829, kind="vonKarman", position=1.278)
        rocket.add_trapezoidal_fins(
            n=4, root_chord=0.120, tip_chord=0.060, span=0.110, position=-1.04956
        )
        return rocket

    rocket_assigned = build_rocket(0.5)
    rocket_assigned.power_off_drag = Function(lambda mach: 0.9)
    rocket_assigned.power_on_drag = Function(lambda mach: 0.9)
    rocket_built = build_rocket(0.9)

    flight_kwargs = {
        "environment": example_plain_env,
        "rail_length": 5.2,
        "inclination": 85,
        "heading": 0,
        "terminate_on_apogee": True,
    }
    apogee_assigned = Flight(rocket=rocket_assigned, **flight_kwargs).apogee
    apogee_built = Flight(rocket=rocket_built, **flight_kwargs).apogee

    assert apogee_assigned == pytest.approx(apogee_built, rel=1e-3)
    assert apogee_assigned < Flight(rocket=build_rocket(0.5), **flight_kwargs).apogee
