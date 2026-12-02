from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rocketpy import (
    Environment,
    Event,
    Flight,
    GenericSurface,
    Parachute,
    Rocket,
    SolidMotor,
)
from rocketpy.simulation.events import Commands, exact_time_solvers
from rocketpy.simulation.events.event_builders import (
    apogee_callback,
    apogee_event_exact_time_function,
    apogee_trigger,
    build_core_events,
    impact_callback,
    impact_event_exact_time_derivative,
    impact_event_exact_time_function,
    impact_trigger,
    out_of_rail_callback,
    out_of_rail_exact_time_function,
    out_of_rail_trigger,
    tip_off_end_callback,
    tip_off_end_exact_time_function,
    tip_off_end_trigger,
)
from rocketpy.simulation.events.event_execution import apply_exact_time_result
from rocketpy.simulation.events.exact_time_solvers import (
    solve_brentq,
    solve_cubic_hermite,
    solve_linear,
)
from rocketpy.simulation.helpers.dynamics import SIX_DOF_DYNAMICS, _PhaseDynamics
from rocketpy.simulation.solution import Solution


def _callback_return_time(context):
    context.record(time=context["time"])


def _docs_root():
    return Path(__file__).resolve().parents[3]


def _docs_style_flight(custom_events):
    root = _docs_root()
    env = Environment(latitude=32.990254, longitude=-106.974998, elevation=0)
    motor = SolidMotor(
        thrust_source=str(root / "data/motors/cesaroni/Cesaroni_M1670.eng"),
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
        burn_time=3.9,
        throat_radius=11 / 1000,
        coordinate_system_orientation="nozzle_to_combustion_chamber",
    )
    rocket = Rocket(
        radius=127 / 2000,
        mass=14.426,
        inertia=(6.321, 6.321, 0.034),
        power_off_drag=str(root / "data/rockets/calisto/powerOffDragCurve.csv"),
        power_on_drag=str(root / "data/rockets/calisto/powerOnDragCurve.csv"),
        center_of_mass_without_motor=0,
        coordinate_system_orientation="tail_to_nose",
    )
    rocket.add_motor(motor, position=-1.255)

    return Flight(
        rocket=rocket,
        environment=env,
        rail_length=5.2,
        inclination=85,
        heading=0,
        max_time=12.0,
        max_time_step=0.1,
        custom_events=custom_events,
        name="Docs-style event flight",
    )


def _sample_state(time, vz):
    return np.array(
        [time, 0.0, 0.0, 0.0, 0.0, 0.0, vz, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    )


def _canonical_solution(*rows):
    """Build a Solution holding the given canonical rows in one phase."""
    solution = Solution()
    solution._start_phase(
        SIX_DOF_DYNAMICS, start_canonical=tuple(rows[0][1:]) if rows else None
    )
    for row in rows:
        solution._append(list(row))
    return solution


def _interpolator(time):
    return np.array(
        [1.0 - 2.0 * time, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    )


def _value_at(time):
    """Crosses zero at t = 0.5."""
    return 1.0 - 2.0 * time


def _rate_at(_time):
    return -2.0


@pytest.mark.parametrize(
    ("solver", "options"),
    [
        (solve_linear, {}),
        (solve_brentq, {}),
        (solve_cubic_hermite, {"rate_at": _rate_at}),
    ],
)
def test_exact_time_solvers_return_expected_event_time(solver, options):
    """All exact-time solvers should resolve the same simple root."""

    assert solver(_value_at, 0.0, 1.0, **options) == pytest.approx(0.5)


def test_exact_time_solvers_search_between_the_given_times():
    """The step does not have to start at zero."""

    def value_at(time):
        return 3.0 - time

    assert solve_linear(value_at, 2.0, 4.0) == pytest.approx(3.0)
    assert solve_brentq(value_at, 2.0, 4.0) == pytest.approx(3.0)
    assert solve_cubic_hermite(
        value_at, 2.0, 4.0, rate_at=lambda _t: -1.0
    ) == pytest.approx(3.0)


def test_exact_time_linear_raises_when_the_value_sits_at_the_target():
    """A value exactly at its target at both ends gives no single crossing."""

    with pytest.raises(ValueError, match="at its target at both ends"):
        solve_linear(lambda _t: 0.0, 0.0, 1.0)


def test_exact_time_linear_raises_when_the_value_does_not_cross_zero():
    """A line that reaches zero only outside the step gives no event time,
    rather than one before the step started (here, t = -1)."""

    with pytest.raises(ValueError, match="does not cross its target"):
        solve_linear(lambda t: 1.0 + t, 0.0, 1.0)


def test_exact_time_linear_accepts_a_crossing_at_either_end():
    """A value that is exactly zero at one end of the step crosses there."""

    assert solve_linear(lambda t: -t, 0.0, 1.0) == pytest.approx(0.0)
    assert solve_linear(lambda t: 1.0 - t, 0.0, 1.0) == pytest.approx(1.0)


def test_exact_time_brentq_raises_when_no_sign_change_occurs():
    """Brent's method should fail cleanly when the value does not change sign."""

    with pytest.raises(ValueError, match="does not cross its target"):
        solve_brentq(lambda _t: 1.0, 0.0, 1.0)


def test_exact_time_brentq_wraps_runtime_errors_from_brentq(monkeypatch):
    """Brentq failures inside the solver should be wrapped in ValueError."""

    def failing_brentq(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(exact_time_solvers, "brentq", failing_brentq)

    with pytest.raises(ValueError, match="boom"):
        solve_brentq(_value_at, 0.0, 1.0)


def test_exact_time_cubic_hermite_raises_when_multiple_roots_are_found():
    """A cubic crossing zero more than once inside the step is rejected."""

    # (t - 0.2)(t - 0.5)(t - 0.8), with its exact rates at the ends
    def value_at(t):
        return (t - 0.2) * (t - 0.5) * (t - 0.8)

    def rate_at(t):
        return (t - 0.5) * (t - 0.8) + (t - 0.2) * (t - 0.8) + (t - 0.2) * (t - 0.5)

    with pytest.raises(ValueError, match="reaches the target 3 times"):
        solve_cubic_hermite(value_at, 0.0, 1.0, rate_at=rate_at)


def test_exact_time_cubic_hermite_raises_when_no_roots_are_found():
    """A cubic that stays away from zero inside the step is rejected."""

    with pytest.raises(ValueError, match="does not cross its target"):
        solve_cubic_hermite(lambda _t: 1.0, 0.0, 1.0, rate_at=lambda _t: 0.0)


def test_exact_time_cubic_hermite_finds_the_crossing_after_a_turn():
    """A cubic that turns around inside the step still gives its one crossing."""

    # rises to a peak at t = 0.25, then falls through zero once
    def value_at(t):
        return 0.3 + t - 2 * t**2

    def rate_at(t):
        return 1 - 4 * t

    event_time = solve_cubic_hermite(value_at, 0.0, 1.0, rate_at=rate_at)

    assert event_time == pytest.approx((1 + 3.4**0.5) / 4)


def _steady_descent(t0, duration, speed, crossing, speed_change):
    """Height above ground falling at ``speed`` (m/s), with the speed changing
    by the relative amount ``speed_change`` over the step, reaching zero
    ``crossing`` seconds after ``t0``."""
    acceleration = speed * speed_change / duration

    def value_at(t):
        return speed * (t - t0 - crossing) + 0.5 * acceleration * (
            (t - t0) ** 2 - crossing**2
        )

    def rate_at(t):
        return speed + acceleration * (t - t0)

    return value_at, rate_at


@pytest.mark.parametrize(
    ("t0", "duration", "speed", "crossing", "speed_change"),
    [
        (0.0, 10.0, -5.0, 7.0, 0.0),
        (0.0, 10.0, -5.0, 7.0, 1e-15),
        (0.0, 0.5, -5.0, 0.05, 1e-15),
        (0.0, 10.0, -8.0, 5.0, -1e-13),
        (0.0, 5.0, -8.0, 0.5, 1e-11),
        (0.0, 5.0, -25.0, 0.5, 1e-4),
        (137.3, 2.0, -8.0, 1.0, -1e-5),
        (137.3, 10.0, -5.0, 1.0, -1e-5),
        (137.3, 2.0, -25.0, 1.0, 1e-4),
    ],
)
def test_exact_time_cubic_hermite_finds_a_steady_descent_crossing(
    t0, duration, speed, crossing, speed_change
):
    """A nearly straight-line descent gives the exact impact time.

    Under a parachute at terminal speed the height falls almost linearly, so
    the cubic and quadratic terms of the fit are close to rounding noise.
    Cardano's formula lost all precision there: these steps came out up to
    3 s off, or with no crossing found at all.
    """
    value_at, rate_at = _steady_descent(t0, duration, speed, crossing, speed_change)

    event_time = solve_cubic_hermite(value_at, t0, t0 + duration, rate_at=rate_at)

    assert event_time == pytest.approx(t0 + crossing, abs=1e-9)


def test_commands_api_records_expected_payloads():
    """The command container should store all command types and reset cleanly."""

    commands = Commands()
    event = SimpleNamespace(name="other")

    commands.enable()
    commands.disable()
    commands.add_event(event)
    commands.disable_event(event)
    commands.set_dynamics(SIX_DOF_DYNAMICS, parachute="main")
    commands.start_flight_phase("descent", lag=1.5)
    commands.terminate_flight()

    assert commands._disabled is True
    assert commands.new_events == [event]
    assert commands.disable_events == [event]
    assert commands.new_dynamics is SIX_DOF_DYNAMICS
    assert commands.new_dynamics_kwargs == {"parachute": "main"}
    assert commands.changes_trajectory is True
    assert commands.new_flight_phase is True
    assert commands.new_flight_phase_name == "descent"
    assert commands.new_flight_phase_lag == 1.5
    assert commands._terminate is True

    commands.reset()

    assert commands._disabled is None
    assert commands.new_events == []
    assert commands.new_dynamics is None
    assert commands.new_dynamics_kwargs == {}
    assert commands.changes_trajectory is False
    assert commands._terminate is False


def test_core_event_builders_update_flight_state_and_commands():
    """The built-in event builders should mutate the flight state as expected."""

    flight = SimpleNamespace(
        env=SimpleNamespace(elevation=0.0),
        effective_1rl=1.0,
        # No lower rail button exit after the upper one: no tip-off phase
        effective_2rl=0.0,
        simulation_mode="6DOF",
        equations_of_motion="standard",
        out_of_rail_state=np.array([0.0]),
        out_of_rail_time=None,
        out_of_rail_time_index=None,
        apogee_state=np.array([0.0]),
        apogee_time=None,
        apogee_x=None,
        apogee_y=None,
        apogee=None,
        terminate_on_apogee=True,
        impact_state=np.array([0.0]),
        x_impact=None,
        y_impact=None,
        z_impact=None,
        impact_velocity=None,
        impact_time=None,
        solution=_canonical_solution(_sample_state(0.0, 1.0), _sample_state(1.0, -1.0)),
        u_dot_generalized=lambda *_args, **_kwargs: "new-derivative",
    )
    out_of_rail_event, _, apogee_event, impact_event = build_core_events(flight)

    out_of_rail_state = _sample_state(0.5, 1.0)
    out_of_rail_state[1] = 1.0
    assert out_of_rail_trigger(flight, {"canonical_state": out_of_rail_state[1:]})
    out_of_rail_callback(
        flight,
        {
            "event": out_of_rail_event,
            "time": 0.5,
            "canonical_state": out_of_rail_state[1:],
        },
    )
    assert flight.out_of_rail_time == pytest.approx(0.5)
    assert flight.out_of_rail_time_index == 1
    assert np.allclose(flight.out_of_rail_state, out_of_rail_state[1:])
    assert out_of_rail_event.commands.new_dynamics is flight.u_dot_generalized
    assert out_of_rail_event.commands.new_dynamics_kwargs == {}
    assert out_of_rail_event.commands.new_flight_phase is True
    assert out_of_rail_event.commands.new_flight_phase_name == "free_flight"
    # Without a tip-off phase the rocket is free as the upper button leaves
    assert flight.tip_off_end_time == flight.out_of_rail_time
    assert flight.tip_off_end_time_index == flight.out_of_rail_time_index

    assert apogee_trigger(flight, {"canonical_state": _sample_state(1.0, -1.0)[1:]})
    apogee_result = apogee_callback(
        flight,
        {
            "event": apogee_event,
            "time": 1.0,
            "canonical_state": _sample_state(1.0, -1.0)[1:],
        },
    )
    assert apogee_result is False
    assert flight.apogee_time == pytest.approx(1.0)
    assert flight.apogee_x == pytest.approx(0.0)
    assert flight.apogee_y == pytest.approx(0.0)
    assert flight.apogee == pytest.approx(0.0)
    assert apogee_event.commands._terminate is True

    impact_state = _sample_state(2.0, -1.0)
    impact_state[1] = 2.0
    impact_state[2] = -3.0
    impact_state[3] = -4.0
    impact_state[6] = -4.0
    assert impact_trigger({"height_agl": impact_state[3]})
    impact_callback(
        flight,
        {
            "event": impact_event,
            "time": 2.0,
            "canonical_state": impact_state[1:],
        },
    )
    assert flight.impact_time == pytest.approx(2.0)
    assert flight.x_impact == pytest.approx(2.0)
    assert flight.y_impact == pytest.approx(-3.0)
    assert flight.z_impact == pytest.approx(-4.0)
    assert flight.impact_velocity == pytest.approx(-4.0)
    assert impact_event.commands._terminate is True

    assert out_of_rail_exact_time_function(
        flight, {"canonical_state": out_of_rail_state[1:]}
    ) == pytest.approx(0.0)
    assert apogee_event_exact_time_function(
        {"canonical_state": _sample_state(1.0, -1.0)[1:]}
    ) == pytest.approx(-1.0)
    assert impact_event_exact_time_function({"height_agl": -4.0}) == pytest.approx(-4.0)
    assert impact_event_exact_time_derivative(
        {"canonical_state": impact_state[1:]}
    ) == pytest.approx(-4.0)


@pytest.mark.parametrize(
    "apogee_state, solution",
    [
        (np.array([0.0, 0.0]), [_sample_state(0.0, 1.0), _sample_state(1.0, -1.0)]),
        (np.array([0.0]), [_sample_state(0.0, 1.0)]),
    ],
)
def test_apogee_trigger_returns_false_without_complete_history(
    apogee_state,
    solution,
):
    """Apogee should not trigger until a prior sample and a pending crossing exist."""

    flight = SimpleNamespace(apogee_state=apogee_state, solution=solution)

    assert (
        apogee_trigger(flight, {"canonical_state": _sample_state(1.0, -1.0)[1:]})
        is False
    )


def test_flight_with_disable_and_enable_examples_from_docs():
    """The docs-style disable_on and enable_on examples should work in Flight."""

    def my_callback(context):
        context.record(time=context["time"])

    def disable_above_altitude(context):
        return context["height_agl"] > 700.0

    def enable_above_altitude(context):
        return context["height_agl"] > 500.0

    time_gated = Event(
        callback=my_callback,
        name="Disabled at t=3s",
        disable_on=3.0,
    )
    burnout_gated = Event(
        callback=my_callback,
        name="Disabled at burnout",
        disable_on="burnout",
        sampling_rate=10,
    )
    altitude_gated = Event(
        callback=my_callback,
        name="Disabled above 700m",
        disable_on=disable_above_altitude,
    )
    time_enabled = Event(
        callback=my_callback,
        name="Re-enabled at t=2s",
        enabled=False,
        enable_on=2.0,
        sampling_rate=10,
    )
    altitude_enabled = Event(
        callback=my_callback,
        name="Enabled above 500m",
        enabled=False,
        enable_on=enable_above_altitude,
        sampling_rate=10,
    )

    flight = _docs_style_flight(
        [
            time_gated,
            burnout_gated,
            altitude_gated,
            time_enabled,
            altitude_enabled,
        ]
    )

    assert time_gated.disabled_times
    assert burnout_gated.disabled_times
    assert altitude_gated.disabled_times
    assert time_enabled.enabled_times
    assert altitude_enabled.enabled_times
    assert time_gated.enabled is False
    assert burnout_gated.enabled is False
    assert altitude_gated.enabled is False
    assert time_enabled.enabled is True
    assert altitude_enabled.enabled is True
    assert time_gated.disabled_times[0] >= 3.0
    assert burnout_gated.disabled_times[0] >= flight.rocket.motor.burn_out_time
    assert altitude_gated.disabled_times[0] > 0.0


def test_flight_with_exact_time_example_from_docs():
    """The docs-style exact-time event should be more precise than sampling."""

    def altitude_trigger(context):
        target_altitude = context["event"].memory["target_altitude"]
        return context["height_agl"] > target_altitude

    def altitude_exact_time_function(context):
        return context["height_agl"]

    exact_time_event = Event(
        callback=_callback_return_time,
        trigger=altitude_trigger,
        exact_time_function=altitude_exact_time_function,
        exact_time_config={"target": 543.21},
        name="Exact-time altitude detector",
        memory={"target_altitude": 543.21},
        trigger_only_once=True,
    )
    sampled_altitude_event = Event(
        callback=_callback_return_time,
        trigger=altitude_trigger,
        name="Sampled altitude detector",
        memory={"target_altitude": 543.21},
        trigger_only_once=True,
    )

    flight = _docs_style_flight([exact_time_event, sampled_altitude_event])

    assert exact_time_event.triggered_times
    assert sampled_altitude_event.triggered_times

    target_altitude = exact_time_event.memory["target_altitude"]
    exact_error = abs(flight.z(exact_time_event.triggered_times[0]) - target_altitude)
    sampled_error = abs(
        flight.z(sampled_altitude_event.triggered_times[0]) - target_altitude
    )

    assert exact_error <= sampled_error
    assert exact_error < 1.0
    assert exact_time_event.enabled is False
    assert sampled_altitude_event.enabled is False


# ---------------------------------------------------------------------------
# Phases narrower and wider than the canonical state, in a running flight
# ---------------------------------------------------------------------------
#
# Every set of equations RocketPy ships integrates the full canonical state, so
# the two capabilities below are exercised against purpose-built ones handed to
# a flight through the set_dynamics command, which is how a phase reaches a
# simulation in the first place.

GRAVITY = 9.80665

BALLISTIC_STATES = ("x", "y", "z", "vx", "vy", "vz")


def _ballistic_derivative(_flight, _t, x, _u, post_processing=False):
    """Free fall: position follows velocity, velocity follows gravity."""
    if post_processing:
        return ()
    return [x[3], x[4], x[5], 0.0, 0.0, -GRAVITY]


def _parafoil_derivative(_flight, _t, x, _u, post_processing=False):
    """Free fall that also turns, carrying a heading the canonical state lacks."""
    if post_processing:
        return ()
    return [x[3], x[4], x[5], 0.0, 0.0, -GRAVITY, 0.5]


BALLISTIC_DYNAMICS = _PhaseDynamics(
    "test_ballistic", _ballistic_derivative, BALLISTIC_STATES
)

PARAFOIL_DYNAMICS = _PhaseDynamics(
    "test_parafoil",
    _parafoil_derivative,
    (*BALLISTIC_STATES, "heading"),
    # A heading is not a canonical state, so it cannot be picked out of the
    # state that ended the previous phase. The phase says where it starts.
    initial_state=lambda _flight, _t, canonical, _previous: [*canonical[:6], 0.0],
)


def _flight_switching_dynamics_at(time, dynamics, phase_name):
    """Run a flight that switches to ``dynamics`` once ``time`` is reached."""

    def switch(context):
        context["event"].commands.set_dynamics(dynamics)
        context["event"].commands.start_flight_phase(phase_name)
        return f"switched at {context['time']:.2f} s"

    switch_event = Event(
        callback=switch,
        trigger=lambda context: context["time"] >= time,
        name=f"Switch to {phase_name}",
        sampling_rate=10,
        trigger_only_once=True,
    )
    return _docs_style_flight([switch_event]), switch_event


def test_a_phase_narrower_than_the_canonical_state_flies():
    """A six-state phase integrates, stores and reads back correctly."""
    flight, switch_event = _flight_switching_dynamics_at(
        5.0, BALLISTIC_DYNAMICS, "ballistic"
    )
    solution = flight.solution

    assert switch_event.triggered_times, "the flight never switched dynamics"
    ballistic = solution.phases[-1]
    assert ballistic.name == "ballistic"
    assert ballistic.dynamics.states == BALLISTIC_STATES

    # rows of that phase are stored at its own width, not the canonical one
    assert len(solution.raw_row(-1)) == 7
    assert len(solution.raw_row(0)) == 14
    # but the flight still reads as 14-value canonical rows throughout
    assert len(solution[-1]) == 14
    assert np.array(solution).shape == (len(solution), 14)

    # a canonical state the phase does not integrate is held at the value it
    # had when the phase began, so its history still covers the whole flight
    switch_index = ballistic.start - 1
    assert solution["e0"].shape == (len(solution), 2)
    assert solution.value_at(-1, "e0") == pytest.approx(
        solution.value_at(switch_index, "e0")
    )
    # and one it does integrate keeps moving
    assert solution.value_at(-1, "vz") != solution.value_at(switch_index, "vz")

    # the phase reports no post-process variables, so it contributes zeros
    # rather than breaking the flight's own accelerations
    assert np.isfinite(flight.az(flight.t_final))


def test_a_phase_wider_than_the_canonical_state_flies():
    """A phase carrying a state of its own integrates and reads back by name."""
    flight, switch_event = _flight_switching_dynamics_at(
        5.0, PARAFOIL_DYNAMICS, "parafoil"
    )
    solution = flight.solution

    assert switch_event.triggered_times, "the flight never switched dynamics"
    parafoil = solution.phases[-1]
    assert parafoil.dynamics.states == (*BALLISTIC_STATES, "heading")

    # time plus six canonical states plus the phase's own heading
    assert len(solution.raw_row(-1)) == 8
    # the extra state is not part of the canonical row
    assert len(solution[-1]) == 14
    assert np.array(solution).shape == (len(solution), 14)

    # the heading exists only in this phase, and reading it says so
    with pytest.warns(UserWarning, match="not defined during"):
        heading = solution["heading"]
    assert len(heading) == len(solution) - parafoil.start
    # The phase's own rule seeds the heading at zero when the phase begins, and
    # it turns at 0.5 rad/s from there. The first row is stored one solver step
    # in, so both rows are checked against the time the phase started.
    assert heading[0, 1] == pytest.approx(
        0.5 * (heading[0, 0] - parafoil.t_start), abs=1e-9
    )
    assert heading[-1, 1] == pytest.approx(
        0.5 * (heading[-1, 0] - parafoil.t_start), rel=1e-9
    )
    assert heading[-1, 1] > heading[0, 1] > 0.0
    # and it reads through the single-row accessors as well
    assert solution.at_index(-1)["heading"] == pytest.approx(heading[-1, 1])
    assert solution.value_at(-1, "heading") == pytest.approx(heading[-1, 1])
    # while the phases before it have no such state
    with pytest.raises(KeyError, match="not defined in this flight phase"):
        solution.value_at(0, "heading")


def test_an_event_switches_a_surface_off_and_another_on_mid_flight(
    calisto_robust, example_plain_env
):
    """A surface switched by an event produces force only while switched on,
    during the flight and in the outputs worked out after it."""
    rocket = calisto_robust
    area, length = rocket.area, 2 * rocket.radius
    fairing = GenericSurface(area, length, {"cA": 0.3}, name="Fairing")
    brake = GenericSurface(area, length, {"cA": 5.0}, name="Brake", active=False)
    rocket.add_surfaces([fairing, brake], positions=[0.0, 0.0])
    switch_time = 8.0

    def switch(context):
        context.event.commands.deactivate_surface(fairing)
        context.event.commands.activate_surface(brake)

    switch_event = Event(
        callback=switch,
        trigger=switch_time,
        sampling_rate=100,
        trigger_only_once=True,
        name="Switch surfaces",
    )

    def fly(events):
        return Flight(
            rocket=rocket,
            environment=example_plain_env,
            rail_length=5.2,
            inclination=85,
            heading=0,
            terminate_on_apogee=True,
            custom_events=events,
        )

    plain = fly([])
    switched = fly([switch_event])

    # the event fired once, at its first sampling time past the switch time
    assert len(switch_event.triggered_times) == 1
    fired = switch_event.triggered_times[0]
    assert fired == pytest.approx(switch_time, abs=0.011)

    # which surfaces produce force before and after it
    assert fairing.is_active(fired - 0.5, switched) is True
    assert brake.is_active(fired - 0.5, switched) is False
    assert fairing.is_active(fired + 0.5, switched) is False
    assert brake.is_active(fired + 0.5, switched) is True

    # the surfaces themselves are untouched, so the plain flight flown first
    # and any later one start from their own settings
    assert fairing.active is True
    assert brake.active is False
    assert brake.is_active(fired + 0.5, plain) is False

    # the brake has far more drag than the fairing, so the rocket slows down
    # faster once it is on: same flight up to the switch, lower apogee after
    assert switched.z(fired - 0.5) == pytest.approx(plain.z(fired - 0.5), rel=1e-4)
    assert switched.apogee < plain.apogee - 10.0
    # and the outputs worked out after the flight show the extra drag only
    # from the switch on (az is more negative with the brake on). They are
    # compared at the time steps: between them the curve through the jump at
    # the switch swings a little before it
    before = [t for t in plain.time if t < fired]
    assert [switched.az(t) for t in before] == pytest.approx(
        [plain.az(t) for t in before], rel=1e-2
    )
    assert switched.az(fired + 0.5) < plain.az(fired + 0.5) - 1.0


def _fly_calisto(rocket, environment, events, **options):
    return Flight(
        rocket=rocket,
        environment=environment,
        rail_length=5.2,
        inclination=85,
        heading=0,
        custom_events=events,
        **options,
    )


def _cutting_callback(calls):
    """A callback that logs its time and cuts the solver step there, with a
    command that changes nothing: switching on a surface that is already on."""

    def callback(context):
        calls.append(context["time"])
        surface = context.rocket.aerodynamic_surfaces.get_components()[0]
        context.commands.activate_surface(surface)

    return callback


def test_an_event_that_cuts_every_step_flies_to_max_time(
    calisto_robust, example_plain_env
):
    """A solver step that runs to max_time and is cut back to the event's
    sampling time goes on from the cut to max_time.

    On the pad the solver sees no motion until the thrust beats the weight, so
    with max_time=8 and no max_time_step its first long step runs straight to
    8 s and the event cuts it back to 0.1 s. That flight used to end at 0.1 s.
    """
    calls = []
    event = Event(
        callback=_cutting_callback(calls),
        sampling_rate=10,
        name="Cuts every step",
    )
    flight = _fly_calisto(calisto_robust, example_plain_env, [event], max_time=8)

    assert flight.t_final == pytest.approx(8.0)
    assert flight.solution.raw_row(-1)[0] == pytest.approx(8.0)
    assert len(calls) == pytest.approx(80, abs=1)
    assert flight.z(8.0) - example_plain_env.elevation > 1000


@pytest.mark.parametrize("time_overshoot", [True, False])
def test_events_that_cut_the_step_at_the_same_time_all_run(
    calisto_robust, example_plain_env, time_overshoot
):
    calls = {"First": [], "Second": []}

    def cutting(name):
        return Event(
            callback=_cutting_callback(calls[name]),
            trigger=lambda context: context["time"] > 2.0,
            sampling_rate=10,
            name=name,
        )

    _fly_calisto(
        calisto_robust,
        example_plain_env,
        [cutting("First"), cutting("Second")],
        time_overshoot=time_overshoot,
        max_time=6,
    )
    assert len(calls["First"]) == pytest.approx(40, abs=1)
    assert calls["Second"] == calls["First"]


def test_an_event_checked_at_every_step_never_runs_past_the_flight(
    calisto_robust, example_plain_env
):
    """An event that happens at an exact time inside a solver step, such as
    leaving the rail or the impact, takes the flight back to that time. The
    events checked after it in the same step run there, not at the end of the
    step that was cut, so their times never go backwards."""
    times, steps = [], []

    def callback(context):
        times.append(context["time"])
        steps.append(context.dt)
        context.record(time=context["time"])

    event = Event(callback=callback, name="Every step")
    flight = _fly_calisto(calisto_robust, example_plain_env, [event], max_time=3)

    assert flight.out_of_rail_time in times
    assert times == sorted(times)
    assert all(step > 0 for step in steps if step is not None)
    recorded = [time for time, _ in flight.records["Every step"].time]
    assert recorded == times
    assert times[-1] <= flight.t_final


def _event_adding_a_follow_up():
    """An event that, when it fires, adds a second event to the flight."""

    def add_follow_up(context):
        follow_up = Event(
            callback=_callback_return_time,
            trigger=lambda follow_up_context: follow_up_context.time >= 4,
            name="Follow-up event",
            sampling_rate=10,
            trigger_only_once=True,
        )
        context.event.commands.add_event(follow_up)

    return Event(
        callback=add_follow_up,
        trigger=lambda context: context.time > 2,
        name="Add follow-up event",
        sampling_rate=10,
        trigger_only_once=True,
    )


def test_a_single_custom_event_can_add_an_event():
    """``custom_events`` given as one Event, not a list, still takes the events
    added during the flight."""
    event = _event_adding_a_follow_up()

    flight = _docs_style_flight(custom_events=event)

    assert [e.name for e in flight.custom_events] == [
        "Add follow-up event",
        "Follow-up event",
    ]
    assert flight.custom_events[0] is event
    assert len(flight.custom_events[1].triggered_times) == 1


def test_the_custom_events_list_given_is_not_changed_by_the_flight():
    """Events added during a flight stay in that flight: the list the user
    passed is the same after it, so a second flight starts from it as given."""
    custom_events = [_event_adding_a_follow_up()]

    first = _docs_style_flight(custom_events=custom_events)
    second = _docs_style_flight(custom_events=custom_events)

    assert len(custom_events) == 1
    assert len(first.custom_events) == 2
    assert len(second.custom_events) == 2
    assert first.custom_events[1] is not second.custom_events[1]


def _flight_on_the_rail(*rows, effective_2rl=0.0):
    """A stand-in flight holding the given rows, for the rail exit callbacks.
    With ``effective_2rl`` above 1 m the lower rail button leaves the rail
    after the upper one, so the rocket goes through the tip-off phase."""
    return SimpleNamespace(
        env=SimpleNamespace(elevation=0.0),
        effective_1rl=1.0,
        effective_2rl=effective_2rl,
        simulation_mode="6DOF",
        equations_of_motion="standard",
        solution=_canonical_solution(*rows),
        u_dot_generalized=lambda *_args, **_kwargs: None,
        udot_rail2=lambda *_args, **_kwargs: None,
    )


def test_a_rocket_with_two_rail_buttons_goes_through_tip_off():
    """When the upper button leaves the rail first, the rocket pivots about the
    lower one until it reaches ``effective_2rl``, then flies freely."""
    flight = _flight_on_the_rail(
        _sample_state(0.0, 1.0), _sample_state(1.0, 1.0), effective_2rl=2.0
    )
    out_of_rail_event, tip_off_end_event, _, _ = build_core_events(flight)
    exit_state = _sample_state(1.0, 1.0)[1:]

    out_of_rail_callback(
        flight,
        {
            "event": out_of_rail_event,
            "time": 1.0,
            "canonical_state": exit_state,
        },
    )
    assert out_of_rail_event.commands.new_dynamics is flight.udot_rail2
    assert out_of_rail_event.commands.new_flight_phase_name == "tip_off"

    # The lower button leaves the rail at 2 m, during the tip-off phase only
    lower_exit = _sample_state(2.0, 1.0)[1:]
    lower_exit[:3] = [0.0, 0.0, 2.0]
    flight.solution.phases[-1].dynamics = SimpleNamespace(name="tip_off")
    context = {"canonical_state": lower_exit}
    assert tip_off_end_trigger(flight, context)
    assert tip_off_end_exact_time_function(flight, context) == pytest.approx(0.0)
    flight.solution.phases[-1].dynamics = SimpleNamespace(name="six_dof")
    assert not tip_off_end_trigger(flight, context)

    tip_off_end_callback(
        flight,
        {
            "event": tip_off_end_event,
            "time": 1.0,
            "canonical_state": lower_exit,
        },
    )
    assert flight.tip_off_end_time == 1.0
    assert tip_off_end_event.commands.new_dynamics is flight.u_dot_generalized
    assert tip_off_end_event.commands.new_flight_phase_name == "free_flight"


def test_a_parachute_triggered_on_the_rail_is_refused(
    calisto_robust, example_plain_env
):
    """A parachute cannot open while a rail button is still on the rail: the
    flight raises when it would open it."""
    calisto_robust.add_parachute(
        name="Early", cd_s=1.0, trigger=("time", 0.1), sampling_rate=10
    )

    with pytest.raises(ValueError, match="'Early' is set to deploy at"):
        Flight(
            rocket=calisto_robust,
            environment=example_plain_env,
            rail_length=5.2,
            inclination=85,
            heading=0,
        )


@pytest.mark.parametrize(
    "exit_time, rows_left",
    [
        (1.5, 3),  # inside the step: the exact row replaces the step's end
        (1.0, 2),  # right where the step began: the step's end is dropped
    ],
)
def test_out_of_rail_index_is_the_row_of_the_exact_exit_time(exit_time, rows_left):
    """``out_of_rail_time_index`` is the row stored at the rail exit time, also
    when the exit is found at the start of the step and no row is added."""
    flight = _flight_on_the_rail(
        _sample_state(0.0, 1.0), _sample_state(1.0, 1.0), _sample_state(2.0, 1.0)
    )
    out_of_rail_event = build_core_events(flight)[0]
    exit_state = _sample_state(exit_time, 1.0)[1:]

    out_of_rail_callback(
        flight,
        {
            "event": out_of_rail_event,
            "time": exit_time,
            "canonical_state": exit_state,
        },
    )
    commands = out_of_rail_event.commands
    commands.exact_time = exit_time
    commands.exact_state = exit_state
    apply_exact_time_result(flight, commands)

    assert len(flight.solution) == rows_left
    assert flight.out_of_rail_time_index == rows_left - 1
    assert flight.solution.raw_row(flight.out_of_rail_time_index)[0] == exit_time


def test_exact_time_result_leaves_a_single_row_alone():
    """With one stored row there is no step to place an exact row in."""
    flight = _flight_on_the_rail(_sample_state(0.0, 1.0))
    commands = Commands()
    commands.exact_time = 0.5
    commands.exact_state = _sample_state(0.5, 1.0)[1:]

    apply_exact_time_result(flight, commands)

    assert len(flight.solution) == 1
    assert flight.solution.raw_row(0)[0] == 0.0


def test_no_sampled_event_runs_after_the_landing(calisto_robust, example_plain_env):
    """The last solver step goes past the ground and is cut at the impact. The
    sampling times in the part that is cut are not part of the flight."""
    calls = []
    event = Event(lambda context: calls.append(context.time), sampling_rate=1)

    flight = Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
        custom_events=[event],
    )

    assert calls[-1] == np.floor(flight.t_final)
    assert event.triggered_times == calls


def test_a_sampled_event_runs_once_at_each_time_around_the_rail_exit():
    """The step that leaves the rail is cut at the exit and flown again from
    there. The sampling times after the exit in it are checked once."""
    calls = []
    event = Event(lambda context: calls.append(context.time), sampling_rate=100)

    flight = _docs_style_flight([event])

    assert 0 < flight.out_of_rail_time < calls[-1]
    assert len(calls) == len(set(calls))
    assert np.allclose(np.diff(calls), 0.01)
