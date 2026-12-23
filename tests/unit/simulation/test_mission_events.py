"""How Mission turns a user's Event into one that ends a Flight.

Mission splits a flight wherever a stage separates, ignites or ejects a
deployable, and those moments are given as plain rocketpy Events. These
tests pin the behaviour of the Event system that Mission relies on, through
Mission's single adapter, so that a change to Events upstream fails here
first.
"""

import warnings

import pytest

from rocketpy import Event, Flight
from rocketpy.motors.point_mass_motor import PointMassMotor
from rocketpy.rocket.rocket import Rocket
from rocketpy.simulation.mission import _is_apogee_event, _wrap_event


def _rocket():
    rocket = Rocket(
        radius=0.1,
        mass=10.0,
        inertia=(1.0, 1.0, 0.01),
        power_off_drag=0.5,
        power_on_drag=0.6,
        center_of_mass_without_motor=0.0,
    )
    rocket.add_motor(
        PointMassMotor(
            thrust_source=400,
            dry_mass=1.0,
            propellant_initial_mass=2.0,
            burn_time=1.0,
        ),
        position=0.0,
    )
    return rocket


def _flight(environment, events, terminate_on_apogee=False):
    return Flight(
        rocket=_rocket(),
        environment=environment,
        rail_length=1.0,
        inclination=90,
        heading=0,
        terminate_on_apogee=terminate_on_apogee,
        custom_events=events,
    )


def test_wrapped_event_ends_the_flight_exactly_where_its_exact_time_function_is_zero(
    example_plain_env,
):
    target_height = 20.0
    user_event = Event(
        lambda context: None,
        trigger=lambda context: context.height_agl >= target_height,
        exact_time_function=lambda context: context.height_agl - target_height,
    )
    staging_event = _wrap_event(user_event)

    flight = _flight(example_plain_env, [staging_event])

    assert staging_event.triggered_times == [pytest.approx(flight.t_final)]
    final_height = flight.solution[-1][3] - example_plain_env.elevation
    assert final_height == pytest.approx(target_height, abs=1e-6)


def test_wrapped_event_runs_the_users_callback_once_and_leaves_the_event_untouched(
    example_plain_env,
):
    # The callback runs when Mission asks, after the Flight, with the context
    # of the moment the event fired.
    calls = []
    user_event = Event(
        lambda context: calls.append((context.time, context.height_agl)),
        trigger=lambda context: context.height_agl >= 20.0,
        exact_time_function=lambda context: context.height_agl - 20.0,
    )
    staging_event = _wrap_event(user_event)

    flight = _flight(example_plain_env, [staging_event])
    assert not calls
    staging_event.run_user_callback()

    assert calls == [(pytest.approx(flight.t_final), pytest.approx(20.0, abs=1e-6))]
    assert staging_event is not user_event
    assert not user_event.triggered_times


def test_wrapped_apogee_event_fires_at_the_exact_apogee_with_terminate_on_apogee(
    example_plain_env,
):
    # A "apogee" preset trigger alone is only checked at the end of each
    # solver step, so it fires late. With terminate_on_apogee the built-in
    # apogee event root-finds the apogee and ends the step there, and the
    # wrapped event fires on that exact row.
    reference = _flight(example_plain_env, [], terminate_on_apogee=True)
    vertical_speeds = []
    staging_event = _wrap_event(
        Event(
            lambda context: vertical_speeds.append(context.state.vz),
            trigger="apogee",
        )
    )

    flight = _flight(example_plain_env, [staging_event], terminate_on_apogee=True)
    staging_event.run_user_callback()

    assert staging_event.triggered_times == [pytest.approx(reference.apogee_time)]
    assert flight.t_final == pytest.approx(reference.apogee_time)
    assert vertical_speeds == [pytest.approx(0.0, abs=1e-6)]


def test_an_apogee_trigger_is_recognised_after_the_event_resolves_it():
    # Event replaces the "apogee" string with its own preset condition when it
    # is built, so Mission must recognise that condition.
    apogee_event = Event(lambda context: None, trigger="apogee")
    other_event = Event(lambda context: None, trigger=lambda context: True)

    assert _is_apogee_event(apogee_event)
    assert not _is_apogee_event(other_event)


def test_wrapped_apogee_event_fires_from_a_handoff_state(example_plain_env):
    # The exact apogee row's vz is zero only to the root-finder's tolerance and
    # may come out slightly positive, which the "apogee" preset (vz <= 0) alone
    # would miss. Started mid-climb, as after a stage separation, the wrapped
    # event must still fire at that row.
    climbing = _flight(example_plain_env, [], terminate_on_apogee=False)
    handoff_state = list(next(row for row in climbing.solution if row[0] >= 2.0))
    staging_event = _wrap_event(Event(lambda context: None, trigger="apogee"))

    flight = Flight(
        rocket=_rocket(),
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        initial_solution=handoff_state,
        terminate_on_apogee=True,
        custom_events=[staging_event],
    )

    assert staging_event.triggered_times == [pytest.approx(flight.apogee_time)]


def test_an_exact_event_due_just_before_apogee_fires_at_its_moment(
    example_plain_env,
):
    # The event is due inside the solver step that also holds the apogee, so
    # its exact-time search must start at the step's start, not at the
    # apogee row.
    reference = _flight(example_plain_env, [])
    times = [row[0] for row in reference.solution]
    step_start = max(t for t in times if t < reference.apogee_time - 1e-9)
    target = (step_start + reference.apogee_time) / 2
    staging_event = _wrap_event(
        Event(
            lambda context: None,
            trigger=lambda context: context.time - target >= 0,
            exact_time_function=lambda context: context.time - target,
        )
    )

    _flight(example_plain_env, [staging_event])

    assert staging_event.triggered_times == [pytest.approx(target, abs=1e-6)]


def test_the_callback_context_describes_the_moment_the_event_fired(
    example_plain_env,
):
    # Run after the Flight, the callback reads what a callback run inside an
    # identical Flight, at the event, reads.
    def reader(seen):
        def read_context(context):
            seen.update(
                time=context.time,
                vz=context.state.vz,
                az=context.state_dot.az,
                mach=context.mach,
                phase=context.phase_name,
            )

        return read_context

    def height_past_20(context):
        return context.height_agl - 20.0

    after_flight = {}
    staging_event = _wrap_event(
        Event(
            reader(after_flight),
            trigger=lambda context: height_past_20(context) >= 0,
            exact_time_function=height_past_20,
        )
    )
    _flight(example_plain_env, [staging_event])
    staging_event.run_user_callback()

    in_flight = {}
    read_in_flight = reader(in_flight)

    def read_then_stop(context):
        read_in_flight(context)
        context.commands.terminate_flight()

    _flight(
        example_plain_env,
        [
            Event(
                read_then_stop,
                trigger=lambda context: height_past_20(context) >= 0,
                exact_time_function=height_past_20,
            )
        ],
    )

    assert in_flight["phase"] == "free_flight"
    for key, value in in_flight.items():
        assert after_flight[key] == (
            value if isinstance(value, str) else pytest.approx(value)
        )


@pytest.mark.parametrize(
    "callback, warns",
    [
        (lambda context: None, False),
        (lambda context: context.record(height=context.height_agl), True),
        (lambda context: context.commands.terminate_flight(), True),
        (lambda context: context.commands.disable(), True),
    ],
    ids=["nothing", "record", "terminate", "disable"],
)
def test_a_staging_callback_is_warned_that_the_flight_has_ended(
    example_plain_env, callback, warns
):
    # The callback runs once the Flight has ended, at the split: what it
    # asks of the Flight or records there would be lost without a word
    user_event = Event(
        callback,
        trigger=lambda context: context.height_agl >= 20.0,
        exact_time_function=lambda context: context.height_agl - 20.0,
        name="staging",
    )
    staging_event = _wrap_event(user_event)
    _flight(example_plain_env, [staging_event])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        staging_event.run_user_callback()

    messages = [str(warning.message) for warning in caught]
    assert any("'staging'" in message for message in messages) == warns


def test_a_bound_method_callback_runs_on_the_users_own_object(example_plain_env):
    # Mission copies the Event, but the objects its functions belong to are
    # the user's: a recorder's method must record on the user's recorder.
    class Recorder:
        """Records the time of each call of its method callback."""

        def __init__(self):
            self.calls = []

        def on_event(self, context):
            self.calls.append(context.time)

        def reached(self, context):
            return context.height_agl >= 20.0

    recorder = Recorder()
    user_event = Event(
        recorder.on_event,
        trigger=recorder.reached,
        exact_time_function=lambda context: context.height_agl - 20.0,
    )
    staging_event = _wrap_event(user_event)

    flight = _flight(example_plain_env, [staging_event])
    staging_event.run_user_callback()

    assert recorder.calls == [pytest.approx(flight.t_final)]
    assert not user_event.triggered_times
