"""Ready-made Events: plain rocketpy Events that fire once, exactly.

Each factory returns an ordinary Event with an exact_time_function, so a
Flight ended on it stops at the event itself, not at the end of the solver
step that crossed it. A string or a number given as a trigger names the same
moments.
"""

import warnings

import numpy as np
import pytest

from rocketpy import Environment, Event, Flight
from rocketpy.motors.point_mass_motor import PointMassMotor
from rocketpy.rocket.rocket import Rocket
from rocketpy.simulation.mission import _StagingEvent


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


def _flight(environment, events=(), rocket=None, **options):
    return Flight(
        rocket=rocket or _rocket(),
        environment=environment,
        rail_length=1.0,
        inclination=90,
        heading=0,
        custom_events=list(events),
        **options,
    )


def _nothing(_context):
    pass


def _flight_ended_by(environment, event):
    return Flight(
        rocket=_rocket(),
        environment=environment,
        rail_length=1.0,
        inclination=90,
        heading=0,
        custom_events=[_StagingEvent(event).event],
    )


@pytest.mark.parametrize(
    "event",
    [
        Event.after_burnout(0.5),
        Event.at_altitude_agl(20.0),
        Event.at_altitude_asl(20.0),
        Event.at_time(2.0),
        Event.at_apogee(),
    ],
    ids=[
        "after_burnout",
        "at_altitude_agl",
        "at_altitude_asl",
        "at_time",
        "at_apogee",
    ],
)
def test_every_factory_returns_a_plain_event(event):
    assert isinstance(event, Event)
    assert event.trigger_only_once


def test_a_ready_made_event_fires_once_in_a_flight_that_goes_on(example_plain_env):
    # Each condition holds from its moment on. In a flight that does not end
    # there, the callback still runs once, at that moment.
    times = {"after_burnout": [], "at_altitude": [], "at_time": []}
    Flight(
        rocket=_rocket(),
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=2.5,
        custom_events=[
            Event.after_burnout(
                0.5, callback=lambda c: times["after_burnout"].append(c.time)
            ),
            Event.at_altitude_agl(
                20.0, callback=lambda c: times["at_altitude"].append(c.time)
            ),
            Event.at_time(2.0, callback=lambda c: times["at_time"].append(c.time)),
        ],
    )

    assert times["after_burnout"] == [pytest.approx(1.5)]
    assert times["at_time"] == [pytest.approx(2.0)]
    assert len(times["at_altitude"]) == 1


def test_after_burnout_fires_exactly_the_delay_after_the_motor_burns_out(
    example_plain_env,
):
    flight = _flight_ended_by(example_plain_env, Event.after_burnout(0.5))

    burn_out_time = flight.rocket.motor.burn_out_time
    assert flight.t_final == pytest.approx(burn_out_time + 0.5, abs=1e-9)


def test_at_altitude_fires_exactly_at_the_height_above_ground(example_plain_env):
    flight = _flight_ended_by(example_plain_env, Event.at_altitude_agl(20.0))

    final_height = flight.solution[-1][3] - example_plain_env.elevation
    assert final_height == pytest.approx(20.0, abs=1e-6)


def test_at_time_fires_exactly_at_the_mission_time(example_plain_env):
    flight = _flight_ended_by(example_plain_env, Event.at_time(2.0))

    assert flight.t_final == pytest.approx(2.0, abs=1e-9)


def test_at_apogee_fires_exactly_at_apogee(example_plain_env):
    flight = _flight_ended_by(example_plain_env, Event.at_apogee())

    assert flight.t_final == pytest.approx(flight.apogee_time)
    assert flight.solution[-1][6] == pytest.approx(0.0, abs=1e-6)


def test_a_factory_runs_the_callback_it_is_given(example_plain_env):
    times = []

    staging_event = _StagingEvent(
        Event.at_time(2.0, callback=lambda context: times.append(context.time))
    )
    flight = Flight(
        rocket=_rocket(),
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        custom_events=[staging_event.event],
    )
    staging_event.run_user_callback()

    assert times == [pytest.approx(flight.t_final)]


def test_a_factory_takes_the_name_it_is_given():
    assert Event.at_time(2.0, name="booster separation").name == "booster separation"


def test_a_string_or_a_number_fires_when_the_ready_made_event_does(
    example_plain_env,
):
    # Both name one moment. The trigger given as a string or a number then
    # stays true, so that event goes on firing at the steps after it.
    pairs = {
        "apogee": (Event(_nothing, trigger="apogee"), Event.at_apogee()),
        "time": (Event(_nothing, trigger=3.0), Event.at_time(3.0)),
        "burnout": (Event(_nothing, trigger="burnout"), Event.after_burnout(0)),
    }
    events = [event for pair in pairs.values() for event in pair]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message="A point-mass model")
        flight = _flight(example_plain_env, events, max_time=6.0)

    for by_name, ready_made in pairs.values():
        assert by_name.triggered_times[0] == ready_made.triggered_times[0]
        assert len(by_name.triggered_times) > 1
    assert pairs["apogee"][0].triggered_times[0] == pytest.approx(flight.apogee_time)
    assert pairs["time"][0].triggered_times[0] == pytest.approx(3.0, abs=1e-9)
    assert pairs["burnout"][0].triggered_times[0] == pytest.approx(1.0, abs=1e-9)


def test_an_event_whose_moment_is_before_the_flight_start_fires_at_the_start(
    example_plain_env,
):
    # 9 s into the flight, 200 m above the ground and coming down
    elevation = example_plain_env.elevation
    start = [9.0, 0, 0, elevation + 200.0, 0, 0, -5.0, 1, 0, 0, 0, 0, 0, 0]
    events = [
        Event.at_time(3.0),
        Event.at_altitude_agl(100.0),
        Event.after_burnout(0.5),
        Event(_nothing, trigger="apogee", trigger_only_once=True),
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message="A point-mass model")
        flight = _flight(
            example_plain_env, events, initial_solution=start, max_time=10.0
        )

    first_step_end = flight.time[1]
    for event in events:
        assert len(event.triggered_times) == 1
        assert event.triggered_times[0] <= first_step_end


def test_at_altitude_agl_descending_fires_on_the_way_down(example_plain_env):
    down = Event.at_altitude_agl(20.0, descending=True)
    up = Event.at_altitude_agl(20.0)

    flight = _flight(example_plain_env, [down, up])

    assert up.triggered_times[0] < flight.apogee_time < down.triggered_times[0]
    assert flight.altitude(down.triggered_times[0]) == pytest.approx(20.0, abs=1e-6)


def test_at_altitude_asl_measures_from_sea_level():
    # A launch site 1400 m above sea level
    environment = Environment(elevation=1400.0)
    up = Event.at_altitude_asl(1420.0)
    up_agl = Event.at_altitude_agl(20.0)
    down = Event.at_altitude_asl(1420.0, descending=True)

    flight = _flight(environment, [up, up_agl, down])

    assert up.triggered_times == pytest.approx(up_agl.triggered_times, abs=1e-9)
    assert flight.z(up.triggered_times[0]) == pytest.approx(1420.0, abs=1e-6)
    assert down.triggered_times[0] > flight.apogee_time
    assert flight.z(down.triggered_times[0]) == pytest.approx(1420.0, abs=1e-6)


def test_at_altitude_agl_descending_fires_at_apogee_below_its_height(
    example_plain_env,
):
    never_that_high = Event.at_altitude_agl(1.0e6, descending=True)

    flight = _flight(example_plain_env, [never_that_high])

    assert never_that_high.triggered_times == [pytest.approx(flight.apogee_time)]


def test_a_parachute_given_an_event_deploys_as_with_the_height_it_names(
    example_plain_env,
):
    by_number, by_event = _rocket(), _rocket()
    by_number.add_parachute("main", cd_s=1.0, trigger=30.0, sampling_rate=100, lag=0)
    by_event.add_parachute(
        "main",
        cd_s=1.0,
        trigger=Event.at_altitude_agl(30.0, descending=True),
        sampling_rate=100,
        lag=0,
    )

    times = [
        [time for time, _ in flight.parachute_events]
        for flight in (
            _flight(example_plain_env, rocket=by_number),
            _flight(example_plain_env, rocket=by_event),
        )
    ]

    assert len(times[0]) == 1
    assert times[1] == pytest.approx(times[0])


def test_an_event_given_as_a_gate_is_read_and_its_callback_is_not_run(
    example_plain_env,
):
    gate_runs = []
    gate = Event.at_altitude_agl(20.0, callback=lambda c: gate_runs.append(c.time))
    gated = Event(_nothing, sampling_rate=20, enabled=False, enable_on=gate)

    flight = _flight(example_plain_env, [gated], max_time=4.0)

    # Turned on at the first sample, every 0.05 s, above 20 m
    enabled_time = gated.enabled_times[0]
    assert flight.altitude(enabled_time) >= 20.0
    assert flight.altitude(enabled_time - 0.05) < 20.0
    assert gated.triggered_times[0] >= enabled_time
    assert not gate_runs


def test_at_apogee_fires_in_a_flight_that_ends_at_apogee(example_plain_env):
    at_apogee = Event.at_apogee()

    flight = _flight(example_plain_env, [at_apogee], terminate_on_apogee=True)

    assert at_apogee.triggered_times == [pytest.approx(flight.apogee_time)]
    assert flight.t_final == pytest.approx(flight.apogee_time)


def test_two_events_at_the_same_moment_leave_one_row_in_the_solution(
    example_plain_env,
):
    flight = _flight(
        example_plain_env, [Event.at_time(2.0), Event.at_time(2.0)], max_time=4.0
    )

    assert np.all(np.diff(flight.time) > 0)
    assert np.isfinite(flight.altitude(1.0))
