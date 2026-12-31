"""Ready-made Events: plain rocketpy Events that fire once, exactly.

Each factory returns an ordinary Event with an exact_time_function, so a
Flight ended on it stops at the event itself, not at the end of the solver
step that crossed it.
"""

import pytest

from rocketpy import Event, Flight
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
        Event.at_altitude(20.0),
        Event.at_time(2.0),
        Event.at_apogee(),
    ],
    ids=["after_burnout", "at_altitude", "at_time", "at_apogee"],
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
            Event.at_altitude(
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
    flight = _flight_ended_by(example_plain_env, Event.at_altitude(20.0))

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


@pytest.mark.parametrize("height", [2.0, 8.0, 12.0])
def test_two_events_on_the_same_altitude_fire_together(example_plain_env, height):
    """Two Events on the same altitude fire at the same time, though the first
    one ends the Flight there."""
    first = Event.at_altitude(
        height, callback=lambda context: context.commands.terminate_flight()
    )
    second = Event.at_altitude(height)

    Flight(
        rocket=_rocket(),
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        custom_events=[first, second],
    )

    assert len(first.triggered_times) == 1
    assert second.triggered_times == first.triggered_times
