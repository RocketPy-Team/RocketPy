"""When the flight runs its events, without flying. An event answers for its
own sampling times, and the flight works out its time nodes, the times the
solver must stop at, from its events as they are, so it keeps no list to edit."""

import warnings
from types import SimpleNamespace

import pytest

from rocketpy.simulation.events import Event
from rocketpy.simulation.events.commands import Commands
from rocketpy.simulation.events.event_execution import (
    apply_disable_commands,
    apply_enable_commands,
    events_sampled_at,
    sampling_moments,
    split_events,
)


def _sampled(rate, name="Sampled", **options):
    return Event(lambda context: None, sampling_rate=rate, name=name, **options)


def _every_step(name="Every step", **options):
    return Event(lambda context: None, name=name, **options)


def _flight(events, time_overshoot=True):
    """A stand-in flight holding what the schedule reads."""
    return SimpleNamespace(
        _events_by_priority=list(events), time_overshoot=time_overshoot
    )


# The sampling times of one event


def test_sampling_times_are_the_multiples_of_the_sampling_interval():
    """After the start and up to the end, so each falls in one solver step."""
    event = _sampled(4)
    assert event._sampling_times(0.0, 1.0) == [0.25, 0.5, 0.75, 1.0]
    assert event._sampling_times(0.3, 0.7) == [0.5]
    assert event._sampling_times(0.26, 0.49) == []
    assert event._sampling_times(0.5, 0.75) == [0.75]


def test_a_sampling_time_on_a_step_boundary_falls_in_one_step_only():
    """Whichever side of the boundary its rounding error puts it on."""
    event = _sampled(20)
    for boundary in (0.85, 2.15, 1.7, 4.05):  # some just below a sampling time
        before = event._sampling_times(boundary - 0.004, boundary)
        after = event._sampling_times(boundary, boundary + 0.004)
        assert len(before) + len(after) == 1
        assert round((before + after)[0], 7) == boundary


def test_the_next_sampling_time_comes_after_the_one_just_reached():
    event = _sampled(10)
    assert event._next_sampling_time(0.0) == pytest.approx(0.1)
    assert event._next_sampling_time(0.25) == pytest.approx(0.3)
    # 0.3 and 3 * 0.1 differ by a rounding error: both are that sampling time
    assert 3 * 0.1 != 0.3
    assert event._next_sampling_time(0.3) == pytest.approx(0.4)
    assert event._next_sampling_time(3 * 0.1) == pytest.approx(0.4)


def test_a_time_is_a_sampling_time_give_or_take_a_rounding_error():
    event = _sampled(10)
    assert event._sampling_time_at(0.3) == 3 * 0.1
    assert event._sampling_time_at(3 * 0.1) == 3 * 0.1
    assert event._sampling_time_at(0.35) is None
    # just past it: that sampling time is behind
    assert event._sampling_time_at(0.3 + 1e-9) is None


# The events of a flight, by how each is checked


def test_events_are_split_by_how_they_are_checked():
    every_step = _every_step()
    stepped_over = _sampled(10, "Stepped over")
    stopped_at = _sampled(10, "Stopped at", time_overshootable=False)
    flight = _flight([every_step, stepped_over, stopped_at])

    assert split_events(flight) == ([every_step], [stepped_over], [stopped_at])

    # A flight that steps over no sampling time stops at all of them
    flight.time_overshoot = False
    assert split_events(flight) == ([every_step], [], [stepped_over, stopped_at])


def test_an_event_that_is_off_is_left_out_unless_it_can_turn_itself_on():
    off = _every_step("Off", enabled=False)
    comes_back = _every_step("Comes back", enabled=False, enable_on=5.0)

    assert split_events(_flight([off, comes_back]))[0] == [comes_back]


def test_sampling_moments_come_in_time_order_with_their_events():
    fast, slow = _sampled(4, "Fast"), _sampled(2, "Slow")

    assert sampling_moments([slow, fast], 0.2, 1.0) == [
        (0.25, [fast]),
        (0.5, [slow, fast]),
        (0.75, [fast]),
        (1.0, [slow, fast]),
    ]
    assert not sampling_moments([], 0.0, 1.0)


def test_sampling_times_a_rounding_error_apart_are_one_moment():
    """At the earliest of them, as 30 * 0.01 and 3 * 0.1, with its events in
    the order given, their order of priority, not in the order of the times."""
    tenth, hundredth = _sampled(10, "Tenth"), _sampled(100, "Hundredth")
    assert 30 * 0.01 < 3 * 0.1

    assert sampling_moments([tenth, hundredth], 0.295, 0.305) == [
        (30 * 0.01, [tenth, hundredth])
    ]
    assert sampling_moments([hundredth, tenth], 0.295, 0.305) == [
        (30 * 0.01, [hundredth, tenth])
    ]


def test_a_moment_falls_in_the_step_that_holds_its_earliest_time():
    """Whole, even when the step ends between two of its times."""
    tenth, hundredth = _sampled(10, "Tenth"), _sampled(100, "Hundredth")
    boundary = 30 * 0.01
    assert boundary < 3 * 0.1

    assert sampling_moments([tenth, hundredth], 0.295, boundary) == [
        (boundary, [tenth, hundredth])
    ]
    assert not sampling_moments([tenth, hundredth], boundary, 0.305)


def test_a_sensor_is_sampled_before_the_controller_that_reads_it():
    """At every moment they share, though the sensor's time is often the later
    of the two: at 1.8 s, 189 * (1 / 105) is past 9 * (1 / 5)."""
    sensor, controller = _sampled(105, "Sensor"), _sampled(5, "Controller")
    assert 189 * sensor.sampling_interval > 9 * controller.sampling_interval

    shared = [
        events
        for _, events in sampling_moments([sensor, controller], 0.0, 8.0)
        if controller in events
    ]
    assert len(shared) == 40
    assert all(events == [sensor, controller] for events in shared)


def test_events_sampled_at_a_time():
    fast, slow = _sampled(4, "Fast"), _sampled(2, "Slow")

    assert events_sampled_at([slow, fast], 0.5) == [slow, fast]
    assert events_sampled_at([slow, fast], 0.75) == [fast]
    assert not events_sampled_at([slow, fast], 0.6)

    # in the order given, though 30 * 0.01 comes before 3 * 0.1
    tenth, hundredth = _sampled(10, "Tenth"), _sampled(100, "Hundredth")
    assert events_sampled_at([tenth, hundredth], 30 * 0.01) == [tenth, hundredth]


# Turning an event on or off


def test_turning_an_event_off_and_on_only_changes_the_event():
    event, other = _every_step("Switched"), _every_step("Other")
    flight = _flight([event, other])
    commands = Commands()
    commands.disable_event(event)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        apply_disable_commands(commands, other, 2.0)
        assert event.enabled is False and event.disabled_times == [2.0]
        assert split_events(flight)[0] == [other]

        commands = Commands()
        commands.enable_event(event)
        apply_enable_commands(flight, commands, other, 3.0)
        assert event.enabled is True and event.enabled_times == [3.0]
        assert split_events(flight)[0] == [event, other]


def test_turning_off_an_event_that_is_off_warns():
    event = _every_step("Switched", enabled=False)
    commands = Commands()
    commands.disable_event(event)

    with pytest.warns(UserWarning, match="'Switched'.*already disabled"):
        apply_disable_commands(commands, _every_step("Other"), 2.0)


def test_turning_on_an_event_that_is_on_warns():
    event = _every_step("Switched")
    commands = Commands()
    commands.enable_event(event)

    with pytest.warns(UserWarning, match="'Switched'.*already enabled"):
        apply_enable_commands(_flight([event]), commands, _every_step("Other"), 2.0)


# The time nodes: the times the solver must stop at


def _flight_in_a_phase(events, start=0.0, end=10.0, burn_times=()):
    """A flight at the start of a phase from ``start`` to ``end``, holding
    what the next node is worked out from, and the phase."""
    # imported here only to keep Flight out of this module's import graph
    from rocketpy.simulation.flight import (  # pylint: disable=import-outside-toplevel
        Flight,
    )

    flight = Flight.__new__(Flight)
    flight._events_by_priority = list(events)
    flight._burn_times = list(burn_times)
    flight.time_overshoot = True
    flight.t = start
    return flight, SimpleNamespace(t=start, time_bound=end, node=start)


def _next_node(flight, phase):
    return flight._Flight__next_node(phase)


def _reach(flight, phase, node):
    """The solver ran to ``node``."""
    phase.node = flight.t = node


def test_the_solver_stops_at_the_sampling_times_it_may_not_step_over():
    flight, phase = _flight_in_a_phase([_sampled(4, time_overshootable=False)], end=1.1)
    nodes = []
    while (node := _next_node(flight, phase)) is not None:
        nodes.append(node)
        _reach(flight, phase, node)

    assert nodes == [0.25, 0.5, 0.75, 1.0, 1.1]


def test_the_solver_does_not_stop_for_an_event_it_steps_over():
    flight, phase = _flight_in_a_phase([_sampled(4), _every_step()])
    assert _next_node(flight, phase) == 10.0

    # unless the flight steps over no sampling time
    flight.time_overshoot = False
    assert _next_node(flight, phase) == 0.25


def test_the_solver_stops_at_the_burn_times_inside_the_phase():
    flight, phase = _flight_in_a_phase([], start=1.0, burn_times=[0.5, 3.9, 12.0])

    assert _next_node(flight, phase) == 3.9
    _reach(flight, phase, 3.9)
    assert _next_node(flight, phase) == 10.0
    _reach(flight, phase, 10.0)
    assert _next_node(flight, phase) is None


def test_a_node_a_rounding_error_from_the_phase_end_is_the_phase_end():
    flight, phase = _flight_in_a_phase(
        [_sampled(10, time_overshootable=False)], start=0.25, end=0.3
    )
    assert 3 * 0.1 > 0.3

    assert _next_node(flight, phase) == 0.3
    _reach(flight, phase, 0.3)
    assert _next_node(flight, phase) is None


def test_a_cut_step_leaves_the_next_node_where_it_was():
    flight, phase = _flight_in_a_phase([_sampled(4, time_overshootable=False)])
    _reach(flight, phase, 0.25)
    assert _next_node(flight, phase) == 0.5

    flight.t = 0.4  # a step that went to 0.5 was cut back to 0.4
    assert _next_node(flight, phase) == 0.5


def _nodes_run(nodes, end, last_phase):
    """The nodes whose events are run while flying a phase that ends at
    ``end``, with the solver stopping at ``nodes``. Only the part of the flight
    that chooses is real."""
    # imported here only to keep Flight out of this module's import graph
    from rocketpy.simulation.flight import (  # pylint: disable=import-outside-toplevel
        Flight,
    )
    from rocketpy.simulation.helpers.flight_phase import (  # pylint: disable=import-outside-toplevel
        _FlightPhases,
    )

    phases = _FlightPhases(
        t_initial=0.0, initial_dynamics=None, max_time=end if last_phase else 100.0
    )
    if not last_phase:
        phases.add_phase(end, name="next")
    phase = phases[0]
    phase.solver = SimpleNamespace(status="finished", t_bound=None)
    remaining, ran = iter([*nodes, None]), []

    flight = Flight.__new__(Flight)
    flight.flight_phases = phases
    flight._Flight__next_node = lambda phase: next(remaining)
    flight._Flight__set_solver_bound = lambda phase, bound: setattr(
        phase.solver, "t_bound", bound
    )
    flight._Flight__execute_solver_step = lambda phase: setattr(
        phase.solver, "status", "finished"
    )
    flight._Flight__process_events = lambda phase, phase_index: None
    flight._Flight__save_controls_to_last_row = lambda: None
    flight._Flight__run_node_events = lambda phase, phase_index: ran.append(phase.node)
    flight._Flight__fly_phase(phase, 0)
    return ran


def test_the_events_of_a_node_on_a_phase_end_are_left_to_the_next_phase():
    assert _nodes_run([0.5, 1.0], end=1.0, last_phase=False) == [0.5]


def test_a_node_a_rounding_error_before_a_phase_end_is_run_in_that_phase():
    """The next phase starts past it, where it would be skipped."""
    assert _nodes_run([0.5, 1.0], end=1.0 + 1e-12, last_phase=False) == [0.5, 1.0]


def test_the_events_of_the_flights_last_node_are_run():
    """No phase follows to run them: a sampling time on the flight's last
    instant is run, as the others are."""
    assert _nodes_run([0.5, 1.0], end=1.0, last_phase=True) == [0.5, 1.0]


@pytest.mark.parametrize(
    "cut_at, restarted",
    [(4.7, True), (4.8, False)],
    ids=["inside the step", "a rounding error before its end"],
)
def test_the_solver_starts_again_after_a_cut_it_can_integrate_from(
    monkeypatch, cut_at, restarted
):
    """A step that ended on the node 24 * 0.2, cut at 4.8, a rounding error
    before it, leaves the solver nothing to integrate up to that node."""
    # imported here only to keep Flight out of this module's import graph
    from rocketpy.simulation import flight as flight_module  # pylint: disable=import-outside-toplevel

    node = 24 * 0.2
    assert 4.8 < node
    monkeypatch.setattr(flight_module, "run_step_events", lambda *arguments: None)
    flight = flight_module.Flight.__new__(flight_module.Flight)
    flight.t = cut_at
    phase = SimpleNamespace(
        over=False, solver=SimpleNamespace(t=node, t_bound=node, status="finished")
    )
    restarts = []
    flight._Flight__next_node = lambda phase: node
    flight._Flight__restart_phase_solver = lambda phase, bound: restarts.append(bound)

    flight._Flight__process_events(phase, 0)

    assert restarts == ([node] if restarted else [])


def test_turning_an_event_off_at_its_sampling_time_does_not_end_the_phase():
    """The solver stopped for the event, which was turned off right there:
    the flight goes on to the next node, the phase's end."""
    event = _sampled(4, time_overshootable=False)
    flight, phase = _flight_in_a_phase([event])
    _reach(flight, phase, 5.0)

    event._enabled = False
    assert _next_node(flight, phase) == 10.0

    event._enabled = True
    assert _next_node(flight, phase) == 5.25


def test_an_event_turned_on_late_stops_the_solver_at_its_next_sampling_time():
    event = _sampled(4, time_overshootable=False, enabled=False)
    flight, phase = _flight_in_a_phase([event])
    flight.t = 0.6  # no node since the phase's start
    assert _next_node(flight, phase) == 10.0

    event._enabled = True
    assert _next_node(flight, phase) == 0.75
