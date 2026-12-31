import warnings
from operator import itemgetter

import numpy as np

from ...control._helpers import check_writes
from ..helpers.dynamics import _BoundDynamics
from .event import Event
from .event_builders import out_of_rail_trigger, tip_off_end_trigger
from .event_context import build_event_kwargs, refresh_event_kwargs
from .views import output_events


def split_events(flight):
    """Split the events the flight checks by how each one is checked.

    Returns
    -------
    tuple of list
        The events checked at every solver step, the sampled events whose
        sampling times the solver steps over, and the sampled events whose
        sampling times it stops at, each in order of priority. An event that
        is off is left out, unless its ``enable_on`` can turn it on: it cannot
        once an event that fires only once has fired.
    """
    every_step, stepped_over, stopped_at = [], [], []
    overshoot = flight.time_overshoot
    for event in flight._events_by_priority:
        if not event._enabled and (
            event.enable_on is None
            or (event.trigger_only_once and event.triggered_times)
        ):
            continue
        if event.sampling_rate is None:
            every_step.append(event)
        elif overshoot and event.time_overshootable:
            stepped_over.append(event)
        else:
            stopped_at.append(event)
    return every_step, stepped_over, stopped_at


def sampling_moments(events, start, end):
    """List the moments ``events`` are sampled at after ``start`` and up to
    ``end``, included, in time order, each with the events sampled at it.

    Sampling times within a rounding error of each other, as ``30 * 0.01``
    and ``3 * 0.1``, are one moment, at the earliest of them. Its events come
    in the order of ``events``, their order of priority, whichever of their
    times is the earliest: a sensor is read before the controller that uses
    it. A moment falls in the solver step that holds its earliest time, so in
    exactly one step, even when a step ends between two of its times.

    Returns
    -------
    list of tuple
        Each moment as ``(time, events)``.
    """
    if not events:
        return []
    interval = events[0].sampling_interval
    if all(event.sampling_interval == interval for event in events):
        # Sampled together, so their times are the same ones, already in order
        return [(time, events) for time in events[0]._sampling_times(start, end)]
    # A little past both ends, to see every time of a moment near one of them
    samples = [
        (time, order, event)
        for order, event in enumerate(events)
        for time in event._sampling_times(start - 1e-7, end + 1e-7)
    ]
    samples.sort(key=itemgetter(0, 1))
    # Sorted, so the times of one moment follow each other. Two times are
    # rounded only when close enough to round to the same value
    moments = []
    first = together = None
    for time, order, event in samples:
        if first is not None and (
            time == first or (time - first < 2e-7 and round(time, 7) == round(first, 7))
        ):
            together.append((order, event))
        else:
            first, together = time, [(order, event)]
            moments.append((time, together))
    return [
        (time, [event for _, event in sorted(together, key=itemgetter(0))])
        for time, together in moments
        if start < time <= end
    ]


def events_sampled_at(events, time):
    """Return those of ``events`` that have a sampling time at ``time``, give
    or take a rounding error, in the order of ``events``: their order of
    priority."""
    return [event for event in events if event._sampling_time_at(time) is not None]


def run_step_events(flight, phase, phase_index):
    """Run the events of the solver step just taken, in the order of the
    moments they happen at.

    The events checked at every step are checked at the step's end. Those with
    an exact time are checked before any callback runs: the ones found to have
    happened inside the step run among the sampling times the step went past,
    in time order. Then the others run at the step's end, in order of
    priority. An event whose commands change the trajectory cuts the step at
    its time: nothing after that time runs, and the events checked at every
    step that have not run are checked where the step now ends.

    Parameters
    ----------
    flight : Flight
        Flight instance being updated.
    phase : _FlightPhase
        Current flight phase.
    phase_index : int
        Index of the current flight phase.
    """
    end = flight.t
    every_step, stepped_over, _ = split_events(flight)
    context = build_event_kwargs(flight, end, flight.y_sol, phase)

    # 1. The events with an exact time are checked, to learn when they
    # happened. ``waiting`` holds what the others found: the context to run
    # with at the step's end, or ``None`` for one that did not fire
    waiting, checked, moments = {}, [], []
    sampled_context, on_rail = None, False
    for order, event in enumerate(every_step):
        if event.exact_time_function is None:
            continue
        checked.append((event, event._previous_check_values))
        found = event._call_trigger(context)
        if found is not None and found[0]["time"] < end:
            moments.append((found[0]["time"], 1, order, event, found))
        else:
            waiting[event] = found
    found_inside = len(moments)
    if stepped_over:
        step_start = flight.solution.raw_row(flight.solution._step_start)[0]
        # After the step's start: one on it belongs to the step before
        sampled = sampling_moments(stepped_over, step_start, end)
        if sampled:
            # The state at every sampling time, interpolated in one call: one
            # call per time costs several times more
            times = np.array([time for time, _ in sampled])
            states = np.asarray(phase.solver.dense_output()(times)).T.copy()
            moments += [
                (time, 0, 0, events, state)
                for (time, events), state in zip(sampled, states)
            ]
            sampled_context = build_event_kwargs(flight, end, flight.y_sol, phase)
            # Whether a rail button is still on the rail, so a sampling time
            # of this step may come after it leaves
            on_rail = (
                len(flight.out_of_rail_state) == 1
                or flight.solution.phases[-1].dynamics.name == "tip_off"
            )
    # In time order. At the same moment, a sampling time runs first. The
    # sampling times come in order, so only an event found inside the step has
    # to be sorted in
    if found_inside and len(moments) > 1:
        moments.sort(key=itemgetter(0, 1, 2))

    # 2. What happened inside the step, in time order, up to a cut. What
    # happened at the moment of the cut still runs
    ran = set()
    for time, kind, _, item, found in moments:
        if flight.t < end and time > flight.t:
            break
        if kind == 0:
            # A sampling time: ``item`` is its events, ``found`` the state
            refresh_event_kwargs(sampled_context, time, found)
            # A sampling time past the impact or a rail exit, where the step
            # is cut, is not run. The first test is the impact's trigger
            if not (
                sampled_context["height_agl"] < 0
                or on_rail
                and (
                    out_of_rail_trigger(flight, sampled_context)
                    or tip_off_end_trigger(flight, sampled_context)
                )
            ):
                for event in item:
                    call_event(flight, event, sampled_context, phase, phase_index)
        elif _fire_checked_event(flight, item, found, phase, phase_index):
            ran.add(item)

    if flight.t < end:
        # The step was cut, so the checks made at its old end are of a moment
        # that never came. An event that ran keeps a check, moved to where the
        # step now ends. The others are checked again there.
        context = build_event_kwargs(flight, flight.t, flight.y_sol, phase)
        cut_check = (
            context["canonical_state"],
            context["time"],
            context["raw_state"],
            context["phase_names"],
        )
        for event, previous_check in checked:
            event._previous_check_values = cut_check if event in ran else previous_check
        waiting = {}

    # 3. The step's end, in order of priority. The events are listed again,
    # since one that ran may have added an event or turned one on or off. An
    # event checked only now happens now, even if it has an exact time: found
    # earlier, it could come before an event that already ran.
    for event in split_events(flight)[0]:
        if event in ran:
            continue
        if event not in waiting:
            call_event(flight, event, context, phase, phase_index, find_time=False)
        elif waiting[event] is not None:
            _fire_checked_event(flight, event, waiting[event], phase, phase_index)
        elif event.commands._disabled is False:
            # Turned on by its enable_on, though its trigger did not fire
            apply_enable_commands(flight, event.commands, event, end)


def _fire_checked_event(flight, event, found, phase, phase_index):
    """Run the callback of an event checked earlier in the step, at the moment
    it happened, unless an event that ran since turned it off. Returns whether
    it ran."""
    if not (event._enabled or event.commands._disabled is False):
        return False
    context, check = found
    before = dict(flight._controls)
    event._call_callback(context, check)
    _apply_run(flight, event, context, before, True, phase, phase_index)
    return True


def call_events(flight, events, phase, phase_index, time, state):
    """Run ``events`` in order at ``time``, the flight's current time, applying
    what each asks for.

    Parameters
    ----------
    flight : Flight
        Flight instance being updated.
    events : list of Event
        The events to run, in order.
    phase : _FlightPhase
        Current flight phase.
    phase_index : int
        Index of the current flight phase.
    time : float
        The time the events run at, in seconds.
    state : sequence of float
        The current phase's raw state at ``time``.
    """
    context = build_event_kwargs(flight, time, state, phase)
    for event in events:
        call_event(flight, event, context, phase, phase_index)


def call_event(flight, event, context, phase, phase_index, find_time=True):
    """Run one event inside ``flight`` and apply what it asked for.

    After the event runs, what it wrote to the control inputs is checked: a
    changed value is kept inside its limits and marks the event's commands,
    since the trajectory changes from then on (see
    ``Commands.changes_trajectory``).

    If the event fired, its commands are applied. When they change the
    trajectory and ``context`` describes a moment before the flight's current
    time (a sampling time the solver step went past), the step is first cut
    back to that moment, so the commands act from there.

    Parameters
    ----------
    flight : Flight
        Flight instance being updated.
    event : Event
        The event to run.
    context : EventContext
        The values handed to the event, shared with the other events checked
        at the same moment.
    phase : _FlightPhase
        Current flight phase.
    phase_index : int
        Index of the current flight phase.
    find_time : bool, optional
        Whether an event with an ``exact_time_function`` looks for the exact
        time it happened inside the solver step. ``False`` once other events
        of the step have run: it then happens at ``context``'s time, so that
        it never happens before an event that already ran. Default ``True``.

    Returns
    -------
    bool
        Whether the event fired.
    """
    before = dict(flight._controls)
    found = event._call_trigger(context, find_time)
    if found is None:
        # Most checks end here: nothing fired, written or turned on
        if flight._controls != before or event.commands._disabled is False:
            _apply_run(flight, event, context, before, False, phase, phase_index)
        return False
    event._call_callback(*found)
    _apply_run(flight, event, context, before, True, phase, phase_index)
    return True


def _apply_run(flight, event, context, before, fired, phase, phase_index):
    """Handle what one run of ``event`` at ``context`` did: its control writes,
    and the commands it asked for if it fired. ``before`` is a copy of the
    control inputs before it ran."""
    controls = flight._controls
    changes = None
    if controls != before:
        limits = flight._control_limits  # pylint: disable=protected-access
        changes = check_writes(controls, before, limits, event.name)
        event.commands.control_changes.update(changes)
    if changes:
        # In a phase whose equations read no control input, as under a
        # parachute, the write is kept but the trajectory goes on as it was
        dynamics = getattr(getattr(phase, "dynamics", None), "dynamics", None)
        event.commands._controls_read = getattr(dynamics, "reads_controls", True)
        # The derivatives were worked out with the controls as they were
        for key in ("state_dot", "canonical_state_dot", "raw_state_dot"):
            context.pop(key, None)

    if not fired:
        # An event turned on by its enable_on stays on, even if its trigger
        # did not fire in the same check
        if event.commands._disabled is False:
            apply_enable_commands(flight, event.commands, event, context["time"])
        return
    # The cut writes into the solution, so it uses the raw phase-layout state,
    # not the reconstructed canonical one. An event that found its exact time
    # is cut there by apply_exact_time_result instead.
    if (
        event.commands._ends_step
        and event.commands.exact_time is None
        and context["time"] < flight.t
    ):
        cut_step(flight, context["time"], context["raw_state"])
    apply_event_commands(
        flight, event, event.commands, phase, phase_index, context["time"]
    )


def apply_event_commands(
    flight,
    event,
    event_results,
    phase,
    phase_index,
    command_time,
):
    """Apply the command results returned by an event solver.

    Parameters
    ----------
    flight : Flight
        Flight instance being updated.
    event : Event
        Event that produced the results.
    event_results : Commands
        The commands the event queued.
    phase : _FlightPhase
        Current flight phase.
    phase_index : int
        Index of the current flight phase.
    command_time : float
        The time the commands apply at, in seconds. Replaced by the event's
        exact time when it solved one.
    """
    t_apply = command_time
    if event_results.exact_time is not None:
        t_apply = event_results.exact_time
        apply_exact_time_result(flight, event_results)

    # Each kind of command is asked for first: most events that fire, such as
    # a sensor taking a measurement, queue none
    # Before a new phase is started, so its solver begins with these surfaces
    if event_results.surface_switches:
        apply_surface_switches(flight, event_results, time=t_apply)

    if (
        event_results.new_flight_phase is not None
        or event_results.new_dynamics is not None
    ):
        apply_new_phase_or_dynamics(flight, event_results, phase, phase_index, t_apply)
    if event_results._terminate:
        apply_termination(flight, event_results, phase, phase_index, t_apply)

    if event_results.new_events:
        apply_event_list_updates(flight, event_results)
    if event_results.enable_events or event_results._disabled is False:
        apply_enable_commands(flight, event_results, event, t_apply)
    if event_results.disable_events or event_results._disabled:
        apply_disable_commands(event_results, event, t_apply)


def apply_surface_switches(flight, event_results, time):
    """Record the surfaces an event switched on or off, with the time.

    Parameters
    ----------
    flight : Flight
        Flight instance being updated.
    event_results : Commands
        The commands the event queued.
    time : float
        The time the switches happen at, in seconds.

    Raises
    ------
    ValueError
        If a surface is not one of the rocket's aerodynamic surfaces.
    """
    for surface, active in event_results.surface_switches:
        if all(surface is not known for known, _ in flight.rocket.aerodynamic_surfaces):
            raise ValueError(
                f"Cannot switch the surface {getattr(surface, 'name', surface)!r} "
                "on or off: it is not one of the rocket's aerodynamic "
                "surfaces. Add it to the rocket before the flight, with "
                "`active=False` if it should start switched off."
            )
        flight._surface_switches.setdefault(surface, []).append((time, active))


def cut_step(flight, time, state):
    """End the solver step just taken at ``time``, a moment inside it.

    The flight stands at ``time`` and the stored rows after it are dropped.
    The events of a step run in time order, so nothing has run after ``time``
    and there is nothing else to undo.

    Parameters
    ----------
    flight : Flight
        Flight instance being updated.
    time : float
        The time the step now ends at, in seconds.
    state : array_like
        The current phase's raw state at ``time``.
    """
    flight.t = time
    flight.y_sol = state
    flight.solution._cut_step([time, *state])


def apply_disable_commands(event_results, event, time):
    """Turn off the events an event asked to turn off, itself included.

    Parameters
    ----------
    event_results : Commands
        The commands the event queued.
    event : Event
        Event currently being processed.
    time : float
        Simulation time at which the events are disabled.
    """
    to_disable = list(event_results.disable_events or ())
    if event_results._disabled:
        to_disable.append(event)
    for disabled in to_disable:
        if (
            not disabled._enabled
            and disabled.enable_on is None
            and disabled.sampling_rate is None
        ):
            warnings.warn(
                f"Event '{disabled.name}' was requested to disable at t={time}, "
                "but it was already disabled.",
                UserWarning,
            )
        disabled._enabled = False
        disabled.disabled_times.append(time)


def apply_enable_commands(flight, event_results, event, time):
    """Turn on the events an event asked to turn on, itself included.

    Parameters
    ----------
    flight : Flight
        Flight instance being updated.
    event_results : Commands
        The commands the event queued.
    event : Event
        Event currently being processed.
    time : float
        Simulation time at which the events are enabled.
    """
    to_enable = list(event_results.enable_events or ())
    # Commands API uses `_disabled` flag: True -> disable, False -> enable
    if event_results._disabled is False:
        to_enable.append(event)
    for enabled in to_enable:
        stepped_over = (
            flight.time_overshoot
            and enabled.sampling_rate is not None
            and enabled.time_overshootable
        )
        if enabled._enabled and enabled.enable_on is None and not stepped_over:
            warnings.warn(
                f"Event '{enabled.name}' was requested to enable at t={time}, "
                "but it was already enabled.",
                UserWarning,
            )
        enabled._enabled = True
        enabled.enabled_times.append(time)


def apply_exact_time_result(flight, event_results):
    """Store the row at the exact time an event happened.

    When the event changes what happens after it (a new phase, new equations of
    motion, or the end of the flight), the part of the step flown past the event
    no longer happened, so the exact row takes the place of the step's end and
    the flight carries on from it, and the rows other events of the step added
    after it go too. Otherwise the step stands as flown and the exact row is
    added among the step's rows, in time order.

    Parameters
    ----------
    flight : Flight
        Flight instance being updated.
    event_results : Commands
        The commands the event queued, holding its exact time and raw state.
    """
    time = event_results.exact_time
    state = event_results.exact_state
    solution = flight.solution
    # The step's start, not the row before its end: another event of the step
    # may have inserted its own row in between
    step_start = (
        solution.raw_row(solution._step_start)[0] if len(solution) > 1 else None
    )
    if event_results._ends_step:
        cut_step(flight, time, state)
    elif step_start is not None and step_start < time < solution.raw_row(-1)[0]:
        position = solution._insert_in_step([time, *state])
        solution._set_controls(position, dict(flight._controls))


def apply_new_phase_or_dynamics(flight, event_results, phase, phase_index, time):
    """Apply a flight-phase transition or a change of the equations of motion.

    Parameters
    ----------
    flight : Flight
        Flight instance being updated.
    event_results : Commands
        The commands the event queued.
    phase : _FlightPhase
        Current flight phase.
    phase_index : int
        Index of the current flight phase.
    time : float
        Simulation time at which the new phase or derivative takes effect.
    """
    if event_results.new_flight_phase is None and event_results.new_dynamics is None:
        return

    when_time = time
    lag = event_results.new_flight_phase_lag

    # No new dynamics means the new phase keeps flying the current equations.
    # Otherwise the dynamics the event asked for are bound to this flight,
    # with the values the event supplied. Ones already bound to a flight, such
    # as ``flight.u_dot_generalized``, are bound again so those values come
    # along.
    dynamics = event_results.new_dynamics
    if dynamics is None:
        dynamics = phase.dynamics
        if getattr(phase, "over", False):
            # An earlier event of this same moment ended the phase by starting
            # another one, so the current equations are that phase's. Phases
            # started at one moment are a rounding error apart
            for started in flight.flight_phases[phase_index + 1 : -1]:
                if started.t - when_time < 1e-6:
                    dynamics = started.dynamics
    else:
        if isinstance(dynamics, _BoundDynamics):
            dynamics = dynamics.dynamics
        dynamics = dynamics.bind(flight, **event_results.new_dynamics_kwargs)

    parachute = event_results.new_dynamics_kwargs.get("parachute")
    if parachute is not None and len(flight.tip_off_end_state) == 1:
        # A rail button is still on the rail, until the lower one leaves it at
        # the end of tip-off. Deploying here would drop the rail, so the rocket
        # would sink into the ground or lose the parachute at rail exit.
        raise ValueError(
            f"Parachute '{parachute.name}' is set to deploy at "
            f"{round(when_time, 3):g} s, while the rocket is still on the rail."
        )

    # The last phase on the list only marks where the flight ends: at its
    # maximum time, or where an event of this same moment ended it
    start, flight_end = when_time + lag, flight.flight_phases[-1].t
    # A parachute triggered while the flight goes on is noted, with the time it
    # happened, even if the flight ends before it opens
    if parachute is not None and round(when_time, 7) < round(flight_end, 7):
        flight.parachute_events.append([when_time, parachute])
    if round(start, 7) >= round(flight_end, 7):
        warnings.warn(
            f"The flight phase {event_results.new_flight_phase_name!r} would begin "
            f"at t={start:.6g} s, but the flight ends at t={flight_end:.6g} s, so "
            "it is not flown.",
            UserWarning,
        )
        return

    # Inserting the phase also moves the current phase's end to its start.
    flight.flight_phases.add_phase(
        start,
        dynamics=dynamics,
        index=phase_index + 1,
        name=event_results.new_flight_phase_name,
    )

    # The step ends at the trigger time
    cut_step(flight, when_time, flight.solution.raw_row(-1)[1:])

    if lag == 0:
        # The current phase is over, and the flight goes on to the new one
        phase.over = True
        phase.solver.status = "finished"
    # With a lag, the current phase keeps flying its own equations until the
    # new one begins, which is where the current phase now ends


def apply_termination(flight, event_results, phase, phase_index, time):
    """Apply flight termination results.

    Parameters
    ----------
    flight : Flight
        Flight instance being updated.
    event_results : Commands
        The commands the event queued.
    phase : _FlightPhase
        Current flight phase.
    phase_index : int
        Index of the current flight phase.
    time : float
        Simulation time at which the flight is terminated.
    """
    if not event_results._terminate:
        return

    when_time = time

    flight.t_final = when_time

    # Set last flight phase
    flight.flight_phases.flush_after(phase_index)
    flight.flight_phases.add_phase(when_time, name="event_termination_phase")

    # The current phase is over
    phase.over = True
    phase.solver.status = "finished"


def apply_event_list_updates(flight, event_results):
    """Add to the flight the events an event asked to add. They are checked
    from then on, like the flight's other events.

    Parameters
    ----------
    flight : Flight
        Flight instance being updated.
    event_results : Commands
        The commands the event queued.
    """
    if not event_results.new_events:
        return
    # Normalize new_events to always be a list for consistent iteration
    new_events = event_results.new_events
    if isinstance(new_events, Event):
        new_events = [new_events]

    for new_event in new_events:
        flight.events.append(new_event)
        # Its outputs are read and written like those of any other event
        flight._output_events.update(output_events([new_event]))
        flight.custom_events.append(new_event)
        flight._events_by_priority.append(new_event)
    flight._events_by_priority.sort(key=lambda event: event.priority)
