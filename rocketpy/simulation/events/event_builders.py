from ..events.event import Event


def out_of_rail_trigger(context):
    """Check whether the rocket has left the launch rail.

    Parameters
    ----------
    context : EventContext
        Event context containing ``flight`` and ``state``.

    Returns
    -------
    bool
        ``True`` when the rail-exit condition is satisfied.
    """
    flight = context["flight"]
    state = context["canonical_state"]
    return len(flight.out_of_rail_state) == 1 and (
        state[0] ** 2 + state[1] ** 2 + (state[2] - flight.env.elevation) ** 2
        >= flight.effective_1rl**2
    )


def out_of_rail_callback(context):
    """Handle the rail-exit event, when the upper rail button leaves the rail.

    The callback records the rail-exit state and time, then starts the tip-off
    phase, in which the rocket pivots about the lower rail button, or the
    free-flight phase when the tip-off phase does not run.

    Parameters
    ----------
    context : EventContext
        Event context containing ``flight`` and ``event``.

    Returns
    -------
    None
        This callback performs in-place updates on ``flight`` and ``event``.
    """
    flight = context["flight"]
    event = context["event"]

    flight.out_of_rail_time = context["time"]
    flight.out_of_rail_time_index = _exact_row_index(flight, context["time"])
    flight.out_of_rail_state = context["canonical_state"]

    # Tip-off runs only with two buttons on the rail and the standard 6 DOF
    # equations. Otherwise the rocket goes straight to free flight.
    if (
        flight.effective_2rl > flight.effective_1rl > 0
        and flight.simulation_mode == "6DOF"
        and flight.equations_of_motion == "standard"
    ):
        event.commands.set_dynamics(flight.udot_rail2)
        event.commands.start_flight_phase("tip_off")
    else:
        # No tip-off phase: the rocket is free when the upper button leaves
        flight.tip_off_end_time = flight.out_of_rail_time
        flight.tip_off_end_time_index = flight.out_of_rail_time_index
        flight.tip_off_end_state = flight.out_of_rail_state
        event.commands.set_dynamics(flight.u_dot_generalized)
        event.commands.start_flight_phase("free_flight")


def out_of_rail_exact_time_function(context):
    """Evaluate the rail-exit event function.

    Parameters
    ----------
    context : EventContext
        Event context containing ``flight`` and ``state``.

    Returns
    -------
    float
        Value of the event function. The root corresponds to the effective rail
        length being reached.
    """
    flight = context["flight"]
    state = context["canonical_state"]
    return (
        state[0] ** 2
        + state[1] ** 2
        + (state[2] - flight.env.elevation) ** 2
        - flight.effective_1rl**2
    )


def tip_off_end_trigger(context):
    """Check whether the lower rail button has left the rail, ending the
    tip-off phase.

    Parameters
    ----------
    context : EventContext
        Event context containing ``flight`` and ``state``.

    Returns
    -------
    bool
        ``True`` during the tip-off phase once the rocket has travelled the
        effective rail length of the lower button.
    """
    flight = context["flight"]
    state = context["canonical_state"]
    return flight.solution.phases[-1].dynamics.name == "tip_off" and (
        state[0] ** 2 + state[1] ** 2 + (state[2] - flight.env.elevation) ** 2
        >= flight.effective_2rl**2
    )


def tip_off_end_callback(context):
    """Handle the end of the tip-off phase, when the lower rail button leaves
    the rail.

    The callback records the state and time and starts the free-flight phase.

    Parameters
    ----------
    context : EventContext
        Event context containing ``flight`` and ``event``.

    Returns
    -------
    None
        This callback performs in-place updates on ``flight`` and ``event``.
    """
    flight = context["flight"]
    event = context["event"]

    flight.tip_off_end_time = context["time"]
    flight.tip_off_end_time_index = _exact_row_index(flight, context["time"])
    flight.tip_off_end_state = context["canonical_state"]

    event.commands.set_dynamics(flight.u_dot_generalized)
    event.commands.start_flight_phase("free_flight")


def tip_off_end_exact_time_function(context):
    """Evaluate the tip-off end event function.

    Parameters
    ----------
    context : EventContext
        Event context containing ``flight`` and ``state``.

    Returns
    -------
    float
        Value of the event function. The root corresponds to the effective rail
        length of the lower rail button being reached.
    """
    flight = context["flight"]
    state = context["canonical_state"]
    return (
        state[0] ** 2
        + state[1] ** 2
        + (state[2] - flight.env.elevation) ** 2
        - flight.effective_2rl**2
    )


def apogee_trigger(context):
    """Check whether the apogee event should fire.

    Parameters
    ----------
    context : EventContext
        Event context containing ``flight`` and ``state``.

    Returns
    -------
    bool
        ``True`` when the vertical velocity crosses from positive to non-positive
        after the apogee state has not yet been recorded.
    """
    flight = context["flight"]
    state = context["canonical_state"]
    if len(flight.apogee_state) != 1 or len(flight.solution) < 2:
        return False

    previous_vz = flight.solution.value_at(-2, "vz")
    current_vz = state[5]
    return previous_vz > 0 >= current_vz


def apogee_callback(context):
    """Handle the apogee event.

    The callback records the apogee state and time, updates the apogee position
    attributes, and optionally terminates the flight.

    Parameters
    ----------
    context : EventContext
        Event context containing ``flight`` and ``event``.

    Returns
    -------
    bool
        Always returns ``False`` so the event remains non-blocking.
    """
    flight = context["flight"]
    event = context["event"]
    flight.apogee_state = context["canonical_state"]
    flight.apogee_time = context["time"]
    flight.apogee_x = flight.apogee_state[0]
    flight.apogee_y = flight.apogee_state[1]
    flight.apogee = flight.apogee_state[2]

    if flight.terminate_on_apogee:
        event.commands.terminate_flight()

    return False


def apogee_event_exact_time_function(context):
    """Evaluate the apogee event function.

    Parameters
    ----------
    context : EventContext
        Event context containing ``state``.

    Returns
    -------
    float
        Vertical velocity component. The root corresponds to ``vz = 0``.
    """
    return context["canonical_state"][5]


def impact_trigger(context):
    """Check whether the impact event should fire.

    Parameters
    ----------
    context : EventContext
        Event context containing ``flight`` and ``state``.

    Returns
    -------
    bool
        ``True`` when altitude is below the environment elevation.
    """
    flight = context["flight"]
    state = context["canonical_state"]
    return state[2] < flight.env.elevation


def impact_callback(context):
    """Handle the impact event.

    The callback stores the impact state and velocity and terminates the flight
    using the impact termination phase.

    Parameters
    ----------
    context : EventContext
        Event context containing ``flight`` and ``event``.

    Returns
    -------
    None
        This callback performs in-place updates on ``flight`` and ``event``.
    """
    flight = context["flight"]
    event = context["event"]

    flight.impact_state = context["canonical_state"]
    flight.x_impact = flight.impact_state[0]
    flight.y_impact = flight.impact_state[1]
    flight.z_impact = flight.impact_state[2]
    flight.impact_velocity = flight.impact_state[5]
    flight.impact_time = context["time"]

    event.commands.terminate_flight()


def impact_event_exact_time_function(context):
    """Evaluate the impact event function.

    Parameters
    ----------
    context : EventContext
        Event context containing ``height_agl``.

    Returns
    -------
    float
        Altitude above ground level. The root corresponds to ground impact.
    """
    return context["height_agl"]


def impact_event_exact_time_derivative(context):
    """Evaluate the time derivative of the impact event function.

    Parameters
    ----------
    context : EventContext
        Event context containing ``state``.

    Returns
    -------
    float
        Time derivative of :func:`impact_event_exact_time_function`.
    """
    return context["canonical_state"][5]


def build_core_events():
    """Build the default core flight events.

    Returns
    -------
    tuple of Event
        ``(out_of_rail_event, tip_off_end_event, apogee_event, impact_event)``.
    """
    # The rail exits are found on the solver's own interpolation of the step
    # (the default "brentq" solver), so they are as accurate as the solution
    # itself, however long the step is
    out_of_rail_event = Event(
        trigger=out_of_rail_trigger,
        callback=out_of_rail_callback,
        name="Out Of Rail",
        memory=None,
        exact_time_function=out_of_rail_exact_time_function,
        sampling_rate=None,
        trigger_only_once=True,
        time_overshootable=False,
        priority=0,
    )

    tip_off_end_event = Event(
        trigger=tip_off_end_trigger,
        callback=tip_off_end_callback,
        name="Tip Off End",
        memory=None,
        exact_time_function=tip_off_end_exact_time_function,
        sampling_rate=None,
        trigger_only_once=True,
        time_overshootable=False,
        priority=0,
    )

    apogee_event = Event(
        trigger=apogee_trigger,
        callback=apogee_callback,
        name="Apogee",
        memory=None,
        exact_time_function=apogee_event_exact_time_function,
        sampling_rate=None,
        trigger_only_once=True,
        time_overshootable=False,
        priority=0,
    )

    impact_event = Event(
        trigger=impact_trigger,
        callback=impact_callback,
        name="Impact",
        memory=None,
        exact_time_function=impact_event_exact_time_function,
        exact_time_config={
            "solver": "cubic_hermite",
            "derivative_function": impact_event_exact_time_derivative,
        },
        sampling_rate=None,
        trigger_only_once=True,
        time_overshootable=False,
        priority=0,
    )

    return out_of_rail_event, tip_off_end_event, apogee_event, impact_event


def _exact_row_index(flight, time):
    """Index of the row stored for an exact event time.

    The row of the event is the last one, which the exact row replaces. If the
    event is found right where the step began, the last row is dropped instead
    and the row before it, already stored, is the one of the event.
    """
    solution = flight.solution
    index = len(solution) - 1
    if index > 0 and time == solution.raw_row(index - 1)[0]:
        index -= 1
    return index
