"""Functions Mission uses to split a vehicle and start the Flights that follow.

They read nothing from a Mission, so they are plain functions. Mission, its
stacks and its staging events, in ``rocketpy/simulation/mission.py``, call them.
"""

import warnings
from copy import copy, deepcopy

import numpy as np

from rocketpy.mathutils.function import Function
from rocketpy.mathutils.vector_matrix import Matrix, Vector
from rocketpy.motors.empty_motor import EmptyMotor
from rocketpy.rocket.multistage._helpers import build_flight_rocket, copy_parachute

from ..events.event_context import EventContext
from ..events.views import output_events
from .dynamics import PARACHUTE_DYNAMICS

# Motor attributes that are Functions of the motor's own local time and
# must be re-anchored when a stage ignites later than its own local t=0.
# Constants (nozzle_position, dry inertia, center_of_dry_mass_position,
# ...) don't vary with time and are left untouched.
_MOTOR_TIME_FUNCTIONS = (
    "thrust",
    "vacuum_thrust",
    "exhaust_velocity",
    "total_mass",
    "propellant_mass",
    "total_mass_flow_rate",
    "center_of_mass",
    "center_of_propellant_mass",
    "I_11",
    "I_22",
    "I_33",
    "I_12",
    "I_13",
    "I_23",
    "propellant_I_11",
    "propellant_I_22",
    "propellant_I_33",
    "propellant_I_12",
    "propellant_I_13",
    "propellant_I_23",
)


# -- Igniting a motor at a mission time


def shift_motor_ignition(stages, ignition_time):
    """``stages`` with the bottom stage's motor time-shifted so it
    ignites at ``ignition_time`` (absolute mission time) instead of its
    own local t=0.

    Returns a new tuple, with the bottom stage replaced by a copy that
    fires the shifted motor and everything else unchanged. The copy
    shares the stage's Rocket, which is not changed. The stack
    keeps this tuple for the rest of its life, so that a Rocket built
    from it later, after an ejection, still has the shifted motor.
    """
    bottom = stages[0]
    shifted_stage = copy(bottom)
    shifted_stage._shifted_motor = motor_igniting_at(bottom.rocket.motor, ignition_time)
    return (shifted_stage,) + stages[1:]


def motor_igniting_at(motor, ignition_time):
    """A copy of ``motor`` time-shifted so it ignites at
    ``ignition_time`` (absolute mission time) instead of its own local
    t=0. ``motor`` itself is left unchanged, but for the values it
    works out when first read, which are read here.

    Each value is read from ``motor``, not from the copy, because a
    motor that works one value out from others when first read would
    otherwise work it out on the copy from values already shifted.
    """
    shifted = deepcopy(motor)
    # The effectors stay the objects the user added to the motor
    shifted.effectors = list(motor.effectors)
    for attr_name in _MOTOR_TIME_FUNCTIONS:
        if attr_name == "vacuum_thrust" and attr_name not in vars(motor):
            # Not computed yet, so it is built from the shifted thrust
            # when first read. Reading it here would warn about an unset reference
            # pressure for every motor without one.
            continue
        original = getattr(motor, attr_name)
        setattr(
            shifted,
            attr_name,
            Function(_shifted(original, ignition_time)),
        )
    _shift_mass_flow_rate(motor, shifted, ignition_time)
    shifted.burn_time = (
        motor.burn_time[0] + ignition_time,
        motor.burn_time[1] + ignition_time,
    )
    shifted.burn_start_time = motor.burn_start_time + ignition_time
    shifted.burn_out_time = motor.burn_out_time + ignition_time
    shifted.max_thrust_time = motor.max_thrust_time + ignition_time
    return shifted


def rocket_igniting_at(rocket, ignition_time):
    """A copy of ``rocket`` whose motor ignites at ``ignition_time``
    (absolute mission time) instead of its own local t=0, or ``rocket``
    itself when it has no motor."""
    if isinstance(rocket.motor, EmptyMotor):
        return rocket
    return build_flight_rocket(
        [(rocket, 0.0)], motor_igniting_at(rocket.motor, ignition_time)
    )


def _shift_mass_flow_rate(motor, shifted, ignition_time):
    """Give ``shifted`` the mass flow rate of ``motor``, starting at
    ``ignition_time``.

    A motor works its mass flow rate out from its total mass when first
    read, or reads it from a private attribute when it is a property, so it
    is set where that motor keeps it. A motor without one is left as it is.
    """
    try:
        original = motor.mass_flow_rate
    except AttributeError:
        return
    mass_flow_rate = Function(_shifted(original, ignition_time))
    if isinstance(getattr(type(motor), "mass_flow_rate", None), property):
        shifted._mass_flow_rate = mass_flow_rate
    else:
        shifted.mass_flow_rate = mass_flow_rate


def _shifted(function, offset):
    return lambda t: function(t - offset)


# -- Separation physics


def momentum_split(mass_a, mass_b, delta_v):
    """Momentum-conserving split of a relative separation_delta_v
    between two children of masses mass_a and mass_b. Returns
    (delta_v_a, delta_v_b) such that delta_v_b - delta_v_a == delta_v
    and mass_a * delta_v_a + mass_b * delta_v_b == 0 (momentum is
    conserved about the common pre-separation velocity).
    """
    total_mass = mass_a + mass_b
    delta_v_a = -(mass_b / total_mass) * delta_v
    delta_v_b = (mass_a / total_mass) * delta_v
    return delta_v_a, delta_v_b


def handoff_state(
    state,
    parent_rocket,
    child_rocket,
    delta_v,
    *,
    origin_offset=0.0,
):
    """Transform a flight's ending state into a child's
    initial_solution.

    Flight's state vector tracks the CDM of its own rocket
    configuration, so this converts between parent and child CDM. The
    position gets the body-frame offset rotated into the inertial
    frame, and the velocity additionally picks up omega x offset and this
    child's share of separation_delta_v (both along the stack axis,
    in the body frame). Quaternion, angular velocity and time are
    unchanged - same body frame, same instant, absolute mission time.
    ``origin_offset`` is how far towards the nose the origin of the
    child's coordinate system sits from the parent's, in meters. The two
    may have opposite ``coordinate_system_orientation``.
    """
    t, x, y, z, vx, vy, vz, e0, e1, e2, e3, w1, w2, w3 = state
    position = Vector([x, y, z])
    velocity = Vector([vx, vy, vz])
    omega = Vector([w1, w2, w3])
    rotation = Matrix.transformation((e0, e1, e2, e3))

    # From the parent's CDM to the child's along the body axis, which
    # points to the nose whatever the orientation of each coordinate system
    axial_offset = (
        origin_offset
        + child_rocket._csys * child_rocket.center_of_dry_mass_position
        - parent_rocket._csys * parent_rocket.center_of_dry_mass_position
    )
    d = Vector([0, 0, axial_offset])

    child_position = position + rotation @ d
    body_frame_velocity_delta = omega.cross(d) + Vector([0, 0, delta_v])
    child_velocity = velocity + rotation @ body_frame_velocity_delta

    return [
        t,
        *child_position,
        *child_velocity,
        e0,
        e1,
        e2,
        e3,
        w1,
        w2,
        w3,
    ]


# -- Parachutes already deployed at a split


def deployed_parachute(parachute, time, lag):
    """A copy of ``parachute`` that deploys at ``time`` and finishes opening
    ``lag`` seconds later, for a flight that continues one in which the
    parachute had already deployed.

    A sampled event is checked at the multiples of its sampling interval,
    so an interval of ``time`` puts the copy's first check there. Copies
    deployed at the same time apply in decreasing ``lag``. Flight inserts
    each new phase right after the current one, so that order leaves the
    phases sorted.
    """
    copied = copy_parachute(parachute, trigger=_deploy_now, lag=lag)
    event = copied.event
    event.sampling_rate = 1 / time
    event.sampling_interval = time
    # After the sensors (1), and no later than the other parachutes (2)
    event.priority = 2 - lag / (1 + lag)
    return copied


def replaced_parachute(parachute):
    """A copy of ``parachute`` that never deploys, for a flight that
    continues one in which a later parachute already replaced it."""
    return copy_parachute(parachute, trigger=_never_deploy)


def _deploy_now(_context):
    """The trigger of a parachute that was already deployed before a split."""
    return True


def _never_deploy(_context):
    """The trigger of a parachute that a later parachute already replaced."""
    return False


# -- Reading a flight, and messages


def ends_under_parachute(flight):
    """Whether ``flight`` ended in a parachute descent."""
    phases = [phase for phase in flight.flight_phases.list if phase.t < flight.t_final]
    dynamics = getattr(phases[-1].dynamics, "dynamics", None) if phases else None
    return dynamics is PARACHUTE_DYNAMICS


def describe_events(events):
    """The ``events``, each a ``(kind, body, event)`` as
    a stack's ``pending_events`` gives them, named for a message, e.g. "stage
    'booster' separation event"."""
    return ", ".join(
        f"{'deployable' if kind == 'ejection' else 'stage'} '{body.name}' {kind} event"
        for kind, body, _ in events
    )


def warn_never_fired(pending, flight):
    """Warn that the ``pending`` events never fired before ``flight``,
    which carried the vehicle whole, landed or stopped early."""
    described = describe_events(pending)
    ending = (
        "landed"
        if len(flight.impact_state) > 1
        else "stopped before max_time without landing"
    )
    warnings.warn(
        f"The {described} never fired: the flight of {flight.name!r} "
        f"{ending} at t={flight.t_final:.3f} s with every body still aboard.",
        UserWarning,
        stacklevel=4,
    )


# -- Keeping the moment an event fired


def context_snapshot(context):
    """A copy of an Event's context that keeps describing its moment.

    The Flight rewrites the context it gives every event as the solver
    step goes on. The copy keeps the values of this moment, works out now
    the derivatives that need the flight's current phase, and works out
    again from the copied values those that need only them (``state``,
    ``conditions``). The flight's solution and phase it points to stay
    valid, since the copy is only used when the Flight ended at this
    moment.
    """
    context.get("canonical_state_dot")
    context.get("phase_name")
    values = {
        key: deepcopy(value) if isinstance(value, (np.ndarray, dict)) else value
        for key, value in context.items()
        if key not in ("state", "state_dot", "conditions")
    }
    return EventContext(
        values,
        solution=context._solution,
        phase=context._phase,
        output_events=context._output_events,
    )


def context_moved_to(event, context):
    """A copy of ``context``, the context a Flight built at the moment it
    ended, for the callback of ``event``, which was not one of that
    Flight's events. The event reads its own memory and outputs there."""
    outputs = dict(context._output_events or {})
    outputs.update(output_events([event]))
    moved = EventContext(
        context, solution=context._solution, phase=context._phase, output_events=outputs
    )
    moved.bind(event)
    return moved
