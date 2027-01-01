"""The presets of an Event, the moments of a flight it can be told to fire at.

The ready-made Events (``Event.at_apogee()`` and the others) and the strings
and numbers accepted as a ``trigger``, ``enable_on`` or ``disable_on`` are
built from the functions here, so both name the same moment.

Each function returns two functions of the event context. The first is the
condition, which holds from the moment on. The second crosses zero at the
moment itself, which lets an Event find the exact time it happened.
"""

import math


def at_time(time):
    """The moment the flight reaches ``time``, in seconds."""

    def time_past_target(context):
        return context["time"] - time

    return (lambda context: context["time"] >= time), time_past_target


def at_altitude_agl(height, descending=False):
    """The moment the rocket passes ``height`` meters above ground level.

    Climbing, the condition holds whenever the rocket is at ``height`` or
    higher. With ``descending``, it holds whenever the rocket is coming down
    at ``height`` or lower, which for a rocket that never got that high is
    from its apogee on.
    """
    return _at_altitude(lambda context: context["height_agl"], height, descending)


def at_altitude_asl(altitude, descending=False):
    """The moment the rocket passes ``altitude`` meters above sea level. The
    condition holds as in ``at_altitude_agl``."""
    # The third canonical state is z, the altitude above sea level
    return _at_altitude(
        lambda context: context["canonical_state"][2], altitude, descending
    )


def _at_altitude(measure, target, descending):
    """The moment ``measure``, the rocket's altitude read from the context,
    passes ``target``."""
    if descending:

        def past_target(context):
            # Zero when the rocket comes down through the target, or when it
            # starts to come down already below it. Positive before.
            return max(measure(context) - target, context["canonical_state"][5])

        return (lambda context: past_target(context) <= 0), past_target

    def altitude_past_target(context):
        return measure(context) - target

    return (lambda context: measure(context) >= target), altitude_past_target


def at_apogee():
    """The highest point of the flight. The condition holds while the rocket
    is coming down and above the ground."""
    return _past_apogee, _vertical_speed


def _past_apogee(context):
    return context["canonical_state"][5] <= 0 < context["height_agl"]


def _vertical_speed(context):
    return context["canonical_state"][5]


def after_burnout(delay=0.0):
    """``delay`` seconds after the burnout of the motor of the rocket flying
    at that moment.

    In a Mission, the Rocket of stages flying together has the motor of its
    bottom stage. An event of a stage that has not ignited yet counts from
    the burnout of that stage's own motor, which has not happened.
    """

    def time_past_target(context):
        rocket = context["rocket"]
        # Only the Rocket of a configuration of a Mission has this list
        if context.get("event") in getattr(rocket, "_events_of_unlit_stages", ()):
            return -math.inf
        return context["time"] - (rocket.motor.burn_out_time + delay)

    return (lambda context: time_past_target(context) >= 0), time_past_target


# The presets a string names
PRESETS = {"apogee": at_apogee, "burnout": after_burnout}
