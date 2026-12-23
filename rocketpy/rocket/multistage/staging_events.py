"""Ready-made Events for the common staging moments.

Each function returns a plain :class:`rocketpy.Event`, to be given to a
Stage's ``separation`` or ``ignition`` or to a Deployable's ``ejection``.
Any Event works there; these spare writing the trigger twice, once as the
condition and once as the ``exact_time_function`` that lets the event be
located exactly within a solver step. Without that function an event fires
at the end of the step in which its trigger became true, which is later.

The ``context`` the functions read is the one the Flight gives every Event:
``context.time`` is the mission time, and ``context.rocket`` is the vehicle
flying at that moment, whose motor is the stage firing (or last fired).
"""

from rocketpy.simulation.events import Event


def _no_action(_context):
    """The callback of an Event that only marks a moment."""


def after_burnout(delay, callback=None, name="After burnout"):
    """An Event that fires ``delay`` seconds after the motor that is
    burning burns out: the motor of the bottom stage of what is flying at
    that moment. Given to a stage's ``separation``, that is the stage's own
    motor, since it is the bottom stage until it separates.

    Parameters
    ----------
    delay : float
        Seconds after the motor's ``burn_out_time``. ``0`` fires at burnout.
    callback : callable, optional
        ``callback(context)``, run when the event fires. Default: nothing.
    name : str, optional
        The Event's name.

    Returns
    -------
    rocketpy.Event
    """

    def time_past_target(context):
        return context.time - (context.rocket.motor.burn_out_time + delay)

    return Event(
        callback or _no_action,
        trigger=lambda context: time_past_target(context) >= 0,
        exact_time_function=time_past_target,
        name=name,
    )


def at_altitude(height, callback=None, name="At altitude"):
    """An Event that fires when the vehicle is at ``height`` meters above
    ground level or higher: as it climbs past ``height``, or as soon as it
    flies if it is already higher, as an upper stage separating above
    ``height`` is, even on its way down. It does not fire if the vehicle
    never gets that high.

    Parameters
    ----------
    height : float
        Height above ground level, in meters.
    callback : callable, optional
        ``callback(context)``, run when the event fires. Default: nothing.
    name : str, optional
        The Event's name.

    Returns
    -------
    rocketpy.Event
    """

    def height_past_target(context):
        return context.height_agl - height

    return Event(
        callback or _no_action,
        trigger=lambda context: height_past_target(context) >= 0,
        exact_time_function=height_past_target,
        name=name,
    )


def at_time(time, callback=None, name="At time"):
    """An Event that fires at a given mission time.

    Parameters
    ----------
    time : float
        Mission time, in seconds from liftoff.
    callback : callable, optional
        ``callback(context)``, run when the event fires. Default: nothing.
    name : str, optional
        The Event's name.

    Returns
    -------
    rocketpy.Event
    """

    def time_past_target(context):
        return context.time - time

    return Event(
        callback or _no_action,
        trigger=lambda context: time_past_target(context) >= 0,
        exact_time_function=time_past_target,
        name=name,
    )


def at_apogee(callback=None, name="At apogee"):
    """An Event that fires at apogee, the highest point of the flight,
    found exactly.

    Parameters
    ----------
    callback : callable, optional
        ``callback(context)``, run when the event fires. Default: nothing.
    name : str, optional
        The Event's name.

    Returns
    -------
    rocketpy.Event
    """
    return Event(callback or _no_action, trigger="apogee", name=name)
