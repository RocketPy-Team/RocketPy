"""One stage of a multistage rocket."""

import math
from numbers import Real

from rocketpy.prints.stage_prints import _StagePrints
from rocketpy.rocket.rocket import Rocket
from rocketpy.simulation.events import Event


class Stage:
    """One stage of a multistage rocket: a complete Rocket, with its own
    structure, motor, aerodynamic surfaces and parachutes, plus when it
    separates from the stage above and when its motor ignites.

    Attributes
    ----------
    Stage.name : str
        Name of the stage, e.g. "booster". Mission's results are grouped
        by it.
    Stage.rocket : Rocket
        The stage as part of the stack.
    Stage.position : float
        Position of the origin of the stage's own coordinate system in the
        vehicle's, in meters.
    Stage.separation : Event or None
        When this stage separates from the stages above it. None for a
        stage that never separates.
    Stage.separation_delta_v : float
        Speed, in m/s, at which this stage and the rest of the vehicle
        push apart when it separates.
    Stage.ignition : Event or None
        When this stage's motor ignites, if an Event decides it.
    Stage.ignition_delay : float
        Seconds between the separation of the stage below and this
        stage's ignition, when ``ignition`` is None.
    """

    def __init__(
        self,
        name,
        rocket,
        position=0.0,
        separation=None,
        separation_delta_v=0.0,
        ignition=None,
        ignition_delay=0.0,
    ):
        """Initialize a stage from the Rocket that describes it.

        Parameters
        ----------
        name : str
            Name of the stage, e.g. "booster" or "sustainer". Each stage and
            payload of a vehicle needs its own name, since Mission's results
            are grouped by it.
        rocket : Rocket
            The stage as a complete Rocket: its structure, its motor, its
            aerodynamic surfaces and its parachutes. The stage flies alone
            as this Rocket. While stacked with other stages, the vehicle's
            aerodynamics are the sum of every stage's surfaces and drag;
            ``MultiStageRocket.set_aerodynamics`` sets others for any configuration
            of stages, this one alone included. Its parachutes can only open
            once the stage flies alone.
        position : int, float, optional
            Where the origin of the stage's own coordinate system sits along
            the vehicle, in meters, in the coordinate system of the vehicle:
            the same kind of number ``Rocket.add_motor`` or
            ``Rocket.add_nose`` take. The vehicle's coordinate system has the
            ``coordinate_system_orientation`` of its first stage's Rocket,
            whichever one this stage's Rocket uses.
            For example, with every rocket's origin at its own tail and
            ``tail_to_nose``, a sustainer on a 1.5 m booster with a 0.1 m
            adapter between them has ``position=1.6``. Default 0: the stage's
            coordinate system is the vehicle's, so its rocket already places
            its parts where they sit in the full vehicle.
        separation : Event, optional
            When this stage separates from the stages above it. Use one of
            the ready-made Events, such as ``Event.after_burnout(0.5)`` (half
            a second after this stage's motor burns out) or
            ``Event.at_altitude_agl(3000)``, or any other rocketpy Event. The
            Event can fire while stages below this one are still attached.
            The vehicle then splits above this stage into two parts that
            both fly on, the lower one as it was. If the Event has a
            callback, it runs at the moment of the separation,
            once the Flight has ended there, with the context of that
            moment. What the callback asks of the Flight through
            ``context.commands``, writes to ``context.controls`` or
            ``context.outputs``, or records with ``context.record`` is not
            kept. An Event without a ``sampling_rate`` needs an
            ``exact_time_function`` to fire at the exact moment its
            condition is met. If the Event never fires, the stage stays
            attached until the vehicle lands, and Mission warns. Default
            None: the stage never separates. The top stage of a vehicle has
            nothing above it to separate from, so its separation is never
            used.
        separation_delta_v : int, float, optional
            Speed, in m/s, at which this stage and the rest of the vehicle
            push apart at the separation, along the vehicle's axis: the
            stage toward its tail, the rest toward the nose. It must not be
            negative, which would push the stage into the one above it. It
            is shared between the two so that momentum is conserved: the
            lighter part gets the larger share. Default 0, a separation
            with no push.
        ignition : Event, optional
            When this stage's motor ignites, for an upper stage that coasts
            unlit after the stage below separates, e.g. ``Event.at_time(12)``
            or ``Event.at_apogee()``. Until then the stage flies at its full
            mass with no thrust. If the Event has a callback, it runs at the
            ignition, once the Flight has ended there, as a separation
            callback does. An Event without a ``sampling_rate`` needs an
            ``exact_time_function`` to fire at the exact moment its
            condition is met. If the Event never fires, the stage lands
            unlit, and Mission warns. Cannot be used on the first stage,
            which ignites at liftoff. Default None: the stage ignites
            ``ignition_delay`` seconds after the stage below separates.
        ignition_delay : float, optional
            Seconds between the separation of the stage below and this
            stage's ignition. Used only when ``ignition`` is None; must not
            be negative. Default 0, ignition at the separation.

        Returns
        -------
        None
        """
        if not isinstance(rocket, Rocket):
            raise TypeError(
                f"Stage '{name}': rocket must be a Rocket or a PointMassRocket, "
                f"got {rocket!r}."
            )
        if (
            isinstance(separation_delta_v, bool)
            or not isinstance(separation_delta_v, Real)
            or not math.isfinite(separation_delta_v)
            or separation_delta_v < 0
        ):
            raise ValueError(
                f"Stage '{name}': separation_delta_v must be a finite number, not "
                f"negative, got {separation_delta_v!r}; a negative push would "
                "drive the stage into the one above it."
            )
        self.name = name
        self.rocket = rocket
        self.separation_delta_v = separation_delta_v
        if separation is not None and not isinstance(separation, Event):
            raise TypeError(
                f"Stage '{name}': separation must be a rocketpy Event or None, "
                f"got {separation!r}. For a delay after burnout, use "
                f"Event.after_burnout({separation!r})."
            )
        self.separation = separation
        if ignition is not None and not isinstance(ignition, Event):
            raise TypeError(
                f"Stage '{name}': ignition must be a rocketpy Event or None, "
                f"got {ignition!r}. For a delay after the separation below, "
                "use ignition_delay."
            )
        if (
            isinstance(ignition_delay, bool)
            or not isinstance(ignition_delay, Real)
            or not math.isfinite(ignition_delay)
        ):
            raise ValueError(
                f"Stage '{name}': ignition_delay must be a finite number, got "
                f"{ignition_delay!r}."
            )
        if ignition is not None and ignition_delay != 0:
            raise ValueError(
                f"Stage '{name}': give either an ignition Event or an "
                "ignition_delay, not both."
            )
        if ignition_delay < 0:
            raise ValueError(
                f"Stage '{name}': ignition_delay must not be negative, got "
                f"{ignition_delay!r}; a stage cannot ignite before the stage "
                "below it separates."
            )
        self.ignition = ignition
        self.ignition_delay = ignition_delay
        if (
            isinstance(position, bool)
            or not isinstance(position, Real)
            or not math.isfinite(position)
        ):
            raise ValueError(
                f"Stage '{name}': position must be a finite number, got {position!r}."
            )
        self.position = position
        # Set by Mission on its own copy of a stage that ignites later than
        # its motor's own t=0, to the motor time-shifted to mission time
        self._shifted_motor = None

        self.prints = _StagePrints(self)

    def __repr__(self):
        return f"Stage(name={self.name!r})"

    def info(self):
        """Prints out a summary of the data available about the Stage.

        Returns
        -------
        None
        """
        self.prints.all()

    def all_info(self):
        """Prints out all data and graphs available about the Stage. That
        is its own summary and then everything about its Rocket.

        Returns
        -------
        None
        """
        self.info()
        self.rocket.all_info()

    @property
    def _motor(self):
        """The motor this stage fires with in a mission: its rocket's, or
        the time-shifted copy Mission gave it."""
        return (
            self._shifted_motor
            if self._shifted_motor is not None
            else (self.rocket.motor)
        )
