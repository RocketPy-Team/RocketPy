"""One stage of a multistage rocket."""

from rocketpy.rocket.multistage.separable_body import SeparableBody
from rocketpy.simulation.events import Event


class Stage(SeparableBody):
    """One stage of a multistage rocket: a complete Rocket, with its own
    structure, motor, aerodynamic surfaces and parachutes, plus when it
    separates from the stage above and when its motor ignites.

    Attributes
    ----------
    Stage.name : str
        Name of the stage, e.g. "booster". Mission's results are grouped
        by it.
    Stage.rocket : Rocket
        The stage as a Rocket that could fly by itself.
    Stage.separation : Event or None
        When this stage separates from the stages above it. None for a
        stage that never separates, such as the top stage.
    Stage.separation_delta_v : float
        Speed, in m/s, at which this stage and the rest of the vehicle
        push apart when it separates.
    Stage.ignition : Event or None
        When this stage's motor ignites, if an Event decides it.
    Stage.ignition_delay : float
        Seconds between the separation of the stage below and this
        stage's ignition, when ``ignition`` is None.
    Stage.length : float or None
        Length of the stage, in meters, if given.
    """

    def __init__(
        self,
        name,
        rocket,
        separation=None,
        separation_delta_v=0.0,
        ignition=None,
        ignition_delay=0.0,
        length=None,
    ):
        """Initialize a stage from the Rocket that describes it.

        Parameters
        ----------
        name : str
            Name of the stage, e.g. "booster" or "sustainer". Each stage and
            payload of a vehicle needs its own name, since Mission's results
            are grouped by it.
        rocket : Rocket
            The stage as a complete Rocket that could fly by itself: its
            structure, its motor, its aerodynamic surfaces and its
            parachutes. Its parachutes can only open once the stage flies
            alone.
        separation : Event, optional
            When this stage separates from the stages above it. Use one of
            the ready-made Events, such as ``after_burnout(0.5)`` (half a
            second after this stage's motor burns out) or
            ``at_altitude(3000)``, or any other rocketpy Event. If the Event
            has a callback, it runs at the moment of the separation.
            Default None: the stage never separates, which is what the top
            stage needs.
        separation_delta_v : float, optional
            Speed, in m/s, at which this stage and the rest of the vehicle
            push apart at the separation, along the vehicle's axis. It is
            shared between the two so that momentum is conserved: the
            lighter part gets the larger share. Default 0, a separation
            with no push.
        ignition : Event, optional
            When this stage's motor ignites, for an upper stage that coasts
            unlit after the stage below separates, e.g. ``at_time(12)`` or
            ``at_apogee()``. Until then the stage flies at its full mass
            with no thrust. Cannot be used on the first stage, which
            ignites at liftoff. Default None: the stage ignites
            ``ignition_delay`` seconds after the stage below separates.
        ignition_delay : float, optional
            Seconds between the separation of the stage below and this
            stage's ignition. Used only when ``ignition`` is None; must not
            be negative. Default 0, ignition at the separation.
        length : float, optional
            Length of the stage, in meters. Needed only when the vehicle
            uses ``interstage_lengths`` and the stage's own surfaces do not
            show where it starts and ends. With a nose cone and no fins or
            tail, the stage's bottom is ``length`` below the nose tip. With
            fins or a tail and no nose cone, its top is ``length`` above its
            lowest surface. With no surfaces at all, its bottom is at
            position 0 of its coordinate system. Default None.

        Returns
        -------
        None
        """
        super().__init__(name=name, separation_delta_v=separation_delta_v)
        self.rocket = rocket
        if separation is not None and not isinstance(separation, Event):
            raise TypeError(
                f"Stage '{name}': separation must be a rocketpy Event or None, "
                f"got {separation!r}. For a delay after burnout, use "
                f"after_burnout({separation!r})."
            )
        self.separation = separation
        if ignition is not None and not isinstance(ignition, Event):
            raise TypeError(
                f"Stage '{name}': ignition must be a rocketpy Event or None, "
                f"got {ignition!r}. For a delay after the separation below, "
                "use ignition_delay."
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
        self.length = length
