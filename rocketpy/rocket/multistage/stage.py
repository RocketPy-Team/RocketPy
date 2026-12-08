"""One stage of a multistage rocket."""

from rocketpy.rocket.multistage.separable_body import SeparableBody
from rocketpy.simulation.events import Event


class Stage(SeparableBody):
    """One stage of a multistage rocket.

    Wraps a fully built single-stage ``Rocket`` describing this stage flying
    by itself: structure, motor, aerodynamic surfaces and parachutes.

    Parameters
    ----------
    name : str
        Stage name, e.g. "booster", "sustainer".
    rocket : Rocket
        This stage flying by itself, motor attached.
    separation : rocketpy.Event, optional
        When this stage (and everything below it) is jettisoned from the
        stages above. Top stage: None. Any Event works; the ready-made ones
        in this package fire exactly, e.g. ``after_burnout(0.5)`` or
        ``at_altitude(3000)``. The Event's callback runs at the separation.
    separation_delta_v : float, optional
        See SeparableBody.
    ignition : rocketpy.Event, optional
        When this stage's motor ignites, for a stage that coasts unlit after
        the stage below separates. Until the Event fires the stage flies as
        inert cargo at its full mass, with no thrust; then its motor starts
        from its own t=0. E.g. ``at_time(12)`` or ``at_apogee()``. Not for
        the bottom stage, which ignites at liftoff. Default None: ignite
        ``ignition_delay`` seconds after the separation.
    ignition_delay : float, optional
        Time between the separation of the stage below and this stage's
        motor ignition, in seconds, when ``ignition`` is None. Default 0.
    length : float, optional
        Total axial length of this stage, used only when stacking with
        ``interstage_lengths`` and the stage's own aerodynamic surfaces
        don't already mark both ends of its extent (see
        :func:`~rocketpy.rocket.multistage.axial_extent` and
        :meth:`MultiStageRocket._stage_extent`). When the stage has a
        NoseCone but no Tail/Fins, ``length`` extends aft from the nose
        tip; when it has a Tail/Fins but no NoseCone, it extends toward
        the nose from the aft-most surface; only when the stage has no
        surfaces at all does it fall back to treating the stage's own
        coordinate origin (position 0) as its bottom.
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

    @property
    def burn_out_time(self):
        """Burn out time of this stage's motor in the motor's own time."""
        return self.rocket.motor.burn_out_time

    @property
    def dry_mass(self):
        """Stage dry mass (structure + motor dry mass), in kg."""
        return self.rocket.dry_mass
