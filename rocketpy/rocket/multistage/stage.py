"""One stage of a multistage rocket."""

import math
from copy import copy
from numbers import Real

from rocketpy.rocket.multistage.separable_body import SeparableBody
from rocketpy.rocket.rocket import Rocket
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
        The stage as part of the stack.
    Stage.position : float
        Position of the origin of the stage's own coordinate system in the
        vehicle's, in meters.
    Stage.free_rocket : Rocket or None
        The stage flying alone, if it flies differently from ``rocket``
        then.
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
        free_rocket=None,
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
            aerodynamic surfaces and its parachutes. While stacked with
            other stages, the vehicle's aerodynamics are the sum of every
            stage's surfaces and drag. Its parachutes can only open once
            the stage flies alone. Without a ``free_rocket``, the stage also
            flies alone as this Rocket.
        position : int, float, optional
            Where the origin of the stage's own coordinate system sits along
            the vehicle, in meters, in the coordinate system of the vehicle:
            the same kind of number ``Rocket.add_motor`` or
            ``Rocket.add_nose`` take. Every stage must use the same
            ``coordinate_system_orientation``, which is also the vehicle's.
            For example, with every rocket's origin at its own tail and
            ``tail_to_nose``, a sustainer on a 1.5 m booster with a 0.1 m
            adapter between them has ``position=1.6``. Default 0: the stage's
            coordinate system is the vehicle's, so its rocket already places
            its parts where they sit in the full vehicle.
        separation : Event, optional
            When this stage separates from the stages above it. Use one of
            the ready-made Events, such as ``after_burnout(0.5)`` (half a
            second after this stage's motor burns out) or
            ``at_altitude(3000)``, or any other rocketpy Event. If the Event
            has a callback, it runs at the moment of the separation. If the
            Event never fires, the stage stays attached until the vehicle
            lands, and Mission warns. Default None: the stage never
            separates, which is what the top stage needs.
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
            with no thrust. If the Event never fires, the stage lands
            unlit, and Mission warns. Cannot be used on the first stage,
            which ignites at liftoff. Default None: the stage ignites
            ``ignition_delay`` seconds after the stage below separates.
        ignition_delay : float, optional
            Seconds between the separation of the stage below and this
            stage's ignition. Used only when ``ignition`` is None; must not
            be negative. Default 0, ignition at the separation.
        free_rocket : Rocket, optional
            The stage when it is the only stage flying: after the stage
            below separates, when the stages above have separated from it,
            or from the pad for a single-stage vehicle. Use it when the
            stage's aerodynamics differ between stacked and alone, for
            example a booster whose ``rocket`` has only its fins and body,
            since the stage above covers its top, while its ``free_rocket``
            also has the drag of its open top, or a full-body model of the
            stage alone. It is the same stage, so it must be the same class
            as ``rocket``, with the same mass, center of mass, inertia,
            motor and ``coordinate_system_orientation``; its aerodynamic
            surfaces, drag, parachutes and rail buttons may differ. For a
            single-stage vehicle, the vehicle's ``stack_power_off_drag`` and
            ``stack_power_on_drag``, if given, still replace its drag.
            Default None: the stage flies alone as ``rocket``.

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
        if not isinstance(position, Real) or not math.isfinite(position):
            raise ValueError(
                f"Stage '{name}': position must be a finite number, got {position!r}."
            )
        self.position = position
        _check_free_rocket(name, rocket, free_rocket)
        self.free_rocket = free_rocket
        # Set by Mission on its own copy of a stage that ignites later than
        # its motor's own t=0: the motor, time-shifted to mission time, and
        # the mission time of its ignition.
        self._shifted_motor = None
        self._ignition_time = 0.0

    @property
    def _motor(self):
        """The motor this stage fires with in a mission: its rocket's, or
        the time-shifted copy Mission gave it."""
        return (
            self._shifted_motor
            if self._shifted_motor is not None
            else (self.rocket.motor)
        )

    def _flying_alone(self):
        """This stage as it flies when it is the only stage flying: its
        free_rocket in place of its rocket, if it has one."""
        if self.free_rocket is None:
            return self
        alone = copy(self)
        alone.rocket = self.free_rocket
        alone.free_rocket = None
        return alone


def _check_free_rocket(name, rocket, free_rocket):
    """Raise unless ``free_rocket`` describes the same stage as ``rocket``:
    the same class, mass, center of mass, inertia, motor and
    orientation."""
    if free_rocket is None:
        return
    if not isinstance(free_rocket, Rocket):
        raise TypeError(
            f"Stage '{name}': free_rocket must be a Rocket or None, got "
            f"{free_rocket!r}."
        )

    def differ(first, second):
        return not math.isclose(first, second, rel_tol=1e-6, abs_tol=1e-9)

    def differ_all(pairs):
        return any(differ(first, second) for first, second in pairs)

    rocket_motor, free_motor = rocket.motor, free_rocket.motor
    mismatch = None
    if type(free_rocket) is not type(rocket):
        mismatch = "class"
    elif free_rocket.coordinate_system_orientation != (
        rocket.coordinate_system_orientation
    ):
        mismatch = "coordinate_system_orientation"
    elif differ(free_rocket.total_mass(0), rocket.total_mass(0)):
        mismatch = "mass"
    elif differ_all(
        [
            (
                free_rocket.center_of_dry_mass_position,
                rocket.center_of_dry_mass_position,
            ),
            (free_rocket.center_of_mass(0), rocket.center_of_mass(0)),
        ]
    ):
        mismatch = "center of mass"
    elif differ_all(
        (getattr(free_rocket, axis), getattr(rocket, axis))
        for axis in ("dry_I_11", "dry_I_22", "dry_I_33")
    ):
        mismatch = "inertia"
    elif differ_all(
        (getattr(free_motor, attribute), getattr(rocket_motor, attribute))
        for attribute in ("burn_start_time", "burn_out_time", "total_impulse")
    ):
        mismatch = "motor"
    if mismatch is not None:
        raise ValueError(
            f"Stage '{name}': its free_rocket has a different {mismatch} from "
            "its rocket. The free_rocket is the same stage flying alone, so "
            "only its aerodynamics, parachutes and rail buttons may differ."
        )
