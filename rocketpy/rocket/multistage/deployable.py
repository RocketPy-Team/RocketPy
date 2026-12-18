"""A payload the vehicle carries and may release in flight."""

import math

from rocketpy.rocket.multistage.separable_body import SeparableBody
from rocketpy.simulation.events import Event


class Deployable(SeparableBody):
    """A payload carried inside one of the vehicle's stages, which may be
    released (ejected) in flight and then fly on by itself.

    While aboard, a deployable is only mass and inertia at a point inside
    the stage that carries it: it has no aerodynamics of its own and no
    parachutes. Once ejected, it flies as its ``free_rocket``, a complete
    Rocket with its own surfaces, parachutes and, for a kick stage, motor.

    Attributes
    ----------
    Deployable.name : str
        Name of the deployable. Mission's results are grouped by it.
    Deployable.mass : float
        Mass carried aboard, in kg.
    Deployable.inertia : tuple of float
        Inertia (I11, I22, I33) about its own center of mass, in kg*m^2.
    Deployable.position : float
        Position of its center of mass in the carrying stage's coordinate
        system, in meters.
    Deployable.free_rocket : Rocket or None
        The Rocket it flies as after it is ejected.
    Deployable.ejection : Event or None
        When it is ejected. None for a deployable that is never released.
    Deployable.separation_delta_v : float
        Speed, in m/s, at which it and the vehicle push apart when it is
        ejected.
    Deployable.stage : Stage
        The stage that carries it, once it is part of a MultiStageRocket.
    """

    def __init__(
        self,
        name,
        mass,
        inertia,
        position,
        free_rocket=None,
        ejection=None,
        separation_delta_v=0.0,
        stage=None,
    ):
        """Initialize a deployable from its mass, its position in the
        carrying stage and, if it is released, how it flies afterwards.

        Parameters
        ----------
        name : str
            Name of the deployable, e.g. "payload". Each stage and payload
            of a vehicle needs its own name, since Mission's results are
            grouped by it.
        mass : float
            Mass carried aboard, in kg. When a ``free_rocket`` is given, its
            total mass must equal this.
        inertia : tuple of float
            Inertia (I11, I22, I33) about the deployable's own center of
            mass, in kg*m^2, where I33 is about the vehicle's axis.
        position : float
            Position of the deployable's center of mass in the coordinate
            system of the stage that carries it, in meters.
        free_rocket : Rocket, PointMassRocket, optional
            How the deployable flies once ejected: a complete Rocket, with
            its own aerodynamic surfaces and parachutes. If it has a motor,
            as a kick stage does, the motor ignites at the ejection.
            Required for a deployable that is ejected; not needed for one
            that is never released. Default None.
        ejection : Event, optional
            When the deployable is ejected. Use one of the ready-made
            Events, such as ``at_apogee()`` or ``at_altitude(3000)``, or any
            other rocketpy Event. If the Event has a callback, it runs at
            the moment of the ejection. If the Event never fires, the
            deployable lands aboard, and Mission warns. Default None: the
            deployable is never released and stays aboard as mass.
        separation_delta_v : float, optional
            Speed, in m/s, at which the deployable and the vehicle push
            apart at the ejection, along the vehicle's axis. It is shared
            between the two so that momentum is conserved: the lighter part
            gets the larger share. Default 0, an ejection with no push.
        stage : str or Stage, optional
            The stage that carries the deployable, by name or as the Stage
            itself. Default None: the top stage.

        Returns
        -------
        None
        """
        super().__init__(name=name, separation_delta_v=separation_delta_v)
        if not mass > 0 or not math.isfinite(mass):
            raise ValueError(
                f"Deployable '{name}': mass must be a positive number, got {mass!r}."
            )
        if not math.isfinite(position):
            raise ValueError(
                f"Deployable '{name}': position must be a finite number, got "
                f"{position!r}."
            )
        if free_rocket is not None:
            free_mass = free_rocket.total_mass(0)
            if not math.isclose(free_mass, mass, rel_tol=1e-6, abs_tol=1e-9):
                raise ValueError(
                    f"Deployable '{name}': its free_rocket weighs {free_mass!r} kg "
                    f"but its mass is {mass!r} kg. The vehicle carries mass and "
                    "the deployable flies on as free_rocket, so they must match."
                )
        self.mass = mass
        self.inertia = inertia
        self.position = position
        self.free_rocket = free_rocket
        if ejection is not None and not isinstance(ejection, Event):
            raise TypeError(
                f"Deployable '{name}': ejection must be a rocketpy Event or None, "
                f"got {ejection!r}. For an ejection at apogee, use at_apogee()."
            )
        if ejection is not None and free_rocket is None:
            raise ValueError(
                f"Deployable '{name}': it is ejected, so it needs a free_rocket "
                "to fly as afterwards."
            )
        self.ejection = ejection
        self.stage = stage
