"""A payload the vehicle carries and may release in flight."""

import math
from numbers import Real

from rocketpy.rocket.rocket import Rocket
from rocketpy.simulation.events import Event


class Deployable:
    """A payload carried inside one of the vehicle's stages, which may be
    released (ejected) in flight and then fly on by itself.

    A deployable is described by its own Rocket, which gives both its mass
    while it is aboard and how it flies once ejected. While aboard, it is
    only mass and inertia inside the stage that carries it: its surfaces,
    parachutes and anything else on its Rocket act only once it flies free.
    A payload that never flies on its own can be a ``PointMassRocket``.

    Attributes
    ----------
    Deployable.name : str
        Name of the deployable. Mission's results are grouped by it.
    Deployable.rocket : Rocket
        The deployable as a complete Rocket.
    Deployable.position : float
        Position of the origin of its Rocket's coordinate system in the
        carrying stage's coordinate system, in meters.
    Deployable.ejection : Event or None
        When it is ejected. None for a deployable that is never released.
    Deployable.ejection_delta_v : float
        Speed, in m/s, at which it and the vehicle push apart when it is
        ejected. Positive pushes the deployable toward the nose.
    Deployable.stage : Stage or str or None
        The stage that carries it: as given, then the Stage itself once it
        is part of a MultiStageRocket.
    """

    def __init__(
        self,
        name,
        rocket,
        position,
        ejection=None,
        ejection_delta_v=0.0,
        stage=None,
    ):
        """Initialize a deployable from its Rocket and where it sits in the
        stage that carries it.

        Parameters
        ----------
        name : str
            Name of the deployable, e.g. "payload". Each stage and payload
            of a vehicle needs its own name, since Mission's results are
            grouped by it.
        rocket : Rocket, PointMassRocket
            The deployable as a complete Rocket. Its total mass and its
            inertia about its center of mass, both at its own t=0, are what
            the vehicle carries while it is aboard. Once ejected, it flies as
            this Rocket, with its own aerodynamic surfaces and parachutes;
            if it has a motor, as a kick stage does, the motor ignites at the
            ejection. It must use the same ``coordinate_system_orientation``
            as the stage that carries it.
        position : int, float
            Where the origin of the deployable's Rocket coordinate system
            sits in the coordinate system of the stage that carries it, in
            meters: the same kind of number ``Rocket.add_motor`` takes.
        ejection : Event, optional
            When the deployable is ejected. Use one of the ready-made
            Events, such as ``at_apogee()`` or ``at_altitude(3000)``, or any
            other rocketpy Event. If the Event has a callback, it runs at
            the moment of the ejection. If the Event never fires, the
            deployable lands aboard, and Mission warns. Default None: the
            deployable is never released and stays aboard as mass.
        ejection_delta_v : int, float, optional
            Speed, in m/s, at which the deployable and the vehicle push
            apart at the ejection, along the vehicle's axis. A positive value
            pushes the deployable toward the nose and the vehicle toward its
            tail, as for a payload leaving through the nose; a payload that
            leaves through the tail needs a negative value. It is shared
            between the two so that momentum is conserved: the lighter part
            gets the larger share. Default 0, an ejection with no push.
        stage : str or Stage, optional
            The stage that carries the deployable, by name or as the Stage
            itself. Default None: the top stage.

        Returns
        -------
        None
        """
        if not isinstance(rocket, Rocket):
            raise TypeError(
                f"Deployable '{name}': rocket must be a Rocket or a "
                f"PointMassRocket, got {rocket!r}."
            )
        mass = rocket.total_mass(0)
        if not mass > 0 or not math.isfinite(mass):
            raise ValueError(
                f"Deployable '{name}': its rocket's mass must be a positive "
                f"number, got {mass!r}."
            )
        if not isinstance(position, Real) or not math.isfinite(position):
            raise ValueError(
                f"Deployable '{name}': position must be a finite number, got "
                f"{position!r}."
            )
        if ejection is not None and not isinstance(ejection, Event):
            raise TypeError(
                f"Deployable '{name}': ejection must be a rocketpy Event or None, "
                f"got {ejection!r}. For an ejection at apogee, use at_apogee()."
            )
        if not isinstance(ejection_delta_v, Real) or not math.isfinite(
            ejection_delta_v
        ):
            raise ValueError(
                f"Deployable '{name}': ejection_delta_v must be a finite number, "
                f"got {ejection_delta_v!r}."
            )
        self.name = name
        self.rocket = rocket
        self.position = position
        self.ejection = ejection
        self.ejection_delta_v = ejection_delta_v
        self.stage = stage
