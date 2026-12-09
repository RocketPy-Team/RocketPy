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
    Deployable.radius : float or None
        Its largest radius, in meters, if given.
    Deployable.free_rocket : Rocket or None
        The Rocket it flies as after it is ejected.
    Deployable.ejection : Event or None
        When it is ejected. None for a deployable that is never released.
    Deployable.separation_delta_v : float
        Speed, in m/s, at which it and the vehicle push apart when it is
        ejected.
    Deployable.stage : Stage
        The stage that carries it, once it is part of a MultiStageRocket.
    Deployable.surfaces : list
        The surfaces added with :meth:`add_surface`.
    """

    def __init__(
        self,
        name,
        mass,
        inertia,
        position,
        radius=None,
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
        radius : float, optional
            The deployable's largest radius, in meters. Needed only with
            :meth:`add_surface`. Default None.
        free_rocket : Rocket, PointMassRocket, optional
            How the deployable flies once ejected: a complete Rocket, with
            its own aerodynamic surfaces and parachutes. If it has a motor,
            as a kick stage does, the motor ignites at the ejection.
            Required for a deployable that is ejected; not needed for one
            that is never released. Cannot be combined with
            :meth:`add_surface`. Default None.
        ejection : Event, optional
            When the deployable is ejected. Use one of the ready-made
            Events, such as ``at_apogee()`` or ``at_altitude(3000)``, or any
            other rocketpy Event. If the Event has a callback, it runs at
            the moment of the ejection. Default None: the deployable is
            never released and stays aboard as mass.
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
        self.radius = radius
        self.free_rocket = free_rocket
        if ejection is not None and not isinstance(ejection, Event):
            raise TypeError(
                f"Deployable '{name}': ejection must be a rocketpy Event or None, "
                f"got {ejection!r}. For an ejection at apogee, use at_apogee()."
            )
        self.ejection = ejection
        self.stage = stage
        self.surfaces = []

    def add_surface(self, surface, position):
        """Add an aerodynamic surface for the deployable's flight after
        ejection, as an alternative to giving a ``free_rocket``.

        Mission cannot fly a deployable defined this way yet: it raises
        NotImplementedError when one is ejected. Use ``free_rocket`` for
        now.

        Parameters
        ----------
        surface : AeroSurface
            The aerodynamic surface to add.
        position : float
            Position of the surface in the deployable's own coordinate
            system, in meters.

        Returns
        -------
        None
        """
        if self.free_rocket is not None:
            raise ValueError(
                "add_surface is mutually exclusive with free_rocket; "
                "a free_rocket was already provided for this deployable."
            )
        if self.radius is None:
            raise ValueError("add_surface requires radius to be set on the deployable.")
        self.surfaces.append((surface, position))
