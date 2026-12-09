"""An inert body the vehicle carries and ejects in flight."""

import math

from rocketpy.rocket.multistage.separable_body import SeparableBody
from rocketpy.simulation.events import Event


class Deployable(SeparableBody):
    """An inert body carried by the vehicle and ejected in flight.

    No aerodynamic identity while attached: contributes only mass and
    inertia at a position inside the carrying stage.

    Free-flight aerodynamics come from one of two sources, mutually
    exclusive:
    - ``free_rocket``: a fully built Rocket or PointMassRocket (full
      control);
    - surfaces added with ``add_surface()``: Mission assembles the
      free-flight Rocket from the deployable's mass, inertia, radius and
      the added surfaces.

    Parameters
    ----------
    name : str
        Unique body name; used to group Mission results.
    mass : float
        Carried mass in kg.
    inertia : tuple of float
        Inertia (I11, I22, I33) about the deployable's own center of
        mass, in kg*m^2.
    position : float
        Position of the deployable's center of mass in the carrying
        stage's rocket coordinate system, in meters.
    radius : float, optional
        The deployable's largest radius in meters. Required only when
        defining its free-flight aerodynamics via add_surface().
    free_rocket : Rocket, PointMassRocket, optional
        Free-flight configuration after ejection. Mutually exclusive
        with add_surface(). If it has a motor, as a kick stage does, the
        motor ignites at the ejection and runs on its own clock from
        there. Not needed for a deployable that is never released.
    ejection : rocketpy.Event, optional
        When the deployable is released. Any Event works; the ready-made ones
        in this package fire exactly, e.g. ``at_apogee()`` or
        ``at_altitude(3000)``. The Event's callback runs at the ejection.
        None: the deployable is never released.
    separation_delta_v : float, optional
        See SeparableBody.
    stage : str or Stage, optional
        The stage that carries the deployable, by name or as the Stage
        itself. Default None: the top stage.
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
        """Add an aerodynamic surface to the deployable's free flight.

        Takes effect only after ejection; while attached the deployable
        still contributes only mass and inertia. ``position`` is in the
        deployable's own coordinate system, in meters. Requires
        ``radius`` to be set and is mutually exclusive with
        ``free_rocket``.
        """
        if self.free_rocket is not None:
            raise ValueError(
                "add_surface is mutually exclusive with free_rocket; "
                "a free_rocket was already provided for this deployable."
            )
        if self.radius is None:
            raise ValueError("add_surface requires radius to be set on the deployable.")
        self.surfaces.append((surface, position))
