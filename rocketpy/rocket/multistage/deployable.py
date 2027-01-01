"""A payload a rocket carries and may release in flight."""

import math
import warnings
from numbers import Real

from rocketpy.prints.deployable_prints import _DeployablePrints
from rocketpy.rocket.rocket import Rocket
from rocketpy.simulation.events import Event
from rocketpy.tools import from_hex_decode, to_hex_encode


class Deployable:
    """A payload carried aboard a rocket, which may be released (ejected) in
    flight and then fly on by itself.

    A deployable is described by its own Rocket, which gives both its mass
    while it is aboard and how it flies once ejected. It is put aboard the
    rocket that carries it with ``Rocket.add_deployable(deployable,
    position)``, as a motor or a sensor is. While aboard, it is only mass
    and inertia inside that rocket: its surfaces, parachutes and anything
    else on its Rocket act only once it flies free. A payload that never
    flies on its own can be a ``PointMassRocket``.

    Attributes
    ----------
    Deployable.name : str
        Name of the deployable. Mission's results are grouped by it.
    Deployable.rocket : Rocket
        The deployable as a complete Rocket.
    Deployable.ejection : Event or None
        When it is ejected. None for a deployable that is never released.
    Deployable.ejection_delta_v : float
        Speed, in m/s, at which it and the rocket carrying it push apart when
        it is ejected. Positive pushes the deployable toward the nose.
    """

    def __init__(self, name, rocket, ejection=None, ejection_delta_v=0.0):
        """Initialize a deployable from its Rocket and when it is released.

        Parameters
        ----------
        name : str
            Name of the deployable, e.g. "payload". Each stage and payload
            of a vehicle needs its own name, since Mission's results are
            grouped by it.
        rocket : Rocket, PointMassRocket
            The deployable as a complete Rocket. Its total mass and its
            inertia about its center of mass, both at its own t=0, are what
            the rocket carrying it holds while it is aboard. Once ejected, it
            flies as this Rocket, with its own aerodynamic surfaces and
            parachutes; if it has a motor, as a kick stage does, the motor
            ignites at the ejection.
        ejection : Event, optional
            When the deployable is ejected. Use one of the ready-made
            Events, such as ``Event.at_apogee()`` or
            ``Event.at_altitude_agl(3000)``, or any other rocketpy Event. If the
            Event has a callback, it runs at the moment of the ejection,
            once the Flight has ended there, with the context of that
            moment. What the callback asks of the Flight through
            ``context.commands``, writes to ``context.controls`` or
            ``context.outputs``, or records with ``context.record`` is not
            kept. An Event without a ``sampling_rate`` needs an
            ``exact_time_function`` to fire at the exact moment its
            condition is met. If the Event never fires, the deployable
            lands aboard, and Mission warns. Default None: the deployable
            is never released and stays aboard as mass.
        ejection_delta_v : int, float, optional
            Speed, in m/s, at which the deployable and the rocket carrying it
            push apart at the ejection, along the rocket's axis. A positive
            value pushes the deployable toward the nose and the rocket
            toward its tail, as for a payload leaving through the nose; a
            payload that leaves through the tail needs a negative value. It
            is shared between the two so that momentum is conserved: the
            lighter part gets the larger share. Default 0, an ejection with
            no push.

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
        if ejection is not None and not isinstance(ejection, Event):
            raise TypeError(
                f"Deployable '{name}': ejection must be a rocketpy Event or None, "
                f"got {ejection!r}. For an ejection at apogee, use "
                "Event.at_apogee()."
            )
        if (
            isinstance(ejection_delta_v, bool)
            or not isinstance(ejection_delta_v, Real)
            or not math.isfinite(ejection_delta_v)
        ):
            raise ValueError(
                f"Deployable '{name}': ejection_delta_v must be a finite number, "
                f"got {ejection_delta_v!r}."
            )
        self.name = name
        self.rocket = rocket
        self.ejection = ejection
        self.ejection_delta_v = ejection_delta_v

        self.prints = _DeployablePrints(self)

    def __repr__(self):
        return f"Deployable(name={self.name!r})"

    def info(self):
        """Prints out a summary of the data available about the Deployable.

        Returns
        -------
        None
        """
        self.prints.all()

    def all_info(self):
        """Prints out all data and graphs available about the Deployable. That
        is its own summary and then everything about its Rocket.

        Returns
        -------
        None
        """
        self.info()
        self.rocket.all_info()

    def to_dict(self, **kwargs):
        """Return the deployable as a dictionary, to save it with the rocket
        that carries it.

        The ejection Event is saved pickled, as a parachute's trigger
        function is, unless ``allow_pickle=False`` is given: it is then left
        out, with a warning, and the rebuilt deployable is never released.
        """
        ejection = self.ejection
        if ejection is not None:
            if kwargs.get("allow_pickle", True):
                ejection = to_hex_encode(ejection)
            else:
                warnings.warn(
                    f"Deployable {self.name!r}: its ejection Event is not saved "
                    "without allow_pickle, so the rebuilt deployable is never "
                    "released.",
                    UserWarning,
                    stacklevel=2,
                )
                ejection = None
        return {
            "name": self.name,
            "rocket": self.rocket,
            "ejection": ejection,
            "ejection_delta_v": self.ejection_delta_v,
        }

    @classmethod
    def from_dict(cls, data):
        """Rebuild a deployable saved with :meth:`to_dict`."""
        ejection = data.get("ejection")
        if ejection is not None:
            ejection = from_hex_decode(ejection)
        return cls(
            name=data["name"],
            rocket=data["rocket"],
            ejection=ejection,
            ejection_delta_v=data.get("ejection_delta_v", 0.0),
        )
