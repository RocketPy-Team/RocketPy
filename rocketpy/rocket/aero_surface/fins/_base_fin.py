import math
from abc import abstractmethod

import numpy as np

from rocketpy.mathutils.function import Function

from .._barrowman_surface import _BarrowmanSurface
from ..generic_surface import GenericSurface


class _BaseFin(_BarrowmanSurface):
    """
    Base class for fins, shared by both Fin and Fins classes.
    Inherits from :class:`_BarrowmanSurface`, translating the fin geometry into
    generic-surface coefficients.

    Handles shared initialization logic and common properties.
    """

    # GenericSurface.__init__ runs later, in _build_surface, once the fin shape
    # class has set up its geometry
    def __init__(  # pylint: disable=super-init-not-called
        self, name, rocket_radius, root_chord, span, airfoil=None, cant_angle=0
    ):
        """
        Initialize the base fin class.

        Parameters
        ----------
        name : str
            Name of the fin or fin set.
        rocket_radius : float
            Rocket radius in meters.
        root_chord : float
            Root chord of the fin in meters.
        span : float
            Span of the fin in meters.
        airfoil : tuple, optional
            Tuple containing airfoil data and unit ('degrees' or 'radians').
        cant_angle : float, optional
            Cant angle in degrees.
        """
        self.name = name
        self._rocket_radius = rocket_radius
        self._root_chord = root_chord
        self._span = span
        self._airfoil = airfoil
        self._cant_angle = cant_angle
        self._cant_angle_rad = math.radians(cant_angle)
        self.geometry = None

        self.reference_area = np.pi * rocket_radius**2
        self.reference_length = self.rocket_diameter

    def _update_reference_quantities(self):
        """Update quantities that depend on rocket radius."""
        self.reference_area = np.pi * self._rocket_radius**2
        self.reference_length = self.rocket_diameter

    def _evaluate_geometry(self):
        """Compute the fin's geometric and aerodynamic parameters.

        Each step uses the results of the one before it, so the order matters.
        """
        self.evaluate_geometrical_parameters()
        self.evaluate_center_of_pressure()
        self.evaluate_lift_coefficient()
        self.evaluate_roll_parameters()

    def _build_surface(self):
        """Compute the fin's parameters and set it up as an aerodynamic surface.

        Called once, at the end of the constructor of each fin class.
        """
        self._evaluate_geometry()
        GenericSurface.__init__(
            self,
            reference_area=self.reference_area,
            reference_length=self.reference_length,
            coefficients={},
            center_of_pressure=(self.cpx, self.cpy, self.cpz),
            name=self.name,
        )

    def _update_geometry_chain(self):
        """Recompute the fin after one of its dimensions changes.

        Called by the geometry setters once the fin is built. It also tells the
        rockets holding the fin that it changed.
        """
        self._evaluate_geometry()
        self._geometry_changed()

    def _bind_coefficients(self):
        """Rebuild the coefficients of a deep copy, the roll ones included."""
        self.evaluate_lift_coefficient()
        self.evaluate_roll_parameters()
        self._geometry_changed()

    def _cant_changed(self):
        """Update the fin after its cant angle changes.

        The coefficients read the cant angle each time they are evaluated, so
        nothing is recomputed here: only the rockets holding the fin are told
        that it changed. A controller may set the cant angle at every step of
        the simulation, so this must stay cheap. ``Fin`` overrides it to also
        turn its frame with the new cant angle.
        """
        self._version += 1

    @property
    def _roll_cant_angle_rad(self):
        """Cant angle, in radians, with the sign used by the roll coefficients
        ``cl_0`` and ``cl``.

        ``Fins`` overrides it to flip the sign.

        Returns
        -------
        float
            Cant angle in radians.
        """
        return self.cant_angle_rad

    @property
    def roll_parameters(self):
        """Roll forcing and roll damping coefficients of the fin, and its cant
        angle.

        The roll moment coefficient of a fin set is
        ``cl = -clf_delta * cant_angle + cld_omega * cos(cant_angle) * roll_rate``,
        where ``roll_rate`` is the reduced roll rate ``p * L / (2 * V)``. A
        positive cant angle therefore gives a negative roll moment. A single fin
        has no forcing term: its roll moment comes from the force acting at its
        center of pressure.

        Returns
        -------
        list
            ``[clf_delta, cld_omega, cant_angle_rad]``: the roll forcing and
            roll damping coefficients, both Functions of Mach for the fin at
            zero cant angle, and the cant angle in radians.
        """
        return [self._clf_delta, self._cld_omega, self.cant_angle_rad]

    @property
    def rocket_radius(self):
        """Rocket radius in meters.

        Returns
        -------
        float
            Rocket radius in meters.
        """
        return self._rocket_radius

    @rocket_radius.setter
    def rocket_radius(self, value):
        """Set rocket radius and update dependent properties.

        Parameters
        ----------
        value : float
            Rocket radius in meters.
        """
        self._rocket_radius = value
        self._update_reference_quantities()
        self._update_geometry_chain()

    @property
    def rocket_diameter(self):
        """Reference rocket diameter in meters."""
        return 2 * self._rocket_radius

    @rocket_diameter.setter
    def rocket_diameter(self, value):
        """Set reference rocket diameter in meters."""
        self.rocket_radius = value / 2

    @property
    def diameter(self):
        """Backward-compatible alias for :attr:`rocket_diameter`."""
        return self.rocket_diameter

    @diameter.setter
    def diameter(self, value):
        """Backward-compatible alias setter for :attr:`rocket_diameter`."""
        self.rocket_diameter = value

    @property
    def d(self):
        """Backward-compatible alias for :attr:`rocket_diameter`."""
        return self.rocket_diameter

    @d.setter
    def d(self, value):
        """Backward-compatible alias setter for :attr:`rocket_diameter`."""
        self.rocket_diameter = value

    @property
    def ref_area(self):
        """Backward-compatible alias for :attr:`reference_area`."""
        return self.reference_area

    @ref_area.setter
    def ref_area(self, value):
        """Backward-compatible alias setter for :attr:`reference_area`."""
        self.reference_area = value

    @property
    def root_chord(self):
        """Root chord length in meters.

        Returns
        -------
        float
            Root chord length in meters.
        """
        return self._root_chord

    @root_chord.setter
    def root_chord(self, value):
        """Set root chord and update dependent properties.

        Parameters
        ----------
        value : float
            Root chord length in meters.
        """
        self._root_chord = value
        self._update_geometry_chain()
        self.evaluate_shape()

    @property
    def span(self):
        """Fin span in meters.

        Returns
        -------
        float
            Fin span in meters.
        """
        return self._span

    @span.setter
    def span(self, value):
        """Set fin span and update dependent properties.

        Parameters
        ----------
        value : float
            Fin span in meters.
        """
        self._span = value
        self._update_geometry_chain()
        self.evaluate_shape()

    @property
    def cant_angle(self):
        """Cant angle in degrees.

        Returns
        -------
        float
            Cant angle in degrees.
        """
        return self._cant_angle

    @cant_angle.setter
    def cant_angle(self, value):
        """Set cant angle and update radian representation.

        Parameters
        ----------
        value : float
            Cant angle in degrees.
        """
        self._cant_angle = value
        self.cant_angle_rad = math.radians(value)

    @property
    def cant_angle_rad(self):
        """Cant angle in radians.

        Returns
        -------
        float
            Cant angle in radians.
        """
        return self._cant_angle_rad

    @cant_angle_rad.setter
    def cant_angle_rad(self, value):
        """Set cant angle in radians and update dependent properties.

        Parameters
        ----------
        value : float
            Cant angle in radians.
        """
        self._cant_angle_rad = value
        self._cant_changed()

    @property
    def airfoil(self):
        """Airfoil data for the fin.

        Returns
        -------
        tuple or None
            Tuple containing airfoil data and unit ('degrees' or 'radians'),
            or None if using planar fin.
        """
        return self._airfoil

    @airfoil.setter
    def airfoil(self, value):
        """Set airfoil data and update dependent properties.

        Parameters
        ----------
        value : tuple or None
            Tuple containing airfoil data and unit ('degrees' or 'radians'),
            or None for planar fin.
        """
        self._airfoil = value
        self._update_geometry_chain()

    def info(self):
        """Print fin geometry and lift information."""
        self.prints.geometry()
        self.prints.lift()

    def all_info(self):
        """Print all available fin information and show all fin plots."""
        self.prints.all()
        self.plots.all()

    def evaluate_single_fin_lift_coefficient(self):
        """Evaluate the lift coefficient derivative for a single fin.

        Computes the lift coefficient derivative (clalpha) considering the
        fin's geometry, airfoil characteristics (if provided), and Mach number
        effects using Prandtl-Glauert compressibility correction and
        Diederich's planform correlation.

        Sets the `clalpha_single_fin` attribute as a Function of Mach number.
        """
        if not self.airfoil:
            # Defines clalpha2D as 2*pi for planar fins
            clalpha2D_incompressible = 2 * np.pi
        else:
            if self.airfoil[1] not in ("degrees", "radians"):
                raise ValueError("Airfoil angle unit must be 'degrees' or 'radians'.")

            # Defines clalpha2D as the derivative of the lift coefficient curve
            # for the specific airfoil
            self.airfoil_cl = Function(
                self.airfoil[0],
                title="Airfoil lift coefficient",
                interpolation="linear",
            )

            # Differentiating at alpha = 0 to get cl_alpha
            clalpha2D_incompressible = self.airfoil_cl.differentiate(x=1e-3, dx=1e-3)

            # Convert to radians if needed
            if self.airfoil[1] == "degrees":
                clalpha2D_incompressible *= 180 / np.pi

        # Correcting for compressible flow (apply Prandtl-Glauert correction)
        clalpha2D = Function(lambda mach: clalpha2D_incompressible / self._beta(mach))

        # Diederich's Planform Correlation Parameter
        planform_correlation_parameter = (
            2 * np.pi * self.AR / (clalpha2D * np.cos(self.gamma_c))
        )

        # Normal-force coefficient derivative for a single fin
        def force_source(mach):
            return (
                clalpha2D(mach)
                * planform_correlation_parameter(mach)
                * (self.Af / self.reference_area)
                * np.cos(self.gamma_c)
            ) / (
                2
                + planform_correlation_parameter(mach)
                * np.sqrt(1 + (2 / planform_correlation_parameter(mach)) ** 2)
            )

        self.clalpha_single_fin = Function(
            force_source,
            "Mach",
            "Normal-force coefficient derivative for a single fin",
        )

    @abstractmethod
    def evaluate_lift_coefficient(self):
        """Evaluate the lift coefficient for the fin."""

    @abstractmethod
    def evaluate_roll_parameters(self):
        """Evaluate roll-related parameters for the fin."""

    @abstractmethod
    def evaluate_center_of_pressure(self):
        """Evaluate the center of pressure for the fin."""

    def evaluate_geometrical_parameters(self):
        """Evaluate geometric parameters of the fin.

        This method delegates to the configured geometry strategy.
        """
        geometry_data = self.geometry.evaluate_geometrical_parameters()
        for key, value in geometry_data.items():
            setattr(self, key, value)

    def evaluate_shape(self):
        """Evaluate the shape representation of the fin.

        This method delegates to the configured geometry strategy.
        """
        self.shape_vec = self.geometry.evaluate_shape()

    @abstractmethod
    def draw(self):
        """Draw or render the fin."""

    def to_dict(self, include_outputs=False, **kwargs):
        discretize = kwargs.get("discretize", False)
        airfoil = None
        if self.airfoil:
            # The curve is saved rather than the file it came from, so the saved
            # rocket loads anywhere. A table is kept as is: resampling it would
            # change the slope the lift is computed from.
            airfoil_cl = self.airfoil_cl
            if discretize and callable(airfoil_cl.source):
                limit = np.pi / 6 if self.airfoil[1] == "radians" else 30
                airfoil_cl = airfoil_cl.set_discrete(
                    -limit, limit, 50, mutate_self=False
                )
            airfoil = (airfoil_cl, self.airfoil[1])
        data = {
            "root_chord": self.root_chord,
            "span": self.span,
            "rocket_radius": self.rocket_radius,
            "cant_angle": self.cant_angle,
            "airfoil": airfoil,
            "name": self.name,
        }
        if include_outputs:
            clalpha = self.clalpha
            if discretize:
                clalpha = clalpha.set_discrete(0, 4, 50, mutate_self=False)
            data.update(
                {
                    "cp": self.cp,
                    "clalpha": clalpha,
                    "roll_parameters": self.roll_parameters,
                    "rocket_diameter": self.rocket_diameter,
                    "diameter": self.rocket_diameter,
                    "d": self.rocket_diameter,
                    "reference_area": self.reference_area,
                    "ref_area": self.reference_area,
                }
            )
        return data
