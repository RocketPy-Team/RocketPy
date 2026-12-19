import numpy as np

from rocketpy.mathutils.function import Function
from rocketpy.plots.aero_surface_plots import _TailPlots
from rocketpy.prints.aero_surface_prints import _TailPrints

from ._barrowman_surface import _BarrowmanSurface


class Tail(_BarrowmanSurface):
    """Class that defines a tail. Currently only accepts conical tails.

    Note
    ----
    Local coordinate system:
        - Z axis along the longitudinal axis of symmetry, positive downwards (top -> bottom).
        - Origin located at top of the tail (generally the portion closest to the rocket's nose).

    Attributes
    ----------
    Tail.top_radius : int, float
        Radius of the top of the tail. The top radius is defined as the radius
        of the transversal section that is closest to the rocket's nose.
    Tail.bottom_radius : int, float
        Radius of the bottom of the tail.
    Tail.length : int, float
        Length of the tail. The length is defined as the distance between the
        top and bottom of the tail. The length is measured along the rocket's
        longitudinal axis. Has the unit of meters.
    Tail.rocket_radius: int, float
        The reference rocket radius used for lift coefficient normalization in
        meters.
    Tail.name : str
        Name of the tail. Default is 'Tail'.
    Tail.cpx : int, float
        x local coordinate of the center of pressure of the tail.
    Tail.cpy : int, float
        y local coordinate of the center of pressure of the tail.
    Tail.cpz : int, float
        z local coordinate of the center of pressure of the tail.
    Tail.cp : tuple
        Tuple containing the coordinates of the center of pressure of the tail.
    Tail.cN : AeroCoefficient
        Normal force coefficient, the force in the pitch plane.
    Tail.cY : AeroCoefficient
        Side force coefficient, the force in the yaw plane.
    Tail.cA : AeroCoefficient
        Axial force coefficient, the force along the rocket's axis.
    Tail.cm : AeroCoefficient
        Pitching moment coefficient.
    Tail.cn : AeroCoefficient
        Yawing moment coefficient.
    Tail.cl : AeroCoefficient
        Roll moment coefficient. Always zero for a tail.
    Tail.cL : Function
        Lift coefficient, the force perpendicular to the airflow.
    Tail.cD : Function
        Drag coefficient, the force along the airflow.
    Tail.cQ : Function
        Crosswind coefficient, the side force relative to the airflow.
    Tail.cN_alpha : AeroCoefficient
        Slope of ``cN`` with the angle of attack, as a function of Mach.
        Has units of 1/rad.
    Tail.cY_beta : AeroCoefficient
        Slope of ``cY`` with the sideslip angle, as a function of Mach.
        Has units of 1/rad.
    Tail.cm_alpha : AeroCoefficient
        Slope of ``cm`` with the angle of attack, as a function of Mach.
        Has units of 1/rad.
    Tail.cn_beta : AeroCoefficient
        Slope of ``cn`` with the sideslip angle, as a function of Mach.
        Has units of 1/rad.
    Tail.clalpha : float
        Normal-force coefficient slope. Has the unit of 1/rad.
    Tail.slant_length : float
        Slant length of the tail. The slant length is defined as the distance
        between the top and bottom of the tail. The slant length is measured
        along the tail's slant axis. Has the unit of meters.
    Tail.surface_area : float
        Surface area of the tail. Has the unit of meters squared.
    """

    def __init__(self, top_radius, bottom_radius, length, rocket_radius, name="Tail"):
        """Initializes the tail object by computing and storing the most
        important values.

        Parameters
        ----------
        top_radius : int, float
            Radius of the top of the tail. The top radius is defined as the
            radius of the transversal section that is closest to the rocket's
            nose.
        bottom_radius : int, float
            Radius of the bottom of the tail.
        length : int, float
            Length of the tail.
        rocket_radius : int, float
            The reference rocket radius used for lift coefficient normalization.
        name : str
            Name of the tail. Default is 'Tail'.

        Returns
        -------
        None
        """
        self.name = name
        self.reference_area = np.pi * rocket_radius**2
        self.reference_length = 2 * rocket_radius

        self._top_radius = top_radius
        self._bottom_radius = bottom_radius
        self._length = length
        self._rocket_radius = rocket_radius

        self.evaluate_geometrical_parameters()
        self.evaluate_lift_coefficient()
        self.evaluate_center_of_pressure()
        self.evaluate_body_lift_geometry()

        # Translate the Barrowman geometry (clalpha, cpz) into generic-surface
        # coefficients.
        super().__init__(
            reference_area=self.reference_area,
            reference_length=self.reference_length,
            coefficients={},
            center_of_pressure=(self.cpx, self.cpy, self.cpz),
            name=name,
        )

        self.plots = _TailPlots(self)
        self.prints = _TailPrints(self)

    @property
    def top_radius(self):
        return self._top_radius

    @top_radius.setter
    def top_radius(self, value):
        self._top_radius = value
        self.evaluate_geometrical_parameters()
        self.evaluate_lift_coefficient()
        self.evaluate_center_of_pressure()
        self.evaluate_body_lift_geometry()
        self._geometry_changed()

    @property
    def bottom_radius(self):
        return self._bottom_radius

    @bottom_radius.setter
    def bottom_radius(self, value):
        self._bottom_radius = value
        self.evaluate_geometrical_parameters()
        self.evaluate_lift_coefficient()
        self.evaluate_center_of_pressure()
        self.evaluate_body_lift_geometry()
        self._geometry_changed()

    @property
    def length(self):
        return self._length

    @length.setter
    def length(self, value):
        self._length = value
        self.evaluate_geometrical_parameters()
        self.evaluate_center_of_pressure()
        self.evaluate_body_lift_geometry()
        self._geometry_changed()

    @property
    def rocket_radius(self):
        return self._rocket_radius

    @rocket_radius.setter
    def rocket_radius(self, value):
        self._rocket_radius = value
        self.reference_area = np.pi * value**2
        self.reference_length = 2 * value
        self.evaluate_lift_coefficient()
        self._geometry_changed()

    def evaluate_geometrical_parameters(self):
        """Calculates and saves tail's slant length and surface area.

        Returns
        -------
        None
        """
        self.slant_length = np.sqrt(
            (self.length) ** 2 + (self.top_radius - self.bottom_radius) ** 2
        )
        self.surface_area = (
            np.pi * self.slant_length * (self.top_radius + self.bottom_radius)
        )
        self.evaluate_shape()

    def evaluate_shape(self):
        # Assuming the tail is a cone, calculate the shape vector
        self.shape_vec = [
            np.array([0, self.length]),
            np.array([self.top_radius, self.bottom_radius]),
        ]

    def evaluate_body_lift_geometry(self):
        """Compute the planform (side-projection) geometry used by the Galejs
        body-lift term of ``_BarrowmanSurface.compute_forces_and_moments``.

        The tail is a conical frustum, so its planform is a trapezoid with
        parallel sides ``2 * top_radius`` and ``2 * bottom_radius``. The
        centroid is measured from the top of the tail, in the same convention
        as ``cpz``. The slender-body CP required by the CP blend is stored as
        well.

        Returns
        -------
        None
        """
        self._planform_area = (self.top_radius + self.bottom_radius) * self.length
        self._planform_centroid = (
            self.length
            / 3
            * (self.top_radius + 2 * self.bottom_radius)
            / (self.top_radius + self.bottom_radius)
        )
        self._cp_slender = self.cpz

    def evaluate_lift_coefficient(self):
        """Calculates and returns tail's lift coefficient.
        The lift coefficient is saved and returned. This function
        also calculates and saves its lift coefficient derivative.

        Returns
        -------
        None
        """
        # Calculate clalpha
        self.clalpha = Function(
            lambda mach: (
                2
                * (
                    (self.bottom_radius / self.rocket_radius) ** 2
                    - (self.top_radius / self.rocket_radius) ** 2
                )
            ),
            "Mach",
            f"Normal-force coefficient derivative for {self.name}",
        )

    def evaluate_center_of_pressure(self):
        """Calculates and returns the center of pressure of the tail in local
        coordinates. The center of pressure position is saved and stored as a
        tuple.

        Returns
        -------
        None
        """
        # Calculate cp position in local coordinates
        r = self.top_radius / self.bottom_radius
        cpz = (self.length / 3) * (1 + (1 - r) / (1 - r**2))

        # Store values as class attributes
        self._set_center_of_pressure((0, 0, cpz))

    def info(self):
        self.prints.geometry()
        self.prints.lift()

    def all_info(self):
        self.prints.all()
        self.plots.all()

    def to_dict(self, include_outputs=False, **kwargs):
        data = {
            "top_radius": self._top_radius,
            "bottom_radius": self._bottom_radius,
            "length": self._length,
            "rocket_radius": self._rocket_radius,
            "name": self.name,
        }

        if include_outputs:
            clalpha = self.clalpha
            if kwargs.get("discretize", False):
                clalpha = clalpha.set_discrete(0, 4, 50, mutate_self=False)

            data.update(
                {
                    "cp": self.cp,
                    "clalpha": clalpha,
                    "slant_length": self.slant_length,
                    "surface_area": self.surface_area,
                }
            )

        return data

    @classmethod
    def from_dict(cls, data):
        return cls(
            top_radius=data["top_radius"],
            bottom_radius=data["bottom_radius"],
            length=data["length"],
            rocket_radius=data["rocket_radius"],
            name=data["name"],
        )
