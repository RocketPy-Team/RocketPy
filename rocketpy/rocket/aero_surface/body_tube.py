import numpy as np

from rocketpy.mathutils.function import Function
from rocketpy.plots.aero_surface_plots import _BodyTubePlots
from rocketpy.prints.aero_surface_prints import _BodyTubePrints

from ._barrowman_surface import _BarrowmanSurface


class BodyTube(_BarrowmanSurface):
    """Class that defines a body tube: a section of the rocket's body with a
    constant diameter.

    A tube has no Barrowman normal force. Its force is the body lift: the drag
    of the air that crosses the tube sideways when the rocket flies at an angle
    of attack. It grows with the square of the sine of that angle, so it is
    negligible at small angles and comparable to the force of the fins at 15
    to 20 degrees. It also resists the rotation of the rocket.

    Adding a body tube to a rocket is what turns the body lift on, for the
    tube and for the rocket's nose cones and tails. See
    :meth:`rocketpy.Rocket.add_body_tube`.

    Note
    ----
    Local coordinate system:
        - Z axis along the longitudinal axis of symmetry, positive downwards (top -> bottom).
        - Origin located at top of the tube (the end closest to the rocket's nose).

    Attributes
    ----------
    BodyTube.length : int, float
        Length of the tube, in meters, measured along the rocket's axis.
    BodyTube.radius : int, float
        Outer radius of the tube, in meters.
    BodyTube.rocket_radius : int, float
        The reference rocket radius used to normalize the coefficients, in
        meters.
    BodyTube.name : str
        Name of the tube. Default is 'Body Tube'.
    BodyTube.planform_area : float
        Area of the tube seen from the side, ``2 * radius * length``, in
        square meters.
    BodyTube.planform_centroid : float
        Distance from the top of the tube to the centroid of its side-view
        area, ``length / 2``, in meters.
    BodyTube.surface_area : float
        Area of the outer surface of the tube, in square meters.
    BodyTube.cpx : int, float
        x local coordinate of the point the tube's force is applied at.
    BodyTube.cpy : int, float
        y local coordinate of the point the tube's force is applied at.
    BodyTube.cpz : int, float
        z local coordinate of the point the tube's force is applied at: the
        middle of the tube.
    BodyTube.cp : tuple
        Tuple containing the coordinates of that point.
    BodyTube.clalpha : Function
        Barrowman normal-force coefficient slope, as a function of Mach. Zero
        for a tube. Has the unit of 1/rad.
    BodyTube.cN : AeroCoefficient
        Normal force coefficient, the force in the pitch plane.
    BodyTube.cY : AeroCoefficient
        Side force coefficient, the force in the yaw plane.
    BodyTube.cA : AeroCoefficient
        Axial force coefficient, the force along the rocket's axis. Always
        zero: the drag of the body is in the rocket's drag curves.
    BodyTube.cm : AeroCoefficient
        Pitching moment coefficient, about the middle of the tube.
    BodyTube.cn : AeroCoefficient
        Yawing moment coefficient, about the middle of the tube.
    BodyTube.cl : AeroCoefficient
        Roll moment coefficient. Always zero for a tube.
    BodyTube.cL : Function
        Lift coefficient, the force perpendicular to the airflow.
    BodyTube.cD : Function
        Drag coefficient, the force along the airflow.
    BodyTube.cQ : Function
        Crosswind coefficient, the side force relative to the airflow.
    BodyTube.cN_alpha : AeroCoefficient
        Slope of ``cN`` with the angle of attack at zero angle, as a function
        of Mach. Zero for a tube. Has units of 1/rad.
    BodyTube.cY_beta : AeroCoefficient
        Slope of ``cY`` with the sideslip angle at zero angle, as a function
        of Mach. Zero for a tube. Has units of 1/rad.
    """

    # The force of a tube is summed along its length, where the sideways air
    # speed changes when the rocket rotates
    _body_lift_along_length = True

    def __init__(self, length, radius, rocket_radius=None, name="Body Tube"):
        """Initializes the body tube object by computing and storing the most
        important values.

        Parameters
        ----------
        length : int, float
            Length of the tube, in meters, measured along the rocket's axis.
            Must be positive.
        radius : int, float
            Outer radius of the tube, in meters. Must be positive.
        rocket_radius : int, float, optional
            The reference rocket radius used to normalize the coefficients, in
            meters. Default is ``None``, which uses ``radius``.
        name : str, optional
            Name of the tube. Default is 'Body Tube'.

        Returns
        -------
        None
        """
        if length <= 0 or radius <= 0:
            raise ValueError(
                "The length and the radius of a body tube must be positive, got "
                f"length={length} and radius={radius}."
            )
        rocket_radius = radius if rocket_radius is None else rocket_radius
        self.name = name
        self.reference_area = np.pi * rocket_radius**2
        self.reference_length = 2 * rocket_radius

        self._length = length
        self._radius = radius
        self._rocket_radius = rocket_radius
        self._evaluate_fineness_alone()

        self.evaluate_geometrical_parameters()
        self.evaluate_lift_coefficient()
        self.evaluate_center_of_pressure()

        super().__init__(
            reference_area=self.reference_area,
            reference_length=self.reference_length,
            coefficients={},
            center_of_pressure=(self.cpx, self.cpy, self.cpz),
            name=name,
        )

        self.plots = _BodyTubePlots(self)
        self.prints = _BodyTubePrints(self)

    @property
    def length(self):
        return self._length

    @length.setter
    def length(self, value):
        self._length = value
        self._evaluate_fineness_alone()
        self.evaluate_geometrical_parameters()
        self.evaluate_center_of_pressure()
        self._geometry_changed()

    @property
    def radius(self):
        return self._radius

    @radius.setter
    def radius(self, value):
        self._radius = value
        self.evaluate_geometrical_parameters()
        self._geometry_changed()

    @property
    def rocket_radius(self):
        return self._rocket_radius

    @rocket_radius.setter
    def rocket_radius(self, value):
        self._rocket_radius = value
        self.reference_area = np.pi * value**2
        self.reference_length = 2 * value
        self._evaluate_fineness_alone()
        self._geometry_changed()

    def _evaluate_fineness_alone(self):
        """Set the length-to-diameter ratio of the body to that of the tube
        alone, as if the tube were the whole body. A rocket replaces it with
        the ratio of its own whole body (see ``Rocket._evaluate_body``), and
        does so again after a change to the tube."""
        self._body_fineness = self._length / (2 * self._rocket_radius)

    def evaluate_geometrical_parameters(self):
        """Calculates and saves the tube's outer surface area, its side-view
        area, the centroid of that area and the outline used to draw it.

        Returns
        -------
        None
        """
        self.surface_area = 2 * np.pi * self.radius * self.length
        self.planform_area = 2 * self.radius * self.length
        self.planform_centroid = self.length / 2
        self.shape_vec = [
            np.array([0, self.length]),
            np.array([self.radius, self.radius]),
        ]

    def evaluate_lift_coefficient(self):
        """Saves the Barrowman normal-force coefficient slope of the tube,
        which is zero: a cylinder has no Barrowman force.

        Returns
        -------
        None
        """
        self.clalpha = Function(
            lambda mach: 0.0,
            "Mach",
            f"Normal-force coefficient derivative for {self.name}",
        )

    def evaluate_center_of_pressure(self):
        """Saves the point the tube's force is applied at, in local
        coordinates: the middle of the tube.

        Returns
        -------
        None
        """
        self._set_center_of_pressure((0, 0, self.length / 2))

    def draw(self, *, filename=None):
        """Draw the tube's side view.

        Parameters
        ----------
        filename : str | None, optional
            The path the plot should be saved to. By default None, in which
            case the plot will be shown instead of saved. Supported file
            endings are: eps, jpg, jpeg, pdf, pgf, png, ps, raw, rgba, svg,
            svgz, tif, tiff and webp (these are the formats supported by
            matplotlib).

        Returns
        -------
        None
        """
        self.plots.draw(filename=filename)

    def info(self):
        """Prints the geometry of the tube and its lift information.

        Returns
        -------
        None
        """
        self.prints.geometry()
        self.prints.lift()

    def all_info(self):
        """Prints and plots all the information of the tube.

        Returns
        -------
        None
        """
        self.prints.all()
        self.plots.all()

    def to_dict(self, include_outputs=False, **kwargs):  # pylint: disable=unused-argument
        data = {
            "length": self._length,
            "radius": self._radius,
            "rocket_radius": self._rocket_radius,
            "name": self.name,
        }

        if include_outputs:
            data.update(
                {
                    "cp": self.cp,
                    "planform_area": self.planform_area,
                    "planform_centroid": self.planform_centroid,
                    "surface_area": self.surface_area,
                }
            )

        return data

    @classmethod
    def from_dict(cls, data):
        return cls(
            length=data["length"],
            radius=data["radius"],
            rocket_radius=data["rocket_radius"],
            name=data["name"],
        )
