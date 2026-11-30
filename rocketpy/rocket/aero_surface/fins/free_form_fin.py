from rocketpy.plots.aero_surface_plots import _FreeFormFinPlots
from rocketpy.prints.aero_surface_prints import _FreeFormFinPrints
from rocketpy.rocket.aero_surface.fins._geometry import _FreeFormGeometry
from rocketpy.rocket.aero_surface.fins.fin import Fin


class FreeFormFin(Fin):
    """Class that defines and holds information for a free form fin set.

    This class inherits from the Fin class.

    Note
    ----
    Local coordinate system:
        - Origin located at the top of the root chord.
        - Z axis along the longitudinal axis of symmetry, positive downwards (top -> bottom).
        - Y axis perpendicular to the Z axis, in the span direction, positive upwards.
        - X axis completes the right-handed coordinate system.

    See Also
    --------
    Fin

    Attributes
    ----------
    FreeFormFin.n : int
        Number of fins in fin set.
    FreeFormFin.rocket_radius : float
        The reference rocket radius used for lift coefficient normalization, in
        meters.
    FreeFormFin.airfoil : tuple
        Tuple of two items. First is the airfoil lift curve.
        Second is the unit of the curve (radians or degrees).
    FreeFormFin.cant_angle : float
        Fins cant angle with respect to the rocket centerline, in degrees.
    FreeFormFin.cant_angle_rad : float
        Fins cant angle with respect to the rocket centerline, in radians.
    FreeFormFin.root_chord : float
        Fin root chord in meters.
    FreeFormFin.span : float
        Fin span in meters.
    FreeFormFin.name : string
        Name of fin set.
    FreeFormFin.rocket_diameter : float
        Reference diameter of the rocket, in meters.
    FreeFormFin.reference_area : float
        Reference area of the rocket, in m².
    FreeFormFin.Af : float
        Area of the longitudinal section of each fin in the set.
    FreeFormFin.AR : float
        Aspect ratio of the fin.
    FreeFormFin.gamma_c : float
        Fin mid-chord sweep angle.
    FreeFormFin.Yma : float
        Span wise position of the mean aerodynamic chord.
    FreeFormFin.roll_geometrical_constant : float
        Geometrical constant used in roll calculations.
    FreeFormFin.tau : float
        Geometrical relation used to simplify lift and roll calculations.
    FreeFormFin.lift_interference_factor : float
        Factor of Fin-Body interference in the lift coefficient.
    FreeFormFin.cp : tuple
        Tuple with the x, y and z local coordinates of the fin set center of
        pressure. Has units of length and is given in meters.
    FreeFormFin.cpx : float
        Fin set local center of pressure x coordinate. Has units of length and
        is given in meters.
    FreeFormFin.cpy : float
        Fin set local center of pressure y coordinate. Has units of length and
        is given in meters.
    FreeFormFin.cpz : float
        Fin set local center of pressure z coordinate. Has units of length and
        is given in meters.
    FreeFormFin.cN : AeroCoefficient
        Normal force coefficient, the force in the pitch plane.
    FreeFormFin.cY : AeroCoefficient
        Side force coefficient, the force in the yaw plane.
    FreeFormFin.cA : AeroCoefficient
        Axial force coefficient, the force along the rocket's axis.
    FreeFormFin.cm : AeroCoefficient
        Pitching moment coefficient.
    FreeFormFin.cn : AeroCoefficient
        Yawing moment coefficient.
    FreeFormFin.cl : AeroCoefficient
        Roll moment coefficient, from the roll damping only. A canted fin
        rolls the rocket through its side force.
    FreeFormFin.cL : Function
        Lift coefficient, the force perpendicular to the airflow.
    FreeFormFin.cD : Function
        Drag coefficient, the force along the airflow.
    FreeFormFin.cQ : Function
        Crosswind coefficient, the side force relative to the airflow.
    FreeFormFin.cN_alpha : AeroCoefficient
        Slope of ``cN`` with the angle of attack, as a function of Mach.
        Has units of 1/rad.
    FreeFormFin.cY_beta : AeroCoefficient
        Slope of ``cY`` with the sideslip angle, as a function of Mach.
        Has units of 1/rad.
    FreeFormFin.cm_alpha : AeroCoefficient
        Slope of ``cm`` with the angle of attack, as a function of Mach.
        Has units of 1/rad.
    FreeFormFin.cn_beta : AeroCoefficient
        Slope of ``cn`` with the sideslip angle, as a function of Mach.
        Has units of 1/rad.
    FreeFormFin.cl_0 : AeroCoefficient
        Roll moment coefficient at zero roll rate, as a function of Mach.
    FreeFormFin.cl_p : AeroCoefficient
        Slope of ``cl`` with the reduced roll rate (roll damping), as a
        function of Mach.
    FreeFormFin.clalpha : float
        Normal-force coefficient slope. Has units of 1/rad.
    FreeFormFin.mac_length : float
        Mean aerodynamic chord length of the fin set.
    FreeFormFin.mac_lead : float
        Mean aerodynamic chord leading edge x coordinate.
    """

    def __init__(
        self,
        angular_position,
        shape_points,
        rocket_radius,
        cant_angle=0,
        airfoil=None,
        name="Free Form Fin",
    ):
        """Initialize FreeFormFin class.

        Parameters
        ----------
        angular_position : float
            Angular position of the fin in degrees measured as the rotation
            around the symmetry axis of the rocket relative to one of the other
            principal axis. See :ref:`Angular Position Inputs <angular_position>`
        shape_points : list
            List of tuples (x, y) containing the coordinates of the fin's
            geometry defining points. The point (0, 0) is the root leading edge.
            Positive x is rearwards, positive y is upwards (span direction).
            The shape will be interpolated between the points, in the order
            they are given. The last point connects to the first point, and
            represents the trailing edge.
        rocket_radius : int, float
            Reference radius to calculate lift coefficient, in meters.
        cant_angle : int, float, optional
            Fins cant angle with respect to the rocket centerline. Must
            be given in degrees.
            It is the angle the fin is turned by about its span axis, the
            line from its root to its tip, pointing out of the rocket,
            following the right-hand rule. A positive cant angle gives a
            negative roll moment about the rocket's axis: looking at the
            rocket from in front of its nose, it rolls clockwise (see
            :ref:`individual_fins`).
        airfoil : tuple, optional
            Default is null, in which case fins will be treated as flat plates.
            Otherwise, if tuple, fins will be considered as airfoils. The
            tuple's first item specifies the airfoil's lift coefficient
            by angle of attack and must be either a .csv, .txt, ndarray
            or callable. The .csv and .txt files can contain a single line
            header and the first column must specify the angle of attack, while
            the second column must specify the lift coefficient. The
            ndarray should be as [(x0, y0), (x1, y1), (x2, y2), ...]
            where x0 is the angle of attack and y0 is the lift coefficient.
            If callable, it should take an angle of attack as input and
            return the lift coefficient at that angle of attack.
            The tuple's second item is the unit of the angle of attack,
            accepting either "radians" or "degrees".
        name : str
            Name of the free form fin.

        Returns
        -------
        None
        """
        root_chord, span = _FreeFormGeometry.infer_dimensions(shape_points)

        super().__init__(
            angular_position,
            root_chord,
            span,
            rocket_radius,
            cant_angle,
            airfoil,
            name,
        )

        self.geometry = _FreeFormGeometry(self, shape_points)
        self._build_surface()
        self.evaluate_shape()
        self.evaluate_rotation_matrix()

        self.prints = _FreeFormFinPrints(self)
        self.plots = _FreeFormFinPlots(self)

    def evaluate_center_of_pressure(self):
        """Calculates and returns the center of pressure of the fin in local
        coordinates. The center of pressure position is saved and stored as a
        tuple.

        Returns
        -------
        None
        """
        # Center of pressure position in local coordinates
        cpz = self.mac_lead + 0.25 * self.mac_length
        self._set_center_of_pressure((0, self.Yma, cpz))

    @property
    def shape_points(self):
        return self.geometry.shape_points

    def to_dict(self, include_outputs=False, **kwargs):
        data = super().to_dict(include_outputs=include_outputs, **kwargs)
        data.update(self.geometry.get_data(include_outputs=include_outputs))
        return data

    @classmethod
    def from_dict(cls, data):
        return cls(
            angular_position=data["angular_position"],
            shape_points=data["shape_points"],
            rocket_radius=data["rocket_radius"],
            cant_angle=data["cant_angle"],
            airfoil=data["airfoil"],
            name=data["name"],
        )
