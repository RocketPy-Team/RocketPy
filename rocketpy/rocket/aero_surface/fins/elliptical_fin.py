from rocketpy.plots.aero_surface_plots import _EllipticalFinPlots
from rocketpy.prints.aero_surface_prints import _EllipticalFinPrints
from rocketpy.rocket.aero_surface.fins._geometry import _EllipticalGeometry
from rocketpy.rocket.aero_surface.fins.fin import Fin


class EllipticalFin(Fin):
    """Class that defines and holds information for an elliptical fin set.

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
    EllipticalFin.rocket_radius : float
        The reference rocket radius used for lift coefficient normalization, in
        meters.
    EllipticalFin.airfoil : tuple
        Tuple of two items. First is the airfoil lift curve.
        Second is the unit of the curve (radians or degrees)
    EllipticalFin.cant_angle : float
        Fins cant angle with respect to the rocket centerline, in degrees.
    EllipticalFin.cant_angle_rad : float
        Fins cant angle with respect to the rocket centerline, in radians.
    EllipticalFin.root_chord : float
        Fin root chord in meters.
    EllipticalFin.span : float
        Fin span in meters.
    EllipticalFin.name : string
        Name of fin set.
    EllipticalFin.sweep_length : float
        Fins sweep length in meters. By sweep length, understand the axial
        distance between the fin root leading edge and the fin tip leading edge
        measured parallel to the rocket centerline.
    EllipticalFin.sweep_angle : float
        Fins sweep angle with respect to the rocket centerline. Must
        be given in degrees.
    EllipticalFin.rocket_diameter : float
        Reference diameter of the rocket, in meters.
    EllipticalFin.reference_area : float
        Reference area of the rocket.
    EllipticalFin.Af : float
        Area of the longitudinal section of each fin in the set.
    EllipticalFin.AR : float
        Aspect ratio of the fin.
    EllipticalFin.gamma_c : float
        Fin mid-chord sweep angle.
    EllipticalFin.Yma : float
        Span wise position of the mean aerodynamic chord.
    EllipticalFin.roll_geometrical_constant : float
        Geometrical constant used in roll calculations.
    EllipticalFin.tau : float
        Geometrical relation used to simplify lift and roll calculations.
    EllipticalFin.lift_interference_factor : float
        Factor of Fin-Body interference in the lift coefficient.
    EllipticalFin.cp : tuple
        Tuple with the x, y and z local coordinates of the fin set center of
        pressure. Has units of length and is given in meters.
    EllipticalFin.cpx : float
        Fin set local center of pressure x coordinate. Has units of length and
        is given in meters.
    EllipticalFin.cpy : float
        Fin set local center of pressure y coordinate. Has units of length and
        is given in meters.
    EllipticalFin.cpz : float
        Fin set local center of pressure z coordinate. Has units of length and
        is given in meters.
    EllipticalFin.cN : AeroCoefficient
        Normal force coefficient, the force in the pitch plane.
    EllipticalFin.cY : AeroCoefficient
        Side force coefficient, the force in the yaw plane.
    EllipticalFin.cA : AeroCoefficient
        Axial force coefficient, the force along the rocket's axis.
    EllipticalFin.cm : AeroCoefficient
        Pitching moment coefficient.
    EllipticalFin.cn : AeroCoefficient
        Yawing moment coefficient.
    EllipticalFin.cl : AeroCoefficient
        Roll moment coefficient, from the roll damping only. A canted fin
        rolls the rocket through its side force.
    EllipticalFin.cL : Function
        Lift coefficient, the force perpendicular to the airflow.
    EllipticalFin.cD : Function
        Drag coefficient, the force along the airflow.
    EllipticalFin.cQ : Function
        Crosswind coefficient, the side force relative to the airflow.
    EllipticalFin.cN_alpha : AeroCoefficient
        Slope of ``cN`` with the angle of attack, as a function of Mach.
        Has units of 1/rad.
    EllipticalFin.cY_beta : AeroCoefficient
        Slope of ``cY`` with the sideslip angle, as a function of Mach.
        Has units of 1/rad.
    EllipticalFin.cm_alpha : AeroCoefficient
        Slope of ``cm`` with the angle of attack, as a function of Mach.
        Has units of 1/rad.
    EllipticalFin.cn_beta : AeroCoefficient
        Slope of ``cn`` with the sideslip angle, as a function of Mach.
        Has units of 1/rad.
    EllipticalFin.cl_0 : AeroCoefficient
        Roll moment coefficient at zero roll rate, as a function of Mach.
    EllipticalFin.cl_p : AeroCoefficient
        Slope of ``cl`` with the reduced roll rate (roll damping), as a
        function of Mach.
    EllipticalFin.clalpha : float
        Normal-force coefficient slope. Has units of 1/rad.
    """

    def __init__(
        self,
        angular_position,
        root_chord,
        span,
        rocket_radius,
        cant_angle=0,
        airfoil=None,
        name="Elliptical Fin",
    ):
        """Initialize EllipticalFin class.

        Parameters
        ----------
        angular_position : float
            Angular position of the fin in degrees measured as the rotation
            around the symmetry axis of the rocket relative to one of the other
            principal axis. See :ref:`Angular Position Inputs <angular_position>`
        root_chord : int, float
            Fin root chord in meters.
        span : int, float
            Fin span in meters.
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
        sweep_length : int, float, optional
            Fins sweep length in meters. By sweep length, understand the axial
            distance between the fin root leading edge and the fin tip leading
            edge measured parallel to the rocket centerline. If not given, the
            sweep length is assumed to be equal the root chord minus the tip
            chord, in which case the fin is a right trapezoid with its base
            perpendicular to the rocket's axis. Cannot be used in conjunction
            with sweep_angle.
        sweep_angle : int, float, optional
            Fins sweep angle with respect to the rocket centerline. Must
            be given in degrees. If not given, the sweep angle is automatically
            calculated, in which case the fin is assumed to be a right trapezoid
            with its base perpendicular to the rocket's axis.
            Cannot be used in conjunction with sweep_length.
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
            Name of elliptical fin.

        Returns
        -------
        None
        """

        super().__init__(
            angular_position,
            root_chord,
            span,
            rocket_radius,
            cant_angle,
            airfoil,
            name,
        )

        self.geometry = _EllipticalGeometry(self)
        self._build_surface()
        self.evaluate_shape()
        self.evaluate_rotation_matrix()

        self.prints = _EllipticalFinPrints(self)
        self.plots = _EllipticalFinPlots(self)

    def evaluate_center_of_pressure(self):
        """Calculates and returns the center of pressure of the fin in local
        coordinates. The center of pressure position is saved and stored as a
        tuple."""
        # Barrowman elliptical-fin center of pressure location.
        cpz = 0.288 * self.root_chord
        self._set_center_of_pressure((0, self.Yma, cpz))

    def to_dict(self, include_outputs=False, **kwargs):
        data = super().to_dict(include_outputs=include_outputs, **kwargs)
        data.update(self.geometry.get_data(include_outputs=include_outputs))
        return data

    @classmethod
    def from_dict(cls, data):
        return cls(
            angular_position=data["angular_position"],
            root_chord=data["root_chord"],
            span=data["span"],
            rocket_radius=data["rocket_radius"],
            cant_angle=data["cant_angle"],
            airfoil=data["airfoil"],
            name=data["name"],
        )
