import math

import numpy as np

from rocketpy.mathutils.vector_matrix import Matrix, Vector
from rocketpy.rocket.aero_surface._helpers import _wind_axes
from rocketpy.rocket.aero_surface.fins._base_fin import _BaseFin
from rocketpy.tools import point_around


# Still abstract: each fin shape class provides the center of pressure
class Fin(_BaseFin):  # pylint: disable=abstract-method
    """Abstract class that holds common methods for the individual fin classes.
    Cannot be instantiated.

    Note
    ----
    Local coordinate system:
        - Origin located at the top of the root chord.
        - Z axis along the longitudinal axis of symmetry, positive downwards (top -> bottom).
        - Y axis perpendicular to the Z axis, in the span direction, positive upwards.
        - X axis completes the right-handed coordinate system.

    Attributes
    ----------
    Fin.rocket_radius : float
        The reference rocket radius used for lift coefficient normalization,
        in meters.
    Fin.airfoil : tuple
        Tuple of two items. First is the airfoil lift curve.
        Second is the unit of the curve (radians or degrees).
    Fin.cant_angle : float
        Fin cant angle with respect to the rocket centerline, in degrees.
    Fin.changing_attribute_dict : dict
        Dictionary that stores the name and the values of the attributes that
        may be changed during a simulation. Useful for control systems.
    Fin.cant_angle_rad : float
        Fin cant angle with respect to the rocket centerline, in radians.
    Fin.root_chord : float
        Fin root chord in meters.
    Fin.tip_chord : float
        Fin tip chord in meters.
    Fin.span : float
        Fin span in meters.
    Fin.name : string
        Name of fin set.
    Fin.sweep_length : float
        Fin sweep length in meters. By sweep length, understand the axial
        distance between the fin root leading edge and the fin tip leading edge
        measured parallel to the rocket centerline.
    Fin.sweep_angle : float
        Fin sweep angle with respect to the rocket centerline. Must
        be given in degrees.
    Fin.rocket_diameter : float
        Reference diameter of the rocket. Has units of length and is given
        in meters.
    Fin.reference_area : float
        Reference area of the rocket.
    Fin.Af : float
        Area of the longitudinal section of each fin in the set.
    Fin.AR : float
        Aspect ratio of each fin in the set.
    Fin.gamma_c : float
        Fin mid-chord sweep angle.
    Fin.Yma : float
        Span wise position of the mean aerodynamic chord.
    Fin.roll_geometrical_constant : float
        Geometrical constant used in roll calculations.
    Fin.tau : float
        Geometrical relation used to simplify lift and roll calculations.
    Fin.lift_interference_factor : float
        Factor of Fin-Body interference in the lift coefficient.
    Fin.cp : tuple
        Tuple with the x, y and z local coordinates of the fin set center of
        pressure. Has units of length and is given in meters.
    Fin.cpx : float
        Fin set local center of pressure x coordinate. Has units of length and
        is given in meters.
    Fin.cpy : float
        Fin set local center of pressure y coordinate. Has units of length and
        is given in meters.
    Fin.cpz : float
        Fin set local center of pressure z coordinate. Has units of length and
        is given in meters.
    Fin.cN : AeroCoefficient
        Normal force coefficient, the force in the pitch plane.
    Fin.cY : AeroCoefficient
        Side force coefficient, the force in the yaw plane.
    Fin.cA : AeroCoefficient
        Axial force coefficient, the force along the rocket's axis.
    Fin.cm : AeroCoefficient
        Pitching moment coefficient.
    Fin.cn : AeroCoefficient
        Yawing moment coefficient.
    Fin.cl : AeroCoefficient
        Roll moment coefficient, from the roll damping only. A canted fin
        rolls the rocket through its side force.
    Fin.cL : Function
        Lift coefficient, the force perpendicular to the airflow.
    Fin.cD : Function
        Drag coefficient, the force along the airflow.
    Fin.cQ : Function
        Crosswind coefficient, the side force relative to the airflow.
    Fin.cN_alpha : AeroCoefficient
        Slope of ``cN`` with the angle of attack, as a function of Mach.
        Has units of 1/rad.
    Fin.cY_beta : AeroCoefficient
        Slope of ``cY`` with the sideslip angle, as a function of Mach.
        Has units of 1/rad.
    Fin.cm_alpha : AeroCoefficient
        Slope of ``cm`` with the angle of attack, as a function of Mach.
        Has units of 1/rad.
    Fin.cn_beta : AeroCoefficient
        Slope of ``cn`` with the sideslip angle, as a function of Mach.
        Has units of 1/rad.
    Fin.cl_0 : AeroCoefficient
        Roll moment coefficient at zero roll rate, as a function of Mach. Zero:
        the roll moment of a canted fin comes from its force at its center of
        pressure.
    Fin.cl_p : AeroCoefficient
        Slope of ``cl`` with the reduced roll rate (roll damping), as a
        function of Mach. Zero: the damping of a single fin comes from the roll
        rate changing the air the fin meets.
    Fin.clalpha : float
        Normal-force coefficient slope. Has units of 1/rad.
    Fin.roll_parameters : list
        List containing the roll moment forcing coefficient, the roll moment
        damping coefficient (both for the fin at zero cant) and the cant angle
        in radians.
    """

    # A single fin contributes unequally to the pitch and yaw planes, so it is
    # not axisymmetric on its own. A complete, evenly spaced set may still be
    # axisymmetric collectively, which the rocket's numeric check resolves.
    is_axisymmetric = False

    def __init__(
        self,
        angular_position,
        root_chord,
        span,
        rocket_radius,
        cant_angle=0,
        airfoil=None,
        name="Fin",
    ):
        """Initialize Fin class.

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
            Reference rocket radius used for lift coefficient normalization.
        cant_angle : int, float, optional
            Fin cant angle with respect to the rocket centerline. Must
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
            Name of fin.
        """
        super().__init__(
            name=name,
            rocket_radius=rocket_radius,
            root_chord=root_chord,
            span=span,
            airfoil=airfoil,
            cant_angle=cant_angle,
        )

        # Store values
        self._angular_position = angular_position
        self._angular_position_rad = math.radians(angular_position)

    def _evaluate_geometry(self):
        """Compute the fin's parameters and its rotation relative to the rocket
        body."""
        super()._evaluate_geometry()
        self.evaluate_rotation_matrix()

    def _cant_changed(self):
        """Update the fin after its cant angle changes, turning its frame with
        the new cant angle."""
        self.evaluate_rotation_matrix()
        super()._cant_changed()

    def _default_surface_rotation(self):
        """A fin's frame is turned by its angular position and its cant angle,
        see :meth:`evaluate_rotation_matrix`."""
        return self._rotation_fin_to_body

    @property
    def angular_position(self):
        return self._angular_position

    @angular_position.setter
    def angular_position(self, value):
        self._angular_position = value
        self.angular_position_rad = math.radians(value)

    @property
    def angular_position_rad(self):
        return self._angular_position_rad

    @angular_position_rad.setter
    def angular_position_rad(self, value):
        self._angular_position_rad = value
        self._update_geometry_chain()

    def evaluate_lift_coefficient(self):
        """Calculates and returns the individual fin's lift coefficient.

        Note
        ----
        An individual :class:`Fin` models a single physical fin, so its lift
        curve slope is the single-fin value corrected only for fin-body
        interference. It intentionally does NOT include the empirical
        multiple-fin interference correction (``fin_num_correction``) applied by
        the symmetric :class:`Fins` set, because that correction is defined for a
        set of ``n`` identical, evenly spaced fins and has no meaning for an
        individually positioned fin. Consequently, a set of ``n`` identical
        ``Fin`` objects will not reproduce the exact aggregate lift slope of a
        ``Fins(n=...)`` set (they differ by ``fin_num_correction(n) / n``). For
        standard symmetric fin sets, prefer the plural ``*Fins`` classes.

        Returns
        -------
        None
        """
        self.evaluate_single_fin_lift_coefficient()

        self.clalpha = self.clalpha_single_fin * self.lift_interference_factor

        return self.clalpha

    def evaluate_roll_parameters(self):
        """Calculates and returns the fin set's roll coefficients.
        The roll coefficients are saved in a list.

        Returns
        -------
        self.roll_parameters : list
            List containing the roll moment lift coefficient, the
            roll moment damping coefficient and the cant angle in
            radians
        """
        clf_delta = (
            self.roll_forcing_interference_factor
            * (self.Yma + self.rocket_radius)
            * self.clalpha_single_fin
            / self.reference_length
        )  # Function of mach number
        clf_delta.set_inputs("Mach")
        clf_delta.set_outputs("Roll moment forcing coefficient derivative")
        clf_delta.set_title(
            "Roll moment forcing coefficient derivative vs. Mach number"
        )
        # Damping of the fin at zero cant; the cos(cant) factor is applied
        # when the moment is evaluated, so a new cant angle needs no rebuild
        cld_omega = -(
            2
            * self.roll_damping_interference_factor
            * self.clalpha_single_fin
            * self.roll_geometrical_constant
            / (self.reference_area * self.reference_length**2)
        )  # Function of mach number
        cld_omega.set_inputs("Mach")
        cld_omega.set_outputs("Roll moment damping coefficient derivative")
        cld_omega.set_title(
            "Roll moment damping coefficient derivative vs. Mach number"
        )
        self._clf_delta, self._cld_omega = clf_delta, cld_omega
        return self.roll_parameters

    def evaluate_rotation_matrix(self):
        """Calculates and returns the rotation matrix from the rocket body frame
        to the fin frame.

        Note
        ----
        Local coordinate system:

        - Origin located at the leading edge of the root chord.
        - Z axis along the longitudinal axis of the fin, positive
          downwards (leading edge -> trailing edge).
        - Y axis perpendicular to the Z axis, in the span direction,
          positive upwards (root chord -> tip chord).
        - X axis completes the right-handed coordinate system.


        Returns
        -------
        None

        References
        ----------
        :ref:`Individual Fin Model <individual_fins>`
        """
        R_uncanted, R_body_to_fin = self._rotations(self.cant_angle_rad)

        # Store for downstream transforms
        self._rotation_fin_to_body_uncanted = R_uncanted.transpose
        self._rotation_body_to_fin = R_body_to_fin
        self._rotation_fin_to_body = R_body_to_fin.transpose
        self._rotation_surface_to_body = self._rotation_fin_to_body

    def _rotations(self, delta):
        """Return the rotations from the body frame to the fin frame for the
        fin turned by the cant angle ``delta``, in radians: without the cant,
        then with it. ``ControlFins`` calls it with each fin's deflection."""
        phi = self.angular_position_rad
        sin_phi = math.sin(phi)
        cos_phi = math.cos(phi)
        sin_delta = math.sin(delta)
        cos_delta = math.cos(delta)

        # Rotation about body Z by angular position
        R_phi = Matrix(
            [
                [cos_phi, -sin_phi, 0],
                [sin_phi, cos_phi, 0],
                [0, 0, 1],
            ]
        )

        # Cant rotation about body Y
        R_delta = Matrix(
            [
                [cos_delta, 0, -sin_delta],
                [0, 1, 0],
                [sin_delta, 0, cos_delta],
            ]
        )

        # 180 flip about Y to align fin leading/trailing edge
        R_pi = Matrix(
            [
                [-1, 0, 0],
                [0, 1, 0],
                [0, 0, -1],
            ]
        )

        # Uncanted body to fin, then apply cant
        R_uncanted = R_phi @ R_pi
        return R_uncanted, R_delta @ R_uncanted

    @property
    def force_application_point(self):
        """Point where the fin's aerodynamic force is applied, in body frame.

        Returns
        -------
        Vector
            The fin's center of pressure ``[cpx, cpy, cpz]``.
        """
        return Vector([self.cpx, self.cpy, self.cpz])

    def evaluate_coefficients(self):
        """Evaluate the fin's coefficients from its geometry.

        Sets ``cN_alpha`` (pitch plane) and ``cY_beta`` (yaw plane) from the
        fin's normal-force slope projected onto each plane by its angular
        position and reduced by the cosine of its cant angle, and the force
        coefficients ``cN``, ``cY`` and ``cA`` as the force computed in
        :meth:`compute_forces_and_moments` written as functions
        of the angle of attack, the sideslip angle and Mach. Moment coefficients
        are left at zero since the moment is transported geometrically. The
        roll moment a canted fin produces, and its roll damping, both come from
        its force acting at its center of pressure, so ``cl_0`` and ``cl_p``
        are zero as well.
        """
        super().evaluate_coefficients()
        clalpha = self.clalpha
        # The cant tilts the fin's force: only cos(cant) of it acts across the
        # rocket's axis, the rest acts along it. The cant angle is read when
        # the coefficient is evaluated, so a controller may change it freely.
        pitch_share = math.sin(self.angular_position_rad) ** 2
        yaw_share = math.cos(self.angular_position_rad) ** 2
        self.cN_alpha = self._mach_coefficient(
            lambda mach: (
                clalpha.get_value_opt(mach)
                * pitch_share
                * math.cos(self.cant_angle_rad)
            ),
            "cN_alpha",
        )
        self.cY_beta = self._mach_coefficient(
            lambda mach: (
                -clalpha.get_value_opt(mach) * yaw_share * math.cos(self.cant_angle_rad)
            ),
            "cY_beta",
        )

        def force(alpha, beta, mach):
            # Same steps as compute_forces_and_moments, from the flow direction
            u_x, u_y, u_z, _ = _wind_axes(alpha, beta)
            stream_f = self._rotation_body_to_fin @ Vector([-u_x, -u_y, -u_z])
            attack_angle = math.atan2(stream_f[0], stream_f[2])
            return self._rotation_fin_to_body @ Vector(
                [clalpha.get_value_opt(mach) * attack_angle, 0, 0]
            )

        self.cY = self._as_coefficient(
            lambda alpha, beta, mach: force(alpha, beta, mach)[0], "cY"
        )
        self.cN = self._as_coefficient(
            lambda alpha, beta, mach: -force(alpha, beta, mach)[1], "cN"
        )
        self.cA = self._as_coefficient(
            lambda alpha, beta, mach: -force(alpha, beta, mach)[2], "cA"
        )

        # A roll rate adds w x cp to the air the fin meets (see the Flight),
        # which changes its force at the off-axis center of pressure: that is
        # the fin's roll damping, so a roll coefficient would count it twice.
        self.cl_0 = self._mach_coefficient(lambda mach: 0.0, "cl_0")
        self.cl_p = self._mach_coefficient(lambda mach: 0.0, "cl_p")
        self.cl = self._as_coefficient(lambda mach, roll_rate: 0.0, "cl")

    def compute_forces_and_moments(
        self,
        stream_velocity,
        stream_speed,
        stream_mach,
        rho,
        cp,
        omega,
        *args,
    ):  # pylint: disable=arguments-differ,unused-argument
        """Computes the forces and moments acting on the aerodynamic surface.

        Parameters
        ----------
        stream_velocity : tuple of float
            The velocity of the airflow relative to the surface.
        stream_speed : float
            The magnitude of the airflow speed.
        stream_mach : float
            The Mach number of the airflow.
        rho : float
            Air density.
        cp : Vector
            Center of pressure coordinates in the body frame.
        omega: tuple[float, float, float]
            Tuple containing angular velocities around the x, y, z axes.
        *args
            Extra positional arguments accepted for signature compatibility with
            the generic surface (``density``, ``dynamic_viscosity``, ``z`` and
            ``controls``). Unused by the fin's Barrowman model, whose only
            control is ``active``.

        Returns
        -------
        tuple of float
            The aerodynamic force components ``(R1, R2, R3)`` along the body
            x, y and z axes and the moments ``(M1, M2, M3)`` about them, taken
            about the rocket's center of dry mass.
        """
        return self._forces_in_frame(
            stream_velocity,
            stream_speed,
            stream_mach,
            rho,
            cp,
            omega,
            self._rotation_body_to_fin,
            self._rotation_fin_to_body,
            self.cant_angle_rad,
        )

    def _normal_force(
        self, stream_velocity, stream_speed, stream_mach, rho, rotation_body_to_fin
    ):
        """The force on the fin along its own ``x`` axis, in N, from the air it
        meets: lift slope times the angle the air makes with the fin."""
        stream_velocity_f = rotation_body_to_fin @ stream_velocity
        attack_angle = np.arctan2(stream_velocity_f[0], stream_velocity_f[2])
        return (
            0.5
            * rho
            * stream_speed**2
            * self.reference_area
            * self.clalpha.get_value_opt(stream_mach)
            * attack_angle
        )

    def _forces_in_frame(  # pylint: disable=unused-argument
        self,
        stream_velocity,
        stream_speed,
        stream_mach,
        rho,
        cp,
        omega,
        rotation_body_to_fin,
        rotation_fin_to_body,
        cant_angle_rad,
    ):
        """The fin's forces and moments, as in :meth:`compute_forces_and_moments`,
        with the fin turned by ``cant_angle_rad`` through the given rotations.
        ``ControlFins`` calls it with each fin's deflection."""
        X = self._normal_force(
            stream_velocity, stream_speed, stream_mach, rho, rotation_body_to_fin
        )
        # Force in body frame
        R1, R2, R3 = rotation_fin_to_body @ Vector([X, 0, 0])
        # Moments
        M1, M2, M3 = cp ^ Vector([R1, R2, R3])
        # Apply roll interference factor, disregarding lift interference factor
        M3 *= self.roll_forcing_interference_factor / self.lift_interference_factor

        # No roll damping term: the roll rate already reaches stream_velocity
        # (w x cp) and damps through cp ^ R, so a term would count it twice
        return R1, R2, R3, M1, M2, M3

    def _cant_shift(
        self, cant_angle_rad, rotation_fin_to_body_uncanted, hinge_position=0.5
    ):
        """How far turning the fin by ``cant_angle_rad`` about its hinge line, at
        ``hinge_position`` of the root chord from the leading edge, moves its
        leading edge, in the body frame."""
        # Point from deflection from cant angle in the plane perpendicular to
        # the fuselage where the fin is located in the fin frame
        hinge = hinge_position * self.root_chord
        p = Vector(
            [
                -hinge * np.sin(cant_angle_rad),
                0,
                hinge * (1 - np.cos(cant_angle_rad)),
            ]
        )
        # Rotate the point to the body frame orientation
        return rotation_fin_to_body_uncanted @ p

    def _compute_leading_edge_position(self, position, _csys):
        """Computes the position of the fin leading edge in a rocket's user,
        given its position in a rocket."""
        p = self._cant_shift(self.cant_angle_rad, self._rotation_fin_to_body_uncanted)

        # Rotate the point to the user-defined coordinate system
        p = Vector([p.x * _csys, p.y, p.z * _csys])

        # Build the leading-edge position in the user frame as if no cant
        # angle was applied. Scalars are interpreted as z coordinates only,
        # while vectors/tuples/lists are interpreted as full (x, y, z)
        # coordinates.
        if isinstance(position, (Vector, tuple, list)):
            position = Vector(position)
        else:
            position = Vector(
                point_around(position, self.angular_position, self.rocket_radius, _csys)
            )

        # Translate the position of the fin leading edge to the position of the
        # fin leading edge with cant angle
        position += p
        return position

    def to_dict(self, include_outputs=False, **kwargs):
        data = super().to_dict(include_outputs=include_outputs, **kwargs)
        data["angular_position"] = self.angular_position
        return data

    def draw(self, *, filename=None):
        """Draw the fin shape along with some important information, including
        the center line, the quarter line and the center of pressure position.

        Parameters
        ----------
        filename : str | None, optional
            The path the plot should be saved to. By default None, in which case
            the plot will be shown instead of saved. Supported file endings are:
            eps, jpg, jpeg, pdf, pgf, png, ps, raw, rgba, svg, svgz, tif, tiff
            and webp (these are the formats supported by matplotlib).
        """
        self.plots.draw(filename=filename)
