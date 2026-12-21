import math

import numpy as np

from rocketpy.mathutils.vector_matrix import Matrix, Vector
from rocketpy.rocket.aero_surface._body_lift import (
    crossflow_force_along_a_tube,
    crossflow_force_at_a_point,
    finite_length_factor,
)
from rocketpy.rocket.aero_surface._helpers import (
    _NO_CROSSFLOW,
    _computed_together,
    _wind_axes,
)
from rocketpy.rocket.aero_surface.aero_coefficient import AeroCoefficient
from rocketpy.rocket.aero_surface.generic_surface import GenericSurface


class _BarrowmanSurface(GenericSurface):
    """Base class for the surfaces modeled with the Barrowman method: nose
    cones, tails/transitions and fins.

    The normal force is ``clalpha(Mach)`` times the total angle of attack and
    acts at the geometric center of pressure ``cpz``. Fins add a roll moment
    from their cant angle and their roll damping.

    The coefficients ``cN``, ``cY`` and ``cl`` describe that same force, so
    what is read or plotted is what flies.
    :meth:`compute_forces_and_moments` computes it in a faster way, and a unit
    test keeps the two in agreement. The slopes ``cN_alpha`` and ``cY_beta``
    are used for the stability margin and the center of pressure.

    The parts of the rocket's body (nose cones, body tubes and tails) also
    have a body lift: the drag of the air that crosses them sideways, which
    grows with the square of the sine of the angle of attack and acts at the
    centroid of the part's side-view area (see ``_body_lift.py``). It is in
    ``cN`` and ``cY``, and in ``cm`` and ``cn`` since it does not act at
    ``cpz``, and :meth:`compute_forces_and_moments` adds it to the Barrowman
    force. It is only there once the rocket has a body tube, which is how
    the rocket knows the length of its whole body.

    Subclasses must set ``self.clalpha`` (a Function of Mach) and the geometric
    center of pressure before calling ``super().__init__``. Fins must also
    provide ``roll_parameters``, ``[clf_delta, cld_omega, cant_angle_rad]``,
    with the two coefficients taken at zero cant. Body parts provide
    ``planform_area`` and ``planform_centroid``.
    """

    # Geometry-defined Barrowman surfaces are axisymmetric by construction
    # (``cY_beta = -cN_alpha``, etc.), so they contribute identically to the
    # pitch and yaw planes. The individual ``Fin`` overrides this back to False.
    is_axisymmetric = True

    # Length of the rocket's whole body divided by the rocket's diameter.
    _body_fineness = None
    # Whether the body lift is summed along the surface's length, as for a
    # body tube, or taken as one force at the centroid of the side-view area
    _body_lift_along_length = False

    def _geometry_changed(self):
        """Rebuild the coefficients after a change to the geometry, and count
        the change so the rockets using this surface update too."""
        if not hasattr(self, "cN_alpha"):
            return  # Still being built: the constructor builds the coefficients
        self.evaluate_coefficients()
        self._evaluate_stability_derivatives()
        self._version += 1

    def _set_body_fineness(self, fineness):
        """Take the length-to-diameter ratio of the rocket's whole body, or
        ``None`` for a rocket without a body tube, and rebuild the
        coefficients if it changed. The rocket calls this on its body parts,
        and what it gives follows from the surfaces and their positions, which
        the rocket already watches: the change is not counted as one of the
        surface."""
        if fineness == self._body_fineness:
            return
        self._body_fineness = fineness
        if not hasattr(self, "cN_alpha"):
            return  # Still being built: the constructor builds the coefficients
        self.evaluate_coefficients()
        if fineness is None:
            # Without body lift the whole force acts at the center of pressure
            self.cm = self._as_coefficient(0, "cm")
            self.cn = self._as_coefficient(0, "cn")
            self._needs_reynolds = False
        self._evaluate_stability_derivatives()

    def _bind_coefficients(self):
        """Rebuild the coefficients, which read the geometry of the surface
        they were built for, so that a deep copy reads its own."""
        self.evaluate_lift_coefficient()
        self._geometry_changed()

    def _evaluate_stability_derivatives(self):
        """The slopes are set from the geometry (see
        :meth:`evaluate_coefficients`), so there is nothing to differentiate:
        only the center-of-pressure accessors are built."""
        self._set_stability_accessors()

    @staticmethod
    def _beta(mach):
        """Prandtl-Glauert compressibility factor used to correct subsonic
        force coefficients of the nose cone, fins and tails/transitions, as in
        Barrowman.

        Parameters
        ----------
        mach : int, float
            Mach number.

        Returns
        -------
        beta : float
            Compressibility factor based on the Mach number.

        References
        ----------
        [1] Barrowman, James S. https://arc.aiaa.org/doi/10.2514/6.1979-504
        """
        if mach < 0.8:
            return np.sqrt(1 - mach**2)
        elif mach < 1.1:
            return np.sqrt(1 - 0.8**2)
        else:
            return np.sqrt(mach**2 - 1)

    def _default_surface_rotation(self):
        """Rotation from the surface-local frame to the body frame. A Barrowman
        surface is defined in a frame flipped 180 degrees about the transverse
        axis relative to the body frame (its z axis runs from the nose toward the
        tail), so its geometric center of pressure maps to the body frame through
        this rotation. This is RocketPy's classic convention, so the surface's
        center of pressure lands at the same body-frame point as before the
        generic-surface refactor.
        """
        return Matrix([[-1, 0, 0], [0, 1, 0], [0, 0, -1]])

    def evaluate_coefficients(self):
        """Populate the coefficients from the surface geometry. Called by
        ``GenericSurface.__init__`` and again whenever the geometry changes.

        Sets the normal-force slopes ``cN_alpha`` (pitch) and ``cY_beta`` (yaw),
        the force coefficients ``cN`` and ``cY`` and, for fins, the roll
        coefficients ``cl_0``, ``cl_p`` and ``cl``. The geometric center of
        pressure is carried by the force application point (not the moment
        coefficients), so ``cm_alpha`` / ``cn_beta`` are zero. A body part
        with body lift also gets ``cm`` and ``cn`` (see
        :meth:`_evaluate_body_lift_coefficients`).
        """
        clalpha = self.clalpha  # normal-force-curve slope, a Function of Mach

        # Axisymmetric Barrowman normal force: equal-magnitude slopes in the
        # pitch and yaw planes. The yaw-plane (side-force) slope is opposite in
        # sign due to the body-frame axis convention.
        self.cN_alpha = self._mach_coefficient(clalpha.get_value_opt, "cN_alpha")
        self.cY_beta = self._mach_coefficient(
            lambda mach: -clalpha.get_value_opt(mach), "cY_beta"
        )

        # The center of pressure is carried by the force application point, so
        # the moment slopes add no further offset
        self.cm_alpha = self._mach_coefficient(lambda mach: 0.0, "cm_alpha")
        self.cn_beta = self._mach_coefficient(lambda mach: 0.0, "cn_beta")

        # The Barrowman normal force: ``clalpha * total angle of attack`` in
        # the plane of the wind, split between the pitch and yaw planes along
        # the crossflow.
        if self._body_fineness is not None:
            self._evaluate_body_lift_coefficients()
        else:
            total_normal = self._as_coefficient(
                lambda alpha_total, mach: clalpha.get_value_opt(mach) * alpha_total,
                "cN",
            )
            c_normal, c_side = self._split_along_crossflow(total_normal, ("cN", "cY"))
            self.cN = self._as_coefficient(c_normal, "cN")
            self.cY = self._as_coefficient(c_side, "cY")

        # Fin roll forcing (cant) and damping, when present. The cant angle is
        # read when the coefficient is evaluated, so a controller may change it
        # without the coefficients being rebuilt.
        roll_parameters = getattr(self, "roll_parameters", None)
        if roll_parameters is not None:
            clf_delta, cld_omega, _ = roll_parameters
            self.cl_0 = self._mach_coefficient(
                lambda mach: clf_delta.get_value_opt(mach) * self._roll_cant_angle_rad,
                "cl_0",
            )
            self.cl_p = self._mach_coefficient(
                lambda mach: (
                    cld_omega.get_value_opt(mach) * math.cos(self.cant_angle_rad)
                ),
                "cl_p",
            )
            self.cl = self._as_coefficient(
                lambda mach, roll_rate: (
                    clf_delta.get_value_opt(mach) * self._roll_cant_angle_rad
                    + cld_omega.get_value_opt(mach)
                    * math.cos(self.cant_angle_rad)
                    * roll_rate
                ),
                "cl",
            )

    def _evaluate_body_lift_coefficients(self):
        """Build ``cN``, ``cY``, ``cm`` and ``cn`` of a body part with body
        lift: the Barrowman force plus the drag of the air crossing the part
        sideways.

        With ``c`` the velocity of the part relative to the air across the
        rocket's axis, divided by the free-stream speed, the body lift per
        unit of side-view area and of dynamic pressure is
        ``-eta * Cdn * |c| * c``. A nose cone or a tail takes it as one force
        at the centroid of its side-view area. A body tube sums it along its
        length, where ``c`` changes when the rocket rotates: its coefficients
        then also depend on the pitch and yaw rates.

        The force is applied at the Barrowman center of pressure like the rest,
        so its moment about that point goes in ``cm`` and ``cn``.
        """
        clalpha = self.clalpha.get_value_opt
        fineness = self._body_fineness
        reference_length = self.reference_length
        area_ratio = self.planform_area / self.reference_area
        # Mean diameter of the part, for the Reynolds number of its crossflow
        diameter = self.planform_area / self.length
        reynolds_ratio = diameter / self.reynolds_length
        along_length = self._body_lift_along_length
        length = self.length
        # From the center of pressure to the centroid of the side-view area,
        # along the body axis (toward the nose), over the reference length.
        # The surface's own axis runs the other way, from the nose to the tail.
        centroid_arm = (self.cpz - self.planform_centroid) / reference_length

        def compute(args):
            alpha, beta, mach, reynolds = args[:4]
            u_x, u_y, u_z, _ = _wind_axes(alpha, beta)
            crossflow = math.hypot(u_x, u_y)
            # Barrowman force, in the plane of the wind
            if crossflow > _NO_CROSSFLOW:
                linear = clalpha(mach) * math.atan2(crossflow, u_z) / crossflow
            else:
                linear = 0.0
            scale = finite_length_factor(fineness, mach) * area_ratio
            reynolds = reynolds * reynolds_ratio
            if along_length:
                # A rotation moves the points of the tube ahead of its middle
                # one way and the points behind it the other way
                gradient_x = 2 * args[5] / reference_length
                gradient_y = -2 * args[4] / reference_length
                sum_x, sum_y, moment_x, moment_y = crossflow_force_along_a_tube(
                    u_x, u_y, gradient_x, gradient_y, length, reynolds, mach
                )
                scale /= length
                return (
                    linear * u_y + scale * sum_y,
                    -linear * u_x - scale * sum_x,
                    scale * moment_y / reference_length,
                    -scale * moment_x / reference_length,
                )
            drag_x, drag_y = crossflow_force_at_a_point(u_x, u_y, reynolds, mach)
            body_normal, body_side = scale * drag_y, -scale * drag_x
            return (
                linear * u_y + body_normal,
                -linear * u_x + body_side,
                body_normal * centroid_arm,
                body_side * centroid_arm,
            )

        variables = ["alpha", "beta", "mach", "reynolds"]
        if along_length:
            variables += ["pitch_rate", "yaw_rate"]
        names = ("cN", "cY", "cm", "cn")
        for name, function in zip(names, _computed_together(compute, variables, names)):
            setattr(self, name, self._as_coefficient(function, name))
        # The crossflow drag coefficient depends on the Reynolds number
        self._needs_reynolds = True

    def compute_forces_and_moments(  # pylint: disable=unused-argument
        self,
        stream_velocity,
        stream_speed,
        stream_mach,
        rho,
        cp,
        omega,
        density=None,
        dynamic_viscosity=None,
        z=0.0,
        controls=None,
    ):
        """Compute the surface's forces and moments with the classic Barrowman
        method. Called at each simulation step.

        The normal force uses the true total angle of attack between the flow
        and the body axis, ``attack_angle = arccos(-v_z / |v|)``, giving
        ``0.5 * rho * V**2 * A_ref * clalpha(Mach) * attack_angle``. It is
        applied perpendicular to the body axis (along the transverse flow) at
        the geometric center of pressure, and its moment about the rocket's
        center of dry mass is the geometric transport ``cp ^ force``.
        Fin sets add their roll moment on top, and the parts of the body of a
        rocket with a body tube add their body lift (see
        :meth:`_body_lift_force_and_moment`).

        Parameters
        ----------
        stream_velocity : Vector
            Velocity of the airflow relative to the surface, in the body frame.
        stream_speed : float
            Magnitude of the airflow speed.
        stream_mach : float
            Mach number of the airflow.
        rho : float
            Air density.
        cp : Vector
            Surface center of pressure relative to the center of dry mass, in
            the body frame (the force-application point; see
            :attr:`force_application_point`).
        omega : tuple of float
            Body angular velocity about the x, y, z axes. Fin sets use the roll
            component (``omega[2]``), and the body lift of a body tube uses
            the other two.
        density : Function, optional
            Atmospheric density as a function of altitude. Accepted to match
            the generic surface; unused by the Barrowman model, which takes
            the density from ``rho``.
        dynamic_viscosity : Function, optional
            Atmospheric dynamic viscosity as a function of altitude. Only used
            for the Reynolds number of the body lift, together with ``z``.
            Without it the Reynolds number is taken as zero.
        z : float, optional
            Altitude of the surface above sea level, in meters.
        controls : sequence of float, optional
            Accepted to match the generic surface; unused by the Barrowman
            model, whose only control is ``active``.

        Returns
        -------
        tuple of float
            The forces (x, y, z) and the moments about the x, y, z axes, in the
            body frame.
        """
        R1 = R2 = R3 = M1 = M2 = M3 = 0.0

        stream_vx, stream_vy, stream_vz = stream_velocity
        if stream_vx**2 + stream_vy**2 != 0:
            stream_vzn = stream_vz / stream_speed
            if -stream_vzn < 1:
                attack_angle = np.arccos(-stream_vzn)
                c_lift = self.clalpha.get_value_opt(stream_mach) * attack_angle
                lift = 0.5 * rho * stream_speed**2 * self.reference_area * c_lift
                # Normal force, perpendicular to the body axis, directed along
                # the transverse component of the flow.
                transverse_norm = (stream_vx**2 + stream_vy**2) ** 0.5
                R1 = lift * stream_vx / transverse_norm
                R2 = lift * stream_vy / transverse_norm
                # The normal force acts at the geometric center of pressure,
                # which ``cp`` already locates relative to the center of dry
                # mass; transport its moment from there.
                force = Vector([R1, R2, R3])
                M1, M2, M3 = cp ^ force

        if self._body_fineness is not None and stream_speed > 0:
            body_x, body_y, body_m1, body_m2 = self._body_lift_force_and_moment(
                stream_velocity,
                stream_speed,
                stream_mach,
                rho,
                omega,
                dynamic_viscosity,
                z,
            )
            R1 += body_x
            R2 += body_y
            # Moment about the center of pressure, then from there to the
            # center of dry mass (the force has no component along the axis)
            M1 += body_m1 - cp[2] * body_y
            M2 += body_m2 + cp[2] * body_x
            M3 += cp[0] * body_y - cp[1] * body_x

        # Fin roll (cant forcing + rate damping); zero for non-fin surfaces.
        M3 += self._roll_moment(stream_speed, stream_mach, rho, omega)

        return R1, R2, R3, M1, M2, M3

    def _body_lift_force_and_moment(  # pylint: disable=too-many-arguments
        self, stream_velocity, stream_speed, mach, rho, omega, dynamic_viscosity, z
    ):
        """Body lift of the surface in flight: the force components along the
        body x and y axes, in newtons, and its moments about those axes taken
        at the surface's center of pressure, in newton meters.

        The same force that :meth:`_evaluate_body_lift_coefficients` writes as
        coefficients, computed here from the flight's values, which are those
        :meth:`compute_forces_and_moments` takes.
        """
        # Reynolds number of the free stream over one meter
        reynolds_per_meter = 0.0
        if dynamic_viscosity is not None:
            viscosity = dynamic_viscosity.get_value_opt(z)
            if viscosity > 0:
                reynolds_per_meter = rho * stream_speed / viscosity
        # Velocity of the surface relative to the air across the axis, over
        # the free-stream speed. The force opposes it.
        u_x = -stream_velocity[0] / stream_speed
        u_y = -stream_velocity[1] / stream_speed
        # Mean diameter of the part, for the Reynolds number of its crossflow
        reynolds = reynolds_per_meter * self.planform_area / self.length
        scale = (
            -0.5
            * rho
            * stream_speed**2
            * finite_length_factor(self._body_fineness, mach)
            * self.planform_area
        )
        if self._body_lift_along_length:
            # A rotation moves the points of the tube ahead of its middle one
            # way and the points behind it the other way
            sum_x, sum_y, moment_x, moment_y = crossflow_force_along_a_tube(
                u_x,
                u_y,
                omega[1] / stream_speed,
                -omega[0] / stream_speed,
                self.length,
                reynolds,
                mach,
            )
            scale /= self.length
            return scale * sum_x, scale * sum_y, -scale * moment_y, scale * moment_x
        drag_x, drag_y = crossflow_force_at_a_point(u_x, u_y, reynolds, mach)
        force_x, force_y = scale * drag_x, scale * drag_y
        # From the center of pressure to the centroid of the side-view area,
        # toward the nose (the surface's own axis runs from the nose to the tail)
        arm = self.cpz - self.planform_centroid
        return force_x, force_y, -arm * force_y, arm * force_x

    def _roll_moment(self, stream_speed, mach, rho, omega):
        """Roll moment from the linear roll coefficients: cant forcing plus
        reduced-rate damping. Returns 0 for surfaces without fins, whose roll
        coefficients are identically zero.
        """
        if self.cl.is_zero:
            return 0.0
        reduced_roll_rate = (
            omega[2] * self.reference_length / (2 * stream_speed)
            if stream_speed > 0
            else 0.0
        )
        # The Barrowman roll coefficients depend only on Mach and the roll rate.
        args = (0.0, 0.0, mach, 0.0, 0.0, 0.0, reduced_roll_rate)
        cl = self.cl.get_value_opt(*args)
        return (
            0.5
            * rho
            * stream_speed**2
            * self.reference_area
            * self.reference_length
            * cl
        )

    def _mach_coefficient(self, func_of_mach, name="coefficient"):
        """Wrap a Mach-only callable into an :class:`AeroCoefficient` that
        depends only on Mach but is callable over the full coefficient argument
        tuple. Storing it at one dimension keeps the Mach table un-smeared and
        evaluates with a single argument in the hot loop.
        """
        return AeroCoefficient(
            func_of_mach,
            depends_on=("mach",),
            control_variables=self._control_axes,
            name=name,
        )
