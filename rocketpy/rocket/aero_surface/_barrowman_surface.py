import math

import numpy as np

from rocketpy.mathutils.vector_matrix import Matrix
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

    The coefficients ``cN``, ``cY`` and ``cl`` hold that force, and the
    simulation computes it from them, so what is read or plotted is what
    flies. The slopes ``cN_alpha`` and ``cY_beta`` are used for the stability
    margin and the center of pressure.

    The parts of the rocket's body (nose cones, body tubes and tails) also
    have a body lift: the drag of the air that crosses them sideways, which
    grows with the square of the sine of the angle of attack and acts at the
    centroid of the part's side-view area (see ``_body_lift.py``). It is in
    ``cN`` and ``cY``, and in ``cm`` and ``cn`` since it does not act at
    ``cpz``. It is only there once the rocket has a body tube, which is how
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

    # Side-view area of the surface, in square meters, and the distance from
    # its top to the centroid of that area, in meters. Zero for fins, which
    # are not part of the body.
    planform_area = 0.0
    planform_centroid = 0.0
    # Length of the rocket's whole body divided by the rocket's diameter. The
    # rocket sets it once it has a body tube; ``None`` means no body lift.
    _body_fineness = None
    # Whether the body lift is summed along the surface's length, as for a
    # body tube, or taken as one force at the centroid of the side-view area
    _body_lift_along_length = False

    @property
    def _has_body_lift(self):
        """Whether the surface is a body part of a rocket with a body tube."""
        return self._body_fineness is not None and self.planform_area > 0

    def _set_body_fineness(self, fineness):
        """Take the length-to-diameter ratio of the rocket's whole body, or
        ``None`` for a rocket without a body tube, and rebuild the
        coefficients if it changed. The rocket calls this, and what it gives
        follows from the surfaces and their positions, which the rocket
        already watches: the change is not counted as one of the surface."""
        if fineness == self._body_fineness:
            return
        self._body_fineness = fineness
        if self.planform_area > 0 and hasattr(self, "cN_alpha"):
            self.evaluate_coefficients()
            self._evaluate_stability_derivatives()

    def _geometry_changed(self):
        """Rebuild the coefficients after a change to the geometry, and count
        the change so the rockets using this surface update too."""
        if not hasattr(self, "cN_alpha"):
            return  # Still being built: the constructor builds the coefficients
        self.evaluate_coefficients()
        self._evaluate_stability_derivatives()
        self._version += 1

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
        if self._has_body_lift:
            self._evaluate_body_lift_coefficients()
        else:
            total_normal = self._as_coefficient(
                lambda alpha_total, mach: clalpha.get_value_opt(mach) * alpha_total,
                "cN",
            )
            c_normal, c_side = self._split_along_crossflow(total_normal, ("cN", "cY"))
            self.cN = self._as_coefficient(c_normal, "cN")
            self.cY = self._as_coefficient(c_side, "cY")
            if self.planform_area > 0:
                # A body part that lost its body lift (the rocket no longer
                # has a body tube)
                self.cm = self._as_coefficient(0, "cm")
                self.cn = self._as_coefficient(0, "cn")
                self._needs_reynolds = False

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
