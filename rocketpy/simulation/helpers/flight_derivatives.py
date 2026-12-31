# pylint: disable=too-many-locals,too-many-statements
import numpy as np

from ...mathutils import Matrix, Vector


def _compute_drag_area(
    flight,
    time,
    stream_velocity_body,
    stream_speed,
    mach,
    density,
    dynamic_viscosity,
    omega,
):
    """Drag coefficient times reference area of the rocket's body, in squared
    meters.

    Selects the power-on/power-off drag curve based on the motor burn state.
    The air brakes' drag is not part of it: they are aerodynamic surfaces,
    summed with the others. The force follows from it as
    ``0.5 * rho * stream_speed * drag_area`` times the velocity of the air
    relative to the rocket: its component along the rocket's axis in a 6-DOF
    phase, the whole vector in a 3-DOF one. The rocket's drag curve is its axial
    force coefficient: at an angle to the air, the normal force of the nose cone,
    fins and tail carries the rest of the drag.

    Parameters
    ----------
    flight : Flight
        Flight object providing the rocket.
    time : float
        Simulation time, used to select the power-on vs power-off drag curve.
    stream_velocity_body : Vector
        Velocity of the air relative to the rocket, in the body frame, in m/s.
        The angle of attack and the sideslip angle are read from it.
    stream_speed : float
        Freestream speed magnitude, in m/s.
    mach : float
        Freestream Mach number.
    density : float
        Atmospheric density, in kg/m^3.
    dynamic_viscosity : float
        Atmospheric dynamic viscosity, in Pa·s. With the density it gives the
        Reynolds number, based on the rocket diameter.
    omega : tuple of float
        Body angular rates ``(omega1, omega2, omega3)``, in rad/s. They are
        passed to the coefficients as the non-dimensional reduced rates
        ``omega * L_ref / (2 * V)``.

    Returns
    -------
    float
        The drag coefficient times the reference area.
    """
    rocket = flight.rocket
    # The inputs of the drag coefficients, in the order they expect them
    alpha = np.arctan2(-stream_velocity_body[1], -stream_velocity_body[2])
    beta = np.arctan2(-stream_velocity_body[0], -stream_velocity_body[2])
    reynolds = (
        density * stream_speed * (2 * rocket.radius) / dynamic_viscosity
        if dynamic_viscosity > 0
        else 0
    )
    reduced_per_length = 1 / (2 * stream_speed) if stream_speed > 0 else 0.0
    reduced = 2 * rocket.radius * reduced_per_length
    drag_7d = (
        rocket.power_on_drag_7d
        if time < rocket.motor.burn_out_time
        else rocket.power_off_drag_7d
    )
    drag_area = rocket.area * drag_7d(
        alpha,
        beta,
        mach,
        reynolds,
        omega[0] * reduced,
        omega[1] * reduced,
        omega[2] * reduced,
    )

    return drag_area


# What a rocket without force effectors adds. Never changed in place.
_NO_VECTOR = Vector([0, 0, 0])


def _effector_thrust(flight, conditions, net_thrust, controls):
    """Return the thrust force, its moment about the center of dry mass and
    the nozzle exit, all in the body frame.

    The motor's net thrust acts along the rocket's axis, through the nozzle
    exit, which is on the axis moved by the thrust eccentricity. The rocket's
    thrust effectors, if it has any, then turn the force and move the nozzle
    exit, each in turn."""
    force = Vector([0, 0, net_thrust])
    nozzle = flight.rocket.nozzle_exit
    names = flight._control_names
    for effector in flight.rocket._thrust_effectors:
        force, nozzle = effector.thrust_and_nozzle(
            force,
            nozzle,
            [controls[name] for name in names.get(effector, ())],
            conditions,
        )
        force, nozzle = Vector(force), Vector(nozzle)
    return force, nozzle ^ force, nozzle


def _effector_force_and_moment(flight, conditions, controls):
    """Return the sum of the force effectors' forces and of their moments
    about the center of dry mass, in the body frame.

    An effector placed somewhere on the rocket (``rocket.add_effector``'s
    ``position``) acts there: the moment of its force about the center of dry
    mass is added to the moment it returns. Both are zero for a rocket without
    force effectors."""
    effectors = flight.rocket._force_effectors
    if not effectors:
        return _NO_VECTOR, _NO_VECTOR
    force, moment = Vector([0, 0, 0]), Vector([0, 0, 0])
    names, points = flight._control_names, flight.rocket._effector_points
    for effector in effectors:
        effector_force, effector_moment = effector.force_and_moment(
            [controls[name] for name in names.get(effector, ())], conditions
        )
        effector_force = Vector(effector_force)
        point = points[effector]
        if point is not None:
            effector_moment = Vector(effector_moment) + (point ^ effector_force)
        force = force + effector_force
        moment = moment + Vector(effector_moment)
    return force, moment


def _surface_forces(  # pylint: disable=too-many-arguments
    flight, t, z, K, Kt, velocity_in_body_frame, w, controls, R1, R2, R3, M1, M2, M3
):
    """Add the forces and moments of the rocket's active aerodynamic surfaces
    to the sums given, in the body frame, and return them.

    Each surface meets the air at its own point: the air at its altitude,
    moving relative to it as the rocket translates and rotates. Its controls,
    if it has any, are read from ``controls`` by name.

    Parameters
    ----------
    flight : Flight
        Flight object providing the rocket and the environment.
    t : float
        Time in seconds, for which surfaces are active.
    z : float
        Altitude of the rocket's center of dry mass, in m.
    K : Matrix
        Rotation from the body frame to the Earth frame.
    Kt : Matrix
        Its transpose.
    velocity_in_body_frame : Vector
        Velocity of the rocket in the body frame, in m/s.
    w : Vector
        Angular velocity of the rocket in the body frame, in rad/s.
    controls : dict
        The flight's control inputs, name to value.
    R1, R2, R3, M1, M2, M3 : float
        The sums to add to, so a caller keeps its own order of summation.

    Returns
    -------
    tuple of float
        ``(R1, R2, R3, M1, M2, M3)`` with the surfaces added.
    """
    rocket, env = flight.rocket, flight.env
    names = flight._control_names
    for aero_surface, _ in rocket.aerodynamic_surfaces:
        if not aero_surface.is_active(t, flight):
            continue
        # Component cp relative to CDM in body frame
        comp_cp = rocket.surfaces_cp_to_cdm[aero_surface]
        # Component absolute velocity in body frame
        comp_vb = velocity_in_body_frame + (w ^ comp_cp)
        # Air at the component's altitude
        comp_z = z + (K @ comp_cp).z
        comp_wind_vx = env.wind_velocity_x.get_value_opt(comp_z)
        comp_wind_vy = env.wind_velocity_y.get_value_opt(comp_z)
        # Component freestream velocity in body frame
        comp_wind_vb = Kt @ Vector([comp_wind_vx, comp_wind_vy, 0])
        comp_stream_velocity = comp_wind_vb - comp_vb
        comp_stream_speed = abs(comp_stream_velocity)
        comp_rho = env.density.get_value_opt(comp_z)
        comp_speed_of_sound = env.speed_of_sound.get_value_opt(comp_z)
        comp_stream_mach = comp_stream_speed / comp_speed_of_sound
        # Forces and moments
        X, Y, Z, M, N, L = aero_surface.compute_forces_and_moments(
            comp_stream_velocity,
            comp_stream_speed,
            comp_stream_mach,
            comp_rho,
            comp_cp,
            w,
            env.density,
            env.dynamic_viscosity,
            comp_z,
            [controls[name] for name in names.get(aero_surface, ())],
        )
        R1 += X
        R2 += Y
        R3 += Z
        M1 += M
        M2 += N
        M3 += L
    return R1, R2, R3, M1, M2, M3


def udot_rail1(flight, t, u, controls, *, post_processing=False, conditions=None):
    """Compute the 1-DOF rail-flight state derivative.

    The rail model advances translation along the launch rail while keeping the
    attitude and angular rates fixed.

    Parameters
    ----------
    flight : Flight
        Flight object containing the environment and the rocket.
    t : float
        Time in seconds.
    u : list
        State vector ``[x, y, z, vx, vy, vz, e0, e1, e2, e3, omega1, omega2, omega3]``.
    controls : dict
        The flight's control inputs, name to value. During the flight
        it is the live dictionary; when a stored row is worked out again, the
        copy stored with that row.
    post_processing : bool, optional
        If ``True``, return this phase's post-process variables instead of the
        state derivative. Default is ``False``.
    conditions : FlightConditions, optional
        The flight at this moment, handed on to the rocket's effectors. The
        equations do not read it themselves. ``None`` for a rocket without
        effectors, continuous laws or parts with states.

    Returns
    -------
    list
        State derivative ``[vx, vy, vz, ax, ay, az, e0dot, e1dot, e2dot, e3dot,
        alpha1, alpha2, alpha3]``. With ``post_processing``, this phase's
        post-process variables in its declared order.
    """
    # Retrieve integration data
    _, _, z, vx, vy, vz, e0, e1, e2, e3, _, _, _ = u

    # Retrieve important quantities
    # Mass
    total_mass_at_t = flight.rocket.total_mass.get_value_opt(t)

    # Get freestream speed
    free_stream_velocity = Vector(
        [
            flight.env.wind_velocity_x.get_value_opt(z) - vx,
            flight.env.wind_velocity_y.get_value_opt(z) - vy,
            -vz,
        ]
    )
    free_stream_speed = abs(free_stream_velocity)
    free_stream_mach = free_stream_speed / flight.env.speed_of_sound.get_value_opt(z)
    rho = flight.env.density.get_value_opt(z)
    K = Matrix.transformation([e0, e1, e2, e3])
    Kt = K.transpose
    stream_velocity_body = Kt @ free_stream_velocity
    dynamic_viscosity = flight.env.dynamic_viscosity.get_value_opt(z)
    drag_area = _compute_drag_area(
        flight,
        t,
        stream_velocity_body,
        free_stream_speed,
        free_stream_mach,
        rho,
        dynamic_viscosity,
        (0, 0, 0),
    )

    # Calculate Forces
    pressure = flight.env.pressure.get_value_opt(z)
    net_thrust = max(
        flight.rocket.motor.thrust.get_value_opt(t)
        + flight.rocket.motor.pressure_thrust(pressure),
        0,
    )
    R3 = 0.5 * rho * free_stream_speed * stream_velocity_body[2] * drag_area
    # On the rail the rocket can only slide along it: only the parts of the
    # forces along its axis move it, so of the surfaces' forces only the
    # axial one is kept (the drag of air brakes, of a generic surface given
    # a cA). The rocket does not turn on the rail.
    _, _, R3, _, _, _ = _surface_forces(
        flight,
        t,
        z,
        K,
        Kt,
        Kt @ Vector([vx, vy, vz]),
        Vector([0, 0, 0]),
        controls,
        0.0,
        0.0,
        R3,
        0.0,
        0.0,
        0.0,
    )
    net_thrust = _effector_thrust(flight, conditions, net_thrust, controls)[0].z
    R3 += _effector_force_and_moment(flight, conditions, controls)[0].z

    # Calculate Linear acceleration
    a3 = (R3 + net_thrust) / total_mass_at_t - (
        e0**2 - e1**2 - e2**2 + e3**2
    ) * flight.env.gravity.get_value_opt(z)
    if a3 > 0:
        ax = 2 * (e1 * e3 + e0 * e2) * a3
        ay = 2 * (e2 * e3 - e0 * e1) * a3
        az = (1 - 2 * (e1**2 + e2**2)) * a3
    else:
        ax, ay, az = 0, 0, 0

    if post_processing:
        # The forces and moments the free-flight equations report, with the
        # rail's own accelerations
        values = list(
            flight.u_dot_generalized.base_derivative(
                t, u, controls, post_processing=True, conditions=conditions
            )
        )
        values[:6] = [ax, ay, az, 0.0, 0.0, 0.0]
        return values

    return [vx, vy, vz, ax, ay, az, 0, 0, 0, 0, 0, 0, 0]


def udot_rail2(flight, t, u, controls, *, post_processing=False, conditions=None):
    """Compute the derivative of the state while only the lower rail button is
    on the rail (tip-off).

    The rocket slides along the rail and is free to pitch and yaw about the
    lower button, while roll is prevented. The accelerations of the free
    rocket, from :func:`u_dot_generalized`, are corrected by a force at the
    button, perpendicular to the rail, and a moment about the rocket axis.
    These are found from three conditions: the acceleration of the button has
    no component perpendicular to the rail (two conditions) and the roll
    angular acceleration is zero. The derivation is in the technical
    documentation, :ref:`Tip-off <tipoff>`.

    Parameters
    ----------
    flight : Flight
        Flight object containing the environment and the rocket.
    t : float
        Time in seconds.
    u : list
        State vector ``[x, y, z, vx, vy, vz, e0, e1, e2, e3, omega1, omega2, omega3]``.
    controls : dict
        The flight's control inputs, name to value. During the flight
        it is the live dictionary; when a stored row is worked out again, the
        copy stored with that row.
    post_processing : bool, optional
        If ``True``, return this phase's post-process variables instead of the
        state derivative. Default is ``False``.
    conditions : FlightConditions, optional
        The flight at this moment, handed on to the rocket's effectors. The
        equations do not read it themselves. ``None`` for a rocket without
        effectors, continuous laws or parts with states.

    Returns
    -------
    list
        State derivative ``[vx, vy, vz, ax, ay, az, e0dot, e1dot, e2dot, e3dot,
        alpha1, alpha2, alpha3]``. With ``post_processing``, this phase's
        post-process variables in its declared order: those of
        :func:`u_dot_generalized`, with the accelerations of the rocket on the
        rail, followed by the force of the lower rail button on the rail along
        body axes 1 and 2, in N.
    """
    u_dot_free = flight.u_dot_generalized
    u_dot = list(u_dot_free.base_derivative(t, u, controls, conditions=conditions))
    a_free = Vector(u_dot[3:6])  # center of dry mass, inertial frame
    alpha_free = Vector(u_dot[10:13])  # body frame
    w = Vector(u[10:13])
    K = Matrix.transformation(u[6:10])
    Kt = K.transpose

    # Positions along the rocket axis, from the center of dry mass
    rocket = flight.rocket
    mass = rocket.total_mass.get_value_opt(t)
    z_cm = -rocket.com_to_cdm_function.get_value_opt(t)
    z_button = (
        rocket.rail_buttons[0].position.z - rocket.center_of_dry_mass_position
    ) * rocket._csys
    r_cm = Vector([0, 0, z_cm])
    r_button = Vector([0, 0, z_button])
    cm_to_button = Vector([0, 0, z_button - z_cm])
    # Inertia about the center of mass (parallel axis theorem)
    shift = mass * z_cm**2
    inertia_cm_inverse = (
        rocket.get_inertia_tensor_at_time(t)
        - Matrix([[shift, 0, 0], [0, shift, 0], [0, 0, 0]])
    ).inverse

    # Unit vector along the rail, in the inertial frame: the rocket axis when
    # the upper button left the rail, the rail the rail phase moved it along
    rail_direction = Matrix.transformation(flight.out_of_rail_state[6:10]) @ Vector(
        [0, 0, 1]
    )
    # Two unit vectors perpendicular to the rail, in the body frame, built
    # from a body axis that is not parallel to the rail
    rail = Kt @ rail_direction
    e1 = rail ^ Vector([1, 0, 0] if abs(rail.x) < 0.9 else [0, 1, 0])
    e1 = e1 / abs(e1)
    e2 = rail ^ e1
    roll_axis = Vector([0, 0, 1])

    # Acceleration of the button if the rocket were free, in the body frame
    a_button_free = (Kt @ a_free) + (alpha_free ^ r_button) + (w ^ (w ^ r_button))

    # Angular acceleration and button acceleration caused by a unit force
    # along e1, a unit force along e2 and a unit roll moment
    alphas = (
        inertia_cm_inverse @ (cm_to_button ^ e1),
        inertia_cm_inverse @ (cm_to_button ^ e2),
        inertia_cm_inverse @ roll_axis,
    )
    a_buttons = (
        e1 / mass + (alphas[0] ^ cm_to_button),
        e2 / mass + (alphas[1] ^ cm_to_button),
        alphas[2] ^ cm_to_button,
    )

    # Force along e1 and e2 and roll moment that meet the three conditions
    response = Matrix(
        [
            [a_button @ e1 for a_button in a_buttons],
            [a_button @ e2 for a_button in a_buttons],
            [alpha @ roll_axis for alpha in alphas],
        ]
    )
    force_1, force_2, roll_moment = response.inverse @ Vector(
        [
            -(a_button_free @ e1),
            -(a_button_free @ e2),
            -(alpha_free @ roll_axis),
        ]
    )

    button_force = e1 * force_1 + e2 * force_2  # on the rocket, body frame
    delta_alpha = alphas[0] * force_1 + alphas[1] * force_2 + alphas[2] * roll_moment
    alpha = alpha_free + delta_alpha
    a_cdm = a_free + K @ (button_force / mass - (delta_alpha ^ r_cm))

    u_dot[3:6] = [a_cdm.x, a_cdm.y, a_cdm.z]
    u_dot[10:13] = [alpha.x, alpha.y, 0.0]  # roll is exactly zero
    if post_processing:
        values = list(
            u_dot_free.base_derivative(
                t, u, controls, post_processing=True, conditions=conditions
            )
        )
        # u_dot_generalized gives the accelerations of the free rocket
        values[:6] = [*u_dot[3:6], *u_dot[10:13]]
        # Force of the lower button on the rail, opposite to the one above
        return [*values, -button_force.x, -button_force.y]
    return u_dot


def u_dot(flight, t, u, controls, *, post_processing=False, conditions=None):
    """Compute the simplified 6DOF free-flight derivative.

    This solver is used for powered ascent and coasting descent without parachutes.
    It uses a simplified rotational treatment relative to
    :func:`u_dot_generalized`.

    Parameters
    ----------
    flight : Flight
        Flight object containing the environment and the rocket.
    t : float
        Time in seconds.
    u : list
        State vector ``[x, y, z, vx, vy, vz, e0, e1, e2, e3, omega1, omega2, omega3]``.
    controls : dict
        The flight's control inputs, name to value. During the flight
        it is the live dictionary; when a stored row is worked out again, the
        copy stored with that row.
    post_processing : bool, optional
        If ``True``, return this phase's post-process variables instead of the
        state derivative. Default is ``False``.
    conditions : FlightConditions, optional
        The flight at this moment, handed on to the rocket's effectors. The
        equations do not read it themselves. ``None`` for a rocket without
        effectors, continuous laws or parts with states.

    Returns
    -------
    list
        State derivative ``[vx, vy, vz, ax, ay, az, e0dot, e1dot, e2dot, e3dot,
        alpha1, alpha2, alpha3]``. With ``post_processing``, this phase's
        post-process variables in its declared order.
    """

    # Retrieve integration data
    _, _, z, vx, vy, vz, e0, e1, e2, e3, omega1, omega2, omega3 = u
    # Determine lift force and moment
    R1, R2, M1, M2, M3 = 0, 0, 0, 0, 0
    # Thrust correction parameters
    pressure = flight.env.pressure.get_value_opt(z)
    motor = flight.rocket.motor
    # Determine current behavior
    if motor.burn_start_time < t < motor.burn_out_time:
        # Motor burning
        # Retrieve important motor quantities
        # Inertias
        motor_I_33_at_t = motor.I_33.get_value_opt(t)
        motor_I_11_at_t = motor.I_11.get_value_opt(t)
        motor_I_33_derivative_at_t = motor.I_33.differentiate(t, dx=1e-6)
        motor_I_11_derivative_at_t = motor.I_11.differentiate(t, dx=1e-6)
        # Mass
        mass_flow_rate_at_t = motor.mass_flow_rate.get_value_opt(t)
        propellant_mass_at_t = motor.propellant_mass.get_value_opt(t)
        # Thrust

        net_thrust = max(
            motor.thrust.get_value_opt(t) + motor.pressure_thrust(pressure),
            0,
        )
    elif t <= motor.burn_start_time:
        # Motor not lit yet: all the propellant is there and none of it flows
        # Inertias
        motor_I_33_at_t = motor.I_33.get_value_opt(t)
        motor_I_11_at_t = motor.I_11.get_value_opt(t)
        motor_I_33_derivative_at_t, motor_I_11_derivative_at_t = 0, 0
        # Mass
        mass_flow_rate_at_t = 0
        propellant_mass_at_t = motor.propellant_mass.get_value_opt(t)
        # thrust
        net_thrust = 0
    else:
        # Motor burned out
        # Inertias
        (
            motor_I_33_at_t,
            motor_I_11_at_t,
            motor_I_33_derivative_at_t,
            motor_I_11_derivative_at_t,
        ) = (0, 0, 0, 0)
        # Mass
        mass_flow_rate_at_t, propellant_mass_at_t = 0, 0
        # thrust
        net_thrust = 0

    # Forces besides the aerodynamic ones and the axial thrust: the sideways
    # thrust of thrust effectors and the force effectors
    extra_x, extra_y = 0.0, 0.0
    if net_thrust != 0 or flight.rocket._thrust_effectors:
        # The jet damping below takes the exhaust along the axis, so a nozzle
        # off the axis changes only the thrust's moment here
        thrust_force, thrust_moment, _ = _effector_thrust(
            flight, conditions, net_thrust, controls
        )
        extra_x, extra_y, net_thrust = thrust_force
        M1 += thrust_moment.x
        M2 += thrust_moment.y
        M3 += thrust_moment.z

    # Retrieve important quantities
    # Inertias
    rocket_dry_I_33 = flight.rocket.dry_I_33
    rocket_dry_I_11 = flight.rocket.dry_I_11
    # Mass
    rocket_dry_mass = flight.rocket.dry_mass  # already with motor's dry mass
    total_mass_at_t = propellant_mass_at_t + rocket_dry_mass
    mu = (propellant_mass_at_t * rocket_dry_mass) / (
        propellant_mass_at_t + rocket_dry_mass
    )
    # Geometry
    # b = -flight.rocket.distance_rocket_propellant
    b = (
        -(
            flight.rocket.center_of_propellant_position.get_value_opt(0)
            - flight.rocket.center_of_dry_mass_position
        )
        * flight.rocket._csys
    )
    c = flight.rocket.nozzle_to_cdm
    nozzle_radius = flight.rocket.motor.nozzle_radius
    # Prepare transformation matrix
    a11 = 1 - 2 * (e2**2 + e3**2)
    a12 = 2 * (e1 * e2 - e0 * e3)
    a13 = 2 * (e1 * e3 + e0 * e2)
    a21 = 2 * (e1 * e2 + e0 * e3)
    a22 = 1 - 2 * (e1**2 + e3**2)
    a23 = 2 * (e2 * e3 - e0 * e1)
    a31 = 2 * (e1 * e3 - e0 * e2)
    a32 = 2 * (e2 * e3 + e0 * e1)
    a33 = 1 - 2 * (e1**2 + e2**2)
    # Transformation matrix: (123) -> (XYZ)
    K = Matrix([[a11, a12, a13], [a21, a22, a23], [a31, a32, a33]])
    Kt = K.transpose

    # Calculate Forces and Moments
    # Get freestream speed
    wind_velocity_x = flight.env.wind_velocity_x.get_value_opt(z)
    wind_velocity_y = flight.env.wind_velocity_y.get_value_opt(z)
    speed_of_sound = flight.env.speed_of_sound.get_value_opt(z)
    free_stream_velocity = Vector([wind_velocity_x - vx, wind_velocity_y - vy, -vz])
    free_stream_speed = abs(free_stream_velocity)
    free_stream_mach = free_stream_speed / speed_of_sound
    stream_velocity_body = Kt @ free_stream_velocity

    # Determine aerodynamics forces
    # Determine Drag Force
    rho = flight.env.density.get_value_opt(z)
    dynamic_viscosity = flight.env.dynamic_viscosity.get_value_opt(z)
    drag_area = _compute_drag_area(
        flight,
        t,
        stream_velocity_body,
        free_stream_speed,
        free_stream_mach,
        rho,
        dynamic_viscosity,
        (omega1, omega2, omega3),
    )
    # The drag curve is the axial force coefficient, so the drag follows the
    # air moving along the rocket's axis: zero sideways, reversed tail first
    R3 = 0.5 * rho * free_stream_speed * stream_velocity_body[2] * drag_area
    # Off center moment
    M1 += flight.rocket.cp_eccentricity_y * R3
    M2 -= flight.rocket.cp_eccentricity_x * R3
    # Get rocket velocity in body frame
    vx_b = a11 * vx + a21 * vy + a31 * vz
    vy_b = a12 * vx + a22 * vy + a32 * vz
    vz_b = a13 * vx + a23 * vy + a33 * vz
    # Calculate lift and moment for each component of the rocket
    velocity_in_body_frame = Vector([vx_b, vy_b, vz_b])
    w = Vector([omega1, omega2, omega3])
    R1, R2, R3, M1, M2, M3 = _surface_forces(
        flight, t, z, K, Kt, velocity_in_body_frame, w, controls, R1, R2, R3, M1, M2, M3
    )
    # Off center moment
    M3 += flight.rocket.cp_eccentricity_x * R2 - flight.rocket.cp_eccentricity_y * R1

    # The aerodynamic moments are taken about the center of dry mass, but the
    # angular equations below hold about the system's center of mass, which
    # sits ``a`` behind it (toward the propellant) while there is propellant.
    # Transfer the lateral forces' moment to that point: M_cm = M_cdm + a z x R.
    # The reported M1, M2 stay about the center of dry mass, as in the
    # generalized equations.
    a = b * mu / rocket_dry_mass  # = b * m_prop / m_total
    effector_force, effector_moment = _effector_force_and_moment(
        flight, conditions, controls
    )
    extra_x += effector_force.x
    extra_y += effector_force.y
    extra_z = effector_force.z
    M1_cm = M1 + effector_moment.x - a * (R2 + extra_y)
    M2_cm = M2 + effector_moment.y + a * (R1 + extra_x)
    M3_total = M3 + effector_moment.z

    # Calculate derivatives
    # Angular acceleration
    alpha1 = (
        M1_cm
        - (
            omega2
            * omega3
            * (
                rocket_dry_I_33
                + motor_I_33_at_t
                - rocket_dry_I_11
                - motor_I_11_at_t
                - mu * b**2
            )
            + omega1
            * (
                (
                    motor_I_11_derivative_at_t
                    + mass_flow_rate_at_t
                    * rocket_dry_mass**2
                    * (b / total_mass_at_t) ** 2
                )
                - mass_flow_rate_at_t
                * ((nozzle_radius / 2) ** 2 + (c - b * mu / rocket_dry_mass) ** 2)
            )
        )
    ) / (rocket_dry_I_11 + motor_I_11_at_t + mu * b**2)
    alpha2 = (
        M2_cm
        - (
            omega1
            * omega3
            * (
                rocket_dry_I_11
                + motor_I_11_at_t
                + mu * b**2
                - rocket_dry_I_33
                - motor_I_33_at_t
            )
            + omega2
            * (
                (
                    motor_I_11_derivative_at_t
                    + mass_flow_rate_at_t
                    * rocket_dry_mass**2
                    * (b / total_mass_at_t) ** 2
                )
                - mass_flow_rate_at_t
                * ((nozzle_radius / 2) ** 2 + (c - b * mu / rocket_dry_mass) ** 2)
            )
        )
    ) / (rocket_dry_I_11 + motor_I_11_at_t + mu * b**2)
    alpha3 = (
        M3_total
        - omega3
        * (motor_I_33_derivative_at_t - mass_flow_rate_at_t * (nozzle_radius**2) / 2)
    ) / (rocket_dry_I_33 + motor_I_33_at_t)
    # Euler parameters derivative
    e0dot = 0.5 * (-omega1 * e1 - omega2 * e2 - omega3 * e3)
    e1dot = 0.5 * (omega1 * e0 + omega3 * e2 - omega2 * e3)
    e2dot = 0.5 * (omega2 * e0 - omega3 * e1 + omega1 * e3)
    e3dot = 0.5 * (omega3 * e0 + omega2 * e1 - omega1 * e2)
    # Linear acceleration. The propellant sits on the rocket axis (body
    # axis 3), a distance b behind the center of dry mass.
    L = [
        (
            R1
            + extra_x
            + b * propellant_mass_at_t * (alpha2 + omega1 * omega3)
            - 2 * c * mass_flow_rate_at_t * omega2
        )
        / total_mass_at_t,
        (
            R2
            + extra_y
            + b * propellant_mass_at_t * (-alpha1 + omega2 * omega3)
            + 2 * c * mass_flow_rate_at_t * omega1
        )
        / total_mass_at_t,
        (R3 + extra_z - b * propellant_mass_at_t * (omega1**2 + omega2**2) + net_thrust)
        / total_mass_at_t,
    ]
    ax, ay, az = K @ Vector(L)
    az -= flight.env.gravity.get_value_opt(z)  # Include gravity

    # Coriolis acceleration
    _, w_earth_y, w_earth_z = flight.env.earth_rotation_vector
    ax -= 2 * (vz * w_earth_y - vy * w_earth_z)
    ay -= 2 * (vx * w_earth_z)
    az -= 2 * (-vx * w_earth_y)

    # Create u_dot
    u_dot = [
        vx,
        vy,
        vz,
        ax,
        ay,
        az,
        e0dot,
        e1dot,
        e2dot,
        e3dot,
        alpha1,
        alpha2,
        alpha3,
    ]

    if post_processing:
        return [
            ax,
            ay,
            az,
            alpha1,
            alpha2,
            alpha3,
            R1,
            R2,
            R3,
            M1,
            M2,
            M3,
            net_thrust,
        ]
    return u_dot


def u_dot_generalized_3dof(
    flight, t, u, controls, *, post_processing=False, conditions=None
):
    """Compute the 3DOF free-flight derivative with weathercocking.

    The model advances translational motion with variable mass while using a kinematic
    alignment rule for the attitude evolution. It does not integrate full rigid-body
    rotational dynamics.

    Parameters
    ----------
    flight : Flight
        Flight object containing the environment and the rocket.
    t : float
        Time in seconds.
    u : list
        State vector ``[x, y, z, vx, vy, vz, e0, e1, e2, e3, omega1, omega2, omega3]``.
    controls : dict
        The flight's control inputs, name to value. During the flight
        it is the live dictionary; when a stored row is worked out again, the
        copy stored with that row.
    post_processing : bool, optional
        If ``True``, return this phase's post-process variables instead of the
        state derivative. Default is ``False``.
    conditions : FlightConditions, optional
        The flight at this moment, handed on to the rocket's effectors. The
        equations do not read it themselves. ``None`` for a rocket without
        effectors, continuous laws or parts with states.

    Returns
    -------
    list
        State derivative ``[vx, vy, vz, ax, ay, az, e0_dot, e1_dot, e2_dot, e3_dot,
        alpha1, alpha2, alpha3]``. With ``post_processing``, this phase's
        post-process variables in its declared order.
    """
    # Unpack state
    _, _, z, vx, vy, vz, e0, e1, e2, e3, omega1, omega2, omega3 = u

    # Define vectors
    v = Vector([vx, vy, vz])
    w = Vector([omega1, omega2, omega3])

    # Mass and transformation
    total_mass = flight.rocket.total_mass.get_value_opt(t)
    K = Matrix.transformation([e0, e1, e2, e3])
    Kt = K.transpose

    # Atmospheric and wind data
    rho = flight.env.density.get_value_opt(z)
    wind_vx = flight.env.wind_velocity_x.get_value_opt(z)
    wind_vy = flight.env.wind_velocity_y.get_value_opt(z)
    wind_velocity = Vector([wind_vx, wind_vy, 0])

    free_stream_velocity = wind_velocity - v
    free_stream_speed = abs(free_stream_velocity)
    speed_of_sound = flight.env.speed_of_sound.get_value_opt(z)
    mach = free_stream_speed / speed_of_sound
    stream_velocity_body = Kt @ free_stream_velocity
    dynamic_viscosity = flight.env.dynamic_viscosity.get_value_opt(z)

    # Drag of the rocket body. A 3-DOF phase does not model the
    # rocket's attitude, so the drag acts against the velocity of the rocket
    # relative to the air instead of along the body axis.
    drag_area = _compute_drag_area(
        flight,
        t,
        stream_velocity_body,
        free_stream_speed,
        mach,
        rho,
        dynamic_viscosity,
        (omega1, omega2, omega3),
    )
    R1, R2, R3 = stream_velocity_body * (0.5 * rho * free_stream_speed * drag_area)

    # The surfaces' forces; a 3-DOF phase models no moments
    R1, R2, R3, _, _, _ = _surface_forces(
        flight, t, z, K, Kt, Kt @ v, w, controls, R1, R2, R3, 0.0, 0.0, 0.0
    )

    # Thrust and weight
    # Calculate net thrust including pressure thrust correction if motor is burning
    if flight.rocket.motor.burn_start_time < t < flight.rocket.motor.burn_out_time:
        pressure = flight.env.pressure.get_value_opt(z)
        net_thrust = max(
            flight.rocket.motor.thrust.get_value_opt(t)
            + flight.rocket.motor.pressure_thrust(pressure),
            0,
        )
    else:
        net_thrust = 0
    gravity = flight.env.gravity.get_value_opt(z)
    weight_body = Kt @ Vector([0, 0, -total_mass * gravity])

    # A 3-DOF phase takes the forces of the thrust and of the force
    # effectors, not their moments
    thrust_force, _, _ = _effector_thrust(flight, conditions, net_thrust, controls)
    net_thrust = thrust_force.z
    total_force = (
        thrust_force
        + weight_body
        + Vector([R1, R2, R3])
        + _effector_force_and_moment(flight, conditions, controls)[0]
    )

    # Dynamics
    v_dot = K @ (total_force / total_mass)
    r_dot = [vx, vy, vz]
    # Weathercocking: evolve body axis direction toward relative wind
    # The body z-axis (attitude vector) should align with -freestream_velocity
    weathercock_coeff = getattr(flight.rocket, "weathercock_coeff", 0.0)
    if weathercock_coeff > 0 and free_stream_speed > 1e-6:
        # Current body z-axis in inertial frame (attitude vector)
        # From rotation matrix: column 3 gives the body z-axis in inertial frame
        body_z_inertial = Vector(
            [
                2 * (e1 * e3 + e0 * e2),
                2 * (e2 * e3 - e0 * e1),
                1 - 2 * (e1**2 + e2**2),
            ]
        )

        # Desired direction: opposite of freestream velocity (into the wind)
        # This is the direction the rocket nose should point
        # Division by free_stream_speed ensures the result is a unit vector
        desired_direction = -free_stream_velocity / free_stream_speed

        # Compute rotation axis (cross product of current and desired)
        rotation_axis = body_z_inertial ^ desired_direction
        rotation_axis_mag = abs(rotation_axis)

        # Determine omega_body based on alignment state
        omega_body = None

        if rotation_axis_mag > 1e-8:
            # Normal case: compute angular velocity from misalignment
            rotation_axis = rotation_axis / rotation_axis_mag

            # The magnitude of the cross product of two unit vectors equals
            # the sine of the angle between them
            sin_angle = min(1.0, max(-1.0, rotation_axis_mag))

            # Angular velocity magnitude proportional to misalignment angle
            omega_mag = weathercock_coeff * sin_angle

            # Angular velocity in inertial frame, then transform to body frame
            omega_body = Kt @ (rotation_axis * omega_mag)
        else:
            # Check if aligned or anti-aligned using dot product
            dot = body_z_inertial @ desired_direction
            if dot < -0.999:  # Anti-aligned
                # Choose an arbitrary perpendicular axis
                x_axis = Vector([1.0, 0.0, 0.0])
                perp_axis = body_z_inertial ^ x_axis
                if abs(perp_axis) < 1e-6:
                    y_axis = Vector([0.0, 1.0, 0.0])
                    perp_axis = body_z_inertial ^ y_axis
                    if abs(perp_axis) < 1e-6:
                        raise ValueError(
                            "Cannot determine a valid rotation axis: "
                            "body_z_inertial is parallel to both x and y axes."
                        )
                rotation_axis = perp_axis.unit_vector
                # 180 degree rotation: sin(angle) = 1
                omega_mag = weathercock_coeff * 1.0
                omega_body = Kt @ (rotation_axis * omega_mag)
            # else: aligned (dot > 0.999) - no rotation needed, omega_body stays None

        # Compute quaternion derivatives from omega_body
        if omega_body is not None:
            omega1_wc, omega2_wc, omega3_wc = (
                omega_body.x,
                omega_body.y,
                omega_body.z,
            )
            e0_dot = 0.5 * (-omega1_wc * e1 - omega2_wc * e2 - omega3_wc * e3)
            e1_dot = 0.5 * (omega1_wc * e0 + omega3_wc * e2 - omega2_wc * e3)
            e2_dot = 0.5 * (omega2_wc * e0 - omega3_wc * e1 + omega1_wc * e3)
            e3_dot = 0.5 * (omega3_wc * e0 + omega2_wc * e1 - omega1_wc * e2)
            e_dot = [e0_dot, e1_dot, e2_dot, e3_dot]
        else:
            e_dot = [0, 0, 0, 0]
        w_dot = [0, 0, 0]  # No angular acceleration in 3DOF model
    else:
        # No weathercocking or negligible freestream speed
        e_dot = [0, 0, 0, 0]
        w_dot = [0, 0, 0]

    u_dot = [*r_dot, *v_dot, *e_dot, *w_dot]

    if post_processing:
        # A 3-DOF phase models no aerodynamic moments, so M1, M2 and M3 are
        # reported as zero.
        return [*v_dot, *w_dot, R1, R2, R3, 0.0, 0.0, 0.0, net_thrust]

    return u_dot


def u_dot_generalized(
    flight, t, u, controls, *, post_processing=False, conditions=None
):
    """Compute the full 6DOF generalized flight derivative.

    This is the highest-fidelity rigid-body flight solver in this module. It
    accounts for variable mass, changing inertia, aerodynamic surface loads,
    thrust eccentricity, and Earth-rotation effects.

    Parameters
    ----------
    flight : Flight
        Flight object containing the environment and the rocket.
    t : float
        Time in seconds.
    u : list
        State vector ``[x, y, z, vx, vy, vz, e0, e1, e2, e3, omega1, omega2, omega3]``.
    controls : dict
        The flight's control inputs, name to value. During the flight
        it is the live dictionary; when a stored row is worked out again, the
        copy stored with that row.
    post_processing : bool, optional
        If ``True``, return this phase's post-process variables instead of the
        state derivative. Default is ``False``.
    conditions : FlightConditions, optional
        The flight at this moment, handed on to the rocket's effectors. The
        equations do not read it themselves. ``None`` for a rocket without
        effectors, continuous laws or parts with states.

    Returns
    -------
    list
        State derivative ``[vx, vy, vz, ax, ay, az, e0_dot, e1_dot, e2_dot, e3_dot,
        alpha1, alpha2, alpha3]``. With ``post_processing``, this phase's
        post-process variables in its declared order.
    """
    # Retrieve integration data
    _, _, z, vx, vy, vz, e0, e1, e2, e3, omega1, omega2, omega3 = u

    # Create necessary vectors
    # r = Vector([x, y, z])  # CDM position vector
    v = Vector([vx, vy, vz])  # CDM velocity vector
    w = Vector([omega1, omega2, omega3])  # Angular velocity vector

    # Retrieve necessary quantities
    ## Rocket mass
    total_mass = flight.rocket.total_mass.get_value_opt(t)
    total_mass_dot = flight.rocket.total_mass_flow_rate.get_value_opt(t)
    total_mass_ddot = flight.rocket.total_mass_flow_rate.differentiate_complex_step(t)
    ## CM position vector and time derivatives relative to CDM in body frame.
    ## ``com_to_cdm_function`` runs from the center of mass to the center of
    ## dry mass, so the position of the center of mass is its negative. Every
    ## term linear in r_CM below (the transfer of the forces' moment to the
    ## center of mass, the gravity moment, the mass-flow Coriolis terms) needs
    ## the position itself.
    r_CM_z = flight.rocket.com_to_cdm_function
    r_CM_t = -r_CM_z.get_value_opt(t)
    r_CM = Vector([0, 0, r_CM_t])
    r_CM_dot = Vector([0, 0, -r_CM_z.differentiate_complex_step(t)])
    r_CM_ddot = Vector([0, 0, -r_CM_z.differentiate(t, order=2)])
    ## Inertia tensor
    inertia_tensor = flight.rocket.get_inertia_tensor_at_time(t)
    ## Inertia tensor time derivative in the body frame
    I_dot = flight.rocket.get_inertia_tensor_derivative_at_time(t)

    # Calculate the Inertia tensor relative to CM
    H = (r_CM.cross_matrix @ -r_CM.cross_matrix) * total_mass
    I_CM = inertia_tensor - H

    # Prepare transformation matrices
    K = Matrix.transformation([e0, e1, e2, e3])
    Kt = K.transpose

    # Compute aerodynamic forces and moments
    R1, R2, R3, M1, M2, M3 = 0, 0, 0, 0, 0, 0

    ## Drag force
    rho = flight.env.density.get_value_opt(z)
    wind_velocity_x = flight.env.wind_velocity_x.get_value_opt(z)
    wind_velocity_y = flight.env.wind_velocity_y.get_value_opt(z)
    wind_velocity = Vector([wind_velocity_x, wind_velocity_y, 0])
    free_stream_velocity = wind_velocity - v
    free_stream_speed = abs(free_stream_velocity)
    speed_of_sound = flight.env.speed_of_sound.get_value_opt(z)
    free_stream_mach = free_stream_speed / speed_of_sound
    stream_velocity_body = Kt @ free_stream_velocity
    dynamic_viscosity = flight.env.dynamic_viscosity.get_value_opt(z)

    if flight.rocket.motor.burn_start_time < t < flight.rocket.motor.burn_out_time:
        pressure = flight.env.pressure.get_value_opt(z)
        net_thrust = max(
            flight.rocket.motor.thrust.get_value_opt(t)
            + flight.rocket.motor.pressure_thrust(pressure),
            0,
        )
    else:
        net_thrust = 0
    drag_area = _compute_drag_area(
        flight,
        t,
        stream_velocity_body,
        free_stream_speed,
        free_stream_mach,
        rho,
        dynamic_viscosity,
        (omega1, omega2, omega3),
    )
    # The drag curve is the axial force coefficient, so the drag follows the
    # air moving along the rocket's axis: zero sideways, reversed tail first
    R3 = 0.5 * rho * free_stream_speed * stream_velocity_body[2] * drag_area
    # Calculate lift and moment for each component of the rocket
    R1, R2, R3, M1, M2, M3 = _surface_forces(
        flight, t, z, K, Kt, Kt @ v, w, controls, R1, R2, R3, M1, M2, M3
    )

    # Off center moment. The exhaust leaves at the nozzle exit (``r_NOZ``,
    # from the center of dry mass, in the body frame), which the mass flow
    # terms (jet damping) below read
    thrust_force, thrust_moment, r_NOZ = _effector_thrust(
        flight, conditions, net_thrust, controls
    )
    net_thrust = thrust_force.z
    ## Nozzle gyration tensor: the rocket's, moved with the nozzle exit when a
    ## thrust effector moved it
    S_nozzle = flight.rocket.nozzle_gyration_tensor
    nozzle_exit = flight.rocket.nozzle_exit
    if r_NOZ is not nozzle_exit:
        S_nozzle = (
            S_nozzle
            + (r_NOZ.cross_matrix @ -r_NOZ.cross_matrix)
            - (nozzle_exit.cross_matrix @ -nozzle_exit.cross_matrix)
        )
    M1 += flight.rocket.cp_eccentricity_y * R3 + thrust_moment.x
    M2 += thrust_moment.y - flight.rocket.cp_eccentricity_x * R3
    M3 += thrust_moment.z
    M3 += flight.rocket.cp_eccentricity_x * R2 - flight.rocket.cp_eccentricity_y * R1

    weight_in_body_frame = Kt @ Vector(
        [0, 0, -total_mass * flight.env.gravity.get_value_opt(z)]
    )

    T00 = total_mass * r_CM
    T03 = 2 * total_mass_dot * (r_NOZ - r_CM) - 2 * total_mass * r_CM_dot
    T04 = (
        thrust_force
        - total_mass * r_CM_ddot
        - 2 * total_mass_dot * r_CM_dot
        + total_mass_ddot * (r_NOZ - r_CM)
    )
    T05 = total_mass_dot * S_nozzle - I_dot

    T20 = (
        ((w ^ T00) ^ w) + (w ^ T03) + T04 + weight_in_body_frame + Vector([R1, R2, R3])
    )

    T21 = (
        ((inertia_tensor @ w) ^ w)
        + T05 @ w
        - (weight_in_body_frame ^ r_CM)
        + Vector([M1, M2, M3])
    )
    effector_force, effector_moment = _effector_force_and_moment(
        flight, conditions, controls
    )
    T20 = T20 + effector_force
    T21 = T21 + effector_moment

    # Angular velocity derivative
    w_dot = I_CM.inverse @ (T21 + (T20 ^ r_CM))

    # Euler parameters derivative
    e_dot = [
        0.5 * (-omega1 * e1 - omega2 * e2 - omega3 * e3),
        0.5 * (omega1 * e0 + omega3 * e2 - omega2 * e3),
        0.5 * (omega2 * e0 - omega3 * e1 + omega1 * e3),
        0.5 * (omega3 * e0 + omega2 * e1 - omega1 * e2),
    ]

    # Velocity vector derivative + Coriolis acceleration. T20 / m is the
    # acceleration of the center of dry mass plus w_dot x r_CM, the part of the
    # center of mass' acceleration the angular acceleration gives it about
    # the center of dry mass.
    w_earth = Vector(flight.env.earth_rotation_vector)
    v_dot = K @ (T20 / total_mass + (r_CM ^ w_dot)) - 2 * (w_earth ^ v)

    # Position vector derivative
    r_dot = [vx, vy, vz]

    # Create u_dot
    u_dot = [*r_dot, *v_dot, *e_dot, *w_dot]

    if post_processing:
        return [*v_dot, *w_dot, R1, R2, R3, M1, M2, M3, net_thrust]

    return u_dot


def u_dot_parachute(flight, t, u, controls, *, post_processing=False, parachute):  # pylint: disable=unused-argument
    """Compute the parachute descent derivative.

    Only position and velocity actually move under a parachute. The attitude and
    angular rates are held fixed at their values when the parachute deployed, so
    their derivatives are zero, but they are still part of this phase's state,
    so that the descent reports the full canonical state.

    Parameters
    ----------
    flight : Flight
        Flight object containing the environment and the rocket.
    t : float
        Time in seconds.
    u : list
        State vector ``[x, y, z, vx, vy, vz, e0, e1, e2, e3, w1, w2, w3]``. Only
        the position and velocity are read; the attitude and angular rates come
        along unchanged.
    controls : dict
        The flight's control inputs. A parachute descent reads none of them.
    post_processing : bool, optional
        If ``True``, return this phase's post-process variables instead of the
        state derivative. Default is ``False``.
    parachute : Parachute
        The parachute descending during this phase, supplying the drag area,
        radius, height and added-mass coefficient. Fixed onto this function
        when the descent phase begins.

    Returns
    -------
    list
        State derivative ``[vx, vy, vz, ax, ay, az, 0, 0, 0, 0, 0, 0, 0]``. With
        ``post_processing``, this phase's post-process variables in its declared
        order.
    """
    # Get relevant state data
    z, vx, vy, vz = u[2:6]

    # Get atmospheric data
    rho = flight.env.density.get_value_opt(z)
    wind_velocity_x = flight.env.wind_velocity_x.get_value_opt(z)
    wind_velocity_y = flight.env.wind_velocity_y.get_value_opt(z)

    # Get the mass of the rocket
    mp = flight.rocket.dry_mass

    # to = 1.2
    # eta = 1
    # Rdot = (6 * R * (1 - eta) / (1.2**6)) * (
    #     (1 - eta) * t**5 + eta * (to**3) * (t**2)
    # )
    # Rdot = 0

    # tf = 8 * nominal diameter / velocity at line stretch

    # Calculate added mass
    ma = (
        parachute.added_mass_coefficient
        * rho
        * (2 / 3)
        * np.pi
        * parachute.radius**2
        * parachute.height
    )

    # Calculate freestream speed
    freestream_x = vx - wind_velocity_x
    freestream_y = vy - wind_velocity_y
    freestream_z = vz
    free_stream_speed = (freestream_x**2 + freestream_y**2 + freestream_z**2) ** 0.5

    # Determine drag force
    pseudo_drag = -0.5 * rho * parachute.cd_s * free_stream_speed
    # pseudo_drag = pseudo_drag - ka * rho * 4 * np.pi * (R**2) * Rdot
    Dx = pseudo_drag * freestream_x  # add eta efficiency for wake
    Dy = pseudo_drag * freestream_y
    Dz = pseudo_drag * freestream_z
    ax = Dx / (mp + ma)
    ay = Dy / (mp + ma)
    az = (Dz - mp * flight.env.gravity.get_value_opt(z)) / (mp + ma)

    # Add coriolis acceleration
    _, w_earth_y, w_earth_z = flight.env.earth_rotation_vector
    ax -= 2 * (vz * w_earth_y - vy * w_earth_z)
    ay -= 2 * (vx * w_earth_z)
    az -= 2 * (-vx * w_earth_y)

    if post_processing:
        return [ax, ay, az, Dx, Dy, Dz]

    return [vx, vy, vz, ax, ay, az, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
