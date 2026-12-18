"""The Rocket that a group of stages and payloads flies as.

Flight flies one Rocket. While several stages fly stacked, or a stage
carries payloads, Mission flies a Rocket built from them here. It is
always a new Rocket: the stages' own Rockets are never changed or copied,
so a sensor, a controller or an effector stays the object the user added,
and what an event reads from a sensor is what that sensor measures. Flight
resets each sensor when it starts, so after a mission a sensor holds the
readings of the last Flight it flew in; each Flight's ``sensor_history``
keeps its own.

Every part of a Rocket has a rule below, in ``PART_RULES``. A test fails
when Rocket gains an attribute that has none, so that a new part is never
silently left behind when stages fly together.
"""

from rocketpy.control.controllable import ThrustEffector
from rocketpy.mathutils.vector_matrix import Vector
from rocketpy.motors.empty_motor import EmptyMotor
from rocketpy.rocket.aero_surface.aero_coefficient import AeroCoefficient
from rocketpy.rocket.aero_surface.air_brakes import AirBrakes
from rocketpy.rocket.point_mass_rocket import PointMassRocket
from rocketpy.rocket.rocket import Rocket
from rocketpy.tools import parallel_axis_theorem_from_com

# How the Rocket of a group gets each attribute a Rocket keeps. "given" ones
# are worked out here and given to the Rocket, "carried" ones are the
# stages' parts added to it, and "derived" ones the Rocket works out itself
# from the others.
PART_RULES = {
    # Given: the sums of every stage and payload aboard
    "mass": "given: structure of the firing stage, full mass of the others",
    "center_of_mass_without_motor": "given: center of that mass",
    "I_11_without_motor": "given: parallel axis theorem, each part about its CoM",
    "I_22_without_motor": "given: as I_11",
    "I_33_without_motor": "given: summed",
    "I_12_without_motor": "given: summed, the stages share one axis",
    "I_13_without_motor": "given: summed, the stages share one axis",
    "I_23_without_motor": "given: summed, the stages share one axis",
    "radius": "given: the largest stage's",
    "coordinate_system_orientation": "given: the stages', all the same",
    "_length": "given: a lone stage's own, otherwise None",
    "_power_off_drag_7d": "given: as set, else a lone stage's own, else stack_drag",
    "_power_on_drag_7d": "given: as _power_off_drag_7d",
    # Carried: the stages' own parts
    "motor": "carried: the firing stage's, an EmptyMotor while none fires",
    "motor_position": "carried: the firing stage's",
    "aerodynamic_surfaces": "carried: every stage's at its place, or a full_body",
    "rail_buttons": "carried: the lowest stage that has any",
    "parachutes": "carried: a lone stage's only",
    "sensors": "carried: every stage's, at its place",
    "sensors_by_name": "carried: with the sensors",
    "_sensor_events": "carried: with the sensors",
    "_controllers": "carried: every stage's",
    "_continuous_controllers": "carried: every stage's",
    "effectors": "carried: every stage's, at its place, see effector rule",
    "cm_eccentricity_x": "carried: lone stage's, else mass-weighted",
    "cm_eccentricity_y": "carried: as cm_eccentricity_x",
    "cp_eccentricity_x": "carried: when every stage has the same, else raise",
    "cp_eccentricity_y": "carried: as cp_eccentricity_x",
    "thrust_eccentricity_x": "carried: the firing stage's",
    "thrust_eccentricity_y": "carried: the firing stage's",
    "stability_phase": "carried: the bottom stage's",
    # Derived by the Rocket from the above
    **dict.fromkeys(
        (
            "I_11",
            "I_22",
            "I_33",
            "I_12",
            "I_13",
            "I_23",
            "dry_I_11",
            "dry_I_22",
            "dry_I_33",
            "dry_I_12",
            "dry_I_13",
            "dry_I_23",
            "area",
            "_csys",
            "center_of_dry_mass_position",
            "center_of_mass",
            "center_of_propellant_position",
            "com_to_cdm_function",
            "dry_mass",
            "total_mass",
            "total_mass_flow_rate",
            "reduced_mass",
            "structural_mass_ratio",
            "thrust_to_weight",
            "motor_center_of_dry_mass_position",
            "motor_center_of_mass_position",
            "nozzle_position",
            "nozzle_exit",
            "nozzle_gyration_tensor",
            "nozzle_to_cdm",
            "power_off_drag_by_mach",
            "power_on_drag_by_mach",
            "surfaces_cp_to_cdm",
            "_surfaces_at_center_of_dry_mass",
            "_effector_points",
            "_force_effectors",
            "_thrust_effectors",
            "_aerodynamic_center",
            "_aerodynamic_center_yaw",
            "_aerodynamic_center_stamp",
            "_lever_arms_stamp",
            "_margins_stamp",
            "_total_lift_coeff_der",
            "_total_side_coeff_der",
            "_static_margin",
            "_static_margin_yaw",
            "_stability_margin",
            "_stability_margin_yaw",
            "_stability_selection",
            "_noticed_configurations",
            "_is_axisymmetric",
            "_is_incidence_linear",
            "_uses_rate_coefficients",
            "_is_point_mass",
            "_aerodynamics_overwritten",
            "plots",
            "prints",
        ),
        "derived",
    ),
}

# The attributes a PointMassRocket keeps on top of a Rocket's. A group flies
# as a PointMassRocket when each of its stages is one.
POINT_MASS_RULES = {
    "weathercock_coeff": "given: the bottom stage's",
    **dict.fromkeys(
        (
            "_center_of_mass_without_motor_pointmass",
            "_center_of_dry_mass_position",
            "_center_of_mass",
        ),
        "derived",
    ),
}


class Part:
    """A stage or a payload as it sits in a group: its Rocket, where the
    origin of the Rocket's coordinate system sits in the group's, and
    whether its motor fires.

    ``motor`` is the motor it fires with, which Mission may have shifted in
    time; ``None`` for a part that rides along inert, at its full mass.
    """

    __slots__ = ("rocket", "offset", "motor")

    def __init__(self, rocket, offset, motor=None):
        self.rocket = rocket
        self.offset = offset
        self.motor = motor


def compose(
    parts,
    payloads=(),
    *,
    lone=False,
    power_off_drag=None,
    power_on_drag=None,
    full_body=None,
):
    """The Rocket a group flies as.

    Parameters
    ----------
    parts : sequence of Part
        The stages, bottom first, each at its offset in the group's
        coordinate system. Only the bottom one may fire; with no motor it
        rides inert like the others, and the Rocket gets an EmptyMotor.
    payloads : sequence of Part
        The payloads aboard, each inert. Only their mass counts.
    lone : bool, optional
        Whether the only stage flies alone: its parachutes, length and
        eccentricities are kept as they are.
    power_off_drag, power_on_drag : optional
        Drag of the group, in any form a Rocket takes, in place of the one
        worked out from its stages.
    full_body : GenericSurface or list of GenericSurface, optional
        A model of the whole group, in place of every surface of its
        stages but their air brakes, and of its drag: with it, a drag not
        given is zero.

    Returns
    -------
    Rocket or PointMassRocket
        A PointMassRocket when every stage of the group is one, so that the
        group flies in 3DOF as its stages do alone. Its payloads count by
        their mass only, whatever their kind.
    """
    bottom = parts[0]
    radius = max(part.rocket.radius for part in parts)
    mass, center_of_mass, inertia = _mass_properties(parts, payloads)
    if all(isinstance(part.rocket, PointMassRocket) for part in parts):
        rocket = PointMassRocket(
            radius=radius,
            mass=mass,
            center_of_mass_without_motor=center_of_mass,
            power_off_drag=0,
            power_on_drag=0,
            weathercock_coeff=bottom.rocket.weathercock_coeff,
        )
        rocket._length = bottom.rocket._length if lone else None
    else:
        rocket = Rocket(
            radius=radius,
            mass=mass,
            inertia=inertia,
            power_off_drag=0,
            power_on_drag=0,
            center_of_mass_without_motor=center_of_mass,
            coordinate_system_orientation=bottom.rocket.coordinate_system_orientation,
            length=bottom.rocket._length if lone else None,
        )
    for which, given in (("power_off", power_off_drag), ("power_on", power_on_drag)):
        if given is not None:
            setattr(rocket, f"{which}_drag", given)
        elif full_body is not None:
            setattr(rocket, f"{which}_drag", 0)
        elif lone:
            setattr(
                rocket, f"{which}_drag_7d", getattr(bottom.rocket, f"{which}_drag_7d")
            )
        else:
            setattr(rocket, f"{which}_drag_7d", stack_drag(parts, which, rocket))

    _set_eccentricities(rocket, parts, payloads, lone)
    rocket.add_motor(
        bottom.motor if bottom.motor is not None else EmptyMotor(),
        bottom.rocket.motor_position + bottom.offset,
    )
    rocket.add_thrust_eccentricity(
        bottom.rocket.thrust_eccentricity_x, bottom.rocket.thrust_eccentricity_y
    )
    rocket.stability_phase = bottom.rocket.stability_phase

    for part in parts:
        for surface, position, *_ in part.rocket.aerodynamic_surfaces:
            if full_body is not None and not isinstance(surface, AirBrakes):
                continue  # the model replaces it
            # add_surfaces gives the group every check a Rocket makes, such as
            # controllables whose names clash across stages
            rocket.add_surfaces(surface, _shifted(position, part.offset))
    if full_body is not None:
        rocket.add_full_body_aerodynamics(full_body)
    _add_rail_buttons(rocket, parts)
    if lone:
        rocket.parachutes = [
            parachute._copy_for_flight() for parachute in bottom.rocket.parachutes
        ]
    for part in parts:
        for sensor, position in part.rocket.sensors:
            rocket.add_sensor(sensor, _shifted(position, part.offset))
        for effector, position in part.rocket.effectors:
            _check_thrust_effector(effector, part, bottom)
            rocket.add_effector(
                effector,
                None if position is None else _shifted(position, part.offset),
            )
        for controller in (
            *part.rocket._controllers,
            *part.rocket._continuous_controllers,
        ):
            rocket.add_controller(controller)
    return rocket


def stack_drag(parts, which, rocket):
    """The drag of a stack: every stage's own coefficient, over all its
    variables, weighted by its cross-section area relative to the stack's.

    Each stage's coefficient is read with the Reynolds number and the
    reduced rates worked out on its own diameter, as it would be flying
    alone. It leaves out the interference between the stages.
    """
    terms = [
        (
            getattr(part.rocket, f"{which}_drag_7d"),
            part.rocket.radius / rocket.radius,
            part.rocket.area / rocket.area,
        )
        for part in parts
    ]

    def coefficient(alpha, beta, mach, reynolds, pitch_rate, yaw_rate, roll_rate):
        return sum(
            area_ratio
            * drag(
                alpha,
                beta,
                mach,
                reynolds * scale,
                pitch_rate * scale,
                yaw_rate * scale,
                roll_rate * scale,
            )
            for drag, scale, area_ratio in terms
        )

    label = "Power On" if which == "power_on" else "Power Off"
    return AeroCoefficient(coefficient, name=f"Drag Coefficient with {label}")


def inertia_about_center_of_mass(rocket):
    """(I_11, I_22, I_33, I_12, I_13, I_23) of ``rocket`` at its own t=0,
    about its center of mass. ``Rocket.I_11`` and ``I_22`` are about its
    center of dry mass, which differs from its center of mass while it
    carries propellant. A PointMassRocket has none."""
    if isinstance(rocket, PointMassRocket):
        return (0.0,) * 6
    mass = rocket.total_mass(0)
    shift = mass * (rocket.center_of_mass(0) - rocket.center_of_dry_mass_position) ** 2
    return (
        rocket.I_11(0) - shift,
        rocket.I_22(0) - shift,
        rocket.I_33(0),
        rocket.I_12(0),
        rocket.I_13(0),
        rocket.I_23(0),
    )


def _mass_properties(parts, payloads):
    """Mass, center of mass and inertia tensor about that center, without
    the firing stage's motor, which the Rocket adds itself."""
    pieces = []  # (mass, center of mass, inertia about it)
    for part in (*parts, *payloads):
        rocket = part.rocket
        if part.motor is not None:
            # The firing stage: its structure; its motor is the Rocket's own
            inertia = tuple(
                getattr(rocket, f"I_{axes}_without_motor")
                for axes in ("11", "22", "33", "12", "13", "23")
            )
            pieces.append(
                (
                    rocket.mass,
                    rocket.center_of_mass_without_motor + part.offset,
                    inertia,
                )
            )
        else:
            pieces.append(
                (
                    rocket.total_mass(0),
                    rocket.center_of_mass(0) + part.offset,
                    inertia_about_center_of_mass(rocket),
                )
            )
    mass = sum(piece_mass for piece_mass, _, _ in pieces)
    center = sum(piece_mass * com for piece_mass, com, _ in pieces) / mass
    inertia = [0.0] * 6
    for piece_mass, com, own in pieces:
        distance = center - com
        inertia[0] += parallel_axis_theorem_from_com(own[0], piece_mass, distance)
        inertia[1] += parallel_axis_theorem_from_com(own[1], piece_mass, distance)
        for index in range(2, 6):
            inertia[index] += own[index]
    return mass, center, tuple(inertia)


def _set_eccentricities(rocket, parts, payloads, lone):
    """Give ``rocket`` the center of mass and center of pressure
    eccentricities of the group, before any part that reads them is added.
    """
    if lone:
        source = parts[0].rocket
        cm = (source.cm_eccentricity_x, source.cm_eccentricity_y)
        cp = (source.cp_eccentricity_x, source.cp_eccentricity_y)
    else:
        masses = [
            part.rocket.mass if part.motor is not None else part.rocket.total_mass(0)
            for part in (*parts, *payloads)
        ]
        cm = tuple(
            sum(
                mass * getattr(part.rocket, f"cm_eccentricity_{axis}")
                for mass, part in zip(masses, (*parts, *payloads))
            )
            / sum(masses)
            for axis in ("x", "y")
        )
        cps = {
            (part.rocket.cp_eccentricity_x, part.rocket.cp_eccentricity_y)
            for part in parts
        }
        if len(cps) > 1:
            raise NotImplementedError(
                "Stages with different center of pressure eccentricities "
                f"({sorted(cps)}) cannot fly stacked yet: give them all the "
                "same add_cp_eccentricity, or none."
            )
        (cp,) = cps
    rocket.cm_eccentricity_x, rocket.cm_eccentricity_y = cm
    rocket.add_cp_eccentricity(*cp)


def _check_thrust_effector(effector, part, bottom):
    """Raise for a thrust effector of a stage riding along inert while the
    stage below fires: it acts on the motor's thrust, and the Rocket's
    motor is the firing stage's, not its own."""
    if (
        isinstance(effector, ThrustEffector)
        and part is not bottom
        and bottom.motor is not None
    ):
        raise NotImplementedError(
            f"The thrust effector '{effector.name}' acts on its own stage's "
            "motor, which does not fire while the stage rides on a firing "
            "stage below it. A stage with a thrust effector cannot ride on a "
            "firing stage yet."
        )


def _add_rail_buttons(rocket, parts):
    """Give ``rocket`` the rail buttons of the lowest stage that has any.

    A Rocket rides the rail on one pair of rail buttons, and the lowest pair
    decides how the stack leaves the rail: it is guided until its second
    lowest button leaves, then pivots on the lowest. With every stage
    stacked above the one below it, those are the two buttons of the lowest
    stage that has any.
    """
    for part in parts:
        if len(part.rocket.rail_buttons):
            for buttons, position in part.rocket.rail_buttons:
                rocket.rail_buttons.add(buttons, _shifted(position, part.offset))
            return


def _shifted(position, offset):
    """``position`` moved ``offset`` along the axis, as a Vector."""
    if not isinstance(position, Vector):
        position = Vector([0, 0, position])
    if offset == 0:
        return position
    return Vector([position.x, position.y, position.z + offset])
