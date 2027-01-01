"""The Rocket that a configuration of stages and payloads flies as.

Flight flies one Rocket. While several stages fly stacked, or a stage
carries payloads, Mission flies a Rocket built from them here. It is
always a new Rocket: the stages' own Rockets are never changed or copied,
so a sensor, a controller or an effector stays the object the user added,
and what an event reads from a sensor is what that sensor measures. Flight
resets each sensor when it starts, so after a mission a sensor holds the
readings of the last Flight it flew in; each Flight's ``sensor_history``
keeps its own.
"""

from rocketpy.control.controllable import ForceEffector
from rocketpy.mathutils.vector_matrix import Vector
from rocketpy.motors.empty_motor import EmptyMotor
from rocketpy.rocket._helpers import (
    combine_mass_properties,
    inertia_about_center_of_mass,
)
from rocketpy.rocket.aero_surface.aero_coefficient import AeroCoefficient
from rocketpy.rocket.aero_surface.air_brakes import AirBrakes
from rocketpy.rocket.point_mass_rocket import PointMassRocket
from rocketpy.rocket.rocket import Rocket
from rocketpy.tools import snake_case_key


def build_flight_rocket(
    stages,
    motor=None,
    payloads=(),
    *,
    power_off_drag=None,
    power_on_drag=None,
    full_body=None,
):
    """The Rocket a configuration flies as.

    A configuration of one stage keeps that stage's length, drag, eccentricities and
    parachutes.

    Parameters
    ----------
    stages : sequence of (Rocket, float)
        The stages' Rockets, bottom first, each with where the origin of its
        coordinate system sits in the configuration's, which is the bottom stage's.
        A stage may use the other ``coordinate_system_orientation``. Its
        parts are then placed with their positions mirrored.
    motor : Motor, optional
        The motor the bottom stage fires with, which Mission may have shifted
        in time. Default None, for a configuration in which no stage fires: every
        stage rides inert at its full mass, and the Rocket gets an
        EmptyMotor.
    payloads : sequence of (Deployable, float)
        The payloads aboard, each with where the origin of its Rocket sits
        in the configuration's coordinate system. Only their mass counts.
    power_off_drag, power_on_drag : optional
        Drag of the configuration, in any form a Rocket takes, in place of the one
        worked out from its stages.
    full_body : GenericSurface or list of GenericSurface, optional
        A model of the whole configuration, in place of every surface of its
        stages but their air brakes, and of its drag. With it, a drag not
        given is zero.

    Returns
    -------
    Rocket or PointMassRocket
        A PointMassRocket when every stage of the configuration is one, so that the
        configuration flies in 3DOF as its stages do alone. Its payloads count by
        their mass only, whatever their kind.

    Notes
    -----
    The Rocket returned has one attribute a Rocket built by hand lacks,
    ``_events_of_unlit_stages``. It lists the events of the stages that have
    not ignited, for which "burnout" has not happened yet (see
    ``event_presets.after_burnout``).
    """
    bottom, bottom_offset = stages[0]
    lone = len(stages) == 1
    radius = max(stage.radius for stage, _ in stages)
    mass, center_of_mass, inertia = _mass_properties(stages, motor, payloads)
    if all(isinstance(stage, PointMassRocket) for stage, _ in stages):
        rocket = PointMassRocket(
            radius=radius,
            mass=mass,
            center_of_mass_without_motor=center_of_mass,
            power_off_drag=0,
            power_on_drag=0,
            weathercock_coeff=bottom.weathercock_coeff,
        )
        rocket._length = bottom._length if lone else None
    else:
        rocket = Rocket(
            radius=radius,
            mass=mass,
            inertia=inertia,
            power_off_drag=0,
            power_on_drag=0,
            center_of_mass_without_motor=center_of_mass,
            coordinate_system_orientation=bottom.coordinate_system_orientation,
            length=bottom._length if lone else None,
        )
    for which, given in (("power_off", power_off_drag), ("power_on", power_on_drag)):
        if given is not None:
            setattr(rocket, f"{which}_drag", given)
        elif full_body is not None:
            setattr(rocket, f"{which}_drag", 0)
        elif lone:
            setattr(rocket, f"{which}_drag_7d", getattr(bottom, f"{which}_drag_7d"))
        else:
            setattr(rocket, f"{which}_drag_7d", _stack_drag(stages, which, rocket))

    thrust_eccentricity = _set_eccentricities(rocket, stages, payloads)
    rocket.add_motor(
        motor if motor is not None else EmptyMotor(),
        bottom.motor_position + bottom_offset,
    )
    rocket.add_thrust_eccentricity(*thrust_eccentricity)
    rocket.stability_phase = bottom.stability_phase

    for stage, offset in stages:
        sign = stage._csys * bottom._csys
        for surface, position, *_ in stage.aerodynamic_surfaces:
            if full_body is not None and not isinstance(surface, AirBrakes):
                continue  # the model replaces it
            if lone and stage._is_at_center_of_dry_mass(surface):
                # It goes on following the center of dry mass, which moves
                # when a payload leaves or the stage flies unlit
                position = None
            else:
                position = _in_configuration(position, offset, sign)
            # add_surfaces gives the configuration every check a Rocket makes, such as
            # controllables whose names clash across stages
            rocket.add_surfaces(surface, position)
    if full_body is not None:
        rocket.add_full_body_aerodynamics(full_body)
    # A Rocket rides the rail on one pair of rail buttons. With every stage
    # stacked above the one below it, the lowest stage that has any decides
    # how the stack leaves the rail.
    for stage, offset in stages:
        if len(stage.rail_buttons):
            sign = stage._csys * bottom._csys
            for buttons, position in stage.rail_buttons:
                rocket.rail_buttons.add(
                    buttons, _in_configuration(position, offset, sign)
                )
            break
    if lone:
        rocket.parachutes = [
            copy_parachute(parachute) for parachute in bottom.parachutes
        ]
    _check_sensor_names(stages)
    for stage, offset in stages:
        sign = stage._csys * bottom._csys
        for sensor, position in stage.sensors:
            rocket.add_sensor(sensor, _in_configuration(position, offset, sign))
        for effector, position in stage.effectors:
            rocket.add_effector(
                effector,
                None if position is None else _in_configuration(position, offset, sign),
            )
        for controller in (*stage._controllers, *stage._continuous_controllers):
            rocket.add_controller(controller)
    # The stages whose motor is not the one of this Rocket have not ignited
    unlit = [stage for stage, _ in stages[0 if motor is None else 1 :]]
    for part in _carried_controllables(stages, unlit, full_body):
        rocket.add_effector(_CarriedControllable(part))
    rocket._events_of_unlit_stages = [
        *(controller for stage in unlit for controller in stage._controllers),
        # A lone stage flies with its parachutes
        *(parachute.event for parachute in rocket.parachutes if motor is None),
    ]
    return rocket


class _CarriedControllable(ForceEffector):
    """An effector that pushes nothing, with the name, the controls and the
    states of a ``part`` that does not act in the configuration. The
    controllers of the part go on running, and find its controls in it."""

    def __init__(self, part):
        super().__init__(
            controls=part.controls,
            control_defaults=part.control_defaults,
            control_limits=part.control_limits,
            name=part.name,
        )
        self.part = part
        self.states = part.states

    def force_and_moment(self, controls, conditions):
        return (0, 0, 0), (0, 0, 0)

    def initial_states(self):
        return self.part.initial_states()

    def state_derivative(self, states, commands, conditions):
        return self.part.state_derivative(states, commands, conditions)


def _carried_controllables(stages, unlit, full_body):
    """The controllables of the stages that do not act in the configuration,
    each of which the Rocket gets a ``_CarriedControllable`` for.

    They are the thrust effectors of the ``unlit`` stages, and the control
    surfaces a ``full_body`` model replaces. A model with a controllable of
    the same name as a surface it replaces takes the place of that surface."""
    carried = [effector for stage in unlit for effector in stage.motor.effectors]
    if full_body is not None:
        model = full_body if isinstance(full_body, (list, tuple)) else [full_body]
        modelled = {snake_case_key(surface.name) for surface in model}
        carried.extend(
            surface
            for stage, _ in stages
            for surface, *_ in stage.aerodynamic_surfaces
            if not isinstance(surface, AirBrakes)
            and (surface.controls or surface.states)
            and snake_case_key(surface.name) not in modelled
        )
    return carried


def _check_sensor_names(stages):
    """Raise if two stages have a sensor of the same name.

    A Rocket numbers the sensors that share a name in the order they were
    added, so a controller would read another stage's sensor while the stages
    fly together and its own once it flies alone."""
    seen = {}
    for index, (stage, _) in enumerate(stages):
        for name in {sensor.name for sensor, _ in stage.sensors}:
            if name in seen:
                raise ValueError(
                    f"Stages {seen[name] + 1} and {index + 1} of the "
                    f"configuration, counted from the bottom, both have a "
                    f"sensor named {name!r}. Give them different names, so "
                    "that each is read by the same name in every flight."
                )
            seen[name] = index


def _stack_drag(stages, which, rocket):
    """The drag of a stack: every stage's own coefficient, over all its
    variables, weighted by its cross-section area relative to the stack's.

    Each stage's coefficient is read with the Reynolds number and the
    reduced rates worked out on its own diameter, as it would be flying
    alone. It leaves out the interference between the stages.
    """
    terms = [
        (
            getattr(stage, f"{which}_drag_7d"),
            stage.radius / rocket.radius,
            stage.area / rocket.area,
        )
        for stage, _ in stages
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


def _mass_properties(stages, motor, payloads):
    """Mass, center of mass and inertia tensor about that center, without
    the firing stage's motor, which the Rocket adds itself.

    Each stage counts without the payloads aboard its own Rocket, and every
    payload still aboard counts once, from ``payloads``.
    """
    pieces = []  # (mass, center of mass, inertia about it)
    configuration_csys = stages[0][0]._csys
    for index, (stage, offset) in enumerate(stages):
        # -1 for a stage whose axis points the other way than the configuration's
        sign = stage._csys * configuration_csys
        if index == 0 and motor is not None:
            # The firing stage: its structure, which leaves out its payloads;
            # its motor is the Rocket's own
            inertia = tuple(
                getattr(stage, f"I_{axes}_without_motor")
                for axes in ("11", "22", "33", "12", "13", "23")
            )
            pieces.append(
                (stage.mass, stage.center_of_mass_without_motor + offset, inertia)
            )
            continue
        # A stage riding inert: all of it at its t=0, then its payloads taken
        # away, each as a piece of negative mass
        pieces.append(
            (
                stage.total_mass(0),
                sign * stage.center_of_mass(0) + offset,
                inertia_about_center_of_mass(stage),
            )
        )
        for deployable, position in stage.deployables:
            payload = deployable.rocket
            pieces.append(
                (
                    -payload.total_mass(0),
                    sign * (position + payload.center_of_mass(0)) + offset,
                    tuple(-value for value in inertia_about_center_of_mass(payload)),
                )
            )
    for deployable, offset in payloads:
        payload = deployable.rocket
        pieces.append(
            (
                payload.total_mass(0),
                payload._csys * configuration_csys * payload.center_of_mass(0) + offset,
                inertia_about_center_of_mass(payload),
            )
        )
    return combine_mass_properties(pieces)


def _set_eccentricities(rocket, stages, payloads):
    """Give ``rocket`` the center of mass and center of pressure
    eccentricities of the configuration, before any part that reads them is added.

    A stage's eccentricities are measured from its center of mass, which
    sits ``cm_eccentricity`` off its center line: the center of pressure
    and the thrust sit ``cp_eccentricity + cm_eccentricity`` and
    ``thrust_eccentricity + cm_eccentricity`` off that line, as
    ``Rocket.add_cm_eccentricity`` sets them. Stacked stages share their
    center line, and the configuration's center of mass sits off it at the mean of
    theirs, each stage weighted by its total mass at its own t=0, without
    the payloads that left it. A payload aboard counts by its mass only, as
    part of the stage carrying it.

    Returns
    -------
    tuple
        The configuration's thrust eccentricity (x, y), for its motor once added.
    """
    if len(stages) == 1:
        source = stages[0][0]
        rocket.cm_eccentricity_x = source.cm_eccentricity_x
        rocket.cm_eccentricity_y = source.cm_eccentricity_y
        rocket.add_cp_eccentricity(source.cp_eccentricity_x, source.cp_eccentricity_y)
        return (source.thrust_eccentricity_x, source.thrust_eccentricity_y)

    aboard = [deployable for deployable, _ in payloads]
    masses = [
        stage.total_mass(0)
        - sum(
            deployable.rocket.total_mass(0)
            for deployable, _ in stage.deployables
            if not any(deployable is other for other in aboard)
        )
        for stage, _ in stages
    ]
    cm = tuple(
        sum(
            mass * getattr(stage, f"cm_eccentricity_{axis}")
            for mass, (stage, _) in zip(masses, stages)
        )
        / sum(masses)
        for axis in ("x", "y")
    )

    def off_center_line(stage, which):
        return tuple(
            getattr(stage, f"{which}_eccentricity_{axis}")
            + getattr(stage, f"cm_eccentricity_{axis}")
            for axis in ("x", "y")
        )

    cps = {off_center_line(stage, "cp") for stage, _ in stages}
    if len(cps) > 1:
        raise NotImplementedError(
            "Stages whose centers of pressure sit at different distances "
            f"from their center line ({sorted(cps)}, from their "
            "add_cp_eccentricity and add_cm_eccentricity) cannot fly stacked "
            "yet: give them all the same add_cp_eccentricity beyond the one "
            "add_cm_eccentricity sets, or none."
        )
    (cp,) = cps
    rocket.cm_eccentricity_x, rocket.cm_eccentricity_y = cm
    rocket.add_cp_eccentricity(cp[0] - cm[0], cp[1] - cm[1])
    thrust = off_center_line(stages[0][0], "thrust")
    return (thrust[0] - cm[0], thrust[1] - cm[1])


def _in_configuration(position, offset, sign):
    """``position``, given in a stage's coordinate system, as a Vector in the
    configuration's. The stage's origin sits ``offset`` along the configuration's axis.
    ``sign`` is -1 for a stage whose ``coordinate_system_orientation`` is
    not the configuration's: its x and z axes point the opposite way, its y axis the
    same way."""
    if not isinstance(position, Vector):
        position = Vector([0, 0, position])
    return Vector([sign * position.x, position.y, sign * position.z + offset])


def copy_parachute(parachute, trigger=None, lag=None):
    """A copy of ``parachute`` with the same settings and none of its flight
    records, so that each Flight keeps its own pressure signals and its own
    deployment.

    ``trigger`` and ``lag`` replace the parachute's own when given.
    """
    copied = type(parachute)(
        name=parachute.name,
        cd_s=parachute.cd_s,
        trigger=parachute.trigger if trigger is None else trigger,
        sampling_rate=parachute.sampling_rate,
        lag=parachute.lag if lag is None else lag,
        noise=parachute.noise,
        radius=parachute.radius,
        height=parachute.height,
        porosity=parachute.porosity,
        drag_coefficient=parachute.drag_coefficient,
    )
    if parachute._seed is not None:
        copied._set_noise_seed(parachute._seed)
    return copied
