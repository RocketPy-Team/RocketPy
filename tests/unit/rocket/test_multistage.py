import warnings
from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import pytest

from rocketpy import (
    ContinuousController,
    Controller,
    Environment,
    Event,
    ForceEffector,
    GenericSurface,
    NoseCone,
    SolidMotor,
    ThrustEffector,
)
from rocketpy.motors.point_mass_motor import PointMassMotor
from rocketpy.plots.multi_stage_rocket_plots import _MultiStageRocketPlots
from rocketpy.rocket.multistage import Deployable, MultiStageRocket, Stage
from rocketpy.rocket.point_mass_rocket import PointMassRocket
from rocketpy.rocket.rocket import Rocket
from rocketpy.sensors import Barometer
from rocketpy.simulation.mission import _Stack


def _small_solid_motor(radius, thrust, grains_center_of_mass_position):
    """A SolidMotor sized to actually fit inside a rocket of the given
    body radius - grain_outer_radius/nozzle_radius scaled well under
    it, so draw() tests exercise real grain/nozzle rendering (unlike
    PointMassMotor, which draw_motor() draws nothing for) without
    repeating the "reused a much bigger motor than the stage it's in"
    mistake found in the two-stage draw() demo.
    """
    return SolidMotor(
        thrust_source=thrust,
        dry_mass=0.3,
        dry_inertia=(0.01, 0.01, 0.001),
        nozzle_radius=radius * 0.4,
        grain_number=3,
        grain_density=1800,
        grain_outer_radius=radius * 0.6,
        grain_initial_inner_radius=radius * 0.2,
        grain_initial_height=radius,
        grain_separation=radius * 0.05,
        grains_center_of_mass_position=grains_center_of_mass_position,
        center_of_dry_mass_position=grains_center_of_mass_position * 0.8,
        nozzle_position=0,
        burn_time=1.5,
        throat_radius=radius * 0.15,
        coordinate_system_orientation="nozzle_to_combustion_chamber",
    )


def _lines_crossing_stage_boundaries(ax, stage_spans):
    """2-point lines on ``ax`` whose x-interval crosses a boundary
    between two adjacent stage spans - i.e. _draw_tubes()-style straight
    tube segments connecting across a stage boundary, which
    _remove_cross_stage_tube_lines() is meant to strip out. Multi-point
    curves (nose cone/fin/tail shape outlines) are never 2-point, so
    they're never matched here regardless of where they sit.
    """
    sorted_spans = sorted(stage_spans, key=lambda span: span[1])
    boundaries = [
        (sorted_spans[i][2] + sorted_spans[i + 1][1]) / 2
        for i in range(len(sorted_spans) - 1)
    ]
    return [
        line
        for line in ax.lines
        if len(line.get_xdata()) == 2
        and any(
            min(line.get_xdata()) < boundary < max(line.get_xdata())
            for boundary in boundaries
        )
    ]


def _two_stage_vehicle():
    """Booster (bottom, firing) + sustainer (upper, inert) test rig.

    Each stage's motor is placed exactly at that stage's own
    center_of_mass_without_motor, and PointMassMotor has zero internal
    inertia and zero CoM offset from its own attachment point. That
    makes each rocket's overall center_of_mass and I_11/I_22/I_33
    time-invariant and exactly equal to the structure-only values given
    at construction - so expected values can be hand-computed directly
    from the constructor arguments below, without depending on
    the vehicle's own composition.
    """
    booster_rocket = Rocket(
        radius=0.1,
        mass=10.0,
        inertia=(1.0, 1.0, 0.01),
        power_off_drag=0.5,
        power_on_drag=0.6,
        center_of_mass_without_motor=0.0,
    )
    booster_rocket.add_motor(
        PointMassMotor(
            thrust_source=100,
            dry_mass=1.0,
            propellant_initial_mass=2.0,
            burn_time=1.0,
        ),
        position=0.0,
    )
    booster = Stage(name="booster", rocket=booster_rocket)

    sustainer_rocket = Rocket(
        radius=0.08,
        mass=5.0,
        inertia=(0.5, 0.5, 0.005),
        power_off_drag=0.3,
        power_on_drag=0.4,
        center_of_mass_without_motor=2.0,
    )
    sustainer_rocket.add_motor(
        PointMassMotor(
            thrust_source=50,
            dry_mass=0.5,
            propellant_initial_mass=1.0,
            burn_time=1.0,
        ),
        position=2.0,
    )
    sustainer = Stage(name="sustainer", rocket=sustainer_rocket)

    return booster, sustainer


def test_flight_rocket_returns_the_original_for_a_single_stage(calisto):
    """An unchanged configuration uses the complete stage rocket."""
    stage = Stage(name="stage_1", rocket=calisto)
    vehicle = MultiStageRocket(stages=[stage])

    flight_rocket = vehicle._flight_rocket(active_stages=(stage,))

    assert flight_rocket is calisto


def test_flight_rocket_uses_the_rail_buttons_of_an_upper_stage():
    """A stack whose bottom stage has none rides on an upper stage's buttons."""
    booster, sustainer = _two_stage_vehicle()
    booster.rocket.add_surfaces(
        NoseCone(length=0.2, kind="conical", base_radius=0.1, rocket_radius=0.1), 1.0
    )
    sustainer.rocket.add_surfaces(
        NoseCone(length=0.3, kind="conical", base_radius=0.08, rocket_radius=0.08), 0.5
    )
    buttons = sustainer.rocket.set_rail_buttons(0.4, 0.1)
    sustainer.position = 0.9
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        composed = vehicle._flight_rocket((booster, sustainer))

    (rail,) = composed.rail_buttons
    assert rail.component is buttons
    # The lower button, at 0.1 in the sustainer's own frame, moves with the
    # sustainer's position, 0.9 m.
    np.testing.assert_allclose(rail.position.z, 1.0)


def test_flight_rocket_rides_on_the_lowest_rail_buttons():
    """With rail buttons on two stages, the stack rides on the lowest pair.

    The stack is guided until its second lowest button leaves the rail, then
    pivots on the lowest: the booster's two buttons, so this is exact.
    """
    booster, sustainer = _two_stage_vehicle()
    lowest = booster.rocket.set_rail_buttons(0.5, -0.5)
    sustainer.rocket.set_rail_buttons(2.5, 1.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        composed = vehicle._flight_rocket((booster, sustainer))

    assert [rail.component for rail in composed.rail_buttons] == [lowest]


def test_two_stage_flight_rocket_composes_bottom_stage_plus_inert_upper_stage():
    booster, sustainer = _two_stage_vehicle()
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    flight_rocket = vehicle._flight_rocket(active_stages=(booster, sustainer))

    # Hand-computed: booster contributes its structure-only mass/CoM (its
    # motor becomes flight_rocket's own motor); the inert sustainer
    # contributes its FULL mass (structure + dry motor + full propellant,
    # since its own motor clock hasn't started) at its own, time-invariant
    # center of mass. See _two_stage_vehicle for why these are exact.
    sustainer_full_mass = 5.0 + 0.5 + 1.0  # structure + motor dry + propellant
    expected_mass = 10.0 + sustainer_full_mass
    expected_center_of_mass = (10.0 * 0.0 + sustainer_full_mass * 2.0) / expected_mass

    booster_distance = expected_center_of_mass - 0.0
    sustainer_distance = expected_center_of_mass - 2.0
    expected_inertia_11 = (1.0 + 10.0 * booster_distance**2) + (
        0.5 + sustainer_full_mass * sustainer_distance**2
    )
    expected_inertia_33 = 0.01 + 0.005  # I_33 unaffected by axial offset

    assert flight_rocket.mass == pytest.approx(expected_mass)
    assert flight_rocket.center_of_mass_without_motor == pytest.approx(
        expected_center_of_mass
    )
    assert flight_rocket.I_11_without_motor == pytest.approx(expected_inertia_11)
    assert flight_rocket.I_33_without_motor == pytest.approx(expected_inertia_33)
    assert flight_rocket.motor is booster.rocket.motor


def test_flight_rocket_after_separation_uses_only_the_remaining_stage():
    booster, sustainer = _two_stage_vehicle()
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    flight_rocket = vehicle._flight_rocket(active_stages=(sustainer,))

    assert flight_rocket is sustainer.rocket


def _three_stage_vehicle():
    """_two_stage_vehicle with a copy of the sustainer on top, all three in
    one coordinate system."""
    booster, sustainer = _two_stage_vehicle()
    kick = Stage(name="kick", rocket=deepcopy(sustainer.rocket))
    return booster, sustainer, kick


def _body_model(radius, name="body model"):
    """A full-body model of a body of ``radius``: a GenericSurface with a
    normal force only."""
    return GenericSurface(
        np.pi * radius**2, 2 * radius, {"cN": lambda alpha: alpha}, name=name
    )


def test_set_aerodynamics_replaces_the_drag_of_the_full_stack():
    booster, sustainer = _two_stage_vehicle()
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    vehicle.set_aerodynamics(
        "booster", "sustainer", power_off_drag=0.9, power_on_drag=0.95
    )

    stack = vehicle.configuration("booster", "sustainer")
    assert stack.power_off_drag(0.3) == pytest.approx(0.9)
    assert stack.power_on_drag(0.3) == pytest.approx(0.95)
    assert vehicle.aerodynamics == {
        ("booster", "sustainer"): {
            "power_off_drag": 0.9,
            "power_on_drag": 0.95,
            "full_body": None,
        }
    }


def test_set_aerodynamics_of_a_configuration_leaves_the_others_as_they_were():
    stages = _three_stage_vehicle()
    vehicle = MultiStageRocket(stages=list(stages))
    unset = MultiStageRocket(stages=list(stages))

    vehicle.set_aerodynamics("sustainer", "kick", power_off_drag=0.9)

    upper = vehicle.configuration("sustainer", "kick")
    assert upper.power_off_drag(0.3) == pytest.approx(0.9)
    # The curve not given stays the sum of the stages' own
    assert upper.power_on_drag(0.3) == pytest.approx(
        unset.configuration("sustainer", "kick").power_on_drag(0.3)
    )
    full_stack = vehicle.configuration("booster", "sustainer", "kick")
    assert full_stack.power_off_drag(0.3) == pytest.approx(
        unset.configuration("booster", "sustainer", "kick").power_off_drag(0.3)
    )
    assert vehicle.configuration("sustainer") is stages[1].rocket


def test_set_aerodynamics_of_a_lone_stage_keeps_the_rest_of_its_rocket():
    booster, sustainer = _two_stage_vehicle()
    sustainer.rocket.add_parachute("main", cd_s=1.0, trigger="apogee")
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    vehicle.set_aerodynamics("sustainer", power_off_drag=1.5)

    alone = vehicle.configuration("sustainer")
    assert alone is not sustainer.rocket
    assert alone.power_off_drag(0.3) == pytest.approx(1.5)
    assert alone.power_on_drag(0.3) == pytest.approx(0.4)
    assert alone.total_mass(0) == pytest.approx(sustainer.rocket.total_mass(0))
    assert [parachute.name for parachute in alone.parachutes] == ["main"]
    # The stage's own Rocket is left as it was
    assert sustainer.rocket.power_off_drag(0.3) == pytest.approx(0.3)


def test_set_aerodynamics_again_replaces_what_was_set_for_the_configuration():
    booster, sustainer = _two_stage_vehicle()
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    vehicle.set_aerodynamics("sustainer", power_off_drag=1.5)
    vehicle.set_aerodynamics("sustainer", power_on_drag=1.2)

    alone = vehicle.configuration("sustainer")
    assert alone.power_off_drag(0.3) == pytest.approx(0.3)
    assert alone.power_on_drag(0.3) == pytest.approx(1.2)


def test_set_aerodynamics_full_body_replaces_every_surface_but_the_air_brakes():
    booster = Stage("booster", _stage_rocket(0.08, 1.5, fins=True))
    sustainer_rocket = _stage_rocket(0.06, 1.2, nose=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sustainer_rocket.add_air_brakes(
            lambda deployment_level, mach: 0.5 * deployment_level,
            lambda *args: None,
            sampling_rate=10,
        )
    sustainer = Stage("sustainer", sustainer_rocket, position=1.6)
    vehicle = MultiStageRocket([booster, sustainer])
    model = _body_model(0.08)

    vehicle.set_aerodynamics(
        "booster", "sustainer", power_off_drag=0.2, full_body=model
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the model has no yaw coefficients
        stack = vehicle.configuration("booster", "sustainer")

    surfaces = {surface for surface, *_ in stack.aerodynamic_surfaces}
    assert surfaces == {model, *sustainer_rocket.air_brakes}
    assert stack._controllers == sustainer_rocket._controllers
    assert stack.power_off_drag(0.3) == pytest.approx(0.2)
    assert stack.power_on_drag(0.3) == pytest.approx(0.0)


def test_draw_shows_each_stage_as_its_rocket_whatever_aerodynamics_are_set(
    calisto_robust,
):
    # The full-body model replaces the stage's surfaces in flight, but the
    # drawing is of the stage as built.
    as_built = MultiStageRocket(stages=[Stage(name="only", rocket=calisto_robust)])
    vehicle = MultiStageRocket(stages=[Stage(name="only", rocket=calisto_robust)])
    vehicle.set_aerodynamics("only", full_body=_body_model(calisto_robust.radius))

    drawn = _drawing(vehicle)

    assert drawn == _drawing(as_built)
    # Its fins and nose are drawn, as they were built
    assert len(drawn) > 20


@pytest.mark.parametrize(
    ("names", "message"),
    [
        (["upper"], "No stage named 'upper'"),
        (["sustainer", "sustainer"], "more than once"),
        (["booster", "kick"], "never fly together"),
        ([], "at least one stage"),
    ],
)
def test_aerodynamics_are_set_and_read_only_for_a_configuration_that_flies(
    names, message
):
    vehicle = MultiStageRocket(stages=list(_three_stage_vehicle()))

    with pytest.raises(ValueError, match=message):
        vehicle.set_aerodynamics(*names, power_off_drag=0.5)
    with pytest.raises(ValueError, match=message):
        vehicle.configuration(*names)


def test_set_aerodynamics_needs_something_to_set():
    vehicle = MultiStageRocket(stages=list(_two_stage_vehicle()))

    with pytest.raises(ValueError, match="power_off_drag, power_on_drag or full_body"):
        vehicle.set_aerodynamics("booster")


def test_set_aerodynamics_full_body_must_be_generic_surfaces():
    vehicle = MultiStageRocket(stages=list(_two_stage_vehicle()))

    with pytest.raises(TypeError, match="booster.*GenericSurface"):
        vehicle.set_aerodynamics("booster", full_body="cfd_model.csv")
    with pytest.raises(TypeError, match="booster.*GenericSurface"):
        vehicle.set_aerodynamics("booster", full_body=[])


def test_set_aerodynamics_checks_a_drag_when_it_is_given():
    vehicle = MultiStageRocket(stages=list(_two_stage_vehicle()))

    with pytest.raises(TypeError, match="power_off_drag.*booster"):
        vehicle.set_aerodynamics("booster", power_off_drag=[1, 2, 3])
    assert not vehicle.aerodynamics


def test_configuration_is_the_rocket_of_a_configuration_with_its_payloads_aboard():
    booster, sustainer = _two_stage_vehicle()
    sustainer_mass = sustainer.rocket.total_mass(0)
    sustainer.rocket.add_deployable(_payload("payload", mass=2.0), 1.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    stack = vehicle.configuration("booster", "sustainer")

    assert stack.motor is booster.rocket.motor
    assert stack.total_mass(0) == pytest.approx(
        booster.rocket.total_mass(0) + sustainer_mass + 2.0
    )
    # The sustainer rides in the stack as its own Rocket, payload included
    sustainer_com = sustainer.position + sustainer.rocket.center_of_mass(0)
    assert stack.center_of_mass(0) == pytest.approx(
        (
            booster.rocket.total_mass(0) * booster.rocket.center_of_mass(0)
            + sustainer.rocket.total_mass(0) * sustainer_com
        )
        / stack.total_mass(0)
    )
    assert vehicle.configuration("booster") is booster.rocket
    # Alone with its payload aboard, the sustainer is its own Rocket
    assert vehicle.configuration("sustainer") is sustainer.rocket
    assert sustainer.rocket.total_mass(0) == pytest.approx(sustainer_mass + 2.0)


def test_flight_rocket_combines_surfaces_of_every_active_stage(calisto_nose_cone):
    booster, sustainer = _two_stage_vehicle()
    sustainer.rocket.add_surfaces(calisto_nose_cone, 0.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    two_stage_rocket = vehicle._flight_rocket(active_stages=(booster, sustainer))
    sustainer_alone_rocket = vehicle._flight_rocket(active_stages=(sustainer,))

    assert len(two_stage_rocket.aerodynamic_surfaces) == 1
    assert len(sustainer_alone_rocket.aerodynamic_surfaces) == 1


def test_flight_rocket_populates_surfaces_cp_to_cdm(calisto, calisto_nose_cone):
    """Composition builds the surface moment arms read by Flight."""
    stage = Stage(name="stage_1", rocket=calisto)
    stage.rocket.add_surfaces(calisto_nose_cone, 1.0)
    vehicle = MultiStageRocket(stages=[stage])
    vehicle.set_aerodynamics("stage_1", power_off_drag=0.25)

    composed_rocket = vehicle._flight_rocket(active_stages=(stage,))

    assert calisto_nose_cone in composed_rocket.surfaces_cp_to_cdm


def test_draw_runs_for_a_stage_with_aerodynamic_surfaces(calisto_robust):
    stage = Stage(name="stage_1", rocket=calisto_robust)
    vehicle = MultiStageRocket(stages=[stage])

    assert vehicle.draw(filename=None) is None


def test_draw_combines_surfaces_of_every_stage(calisto_nose_cone):
    booster, sustainer = _two_stage_vehicle()
    booster.rocket.add_surfaces(calisto_nose_cone, 0.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    assert vehicle.draw(filename=None) is None


def test_flight_rocket_refuses_controllables_whose_names_clash_across_stages():
    # The stack gets every stage's surfaces through Rocket.add_surfaces,
    # so the stack gets the same checks as any Rocket: two air brakes with
    # the same name would both read the controls "air_brakes.<control>".
    booster, sustainer = _two_stage_vehicle()
    for stage in (booster, sustainer):
        stage.rocket.add_air_brakes(
            drag_coefficient_curve=0.8,
            controller_function=lambda *_args, **_kwargs: None,
            sampling_rate=10,
            reference_area=0.01,
        )
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    with pytest.raises(ValueError, match="different names"):
        vehicle._flight_rocket(active_stages=(booster, sustainer))


def test_draw_raises_when_no_stage_has_aerodynamic_surfaces():
    booster, sustainer = _two_stage_vehicle()
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    with pytest.raises(ValueError):
        vehicle.draw(filename=None)


@pytest.mark.parametrize("plane", ["xz", "yz", "pitch", "yaw"])
def test_draw_accepts_the_planes_rocket_draw_accepts(calisto_robust, plane):
    stage = Stage(name="only", rocket=calisto_robust)
    vehicle = MultiStageRocket(stages=[stage])

    assert vehicle.draw(plane=plane, filename=None) is None


def test_draw_raises_for_an_unknown_plane(calisto_robust):
    stage = Stage(name="only", rocket=calisto_robust)
    vehicle = MultiStageRocket(stages=[stage])

    with pytest.raises(ValueError, match="plane"):
        vehicle.draw(plane="xy", filename=None)


def test_draw_saves_a_single_file_for_an_axisymmetric_stack(calisto_robust, tmp_path):
    stage = Stage(name="only", rocket=calisto_robust)
    vehicle = MultiStageRocket(stages=[stage])
    filename = tmp_path / "stack.png"

    vehicle.draw(filename=str(filename))

    assert [path.name for path in tmp_path.iterdir()] == ["stack.png"]


def test_vehicle_draw_is_a_shortcut_for_its_plots_draw(calisto_robust, tmp_path):
    # vehicle.draw() is kept as Rocket.draw() is: the same drawing as
    # vehicle.plots.draw(), pixel for pixel.
    vehicle = MultiStageRocket(stages=[Stage(name="only", rocket=calisto_robust)])

    vehicle.draw(filename=str(tmp_path / "shortcut.png"))
    vehicle.plots.draw(filename=str(tmp_path / "plots.png"))

    shortcut = (tmp_path / "shortcut.png").read_bytes()
    assert shortcut == (tmp_path / "plots.png").read_bytes()


def test_vehicle_plots_all_draws_the_vehicle(calisto_robust):
    vehicle = MultiStageRocket(stages=[Stage(name="only", rocket=calisto_robust)])
    plt.close("all")

    assert vehicle.plots.all() is None

    assert len(plt.get_fignums()) == 1
    plt.close("all")


def _payload_rocket(mass):
    return Rocket(
        radius=0.05,
        mass=mass,
        inertia=(0.1, 0.1, 0.01),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0.0,
    )


def test_vehicle_info_prints_its_summary(capsys):
    booster, sustainer = _two_stage_vehicle()
    vehicle = MultiStageRocket(stages=[booster, sustainer])
    vehicle.prints.all()
    summary = capsys.readouterr().out

    vehicle.info()

    assert capsys.readouterr().out == summary


def _mirrorable_stage_rocket(orientation, mass, nose):
    """A small stage whose every position is mirrored for nose_to_tail,
    so both orientations describe the same physical body: fins from 0 to
    0.1 m above its bottom, center of mass at 0.5 m, and, if ``nose``, a
    nose cone whose tip is 1.0 m above its bottom.
    """
    sign = 1 if orientation == "tail_to_nose" else -1
    rocket = Rocket(
        radius=0.05,
        mass=mass,
        inertia=(0.3, 0.3, 0.005),
        power_off_drag=0.4,
        power_on_drag=0.4,
        center_of_mass_without_motor=sign * 0.5,
        coordinate_system_orientation=orientation,
    )
    rocket.add_motor(
        PointMassMotor(
            thrust_source=100, dry_mass=0.2, propellant_initial_mass=0.3, burn_time=1.0
        ),
        position=sign * 0.5,
    )
    if nose:
        rocket.add_nose(length=0.3, kind="conical", position=sign * 1.0)
    rocket.add_trapezoidal_fins(
        n=3, root_chord=0.1, tip_chord=0.05, span=0.06, position=sign * 0.1
    )
    return rocket


def _mirrorable_vehicle(orientation, upper_orientation=None):
    # The 1.0 m booster, then a 0.2 m adapter: the upper stage's bottom, the
    # origin of its own coordinate system, sits 1.2 m toward the nose. The
    # position is given in the vehicle's coordinate system, the booster's.
    sign = 1 if orientation == "tail_to_nose" else -1
    booster = Stage("booster", _mirrorable_stage_rocket(orientation, 4.0, nose=False))
    upper = Stage(
        "upper",
        _mirrorable_stage_rocket(upper_orientation or orientation, 2.0, nose=True),
        position=sign * 1.2,
    )
    return MultiStageRocket([booster, upper])


def test_stacking_is_the_same_in_either_orientation():
    # The same vehicle, described both ways round.
    tail_to_nose = _mirrorable_vehicle("tail_to_nose")
    nose_to_tail = _mirrorable_vehicle("nose_to_tail")

    stacks = [
        vehicle._flight_rocket(tuple(vehicle.stages))
        for vehicle in (tail_to_nose, nose_to_tail)
    ]
    assert stacks[1].center_of_mass(0) == pytest.approx(-stacks[0].center_of_mass(0))
    assert stacks[1].static_margin(0) == pytest.approx(stacks[0].static_margin(0))


@pytest.mark.parametrize(
    "orientation, upper_orientation",
    [("tail_to_nose", "nose_to_tail"), ("nose_to_tail", "tail_to_nose")],
)
def test_stages_may_use_different_orientations(orientation, upper_orientation):
    # The same vehicle, with its upper stage described the other way round
    # than its booster, is the same stack in the booster's coordinate system.
    same = _mirrorable_vehicle(orientation)
    mixed = _mirrorable_vehicle(orientation, upper_orientation)
    # A payload 0.7 m above the upper stage's bottom, its center of mass 0.1 m
    # above its own origin, each given in the coordinates of that stage
    for vehicle in (same, mixed):
        upper = vehicle.stages[1].rocket
        payload_rocket = Rocket(
            radius=0.05,
            mass=0.5,
            inertia=(0.1, 0.1, 0.01),
            power_off_drag=0.5,
            power_on_drag=0.5,
            center_of_mass_without_motor=0.1 * upper._csys,
            coordinate_system_orientation=upper.coordinate_system_orientation,
        )
        upper.add_deployable(Deployable("payload", payload_rocket), 0.7 * upper._csys)

    for vehicle in (same, mixed):
        # Towards the nose from the booster's origin, however each is described
        assert vehicle._axial_positions == pytest.approx(
            {"booster": 0.0, "upper": 1.2, "payload": 1.2 + 0.7}
        )
    stacks = [
        vehicle._flight_rocket(tuple(vehicle.stages), tuple(vehicle.deployables))
        for vehicle in (same, mixed)
    ]
    assert stacks[1].coordinate_system_orientation == orientation
    assert stacks[1].total_mass(0) == pytest.approx(stacks[0].total_mass(0))
    assert stacks[1].center_of_mass(0) == pytest.approx(stacks[0].center_of_mass(0))
    assert stacks[1].I_11(0) == pytest.approx(stacks[0].I_11(0))
    assert stacks[1].static_margin(0) == pytest.approx(stacks[0].static_margin(0))
    for (_, position), (_, expected) in zip(
        stacks[1].aerodynamic_surfaces, stacks[0].aerodynamic_surfaces
    ):
        assert tuple(position) == pytest.approx(tuple(expected))
    # And so are the labels of the drawing
    assert mixed.plots._stage_and_deployable_positions(mixed.stages) == (
        [
            (name, pytest.approx(bottom), pytest.approx(top))
            for name, bottom, top in same.plots._stage_and_deployable_positions(
                same.stages
            )[0]
        ],
        [
            (name, pytest.approx(position))
            for name, position in same.plots._stage_and_deployable_positions(
                same.stages
            )[1]
        ],
    )


def test_flight_rocket_applies_stack_offset_to_upper_stage_mass_and_com():
    booster, sustainer = _two_stage_vehicle()
    booster.rocket.add_surfaces(
        NoseCone(length=0.2, kind="conical", base_radius=0.1, rocket_radius=0.1), 1.0
    )
    sustainer.rocket.add_surfaces(
        NoseCone(length=0.3, kind="conical", base_radius=0.08, rocket_radius=0.08), 0.5
    )
    sustainer.position = 0.9
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    composed = vehicle._flight_rocket(active_stages=(booster, sustainer))

    # Hand-computed from the constructor arguments and the position.
    sustainer_offset = 0.9

    sustainer_mass = 5.0 + 0.5 + 1.0  # structure + motor dry + propellant
    sustainer_effective_com = 2.0 + sustainer_offset
    expected_mass = 10.0 + sustainer_mass
    expected_com = (
        10.0 * 0.0 + sustainer_mass * sustainer_effective_com
    ) / expected_mass

    assert composed.mass == pytest.approx(expected_mass)
    assert composed.center_of_mass_without_motor == pytest.approx(expected_com)


def test_flight_rocket_applies_stack_offset_to_copied_surface_positions():
    booster, sustainer = _two_stage_vehicle()
    sustainer_nose = NoseCone(
        length=0.3, kind="conical", base_radius=0.08, rocket_radius=0.08
    )
    booster.rocket.add_surfaces(
        NoseCone(length=0.2, kind="conical", base_radius=0.1, rocket_radius=0.1), 1.0
    )
    sustainer.rocket.add_surfaces(sustainer_nose, 0.5)
    sustainer.position = 0.9
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    composed = vehicle._flight_rocket(active_stages=(booster, sustainer))

    offset = 0.9
    positions_by_surface = {
        surface: position for surface, position, *_ in composed.aerodynamic_surfaces
    }
    assert positions_by_surface[sustainer_nose].z == pytest.approx(0.5 + offset)


def test_a_stage_flying_alone_at_its_position_is_its_own_rocket():
    # A lone stage flies in its own coordinate system, wherever it sits in
    # the vehicle, so its own Rocket serves as it is.
    booster, sustainer = _two_stage_vehicle()
    sustainer.position = 0.9
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    assert vehicle._flight_rocket(active_stages=(sustainer,)) is sustainer.rocket


def test_draw_motor_adds_motor_patches_to_an_existing_axes(calisto_robust):
    # MultiStageRocket.draw() needs to add a second (or third, ...)
    # stage's own motor onto the same axes the composed stack's own
    # draw() already built - draw_motor() is the reusable primitive for
    # that: the same per-motor-type patch generation draw() itself
    # uses, targeting an Axes the caller already has, with no
    # aerodynamic surfaces or connecting tube of its own.
    _, ax = plt.subplots()

    calisto_robust.plots.draw_motor(ax)

    labels = [artist.get_label() for artist in ax.collections]
    assert "Grains Center of Mass" in labels


def test_draw_renders_every_active_stages_own_motor(calisto):
    # A composed multi-stage Rocket can only ever carry ONE active
    # motor (add_motor() overwrites), so before this fix, draw() could
    # only ever show the bottom (currently-firing) stage's own motor -
    # every other stage's motor, though riding along as real mass, was
    # completely invisible in the picture. A real two-stage rocket has
    # two physical motors; draw() should show both, at their own
    # positions.
    calisto.add_nose(length=0.55829, kind="von karman", position=1.278)
    booster = Stage(name="booster", rocket=calisto)

    sustainer_rocket = Rocket(
        radius=0.045,
        mass=3.0,
        inertia=(0.2, 0.2, 0.005),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=1.0,
    )
    sustainer_motor = deepcopy(calisto.motor)
    sustainer_rocket.add_motor(sustainer_motor, position=3.0)
    sustainer = Stage(name="sustainer", rocket=sustainer_rocket)

    vehicle = MultiStageRocket(stages=[booster, sustainer])
    vehicle.draw(filename=None)
    ax = plt.gca()

    grains_positions = sorted(
        artist.get_offsets()[0][0]
        for artist in ax.collections
        if artist.get_label() == "Grains Center of Mass"
    )

    assert len(grains_positions) == 2
    booster_grains = (
        calisto.motor_position + calisto.motor.grains_center_of_mass_position
    )
    sustainer_grains = 3.0 + sustainer_motor.grains_center_of_mass_position
    assert grains_positions == pytest.approx(sorted([booster_grains, sustainer_grains]))


@pytest.mark.parametrize("ignition_delay", [-0.5, float("nan"), float("inf"), "1"])
def test_stage_rejects_an_ignition_delay_that_is_negative_or_no_number(
    ignition_delay,
):
    booster, _ = _two_stage_vehicle()

    with pytest.raises(ValueError, match="ignition_delay"):
        Stage(name="sustainer", rocket=booster.rocket, ignition_delay=ignition_delay)


def test_stage_rejects_a_rocket_that_is_not_one():
    with pytest.raises(TypeError, match="booster.*Rocket"):
        Stage(name="booster", rocket="booster.ork")


@pytest.mark.parametrize("delta_v", [-1.0, float("nan"), "2"])
def test_stage_rejects_a_separation_push_that_is_negative_or_no_number(delta_v):
    # A negative push would drive the stage into the one above it
    booster, _ = _two_stage_vehicle()

    with pytest.raises(ValueError, match="booster.*separation_delta_v"):
        Stage(name="booster", rocket=booster.rocket, separation_delta_v=delta_v)


def test_vehicle_needs_a_stage():
    with pytest.raises(ValueError, match="at least one stage"):
        MultiStageRocket(stages=[])


def test_vehicle_rejects_two_stages_with_one_name():
    booster, sustainer = _two_stage_vehicle()
    sustainer.name = booster.name

    with pytest.raises(ValueError, match="booster"):
        MultiStageRocket(stages=[booster, sustainer])


def test_every_stage_with_a_stage_above_it_can_separate():
    # Stages need not separate from the bottom up, so the separations of the
    # booster and of the sustainer both race while the full stack flies.
    booster, sustainer, kick = _three_stage_vehicle()
    booster.separation = Event.at_time(5)
    sustainer.separation = Event.at_time(3)

    vehicle = MultiStageRocket(stages=[booster, sustainer, kick])

    pending = _Stack(vehicle, tuple(vehicle.stages), ()).pending_events()

    assert [(kind, body) for kind, body, _ in pending] == [
        ("separation", booster),
        ("separation", sustainer),
    ]


def _waits_for_ignition(stack, stage):
    """Whether the copy of the separation of ``stage`` that a Flight of
    ``stack`` is given is among the events of the stages not ignited yet."""
    copy = stack.staging_event("separation", stage, stage.separation).event
    return any(copy is event for event in stack.rocket._events_of_unlit_stages)


def test_a_separation_after_burnout_waits_for_its_own_stage_to_fire():
    # Event.after_burnout counts from the stage's own motor, so it cannot fire
    # while a stage below is the one firing, nor while its stage coasts unlit.
    booster, sustainer, kick = _three_stage_vehicle()
    booster.separation = Event.after_burnout(0.5)
    sustainer.separation = Event.after_burnout(0.5)
    sustainer.ignition = Event.at_time(4)

    vehicle = MultiStageRocket(stages=[booster, sustainer, kick])

    stacked = _Stack(vehicle, (booster, sustainer, kick), ())
    # The sustainer coasts unlit until Mission gives it its ignited motor
    coasting = _Stack(vehicle, (sustainer, kick), ())
    ((ignited, _),) = coasting.ignite(4.0)

    assert not _waits_for_ignition(stacked, booster)
    assert _waits_for_ignition(stacked, sustainer)
    assert _waits_for_ignition(coasting, sustainer)
    assert not _waits_for_ignition(ignited, ignited.stages[0])
    # Past the booster's burnout, the burnout the sustainer waits for has not
    # happened
    waiting = stacked.staging_event("separation", sustainer, sustainer.separation)
    state = [0, 0, 100, 0, 0, 10, 1, 0, 0, 0, 0, 0, 0]
    assert not waiting.is_true_at([30.0, *state], stacked.rocket, Environment())


def test_the_events_of_a_stage_are_marked_until_the_stage_ignites():
    booster_rocket = _stage_rocket(0.08, 1.5, fins=True)
    sustainer_rocket = _stage_rocket(0.06, 1.2, nose=True)
    booster_rocket.add_controller(Controller(lambda context: None, 5, name="Low"))
    sustainer_rocket.add_controller(Controller(lambda context: None, 5, name="High"))
    sustainer_rocket.add_parachute("main", 1.0, Event.after_burnout(2.0))
    booster = Stage("booster", booster_rocket)
    sustainer = Stage(
        "sustainer", sustainer_rocket, position=1.6, ignition=Event.at_time(4)
    )
    vehicle = MultiStageRocket([booster, sustainer])

    def marked(*stages, **options):
        rocket = vehicle._flight_rocket(stages, **options)
        return [event.name for event in rocket._events_of_unlit_stages]

    assert marked(booster, sustainer) == ["High"]
    assert marked(booster, sustainer, unlit=True) == ["Low", "High"]
    # Alone and unlit, the sustainer flies with its parachute
    assert marked(sustainer, unlit=True) == ["High", "main Parachute Deployment"]
    # The list is only on a Rocket built for a configuration
    assert not hasattr(sustainer_rocket, "_events_of_unlit_stages")


def test_stages_next_to_each_other_are_a_configuration():
    # The lower two stages fly together once the top one has left first.
    booster, sustainer, kick = _three_stage_vehicle()
    vehicle = MultiStageRocket(stages=[booster, sustainer, kick])

    lower = vehicle.configuration("booster", "sustainer")

    assert lower.total_mass(0) == pytest.approx(
        booster.rocket.total_mass(0) + sustainer.rocket.total_mass(0)
    )


def test_a_separation_on_the_top_stage_is_never_used():
    # Nothing sits above the top stage, so Mission never waits for its
    # separation, in the full stack or once it flies alone.
    booster, sustainer = _two_stage_vehicle()
    booster.separation = Event.at_time(2)
    sustainer.separation = Event.at_time(5)

    vehicle = MultiStageRocket(stages=[booster, sustainer])

    stacked = _Stack(vehicle, tuple(vehicle.stages), ()).pending_events()
    alone = _Stack(vehicle, (sustainer,), ()).pending_events()
    assert [(kind, body) for kind, body, _ in stacked] == [("separation", booster)]
    assert alone == []


@pytest.mark.parametrize("sign", [1, -1])
def test_cross_stage_tube_removal_finds_the_boundary_in_either_orientation(sign):
    # A 2.0 m booster under a 1.0 m upper stage, 0.2 m apart: the boundary
    # sits at 2.1 m toward the nose. Spans run (aft end, nose end), so in
    # nose_to_tail (sign -1) each one runs toward smaller coordinates.
    spans = [("booster", 0.0, sign * 2.0), ("upper", sign * 2.2, sign * 3.2)]
    _, ax = plt.subplots()
    booster_tube = ax.plot([sign * 0.1, sign * 1.9], [0.05, 0.05])[0]
    cross_tube = ax.plot([sign * 1.95, sign * 2.3], [0.05, 0.05])[0]

    _MultiStageRocketPlots._remove_cross_stage_tube_lines(spans, ax)

    assert booster_tube in ax.lines
    assert cross_tube not in ax.lines
    plt.close("all")


def test_vehicle_rejects_a_stage_that_is_not_one():
    with pytest.raises(TypeError, match="Stage.*Mission"):
        MultiStageRocket(stages=[_payload_rocket(1.0)])


def _stage_rocket(radius, length, *, nose=False, fins=False, motor=None):
    """A stage built in its own coordinate system, with its origin at its
    own tail: a motor whose nozzle is at the tail, fins whose trailing edge
    is at the tail, and a nose cone whose tip is ``length`` up.
    """
    rocket = Rocket(
        radius=radius,
        mass=2.0,
        inertia=(0.1, 0.1, 0.002),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=length / 2,
        length=length,
    )
    rocket.add_motor(
        motor
        if motor is not None
        else PointMassMotor(
            thrust_source=150, dry_mass=0.2, propellant_initial_mass=0.3, burn_time=1
        ),
        position=0.0,
    )
    if fins:
        rocket.add_trapezoidal_fins(
            n=3, root_chord=0.1, tip_chord=0.04, span=radius, position=0.1
        )
    if nose:
        rocket.add_nose(length=0.2, kind="conical", position=length)
    return rocket


def test_a_stage_whose_ends_are_unknown_gets_no_span():
    # Fins only, no nose cone and no length: its top is not known.
    rocket = Rocket(
        radius=0.05,
        mass=1.0,
        inertia=(0.1, 0.1, 0.002),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0.3,
    )
    rocket.add_trapezoidal_fins(
        n=3, root_chord=0.1, tip_chord=0.04, span=0.05, position=0.1
    )
    vehicle = MultiStageRocket(stages=[Stage("booster", rocket)])

    stage_spans, _ = vehicle.plots._stage_and_deployable_positions(vehicle.stages)

    assert stage_spans == []


def test_a_stage_with_no_nose_cone_ends_where_the_stage_above_starts():
    # A lower stage has fins and no nose cone. With no length given, its top
    # is the bottom of the stage above it, so the drawing shades it too.
    def fins_only():
        rocket = Rocket(
            radius=0.05,
            mass=1.0,
            inertia=(0.1, 0.1, 0.002),
            power_off_drag=0.5,
            power_on_drag=0.5,
            center_of_mass_without_motor=0.3,
        )
        rocket.add_trapezoidal_fins(
            n=3, root_chord=0.1, tip_chord=0.04, span=0.05, position=0.1
        )
        return rocket

    top = _stage_rocket(0.05, 1.2, nose=True, fins=True)
    vehicle = MultiStageRocket(
        stages=[
            Stage("booster", fins_only()),
            Stage("sustainer", fins_only(), position=1.0),
            Stage("third", top, position=2.1),
        ]
    )

    stage_spans, _ = vehicle.plots._stage_and_deployable_positions(vehicle.stages)

    assert stage_spans == [
        ("booster", pytest.approx(0.0), pytest.approx(1.0)),
        ("sustainer", pytest.approx(1.0), pytest.approx(2.1)),
        ("third", pytest.approx(2.1), pytest.approx(3.3)),
    ]


def test_draw_does_not_connect_a_tube_across_a_stage_boundary():
    # Rocket.plots.draw() connects whichever surfaces end up adjacent once
    # every stage's surfaces are merged; across a stage boundary that tube
    # would make two stages look like one body.
    booster = Stage("booster", _stage_rocket(0.08, 1.5, fins=True))
    sustainer = Stage("sustainer", _stage_rocket(0.06, 1.3, nose=True), position=1.6)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    vehicle.draw(filename=None)
    ax = plt.gca()

    stage_spans, _ = vehicle.plots._stage_and_deployable_positions(vehicle.stages)
    assert len(stage_spans) == 2
    assert _lines_crossing_stage_boundaries(ax, stage_spans) == []


@pytest.mark.parametrize("count", [3, 5])
def test_draw_shows_every_stage_and_its_motor(count):
    # Every stage's own motor is drawn at its place, not only the bottom
    # stage's, which is all a composed Rocket carries; middle stages have
    # only their fins, the top one a nose cone as well.
    stages = []
    position = 0.0
    for index in range(count):
        radius = 0.09 - index * 0.01
        motor = _small_solid_motor(
            radius, thrust=200, grains_center_of_mass_position=0.05
        )
        rocket = _stage_rocket(
            radius, 0.6, fins=True, nose=index == count - 1, motor=motor
        )
        stages.append(Stage(f"stage{index}", rocket, position=position))
        position += 0.65
    vehicle = MultiStageRocket(stages=stages)

    vehicle.draw(filename=None)
    ax = plt.gca()

    stage_spans, _ = vehicle.plots._stage_and_deployable_positions(vehicle.stages)
    assert [name for name, _, _ in stage_spans] == [stage.name for stage in stages]
    assert _lines_crossing_stage_boundaries(ax, stage_spans) == []
    grains_positions = sorted(
        artist.get_offsets()[0][0]
        for artist in ax.collections
        if artist.get_label() == "Grains Center of Mass"
    )
    assert grains_positions == pytest.approx(
        [stage.position + 0.05 for stage in stages]
    )


def _drawing(vehicle):
    """Every point drawn by ``vehicle.draw()``: line vertices, scatter
    offsets and text anchors, rounded."""
    plt.close("all")
    vehicle.draw(filename=None)
    ax = plt.gca()
    points = [
        (round(x, 9), round(y, 9))
        for line in ax.lines
        for x, y in zip(line.get_xdata(), line.get_ydata())
    ]
    points += [
        (round(x, 9), round(y, 9))
        for collection in ax.collections
        for x, y in collection.get_offsets()
    ]
    points += [(text.get_text(), round(text.get_position()[0], 9)) for text in ax.texts]
    plt.close("all")
    return points


def test_draw_is_the_same_wherever_the_vehicle_s_origin_is():
    # Moving every stage by the same amount moves the vehicle's origin, not
    # the vehicle: the drawing, in the bottom stage's coordinate system,
    # stays the same.
    def vehicle(origin):
        stages = [
            Stage(
                f"stage{index}",
                _stage_rocket(
                    0.09 - index * 0.01,
                    0.6,
                    fins=True,
                    nose=index == 2,
                    motor=_small_solid_motor(
                        0.09 - index * 0.01,
                        thrust=200,
                        grains_center_of_mass_position=0.05,
                    ),
                ),
                position=origin + index * 0.65,
            )
            for index in range(3)
        ]
        stages[2].rocket.add_deployable(_payload("payload"), 0.3)
        return MultiStageRocket(stages=stages)

    assert _drawing(vehicle(1.0)) == _drawing(vehicle(0.0))


def test_draw_renders_a_hybrid_motor_on_an_upper_stage(hybrid_motor):
    booster = Stage("booster", _stage_rocket(0.15, 1.0, fins=True))
    sustainer = Stage(
        "sustainer",
        _stage_rocket(0.15, 1.5, nose=True, motor=hybrid_motor),
        position=1.05,
    )
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    vehicle.draw(filename=None)
    ax = plt.gca()

    # The hybrid motor's tanks are marked by single-point scatters, which
    # must sit in the sustainer, above the booster.
    tank_scatter_x = [
        artist.get_offsets()[0][0]
        for artist in ax.collections
        if artist.get_offsets().shape[0] == 1
    ]
    assert any(x > 1.05 for x in tank_scatter_x)


def test_stage_rejects_numbers_that_are_not_finite_numbers():
    booster, _ = _two_stage_vehicle()

    with pytest.raises(ValueError, match="position"):
        Stage(name="sustainer", rocket=booster.rocket, position=float("nan"))
    with pytest.raises(ValueError, match="position"):
        Stage(name="sustainer", rocket=booster.rocket, position="1.6")
    with pytest.raises(ValueError, match="position"):
        Stage(name="sustainer", rocket=booster.rocket, position=True)
    with pytest.raises(ValueError, match="separation_delta_v"):
        Stage(name="sustainer", rocket=booster.rocket, separation_delta_v=True)
    with pytest.raises(ValueError, match="ignition_delay"):
        Stage(name="sustainer", rocket=booster.rocket, ignition_delay=True)


def test_an_inert_stage_adds_its_inertia_about_its_own_center_of_mass():
    # Rocket.I_11 is about the center of dry mass. An inert stage carries its
    # propellant, so its center of mass is elsewhere, and its inertia must be
    # moved there before the parallel axis theorem moves it to the stack's.
    booster, _ = _two_stage_vehicle()
    sustainer_rocket = Rocket(
        radius=0.08,
        mass=5.0,
        inertia=(0.5, 0.5, 0.005),
        power_off_drag=0.3,
        power_on_drag=0.4,
        center_of_mass_without_motor=2.0,
    )
    sustainer_rocket.add_motor(
        PointMassMotor(
            thrust_source=50, dry_mass=0.5, propellant_initial_mass=3.0, burn_time=1
        ),
        position=2.5,
    )
    vehicle = MultiStageRocket(stages=[booster, Stage("sustainer", sustainer_rocket)])

    stack = vehicle._flight_rocket(tuple(vehicle.stages))

    # Point masses but the structure: sustainer about its own center of mass
    sustainer_com = (5.0 * 2.0 + 3.5 * 2.5) / 8.5
    sustainer_i11 = 0.5 + 5.0 * (2.0 - sustainer_com) ** 2
    sustainer_i11 += 3.5 * (2.5 - sustainer_com) ** 2
    stack_com = (10.0 * 0.0 + 8.5 * sustainer_com) / 18.5
    expected = 1.0 + 10.0 * stack_com**2 + sustainer_i11
    expected += 8.5 * (sustainer_com - stack_com) ** 2
    assert stack.center_of_mass_without_motor == pytest.approx(stack_com)
    assert stack.I_11_without_motor == pytest.approx(expected)
    assert stack.I_22_without_motor == pytest.approx(expected)


def _payload(name, mass=1.0, **kwargs):
    """A Deployable whose Rocket is _payload_rocket(mass)."""
    return Deployable(name, _payload_rocket(mass), **kwargs)


def _payload_named():
    return _payload("payload")


def test_deployable_stores_constructor_arguments():
    rocket = _payload_rocket(4.5)
    ejection = Event.at_time(5)

    deployable = Deployable("payload", rocket, ejection=ejection, ejection_delta_v=-2.0)

    assert deployable.name == "payload"
    assert deployable.rocket is rocket
    assert deployable.ejection is ejection
    assert deployable.ejection_delta_v == -2.0


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"rocket": "payload_rocket"}, TypeError, "payload.*Rocket"),
        ({"ejection_delta_v": float("inf")}, ValueError, "payload.*ejection_delta_v"),
        ({"ejection_delta_v": True}, ValueError, "payload.*ejection_delta_v"),
        ({"ejection": "apogee"}, TypeError, "at_apogee"),
    ],
)
def test_deployable_rejects_invalid_inputs(kwargs, error, message):
    arguments = {"rocket": _payload_rocket(1.0), **kwargs}

    with pytest.raises(error, match=message):
        Deployable("payload", **arguments)


def test_flight_rocket_gives_a_stacked_configuration_no_parachutes():
    booster, sustainer = _two_stage_vehicle()
    booster.rocket.add_parachute("drogue", 1.0, "apogee")
    sustainer.rocket.add_parachute("main", 2.0, "apogee")
    payload = _payload("payload")
    sustainer.rocket.add_deployable(payload, 1.0)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    stack = vehicle._flight_rocket((booster, sustainer), (payload,))
    booster_alone = vehicle._flight_rocket((booster,))
    sustainer_with_payload = vehicle._flight_rocket((sustainer,), (payload,))

    assert stack.parachutes == []
    assert [p.name for p in booster_alone.parachutes] == ["drogue"]
    assert [p.name for p in sustainer_with_payload.parachutes] == ["main"]


def test_flight_rocket_preserves_carrier_rail_and_recovery(calisto):
    """Composing a payload stack preserves the carrier's launch and recovery hardware."""
    calisto.set_rail_buttons(0.0818, -0.618, 45)
    original = calisto.add_parachute("recovery", 1.0, "apogee", noise=(0, 2, 0.1))
    original._set_noise_seed(4)
    stage = Stage(name="carrier", rocket=calisto)
    payload = _payload("payload", mass=4.5)
    calisto.add_deployable(payload, 1.1)
    calisto.add_deployable(_payload("probe"), 0.5)
    vehicle = MultiStageRocket([stage])

    # Once the probe is ejected, the carrier flies as a new Rocket
    composed = vehicle._flight_rocket((stage,), (payload,))

    rail = composed.rail_buttons[0]
    np.testing.assert_allclose(
        [
            rail.position.z,
            rail.component.buttons_distance,
            rail.component.angular_position,
        ],
        [-0.618, 0.6998, 45],
    )
    (recovery,) = composed.parachutes
    assert recovery is not original
    assert recovery.trigger == original.trigger
    assert recovery.noise == original.noise
    assert recovery._seed == original._seed
    assert recovery.event is not original.event
    assert recovery.noise_signal is not original.noise_signal


def test_a_rocket_weighs_the_payloads_aboard_until_they_leave(calisto):
    mass = calisto.total_mass(0)
    center_of_mass = calisto.center_of_mass(0)
    stage = Stage(name="stage_1", rocket=calisto)
    payload = _payload("payload", mass=4.5)
    calisto.add_deployable(payload, 1.10)
    vehicle = MultiStageRocket(stages=[stage])

    # The payload's center of mass is its rocket's origin, at 1.10
    assert vehicle._flight_rocket((stage,), (payload,)) is calisto
    assert calisto.total_mass(0) == pytest.approx(mass + 4.5)
    assert calisto.center_of_mass(0) == pytest.approx(
        (mass * center_of_mass + 4.5 * 1.10) / (mass + 4.5)
    )
    # Its structure, as given, is left as it is
    assert calisto.mass == pytest.approx(calisto.to_dict()["mass"])
    after_ejection = vehicle._flight_rocket((stage,), ())
    assert after_ejection.total_mass(0) == pytest.approx(mass)
    assert after_ejection.center_of_mass(0) == pytest.approx(center_of_mass)


def test_a_deployable_aboard_weighs_its_rocket_about_its_center_of_mass():
    # A kick stage carries its propellant: its mass, center of mass and
    # inertia aboard are its rocket's at t=0, the inertia about its center of
    # mass, not about its center of dry mass as Rocket.I_11 gives it.
    carrier = Rocket(
        radius=0.1,
        mass=10.0,
        inertia=(1.0, 1.0, 0.01),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0.0,
    )
    kick = Rocket(
        radius=0.05,
        mass=1.0,
        inertia=(0.05, 0.05, 0.001),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0.2,
    )
    kick.add_motor(
        PointMassMotor(
            thrust_source=50, dry_mass=0.2, propellant_initial_mass=0.8, burn_time=1
        ),
        position=0.0,
    )
    carrier.add_deployable(Deployable("kick", kick), 1.5)

    # Point masses but the kick stage's structure, around its own origin
    kick_com = (1.0 * 0.2 + 1.0 * 0.0) / 2.0
    kick_i11 = 0.05 + 1.0 * (0.2 - kick_com) ** 2 + 1.0 * (0.0 - kick_com) ** 2
    stack_com = (10.0 * 0.0 + 2.0 * (1.5 + kick_com)) / 12.0
    expected_i11 = 1.0 + 10.0 * stack_com**2
    expected_i11 += kick_i11 + 2.0 * (1.5 + kick_com - stack_com) ** 2
    assert carrier.total_mass(0) == pytest.approx(12.0)
    assert carrier.center_of_mass(0) == pytest.approx(stack_com)
    assert carrier.I_11(0) == pytest.approx(expected_i11)
    assert carrier.I_22(0) == pytest.approx(expected_i11)
    assert carrier.I_33(0) == pytest.approx(0.01 + 0.001)


def test_stage_info_prints_its_settings_and_its_rocket(capsys):
    booster, sustainer = _two_stage_vehicle()
    booster.separation = Event.after_burnout(0.5, name="Booster drop")
    booster.separation_delta_v = 2.0
    sustainer.ignition = Event.at_time(4.0, name="Sustainer light")
    booster.rocket.add_deployable(_payload("ballast"), 0.5)

    booster.info()
    output = capsys.readouterr().out

    assert "Stage: booster" in output
    assert f"Position: {booster.position:.3f} m" in output
    assert "Separation Event: Booster drop" in output
    assert "Separation Delta V: 2.000 m/s" in output
    assert "Ignition Delay: 0.000 s" in output
    assert f"Rocket Dry Mass: {booster.rocket.dry_mass:.3f} kg" in output
    assert (
        f"Motor Burn Out Time: {booster.rocket.motor.burn_out_time:.3f} s"
    ) in output
    assert "Payloads Aboard: ballast" in output

    sustainer.info()
    output = capsys.readouterr().out

    assert "Separation Event: None, it never separates" in output
    assert "Ignition Event: Sustainer light" in output
    assert "Payloads Aboard: None" in output


def test_deployable_info_prints_its_ejection_and_its_mass(capsys):
    released = _payload(
        "payload",
        mass=4.0,
        ejection=Event.at_apogee(name="Payload release"),
        ejection_delta_v=1.5,
    )

    released.info()
    output = capsys.readouterr().out

    assert "Deployable: payload" in output
    assert "Ejection Event: Payload release" in output
    assert "Ejection Delta V: 1.500 m/s" in output
    assert "Rocket Loaded Mass: 4.000 kg" in output

    _payload("ballast").info()

    assert "Ejection Event: None, it is never released" in capsys.readouterr().out


@pytest.mark.parametrize("build", [lambda: _two_stage_vehicle()[0], _payload_named])
def test_all_info_prints_the_summary_and_then_everything_about_the_rocket(
    build, capsys, monkeypatch
):
    part = build()
    part.info()
    summary = capsys.readouterr().out
    monkeypatch.setattr(Rocket, "all_info", lambda self: print("the rocket"))

    part.all_info()

    assert capsys.readouterr().out == summary + "the rocket\n"


def test_stage_repr_names_the_stage():
    booster, _ = _two_stage_vehicle()

    assert repr(booster) == f"Stage(name={booster.name!r})"


def test_vehicle_prints_every_stage_and_deployable(capsys):
    booster, sustainer = _two_stage_vehicle()
    sustainer.rocket.add_deployable(
        _payload("payload", ejection=Event.at_time(3.0, name="Payload release")), 1.0
    )
    booster.rocket.add_deployable(_payload("ballast", mass=2.0), 0.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    vehicle.prints.all()

    output = capsys.readouterr().out
    for stage in (booster, sustainer):
        assert (
            f"{stage.name}: dry mass {stage.rocket.dry_mass:.3f} kg | burn out at "
            f"{stage.rocket.motor.burn_out_time:.3f} s"
        ) in output
    assert output.index("booster:") < output.index("sustainer:")
    assert (
        "payload: mass 1.000 kg | carried by sustainer | ejected by 'Payload release'"
    ) in output
    assert "ballast: mass 2.000 kg | carried by booster | never released" in output


def test_draw_runs_with_deployables_aboard(calisto_robust):
    calisto_robust.add_deployable(_payload("payload"), 0.5)
    vehicle = MultiStageRocket(stages=[Stage(name="stage_1", rocket=calisto_robust)])

    assert vehicle.draw(filename=None) is None


def test_stage_spans_and_deployable_positions_follow_each_stage_position():
    # Each span runs from the stage's tail to the top its length gives, or
    # to its nose tip, placed at the stage's position; a payload is marked at
    # its center of mass, its rocket's origin here, placed in its carrier.
    booster = Stage("booster", _stage_rocket(0.08, 1.5, fins=True))
    sustainer = Stage(
        "sustainer", _stage_rocket(0.06, 1.2, nose=True, fins=True), position=1.6
    )
    sustainer.rocket.add_deployable(_payload("payload"), 0.9)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    stage_spans, deployable_positions = vehicle.plots._stage_and_deployable_positions(
        vehicle.stages
    )

    assert stage_spans == [
        ("booster", pytest.approx(0.0), pytest.approx(1.5)),
        ("sustainer", pytest.approx(1.6), pytest.approx(2.8)),
    ]
    assert deployable_positions == [("payload", pytest.approx(2.5))]


def test_vehicle_takes_its_deployables_from_its_stages():
    # A payload rides the stage whose Rocket it was put aboard.
    booster, sustainer = _two_stage_vehicle()
    payload = _payload("payload")
    probe = _payload("probe", mass=0.5)
    booster.rocket.add_deployable(payload, 1.0)
    sustainer.rocket.add_deployable(probe, 2.0)

    vehicle = MultiStageRocket(stages=[booster, sustainer])

    assert vehicle.deployables == [payload, probe]
    assert vehicle._axial_positions["probe"] == pytest.approx(
        sustainer.position - booster.position + 2.0
    )


def test_one_deployable_aboard_two_vehicles_is_kept_by_each():
    # Each carrier holds where the payload sits in it: putting the payload
    # aboard a second vehicle leaves the first one as it was.
    first = Stage("carrier", _payload_rocket(10.0))
    second = Stage("carrier", _payload_rocket(12.0))
    payload = _payload("payload", mass=1.0)
    first.rocket.add_deployable(payload, 0.5)
    vehicle_1 = MultiStageRocket([first])
    mass = vehicle_1.configuration("carrier").total_mass(0)

    second.rocket.add_deployable(payload, 1.5)
    vehicle_2 = MultiStageRocket([second])

    assert vehicle_1.configuration("carrier").total_mass(0) == pytest.approx(mass)
    assert vehicle_1._axial_positions["payload"] == pytest.approx(0.5)
    assert vehicle_2._axial_positions["payload"] == pytest.approx(1.5)


@pytest.mark.parametrize("name", ["sustainer", "payload"])
def test_vehicle_rejects_a_deployable_whose_name_is_taken(name):
    booster, sustainer = _two_stage_vehicle()
    booster.rocket.add_deployable(_payload("payload"), 1.0)
    sustainer.rocket.add_deployable(_payload(name), 1.0)

    with pytest.raises(ValueError, match=name):
        MultiStageRocket(stages=[booster, sustainer])


def test_add_deployable_rejects_a_payload_whose_axes_point_the_other_way():
    payload_rocket = Rocket(
        radius=0.05,
        mass=1.0,
        inertia=(0.1, 0.1, 0.01),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0.0,
        coordinate_system_orientation="nose_to_tail",
    )
    payload = Deployable("payload", payload_rocket)

    with pytest.raises(ValueError, match="payload.*coordinate_system_orientation"):
        _payload_rocket(5.0).add_deployable(payload, 1.0)


@pytest.mark.parametrize(
    ("position", "deployable", "error", "message"),
    [
        (float("nan"), "payload", ValueError, "other.*position"),
        ("1.0", "payload", ValueError, "other.*position"),
        (True, "payload", ValueError, "other.*position"),
        (1.0, "not a deployable", TypeError, "Deployable"),
        (1.0, "itself", ValueError, "itself"),
        (1.0, "nested", NotImplementedError, "payloads of its own"),
        (1.0, "twice", ValueError, "already aboard"),
        (1.0, "same name", ValueError, "already aboard"),
    ],
)
def test_add_deployable_rejects_invalid_inputs(position, deployable, error, message):
    carrier = _payload_rocket(5.0)
    payload = _payload("payload")
    carrier.add_deployable(payload, 0.5)
    nested = _payload("nested")
    nested.rocket.add_deployable(_payload("inner"), 0.1)
    deployable = {
        "payload": _payload("other"),
        "not a deployable": "payload",
        "itself": Deployable("itself", carrier),
        "nested": nested,
        "twice": payload,
        "same name": _payload("payload"),
    }[deployable]

    with pytest.raises(error, match=message):
        carrier.add_deployable(deployable, position)
    assert carrier.deployables == [(payload, 0.5)]


def _rocket_with_every_part():
    """A Rocket with one of every part a Rocket can be given."""
    motor = PointMassMotor(
        thrust_source=150, dry_mass=0.2, propellant_initial_mass=0.3, burn_time=1
    )
    motor.add_effector(
        ThrustEffector(
            lambda thrust, nozzle, conditions: (thrust, nozzle), name="Gimbal"
        )
    )
    rocket = _stage_rocket(0.1, 1.5, nose=True, fins=True, motor=motor)
    rocket.add_tail(top_radius=0.1, bottom_radius=0.08, length=0.05, position=0.0)
    rocket.set_rail_buttons(0.5, 0.2)
    rocket.add_parachute("main", 1.0, "apogee")
    rocket.add_sensor(Barometer(sampling_rate=10), 0.7)
    rocket.add_air_brakes(
        lambda deployment_level, mach: 0.5 * deployment_level,
        lambda *args: None,
        sampling_rate=10,
    )
    rocket.add_effector(
        ForceEffector(lambda conditions: ([0, 0, 0], [0, 0, 0]), name="RCS"), 0.8
    )
    rocket.add_controller(Controller(lambda context: None, 5, name="Computer"))
    rocket.add_controller(
        ContinuousController(lambda states, controls, conditions: None, name="Law")
    )
    rocket.add_cm_eccentricity(0.001, -0.002)
    return rocket


# How build_flight_rocket, in rocketpy.rocket.multistage._helpers, gives the
# Rocket of a configuration each attribute a Rocket keeps. "given" ones are
# worked out there and given to the Rocket, "carried" ones are the stages'
# parts added to it, and "derived" ones the Rocket works out itself from the
# others.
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
    "coordinate_system_orientation": "given: the bottom stage's",
    "_length": "given: a lone stage's own, otherwise None",
    "_power_off_drag_7d": "given: as set, else a lone stage's own, else the stages' drag summed",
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
    "effectors": "carried: every stage's, at its place, and a stand-in that "
    "pushes nothing for each thrust effector of a stage that does not fire "
    "and each control surface a full_body replaces",
    "cm_eccentricity_x": "carried: lone stage's, else mass-weighted",
    "cm_eccentricity_y": "carried: as cm_eccentricity_x",
    "cp_eccentricity_x": "carried: one offset from the center line, else raise",
    "cp_eccentricity_y": "carried: as cp_eccentricity_x",
    "thrust_eccentricity_x": "carried: the firing stage's, about the vehicle's cm",
    "thrust_eccentricity_y": "carried: as thrust_eccentricity_x",
    "stability_phase": "carried: the bottom stage's",
    "deployables": "given: none, the payloads aboard count in its mass",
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
            "_power_off_drag_by_mach",
            "_power_on_drag_by_mach",
            "surfaces_cp_to_cdm",
            "_surfaces_at_center_of_dry_mass",
            "_effector_points",
            "_force_effectors",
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

# The attributes a PointMassRocket keeps on top of a Rocket's. A configuration flies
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


def test_every_part_of_a_rocket_has_a_composition_rule():
    # When Rocket gains an attribute, decide how build_flight_rocket gives it
    # to a configuration of stages, and add it to PART_RULES, so that no new
    # part is ever left behind when stages fly together.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rocket = _rocket_with_every_part()

    assert set(vars(rocket)) == set(PART_RULES)


def test_every_part_of_a_point_mass_rocket_has_a_composition_rule():
    rocket = PointMassRocket(
        radius=0.05,
        mass=1.0,
        center_of_mass_without_motor=0.0,
        power_off_drag=0.5,
        power_on_drag=0.5,
    )

    assert set(vars(rocket)) - set(PART_RULES) == set(POINT_MASS_RULES)


def test_a_stage_with_a_payload_aboard_keeps_every_part_of_its_rocket():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rocket = _rocket_with_every_part()
        rocket.add_cp_eccentricity(0.003, 0.004)
        rocket.add_thrust_eccentricity(0.005, 0.006)
        stage = Stage("carrier", rocket, position=2.0)
        payload = _payload("payload")
        rocket.add_deployable(payload, 1.2)
        rocket.add_deployable(_payload("probe"), 0.3)
        vehicle = MultiStageRocket([stage])

        # Once the probe is ejected, the carrier flies as a new Rocket
        composed = vehicle._flight_rocket((stage,), (payload,))

    assert composed is not rocket
    assert [s.component for s in composed.sensors] == [
        s.component for s in rocket.sensors
    ]
    assert composed.sensors_by_name == rocket.sensors_by_name
    assert composed._controllers == rocket._controllers
    assert composed._continuous_controllers == rocket._continuous_controllers
    assert list(composed.effectors.get_components()) == list(
        rocket.effectors.get_components()
    )
    assert [s for s, *_ in composed.aerodynamic_surfaces] == [
        s for s, *_ in rocket.aerodynamic_surfaces
    ]
    # A lone stage flies in its own coordinate system: nothing moves
    assert [p.z for _, p in composed.sensors] == [p.z for _, p in rocket.sensors]
    assert [p for _, p in composed.effectors] == [p for _, p in rocket.effectors]
    for attribute in (
        "cm_eccentricity_x",
        "cm_eccentricity_y",
        "cp_eccentricity_x",
        "cp_eccentricity_y",
        "thrust_eccentricity_x",
        "thrust_eccentricity_y",
        "stability_phase",
    ):
        assert getattr(composed, attribute) == getattr(rocket, attribute)
    assert composed.length == rocket.length
    assert composed.power_off_drag_7d is rocket.power_off_drag_7d
    assert [p.name for p in composed.parachutes] == ["main"]


def test_a_stacked_stage_brings_its_sensors_and_controllers_to_its_place():
    booster = Stage("booster", _stage_rocket(0.08, 1.5, fins=True))
    sustainer_rocket = _stage_rocket(0.06, 1.2, nose=True)
    barometer = Barometer(sampling_rate=10)
    sustainer_rocket.add_sensor(barometer, 0.4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sustainer_rocket.add_air_brakes(
            lambda deployment_level, mach: 0.5 * deployment_level,
            lambda *args: None,
            sampling_rate=10,
        )
    sustainer = Stage("sustainer", sustainer_rocket, position=1.6)
    vehicle = MultiStageRocket([booster, sustainer])

    stack = vehicle._flight_rocket((booster, sustainer))

    ((sensor, position),) = list(stack.sensors)
    assert sensor is barometer
    assert position.z == pytest.approx(2.0)
    assert stack._controllers == sustainer_rocket._controllers
    assert stack.air_brakes == sustainer_rocket.air_brakes


@pytest.mark.parametrize("payload_aboard", [True, False])
def test_a_stack_is_eccentric_as_the_mass_of_its_stages(payload_aboard):
    # A stage's center of mass eccentricity is that of all of it, motor and
    # payloads included. Stacked, the stages share one center line, from
    # which the stack's center of mass sits at the mean of theirs, weighted
    # by their mass; its center of pressure and its thrust stay on that line.
    booster, sustainer = _two_stage_vehicle()
    booster.rocket.add_cm_eccentricity(0.002, 0.0)
    sustainer.rocket.add_cm_eccentricity(-0.001, 0.003)
    payload = _payload("payload", mass=2.0)
    sustainer.rocket.add_deployable(payload, 1.0)
    vehicle = MultiStageRocket([booster, sustainer])

    stack = vehicle._flight_rocket(
        (booster, sustainer), (payload,) if payload_aboard else ()
    )

    booster_mass = booster.rocket.total_mass(0)
    sustainer_mass = sustainer.rocket.total_mass(0) - (0 if payload_aboard else 2.0)
    expected = [
        (booster_mass * booster_cm + sustainer_mass * sustainer_cm)
        / (booster_mass + sustainer_mass)
        for booster_cm, sustainer_cm in ((0.002, -0.001), (0.0, 0.003))
    ]
    assert [stack.cm_eccentricity_x, stack.cm_eccentricity_y] == pytest.approx(expected)
    centered = pytest.approx([-value for value in expected])
    assert [stack.cp_eccentricity_x, stack.cp_eccentricity_y] == centered
    assert [stack.thrust_eccentricity_x, stack.thrust_eccentricity_y] == centered


def test_payloads_sharing_one_rocket_leave_a_stack_one_at_a_time():
    # Two identical payloads built on one Rocket are still two payloads: once
    # one of them is ejected, the stage carrying them weighs one less.
    booster, sustainer = _two_stage_vehicle()
    booster.rocket.add_cm_eccentricity(0.002, 0.0)
    sustainer.rocket.add_cm_eccentricity(-0.001, 0.0)
    cubesat = _payload_rocket(1.0)
    first, second = Deployable("first", cubesat), Deployable("second", cubesat)
    sustainer.rocket.add_deployable(first, 1.0)
    sustainer.rocket.add_deployable(second, 1.2)
    vehicle = MultiStageRocket([booster, sustainer])

    stack = vehicle._flight_rocket((booster, sustainer), (second,))

    booster_mass = booster.rocket.total_mass(0)
    sustainer_mass = sustainer.rocket.total_mass(0) - 1.0
    assert stack.cm_eccentricity_x == pytest.approx(
        (0.002 * booster_mass - 0.001 * sustainer_mass)
        / (booster_mass + sustainer_mass)
    )


def test_a_stack_keeps_an_offset_of_the_thrust_from_the_center_line():
    booster, sustainer = _two_stage_vehicle()
    booster.rocket.add_cm_eccentricity(0.002, 0.0)
    booster.rocket.add_thrust_eccentricity(0.001, 0.0)  # replaces the -0.002
    vehicle = MultiStageRocket([booster, sustainer])

    stack = vehicle._flight_rocket((booster, sustainer))

    booster_mass = booster.rocket.total_mass(0)
    stack_cm = 0.002 * booster_mass / (booster_mass + sustainer.rocket.total_mass(0))
    assert stack.thrust_eccentricity_x == pytest.approx(0.001 + 0.002 - stack_cm)


def test_stacked_stages_with_different_cp_eccentricities_are_refused():
    booster = Stage("booster", _stage_rocket(0.08, 1.5, fins=True))
    sustainer_rocket = _stage_rocket(0.06, 1.2, nose=True)
    sustainer_rocket.add_cp_eccentricity(0.01, 0.0)
    vehicle = MultiStageRocket(
        [booster, Stage("sustainer", sustainer_rocket, position=1.6)]
    )

    with pytest.raises(NotImplementedError, match="centers of pressure"):
        vehicle._flight_rocket(tuple(vehicle.stages))


def _stage_with_thrust_vectoring(name, radius, length, **parts):
    """A Stage whose motor has a thrust effector named ``"<name> TVC"`` with
    one control, ``angle``."""
    motor = PointMassMotor(
        thrust_source=150, dry_mass=0.2, propellant_initial_mass=0.3, burn_time=1
    )
    motor.add_effector(
        ThrustEffector(
            lambda thrust, nozzle, angle, conditions: (thrust, nozzle),
            controls=("angle",),
            name=f"{name} TVC",
        )
    )
    return _stage_rocket(radius, length, motor=motor, **parts)


def test_a_thrust_effector_acts_only_while_its_own_motor_is_the_one_firing():
    booster_rocket = _stage_with_thrust_vectoring("booster", 0.08, 1.5, fins=True)
    sustainer_rocket = _stage_with_thrust_vectoring("sustainer", 0.06, 1.2, nose=True)
    booster = Stage("booster", booster_rocket)
    sustainer = Stage("sustainer", sustainer_rocket, position=1.6)
    vehicle = MultiStageRocket([booster, sustainer])
    (booster_tvc,) = booster_rocket.motor.effectors

    firing = vehicle._flight_rocket((booster, sustainer))
    coasting = vehicle._flight_rocket((booster, sustainer), unlit=True)

    # The booster's acts on the thrust while the booster fires, and no one's
    # while the stack coasts
    assert firing.motor.effectors == [booster_tvc]
    assert coasting.motor.effectors == []
    # Either way, the controllers of both stages find their controls
    for stack in (firing, coasting):
        assert set(stack.control_names) == {
            "booster_tvc.angle",
            "sustainer_tvc.angle",
        }
    # The one that does not act is an effector of the stack that pushes nothing
    (stand_in,) = firing.effectors.get_components()
    assert stand_in.name == "sustainer TVC"
    assert stand_in.force_and_moment([0.1], None) == ((0, 0, 0), (0, 0, 0))
    # Alone, the sustainer flies as its own Rocket
    assert vehicle._flight_rocket((sustainer,)) is sustainer_rocket


def test_a_thrust_effector_that_does_not_act_keeps_its_limits_and_states():
    class Servo(ThrustEffector):
        """An effector whose angle moves toward its command."""

        states = ("angle",)

        def thrust_and_nozzle(self, thrust, nozzle, controls, conditions):
            return thrust, nozzle

        def initial_states(self):
            return [0.02]

        def state_derivative(self, states, commands, conditions):
            return [5 * (commands[0] - states[0])]

    booster = Stage("booster", _stage_rocket(0.08, 1.5, fins=True))
    sustainer_rocket = _stage_with_thrust_vectoring("sustainer", 0.06, 1.2, nose=True)
    servo = Servo(
        controls=("angle",), control_limits={"angle": (-0.1, 0.1)}, name="Servo"
    )
    sustainer_rocket.motor.add_effector(servo)
    sustainer = Stage("sustainer", sustainer_rocket, position=1.6)

    stack = MultiStageRocket([booster, sustainer])._flight_rocket((booster, sustainer))

    (stand_in,) = stack._parts_with_states
    assert stand_in is not servo
    assert stand_in.control_limits == {"angle": (-0.1, 0.1)}
    assert stand_in._state_names() == ("servo_angle",)
    assert stand_in.initial_states() == [0.02]
    assert stand_in.state_derivative([0.02], [0.1], None) == pytest.approx([0.4])


def test_stages_whose_thrust_effectors_share_a_name_are_refused():
    rockets = [
        _stage_with_thrust_vectoring("same", 0.08, 1.5, fins=True),
        _stage_with_thrust_vectoring("same", 0.06, 1.2, nose=True),
    ]
    vehicle = MultiStageRocket(
        [Stage("booster", rockets[0]), Stage("sustainer", rockets[1], position=1.6)]
    )

    with pytest.raises(ValueError, match="both have controls"):
        vehicle._flight_rocket(tuple(vehicle.stages))


def _canards(coefficient="cl"):
    return GenericSurface(
        0.01,
        0.1,
        {coefficient: lambda mach, deflection: deflection},
        name="Canards",
        controls=("deflection",),
    )


def test_a_control_surface_a_full_body_model_replaces_keeps_its_controls():
    booster, sustainer = _two_stage_vehicle()
    canards = _canards()
    sustainer.rocket.add_surfaces(canards, 0.3)
    vehicle = MultiStageRocket([booster, sustainer])
    vehicle.set_aerodynamics("booster", "sustainer", full_body=_body_model(0.1))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the model has no yaw coefficients
        stack = vehicle._flight_rocket((booster, sustainer))

    # It makes no force, and its controller still finds its control
    assert canards not in [surface for surface, *_ in stack.aerodynamic_surfaces]
    assert stack.control_names == ("canards.deflection",)


def test_a_full_body_model_with_the_controls_of_a_surface_takes_its_place():
    booster, sustainer = _two_stage_vehicle()
    sustainer.rocket.add_surfaces(_canards(), 0.3)
    model = _canards("cN")
    vehicle = MultiStageRocket([booster, sustainer])
    vehicle.set_aerodynamics("booster", "sustainer", full_body=model)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the model has no yaw coefficients
        stack = vehicle._flight_rocket((booster, sustainer))

    assert stack.controllables == (model,)


def test_stages_whose_sensors_share_a_name_are_refused():
    booster_rocket = _stage_rocket(0.08, 1.5, fins=True)
    sustainer_rocket = _stage_rocket(0.06, 1.2, nose=True)
    booster_rocket.add_sensor(Barometer(sampling_rate=10), 0.4)
    sustainer_rocket.add_sensor(Barometer(sampling_rate=10), 0.4)
    booster = Stage("booster", booster_rocket)
    sustainer = Stage("sustainer", sustainer_rocket, position=1.6)
    vehicle = MultiStageRocket([booster, sustainer])

    with pytest.raises(ValueError, match="both have a sensor named 'Barometer'"):
        vehicle._flight_rocket((booster, sustainer))
    # Each flies alone with its own
    assert vehicle._flight_rocket((sustainer,)) is sustainer_rocket


def test_a_stage_with_a_payload_aboard_keeps_its_full_drag_coefficient():
    # Drag that depends on more than the Mach number must not be reduced to
    # its Mach-only view, or it would jump when the payload is ejected.
    rocket = Rocket(
        radius=0.1,
        mass=10.0,
        inertia=(1.0, 1.0, 0.01),
        power_off_drag=lambda alpha, mach: 0.5 + 10 * alpha,
        power_on_drag=lambda alpha, mach: 0.6 + 10 * alpha,
        center_of_mass_without_motor=0.0,
    )
    stage = Stage("carrier", rocket)
    payload = _payload("payload")
    rocket.add_deployable(payload, 1.0)
    vehicle = MultiStageRocket([stage])

    composed = vehicle._flight_rocket((stage,), ())  # once it is ejected

    assert composed is not rocket

    assert composed.power_off_drag_7d(0.1, 0, 0.3, 1e6, 0, 0, 0) == pytest.approx(1.5)


def test_a_stack_adds_each_stage_drag_on_its_own_diameter():
    # Each stage's coefficient is read with the Reynolds number and the
    # reduced rates of its own diameter, and weighted by its area.
    def drag_rig(radius, k):
        return Rocket(
            radius=radius,
            mass=2.0,
            inertia=(0.1, 0.1, 0.002),
            power_off_drag=lambda alpha, mach, reynolds, pitch_rate: (
                k * (alpha + mach + reynolds * 1e-6 + pitch_rate)
            ),
            power_on_drag=0.5,
            center_of_mass_without_motor=0.0,
        )

    booster = Stage("booster", drag_rig(0.1, 1.0))
    sustainer = Stage("sustainer", drag_rig(0.05, 2.0), position=1.0)
    vehicle = MultiStageRocket([booster, sustainer])

    stack = vehicle._flight_rocket((booster, sustainer))

    alpha, mach, reynolds, pitch_rate = 0.1, 0.3, 2e6, 0.02
    expected = 1.0 * (alpha + mach + reynolds * 1e-6 + pitch_rate)
    expected += 0.25 * 2.0 * (alpha + mach + reynolds * 0.5e-6 + pitch_rate * 0.5)
    assert stack.power_off_drag_7d(
        alpha, 0, mach, reynolds, pitch_rate, 0, 0
    ) == pytest.approx(expected)


def test_a_surface_at_the_center_of_dry_mass_follows_it_when_a_payload_leaves():
    # A whole-rocket model added without a position acts at the center of dry
    # mass. The 2 kg payload moves that center, so the model must move with
    # it once the payload is gone, and gain no lever arm.
    rocket = _payload_rocket(10.0)
    model = _body_model(rocket.radius)
    rocket.add_full_body_aerodynamics(model)
    payload = _payload("payload", mass=2.0)
    rocket.add_deployable(payload, 1.0)
    stage = Stage("rocket", rocket)
    vehicle = MultiStageRocket([stage])

    carrying = vehicle._flight_rocket((stage,), (payload,))
    alone = vehicle._flight_rocket((stage,), ())

    assert carrying.center_of_dry_mass_position != pytest.approx(
        alone.center_of_dry_mass_position
    )
    for built in (carrying, alone):
        assert built._is_at_center_of_dry_mass(model)
        assert tuple(built.surfaces_cp_to_cdm[model]) == (0, 0, 0)
