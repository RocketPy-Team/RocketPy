import warnings
from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import pytest

from rocketpy import NoseCone, SolidMotor
from rocketpy.motors.point_mass_motor import PointMassMotor
from rocketpy.plots.multistage_rocket_plots import _MultiStageRocketPlots
from rocketpy.rocket.multistage import (
    Deployable,
    MultiStageRocket,
    Stage,
    at_time,
    axial_extent,
)
from rocketpy.rocket.point_mass_rocket import PointMassRocket
from rocketpy.rocket.rocket import Rocket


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
    flight_rocket's own code path.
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


def test_deployable_stores_constructor_arguments():
    deployable = Deployable(
        name="payload",
        mass=4.5,
        inertia=(0.1, 0.1, 0.001),
        position=1.10,
    )

    assert deployable.name == "payload"
    assert deployable.mass == 4.5
    assert deployable.inertia == (0.1, 0.1, 0.001)
    assert deployable.position == 1.10
    assert deployable.free_rocket is None
    assert deployable.ejection is None


def test_an_ejected_deployable_needs_a_free_rocket():
    # Once ejected, a deployable flies as its free_rocket, so one that is
    # ejected without it could not fly.
    with pytest.raises(ValueError, match="payload.*free_rocket"):
        Deployable(
            name="payload",
            mass=4.5,
            inertia=(0.1, 0.1, 0.001),
            position=1.10,
            ejection=at_time(5),
        )


def test_flight_rocket_returns_the_original_for_a_single_stage(calisto):
    """An unchanged configuration uses the complete stage rocket."""
    stage = Stage(name="stage_1", rocket=calisto)
    vehicle = MultiStageRocket(stages=[stage])

    flight_rocket = vehicle.flight_rocket(active_stages=(stage,))

    assert flight_rocket is calisto


@pytest.mark.parametrize("drag_attribute", ["power_on_drag", "power_off_drag"])
def test_flight_rocket_applies_drag_overrides_to_a_single_stage(
    calisto, drag_attribute
):
    """A stack drag override calls for a new configuration."""
    stage = Stage(name="stage_1", rocket=calisto)
    overrides = {"stack_power_on_drag": None, "stack_power_off_drag": None}
    overrides[f"stack_{drag_attribute}"] = 0.0
    vehicle = MultiStageRocket(stages=[stage], **overrides)

    composed = vehicle.flight_rocket(active_stages=(stage,))

    assert composed is not calisto
    np.testing.assert_allclose(getattr(composed, drag_attribute)(0.5), 0.0)


def test_flight_rocket_gives_a_stacked_configuration_no_parachutes():
    booster, sustainer = _two_stage_vehicle()
    booster.rocket.add_parachute("drogue", 1.0, "apogee")
    sustainer.rocket.add_parachute("main", 2.0, "apogee")
    vehicle = MultiStageRocket(stages=[booster, sustainer])
    payload = vehicle.add_deployable(
        "payload", mass=1.0, inertia=(0.1, 0.1, 0.01), position=1.0
    )

    stack = vehicle.flight_rocket((booster, sustainer), (payload,))
    booster_alone = vehicle.flight_rocket((booster,))
    sustainer_with_payload = vehicle.flight_rocket((sustainer,), (payload,))

    assert stack.parachutes == []
    assert [p.name for p in booster_alone.parachutes] == ["drogue"]
    assert [p.name for p in sustainer_with_payload.parachutes] == ["main"]


def test_flight_rocket_preserves_carrier_rail_and_recovery(calisto):
    """Composing a payload stack preserves the carrier's launch and recovery hardware."""
    calisto.set_rail_buttons(0.0818, -0.618, 45)
    original = calisto.add_parachute("recovery", 1.0, "apogee", noise=(0, 2, 0.1))
    original._set_noise_seed(4)
    stage = Stage(name="carrier", rocket=calisto)
    vehicle = MultiStageRocket([stage])
    payload = vehicle.add_deployable(
        "payload", mass=4.5, inertia=(0.1, 0.1, 0.001), position=1.1
    )

    composed = vehicle.flight_rocket((stage,), (payload,))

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
    vehicle = MultiStageRocket(stages=[booster, sustainer], interstage_lengths=[0.1])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        composed = vehicle.flight_rocket((booster, sustainer))

    (rail,) = composed.rail_buttons
    assert rail.component is buttons
    # The lower button, at 0.1 in the sustainer's own frame, moves with the
    # sustainer's 0.9 m stack offset (see the interstage offset test above).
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
        composed = vehicle.flight_rocket((booster, sustainer))

    assert [rail.component for rail in composed.rail_buttons] == [lowest]


def test_flight_rocket_composes_mass_and_center_of_mass_with_a_deployable(calisto):
    stage = Stage(name="stage_1", rocket=calisto)
    vehicle = MultiStageRocket(stages=[stage])
    deployable = vehicle.add_deployable(
        name="payload",
        mass=4.5,
        inertia=(0.1, 0.1, 0.001),
        position=1.10,
    )

    flight_rocket = vehicle.flight_rocket(
        active_stages=(stage,), carried_deployables=(deployable,)
    )

    # Hand-computed weighted average of calisto's own mass/CoM and the
    # deployable's - independent of flight_rocket's own code path.
    expected_mass = calisto.mass + 4.5
    expected_center_of_mass = (
        calisto.mass * calisto.center_of_mass_without_motor + 4.5 * 1.10
    ) / expected_mass

    assert flight_rocket.mass == pytest.approx(expected_mass)
    assert flight_rocket.center_of_mass_without_motor == pytest.approx(
        expected_center_of_mass
    )


def test_two_stage_flight_rocket_composes_bottom_stage_plus_inert_upper_stage():
    booster, sustainer = _two_stage_vehicle()
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    flight_rocket = vehicle.flight_rocket(active_stages=(booster, sustainer))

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

    flight_rocket = vehicle.flight_rocket(active_stages=(sustainer,))

    assert flight_rocket is sustainer.rocket


def test_stack_drag_override_applies_while_stages_are_stacked():
    booster, sustainer = _two_stage_vehicle()
    vehicle = MultiStageRocket(
        stages=[booster, sustainer],
        stack_power_off_drag=0.9,
        stack_power_on_drag=0.95,
    )

    stack = vehicle.flight_rocket(active_stages=(booster, sustainer))

    assert stack.power_off_drag(0.3) == pytest.approx(0.9)
    assert stack.power_on_drag(0.3) == pytest.approx(0.95)


def test_stack_drag_override_does_not_apply_to_what_is_left_of_the_stack():
    booster, sustainer = _two_stage_vehicle()
    kick = Stage(name="kick", rocket=deepcopy(sustainer.rocket))
    vehicle = MultiStageRocket(
        stages=[booster, sustainer, kick], stack_power_off_drag=0.9
    )
    derived = MultiStageRocket(stages=[booster, sustainer, kick])

    upper = vehicle.flight_rocket(active_stages=(sustainer, kick))

    expected = derived.flight_rocket(active_stages=(sustainer, kick))
    assert upper.power_off_drag(0.3) == pytest.approx(expected.power_off_drag(0.3))
    assert upper.power_off_drag(0.3) != pytest.approx(0.9)


@pytest.mark.parametrize("stage_index", [0, 1])
def test_stack_drag_override_does_not_apply_to_a_stage_flying_alone(stage_index):
    # After separation each stage flies on its own drag curve; the override
    # describes the full stack, not its parts.
    stages = _two_stage_vehicle()
    vehicle = MultiStageRocket(
        stages=list(stages), stack_power_off_drag=0.9, stack_power_on_drag=0.95
    )
    stage = stages[stage_index]

    alone = vehicle.flight_rocket(active_stages=(stage,))

    assert alone.power_off_drag(0.3) == pytest.approx(stage.rocket.power_off_drag(0.3))
    assert alone.power_on_drag(0.3) == pytest.approx(stage.rocket.power_on_drag(0.3))


def test_flight_rocket_combines_surfaces_of_every_active_stage(calisto_nose_cone):
    booster, sustainer = _two_stage_vehicle()
    sustainer.rocket.add_surfaces(calisto_nose_cone, 0.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    two_stage_rocket = vehicle.flight_rocket(active_stages=(booster, sustainer))
    sustainer_alone_rocket = vehicle.flight_rocket(active_stages=(sustainer,))

    assert len(two_stage_rocket.aerodynamic_surfaces) == 1
    assert len(sustainer_alone_rocket.aerodynamic_surfaces) == 1


def test_flight_rocket_populates_surfaces_cp_to_cdm(calisto, calisto_nose_cone):
    """Composition builds the surface moment arms read by Flight."""
    stage = Stage(name="stage_1", rocket=calisto)
    stage.rocket.add_surfaces(calisto_nose_cone, 1.0)
    vehicle = MultiStageRocket(stages=[stage], stack_power_off_drag=0.25)

    composed_rocket = vehicle.flight_rocket(active_stages=(stage,))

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
    # flight_rocket() adds every stage's surfaces through Rocket.add_surfaces,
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
        vehicle.flight_rocket(active_stages=(booster, sustainer))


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


def test_vehicle_prints_every_stage_and_deployable(capsys):
    # The deployables are added after the vehicle is built, so the printed
    # summary must read the vehicle as it is now, not as it was built.
    booster, sustainer = _two_stage_vehicle()
    vehicle = MultiStageRocket(stages=[booster, sustainer])
    vehicle.add_deployable(
        "payload",
        mass=1.0,
        inertia=(0.1, 0.1, 0.01),
        position=1.0,
        free_rocket=_payload_rocket(mass=1.0),
        ejection=at_time(3.0, name="Payload release"),
    )
    vehicle.add_deployable(
        "ballast", mass=2.0, inertia=(0.1, 0.1, 0.01), position=0.5, stage="booster"
    )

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


def test_vehicle_info_prints_its_summary(capsys):
    booster, sustainer = _two_stage_vehicle()
    vehicle = MultiStageRocket(stages=[booster, sustainer])
    vehicle.prints.all()
    summary = capsys.readouterr().out

    vehicle.info()

    assert capsys.readouterr().out == summary


def test_axial_extent_matches_hand_computed_bounds(calisto_robust):
    # calisto_robust: nose cone (length=0.55829) tip at 1.160, trapezoidal
    # fins (root_chord=0.120) leading edge at -1.168, tail (length=0.060)
    # top edge at -1.313, tail_to_nose orientation (_csys=1). Hand-computed
    # independently of axial_extent's own code path:
    #   nose spans [1.160 - 0.55829, 1.160]  = [0.60171, 1.160]
    #   fins spans [-1.168 - 0.120, -1.168]  = [-1.288, -1.168]
    #   tail spans [-1.313 - 0.060, -1.313]  = [-1.373, -1.313]
    # overall: (-1.373, 1.160)
    bottom, top = axial_extent(calisto_robust)

    assert bottom == pytest.approx(-1.373)
    assert top == pytest.approx(1.160)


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


def _mirrorable_vehicle(orientation):
    booster = Stage(
        "booster", _mirrorable_stage_rocket(orientation, 4.0, nose=False), length=1.0
    )
    upper = Stage("upper", _mirrorable_stage_rocket(orientation, 2.0, nose=True))
    return MultiStageRocket([booster, upper], interstage_lengths=[0.2])


def test_axial_extent_runs_from_the_tail_to_the_nose_in_either_orientation():
    tail_to_nose = _mirrorable_stage_rocket("tail_to_nose", 2.0, nose=True)
    nose_to_tail = _mirrorable_stage_rocket("nose_to_tail", 2.0, nose=True)

    assert axial_extent(tail_to_nose) == pytest.approx((0.0, 1.0))
    assert axial_extent(nose_to_tail) == pytest.approx((0.0, -1.0))


def test_interstage_stacking_is_the_same_in_either_orientation():
    # The same vehicle, described both ways round: the upper stage's bottom
    # sits 0.2 m above the 1.0 m booster, so 1.2 m toward the nose.
    tail_to_nose = _mirrorable_vehicle("tail_to_nose")
    nose_to_tail = _mirrorable_vehicle("nose_to_tail")

    assert tail_to_nose._stack_position_of(tail_to_nose.stages[1]) == pytest.approx(1.2)
    assert nose_to_tail._stack_position_of(nose_to_tail.stages[1]) == pytest.approx(
        -1.2
    )

    stacks = [
        vehicle.flight_rocket(tuple(vehicle.stages))
        for vehicle in (tail_to_nose, nose_to_tail)
    ]
    assert stacks[1].center_of_mass(0) == pytest.approx(-stacks[0].center_of_mass(0))
    assert stacks[1].static_margin(0) == pytest.approx(stacks[0].static_margin(0))


def test_axial_extent_raises_without_surfaces(calisto):
    with pytest.raises(ValueError):
        axial_extent(calisto)


def test_stack_position_of_bottom_stage_is_always_zero():
    booster, sustainer = _two_stage_vehicle()
    booster.rocket.add_surfaces(
        NoseCone(length=0.2, kind="conical", base_radius=0.1, rocket_radius=0.1), 1.0
    )
    sustainer.rocket.add_surfaces(
        NoseCone(length=0.3, kind="conical", base_radius=0.08, rocket_radius=0.08), 0.5
    )
    vehicle = MultiStageRocket(stages=[booster, sustainer], interstage_lengths=[0.1])

    assert vehicle._stack_position_of(booster) == pytest.approx(0.0)


def test_stack_position_of_offsets_upper_stage_by_interstage_gap():
    booster, sustainer = _two_stage_vehicle()
    # booster: NoseCone(length=0.2) tip at 1.0 -> local span [0.8, 1.0]
    booster.rocket.add_surfaces(
        NoseCone(length=0.2, kind="conical", base_radius=0.1, rocket_radius=0.1), 1.0
    )
    # sustainer: NoseCone(length=0.3) tip at 0.5 -> local span [0.2, 0.5]
    sustainer.rocket.add_surfaces(
        NoseCone(length=0.3, kind="conical", base_radius=0.08, rocket_radius=0.08), 0.5
    )
    vehicle = MultiStageRocket(stages=[booster, sustainer], interstage_lengths=[0.1])

    # Hand-computed, independent of _stack_position_of's own code path:
    # sustainer's local bottom (0.2) must land at booster's top (1.0) + gap
    # (0.1) = 1.1, so offset = 1.1 - 0.2 = 0.9.
    offset = vehicle._stack_position_of(sustainer)

    assert offset == pytest.approx(0.9)


def test_stack_position_of_is_zero_when_interstage_lengths_not_given():
    booster, sustainer = _two_stage_vehicle()
    booster.rocket.add_surfaces(
        NoseCone(length=0.2, kind="conical", base_radius=0.1, rocket_radius=0.1), 1.0
    )
    sustainer.rocket.add_surfaces(
        NoseCone(length=0.3, kind="conical", base_radius=0.08, rocket_radius=0.08), 0.5
    )
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    assert vehicle._stack_position_of(sustainer) == pytest.approx(0.0)


def test_flight_rocket_applies_stack_offset_to_upper_stage_mass_and_com():
    booster, sustainer = _two_stage_vehicle()
    booster.rocket.add_surfaces(
        NoseCone(length=0.2, kind="conical", base_radius=0.1, rocket_radius=0.1), 1.0
    )
    sustainer.rocket.add_surfaces(
        NoseCone(length=0.3, kind="conical", base_radius=0.08, rocket_radius=0.08), 0.5
    )
    vehicle = MultiStageRocket(stages=[booster, sustainer], interstage_lengths=[0.1])

    composed = vehicle.flight_rocket(active_stages=(booster, sustainer))

    # Hand-computed, reusing the independently-tested _stack_position_of
    # (0.9, see test_stack_position_of_offsets_upper_stage_by_interstage_gap)
    # plus the same weighted-average formula used throughout this file -
    # not a call into flight_rocket's own composition code.
    sustainer_offset = vehicle._stack_position_of(sustainer)
    assert sustainer_offset == pytest.approx(0.9)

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
    vehicle = MultiStageRocket(stages=[booster, sustainer], interstage_lengths=[0.1])

    composed = vehicle.flight_rocket(active_stages=(booster, sustainer))

    offset = vehicle._stack_position_of(sustainer)
    positions_by_surface = {
        surface: position for surface, position, *_ in composed.aerodynamic_surfaces
    }
    assert positions_by_surface[sustainer_nose].z == pytest.approx(0.5 + offset)


def test_flight_rocket_applies_stack_offset_to_bottom_stage_motor_position():
    booster, sustainer = _two_stage_vehicle()
    booster.rocket.add_surfaces(
        NoseCone(length=0.2, kind="conical", base_radius=0.1, rocket_radius=0.1), 1.0
    )
    sustainer.rocket.add_surfaces(
        NoseCone(length=0.3, kind="conical", base_radius=0.08, rocket_radius=0.08), 0.5
    )
    vehicle = MultiStageRocket(stages=[booster, sustainer], interstage_lengths=[0.1])

    # After separation, sustainer flies alone as the "bottom" (only) active
    # stage - it still carries its own nonzero stack offset (0.9), which
    # must shift its motor position too, not just its surfaces.
    composed = vehicle.flight_rocket(active_stages=(sustainer,))

    offset = vehicle._stack_position_of(sustainer)
    assert offset == pytest.approx(0.9)
    assert composed.motor_position == pytest.approx(
        sustainer.rocket.motor_position + offset
    )


def test_stack_position_of_matches_a_shifted_stage_copy_by_name():
    # Mission._shift_motor_ignition builds a fresh Stage (same name,
    # motor time-shifted) rather than mutating the original in place -
    # a stage 3+ levels deep in a separation chain is exactly this kind
    # of copy, not a literal member of self.stages. _stack_position_of
    # must still resolve its offset correctly (matched by name), not
    # raise just because the object identity differs.
    booster, sustainer = _two_stage_vehicle()
    booster.rocket.add_surfaces(
        NoseCone(length=0.2, kind="conical", base_radius=0.1, rocket_radius=0.1), 1.0
    )
    sustainer.rocket.add_surfaces(
        NoseCone(length=0.3, kind="conical", base_radius=0.08, rocket_radius=0.08), 0.5
    )
    vehicle = MultiStageRocket(stages=[booster, sustainer], interstage_lengths=[0.1])
    shifted_sustainer = Stage(name="sustainer", rocket=sustainer.rocket)

    assert shifted_sustainer is not sustainer
    assert vehicle._stack_position_of(shifted_sustainer) == pytest.approx(
        vehicle._stack_position_of(sustainer)
    )


def test_stack_position_of_raises_when_stage_has_no_surfaces_or_length_override():
    booster, sustainer = _two_stage_vehicle()
    booster.rocket.add_surfaces(
        NoseCone(length=0.2, kind="conical", base_radius=0.1, rocket_radius=0.1), 1.0
    )
    # sustainer deliberately has no surfaces and no length override
    vehicle = MultiStageRocket(stages=[booster, sustainer], interstage_lengths=[0.1])

    with pytest.raises(ValueError, match="sustainer"):
        vehicle._stack_position_of(sustainer)


def test_stack_position_of_uses_length_override_when_stage_has_no_surfaces():
    booster, sustainer = _two_stage_vehicle()
    booster.rocket.add_surfaces(
        NoseCone(length=0.2, kind="conical", base_radius=0.1, rocket_radius=0.1), 1.0
    )
    # sustainer has no surfaces, but declares its own axial length: by
    # convention its own coordinate origin (0) is its bottom, extending
    # +0.4 toward the nose (tail_to_nose, _csys=1) -> local bottom = 0.0.
    sustainer.length = 0.4
    vehicle = MultiStageRocket(stages=[booster, sustainer], interstage_lengths=[0.1])

    # Hand-computed: booster top = 1.0 (nose tip), sustainer local bottom
    # = 0.0 (its own origin, per the length-override convention) ->
    # offset = 1.0 + 0.1 - 0.0 = 1.1.
    offset = vehicle._stack_position_of(sustainer)

    assert offset == pytest.approx(1.1)


def test_stage_extent_prefers_explicit_length_over_surfaces_when_both_given():
    # A stage can have surfaces that only partially mark its own extent
    # (e.g. fins near the aft end, but no nose cone marking the forward
    # end - a real booster under a sustainer, which has its own separate
    # nose). axial_extent() would then badly underestimate the booster's
    # true top. An explicit length=... is how the user corrects that,
    # and it must win even though surfaces exist too - otherwise there'd
    # be no way to override a partially-derived extent. It anchors from
    # the fins' own aft-most edge (the one trustworthy bound available),
    # NOT from the stage's own coordinate origin (0) - the fins here sit
    # at a negative position, nowhere near 0, so anchoring at the origin
    # would place the derived extent somewhere the fins don't even span.
    booster, _sustainer = _two_stage_vehicle()
    booster.rocket.add_trapezoidal_fins(
        n=3, root_chord=0.120, tip_chord=0.040, span=0.100, position=-1.0
    )
    booster.length = 1.5

    bottom, top = MultiStageRocket._stage_extent(booster)

    # Hand-computed, independent of _stage_extent's own code path: fins
    # alone (no tail, no nose) span [-1.0 - 0.120, -1.0] = [-1.12, -1.0]
    # (root_chord=0.120, tail_to_nose orientation, _csys=1). Only the
    # aft-most edge (-1.12) is trustworthy (fins mark the aft end, not
    # the forward one) - length extends 1.5 forward from there.
    assert (bottom, top) == pytest.approx((-1.12, 0.38))


def test_stage_extent_anchors_length_at_nose_tip_when_only_nose_present():
    # Mirror case of the fins-only test above: a stage with only a nose
    # cone (no fins/tail marking its aft end) - a sustainer whose own
    # rocket has just a nose stuck on, no body tube surfaces. Here the
    # nose tip (the forward-most trustworthy bound) must anchor the
    # extent, with length extending aft (toward the tail) from there -
    # not from the stage's own coordinate origin, which for a nose
    # positioned well away from 0 would place most of the derived
    # extent somewhere the nose never spans.
    _booster, sustainer = _two_stage_vehicle()
    sustainer.rocket.add_surfaces(
        NoseCone(length=0.3, kind="conical", base_radius=0.08, rocket_radius=0.08), 0.5
    )
    sustainer.length = 1.3

    bottom, top = MultiStageRocket._stage_extent(sustainer)

    # Hand-computed: nose alone spans [0.5 - 0.3, 0.5] = [0.2, 0.5]
    # (tail_to_nose, _csys=1). Only the tip (0.5) is trustworthy -
    # length extends 1.3 aft from there -> bottom = 0.5 - 1.3 = -0.8.
    assert (bottom, top) == pytest.approx((-0.8, 0.5))


def test_undrawn_body_gap_fills_in_the_length_extended_side_for_nose_only_stage():
    # A stage with only a nose cone and a length=... override has a
    # declared extent (-0.8, 0.5) but drawn surfaces only cover (0.2,
    # 0.5) (the nose itself) - the remaining (-0.8, 0.2) has no surface
    # of its own to draw a body outline from, and would otherwise be
    # left as bare empty space in the picture even though it's inside
    # the stage's own shaded span.
    _booster, sustainer = _two_stage_vehicle()
    sustainer.rocket.add_surfaces(
        NoseCone(length=0.3, kind="conical", base_radius=0.08, rocket_radius=0.08), 0.5
    )
    sustainer.length = 1.3

    gap = MultiStageRocket._undrawn_body_gap(sustainer)

    assert gap == pytest.approx((-0.8, 0.2))


def test_undrawn_body_gap_fills_in_the_length_extended_side_for_aft_marker_only_stage():
    # Mirror case: fins/tail mark the aft end, length=... extends
    # forward - the forward portion beyond the fins has no surface of
    # its own.
    booster, _sustainer = _two_stage_vehicle()
    booster.rocket.add_trapezoidal_fins(
        n=3, root_chord=0.120, tip_chord=0.040, span=0.100, position=-1.0
    )
    booster.length = 1.5

    gap = MultiStageRocket._undrawn_body_gap(booster)

    assert gap == pytest.approx((-1.0, 0.38))


def test_undrawn_body_gap_fills_the_whole_declared_extent_without_any_surfaces():
    # A stage with NO aerodynamic surfaces at all (e.g. a bare
    # interstage adapter) but a length=... override still has a
    # declared span (_stage_extent's origin-anchored fallback) - all of
    # it is undrawn, not just a partial side, so the whole thing must
    # be filled in, not skipped.
    _booster, sustainer = _two_stage_vehicle()
    sustainer.length = 0.4

    gap = MultiStageRocket._undrawn_body_gap(sustainer)

    # Hand-computed: no surfaces -> _stage_extent's origin-anchored
    # fallback is (0.0, 0.4) (tail_to_nose, _csys=1) - the entire span.
    assert gap == pytest.approx((0.0, 0.4))


def test_undrawn_body_gap_is_none_when_surfaces_mark_both_ends():
    booster, _sustainer = _two_stage_vehicle()
    booster.rocket.add_surfaces(
        NoseCone(length=0.2, kind="conical", base_radius=0.1, rocket_radius=0.1), 1.0
    )
    booster.rocket.add_trapezoidal_fins(
        n=3, root_chord=0.120, tip_chord=0.040, span=0.100, position=-1.0
    )
    booster.length = 99.0

    assert MultiStageRocket._undrawn_body_gap(booster) is None


def test_undrawn_body_gap_is_none_without_a_length_override():
    _booster, sustainer = _two_stage_vehicle()
    sustainer.rocket.add_surfaces(
        NoseCone(length=0.3, kind="conical", base_radius=0.08, rocket_radius=0.08), 0.5
    )

    assert MultiStageRocket._undrawn_body_gap(sustainer) is None


def test_stage_extent_ignores_length_when_surfaces_already_mark_both_ends():
    # A stage with both a nose cone (forward end) and fins (aft end)
    # already has a fully surface-derived extent - an explicit length
    # override is redundant there and must not silently override the
    # two independently trustworthy bounds with a single, possibly
    # inconsistent one.
    booster, _sustainer = _two_stage_vehicle()
    booster.rocket.add_surfaces(
        NoseCone(length=0.2, kind="conical", base_radius=0.1, rocket_radius=0.1), 1.0
    )
    booster.rocket.add_trapezoidal_fins(
        n=3, root_chord=0.120, tip_chord=0.040, span=0.100, position=-1.0
    )
    booster.length = 99.0

    bottom, top = MultiStageRocket._stage_extent(booster)

    assert (bottom, top) == pytest.approx(axial_extent(booster.rocket))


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


def test_draw_fills_undrawn_body_gap_with_a_tube_outline():
    # Without this, a stage whose length=... override extends past what
    # its own surfaces mark (e.g. a bare nose cone with no body tube of
    # its own) gets a shaded, labeled span with no drawn body outline
    # in most of it - a real interstage gap looks indistinguishable
    # from a stage whose own body just isn't drawn.
    booster, sustainer = _two_stage_vehicle()
    booster.rocket.add_surfaces(
        NoseCone(length=0.2, kind="conical", base_radius=0.1, rocket_radius=0.1), 1.0
    )
    sustainer.rocket.add_surfaces(
        NoseCone(length=0.3, kind="conical", base_radius=0.08, rocket_radius=0.08), 0.5
    )
    sustainer.length = 1.3
    vehicle = MultiStageRocket(stages=[booster, sustainer], interstage_lengths=[0.1])

    vehicle.draw(filename=None)
    ax = plt.gca()

    # Hand-computed: sustainer's own gap (nose alone spans [0.2, 0.5],
    # length=1.3 extends to a declared [-0.8, 0.5]) is [-0.8, 0.2]
    # locally - independently re-derived here, not read back from
    # _undrawn_body_gap's own result.
    offset = vehicle._stack_position_of(sustainer)
    expected_bottom, expected_top = -0.8 + offset, 0.2 + offset

    matching_lines = [
        line
        for line in ax.lines
        if line.get_xdata() == pytest.approx([expected_bottom, expected_top])
        and line.get_ydata()
        == pytest.approx([sustainer.rocket.radius, sustainer.rocket.radius])
    ]
    assert matching_lines


def test_draw_does_not_connect_a_tube_across_a_stage_boundary():
    # _draw_tubes (core Rocket.plots.draw(), used for the composed
    # stack) connects whichever surfaces end up adjacent once every
    # stage's surfaces are merged and sorted by position - it has no
    # notion of "stage". When the bottom stage has no nose of its own
    # (relying on the stage above for one) and the stage above has no
    # aft-marker of its own, it draws ONE straight tube connecting them
    # directly, at one of the two stages' own (mismatched) radius -
    # visually a fixed-diameter tube bridging straight through the
    # interstage gap and into the other stage's own territory, making
    # the two stages look like the same body underneath their shading.
    booster, sustainer = _two_stage_vehicle()
    booster.rocket.add_trapezoidal_fins(
        n=3, root_chord=0.120, tip_chord=0.040, span=0.100, position=-1.0
    )
    booster.length = 1.5
    sustainer.rocket.add_surfaces(
        NoseCone(length=0.3, kind="conical", base_radius=0.08, rocket_radius=0.08), 0.5
    )
    sustainer.length = 1.3
    vehicle = MultiStageRocket(stages=[booster, sustainer], interstage_lengths=[0.1])

    vehicle.draw(filename=None)
    ax = plt.gca()

    stage_spans, _ = vehicle.plots._stage_and_deployable_positions(
        vehicle.stages, vehicle.deployables
    )
    assert _lines_crossing_stage_boundaries(ax, stage_spans) == []


def test_draw_generalizes_to_three_stages():
    # Every draw() fix (per-stage motor rendering, undrawn body gap
    # fill, cross-stage tube removal) was built generic over
    # self.stages, not hardcoded to two - this locks that in rather
    # than trusting it by inspection alone. Middle stage has no
    # surfaces at all (a bare interstage adapter), the other two have
    # partial surfaces needing length=... overrides, matching a
    # realistic three-stage vehicle. Every stage gets a real SolidMotor
    # (not PointMassMotor, which draw_motor() renders nothing for),
    # each sized to its own radius - so this actually exercises motor
    # rendering at N=3, not just the two-stage case.
    def _rocket(radius, mass, motor_position, grains_com):
        r = Rocket(
            radius=radius,
            mass=mass,
            inertia=(0.2, 0.2, 0.005),
            power_off_drag=0.5,
            power_on_drag=0.5,
            center_of_mass_without_motor=0.0,
        )
        r.add_motor(
            _small_solid_motor(
                radius, thrust=200, grains_center_of_mass_position=grains_com
            ),
            position=motor_position,
        )
        return r

    bottom_rocket = _rocket(0.08, 5.0, motor_position=-0.35, grains_com=0.05)
    bottom_rocket.add_trapezoidal_fins(
        n=3, root_chord=0.1, tip_chord=0.03, span=0.08, position=-0.3
    )
    bottom = Stage(name="bottom", rocket=bottom_rocket, length=1.0)

    middle_rocket = _rocket(0.06, 3.0, motor_position=0.3, grains_com=0.04)
    middle = Stage(name="middle", rocket=middle_rocket, length=0.8)

    top_rocket = _rocket(0.045, 1.5, motor_position=-0.2, grains_com=0.03)
    top_rocket.add_nose(length=0.2, kind="conical", position=0.3)
    top = Stage(name="top", rocket=top_rocket, length=0.7)

    vehicle = MultiStageRocket(
        stages=[bottom, middle, top], interstage_lengths=[0.05, 0.05]
    )

    vehicle.draw(filename=None)
    ax = plt.gca()

    stage_spans, _ = vehicle.plots._stage_and_deployable_positions(
        vehicle.stages, vehicle.deployables
    )
    assert [name for name, _, _ in stage_spans] == ["bottom", "middle", "top"]

    assert _lines_crossing_stage_boundaries(ax, stage_spans) == []

    # Every stage's own motor must be visible, at its own stacked
    # position - not just the bottom stage's, which is all
    # flight_rocket()'s composed stack Rocket can attach.
    grains_positions = sorted(
        artist.get_offsets()[0][0]
        for artist in ax.collections
        if artist.get_label() == "Grains Center of Mass"
    )
    assert len(grains_positions) == 3
    expected = sorted(
        [
            -0.35 + 0.05 + vehicle._stack_position_of(bottom),
            0.3 + 0.04 + vehicle._stack_position_of(middle),
            -0.2 + 0.03 + vehicle._stack_position_of(top),
        ]
    )
    assert grains_positions == pytest.approx(expected)


def test_draw_generalizes_to_five_stages():
    # Same guarantee as the three-stage test, at N=5 - nothing in
    # draw()'s fixes should be hardcoded to any specific stage count,
    # including per-stage motor rendering (a real SolidMotor per stage,
    # not PointMassMotor).
    motor_position = -0.18
    grains_com = 0.03

    def _rocket(radius, mass):
        r = Rocket(
            radius=radius,
            mass=mass,
            inertia=(0.1, 0.1, 0.002),
            power_off_drag=0.5,
            power_on_drag=0.5,
            center_of_mass_without_motor=0.0,
        )
        r.add_motor(
            _small_solid_motor(
                radius, thrust=100, grains_center_of_mass_position=grains_com
            ),
            position=motor_position,
        )
        r.add_trapezoidal_fins(
            n=3, root_chord=0.06, tip_chord=0.02, span=0.05, position=-0.15
        )
        return r

    stages = []
    for i in range(5):
        radius = 0.09 - i * 0.01
        rocket = _rocket(radius, 2.0 - i * 0.2)
        if i == 4:
            rocket.add_nose(length=0.15, kind="conical", position=0.2)
        stages.append(Stage(name=f"stage{i}", rocket=rocket, length=0.5))

    vehicle = MultiStageRocket(stages=stages, interstage_lengths=[0.03] * 4)

    vehicle.draw(filename=None)
    ax = plt.gca()

    stage_spans, _ = vehicle.plots._stage_and_deployable_positions(
        vehicle.stages, vehicle.deployables
    )
    assert [name for name, _, _ in stage_spans] == [
        "stage0",
        "stage1",
        "stage2",
        "stage3",
        "stage4",
    ]

    assert _lines_crossing_stage_boundaries(ax, stage_spans) == []

    grains_positions = sorted(
        artist.get_offsets()[0][0]
        for artist in ax.collections
        if artist.get_label() == "Grains Center of Mass"
    )
    assert len(grains_positions) == 5
    expected = sorted(
        motor_position + grains_com + vehicle._stack_position_of(stage)
        for stage in stages
    )
    assert grains_positions == pytest.approx(expected)


def test_stage_and_deployable_positions_matches_hand_computed_values():
    booster, sustainer = _two_stage_vehicle()
    booster.rocket.add_surfaces(
        NoseCone(length=0.2, kind="conical", base_radius=0.1, rocket_radius=0.1), 1.0
    )
    sustainer.rocket.add_surfaces(
        NoseCone(length=0.3, kind="conical", base_radius=0.08, rocket_radius=0.08), 0.5
    )
    vehicle = MultiStageRocket(stages=[booster, sustainer], interstage_lengths=[0.1])
    vehicle.add_deployable(
        name="payload",
        mass=1.0,
        inertia=(0.01, 0.01, 0.001),
        position=0.1,
        stage=sustainer,
    )

    stage_spans, deployable_positions = vehicle.plots._stage_and_deployable_positions(
        vehicle.stages, vehicle.deployables
    )

    # Hand-computed: booster is unshifted (bottom stage), so its own
    # extent is used as-is: [0.8, 1.0] (NoseCone length=0.2 at tip 1.0).
    # Sustainer's own extent is [0.2, 0.5] (NoseCone length=0.3 at tip
    # 0.5), shifted by its independently-verified offset (0.9) ->
    # [1.1, 1.4]. The payload (aboard the sustainer, local position 0.1)
    # shifts by the same 0.9 -> 1.0.
    assert stage_spans == [
        ("booster", pytest.approx(0.8), pytest.approx(1.0)),
        ("sustainer", pytest.approx(1.1), pytest.approx(1.4)),
    ]
    assert deployable_positions == [("payload", pytest.approx(1.0))]


def test_draw_runs_with_deployables_aboard(calisto_robust):
    stage = Stage(name="stage_1", rocket=calisto_robust)
    vehicle = MultiStageRocket(stages=[stage])
    vehicle.add_deployable(
        name="payload",
        mass=1.0,
        inertia=(0.01, 0.01, 0.001),
        position=0.5,
    )

    assert vehicle.draw(filename=None) is None


def test_middle_stage_with_full_surfaces_renders_correctly():
    # Answers a direct question: can a middle/adapter stage carry its
    # own surfaces too, not just be a bare structural gap? A middle
    # stage with nose+fins+tail is fully self-marked (no length=...
    # gap-fill needed for it), and must not disturb cross-stage-tube
    # removal at either of its two boundaries.
    def _rocket(radius):
        r = Rocket(
            radius=radius,
            mass=2.0,
            inertia=(0.1, 0.1, 0.002),
            power_off_drag=0.5,
            power_on_drag=0.5,
            center_of_mass_without_motor=0.0,
        )
        r.add_motor(
            PointMassMotor(
                thrust_source=150,
                dry_mass=0.2,
                propellant_initial_mass=0.3,
                burn_time=1.0,
            ),
            position=0.0,
        )
        return r

    bottom_rocket = _rocket(0.08)
    bottom_rocket.add_trapezoidal_fins(
        n=3, root_chord=0.08, tip_chord=0.03, span=0.06, position=-0.2
    )
    bottom = Stage(name="bottom", rocket=bottom_rocket, length=0.5)

    middle_rocket = _rocket(0.06)
    middle_rocket.add_nose(length=0.1, kind="conical", position=0.4)
    middle_rocket.add_trapezoidal_fins(
        n=3, root_chord=0.05, tip_chord=0.02, span=0.04, position=0.05
    )
    middle_rocket.add_tail(
        top_radius=0.06, bottom_radius=0.045, length=0.03, position=-0.05
    )
    middle = Stage(name="middle", rocket=middle_rocket)

    top_rocket = _rocket(0.045)
    top_rocket.add_nose(length=0.15, kind="conical", position=0.2)
    top = Stage(name="top", rocket=top_rocket, length=0.6)

    vehicle = MultiStageRocket(
        stages=[bottom, middle, top], interstage_lengths=[0.03, 0.03]
    )

    vehicle.draw(filename=None)
    ax = plt.gca()

    stage_spans, _ = vehicle.plots._stage_and_deployable_positions(
        vehicle.stages, vehicle.deployables
    )
    assert [name for name, _, _ in stage_spans] == ["bottom", "middle", "top"]

    # middle is fully marked by its own surfaces - _stage_extent should
    # match axial_extent() directly, no length-driven extension.
    middle_extent = axial_extent(middle_rocket)
    middle_span = next(span for span in stage_spans if span[0] == "middle")
    offset = vehicle._stack_position_of(middle)
    assert (middle_span[1] - offset, middle_span[2] - offset) == pytest.approx(
        middle_extent
    )

    assert _lines_crossing_stage_boundaries(ax, stage_spans) == []


def test_middle_stage_with_partial_surfaces_at_both_boundaries():
    # Deeper than the bare-adapter case: middle stage has ITS OWN
    # partial surfaces (fins only, no nose) - so it needs its own
    # length=... gap-fill on the nose-less side, AND sits between two
    # OTHER stages with their own partial surfaces, creating two
    # separate mismatched-radius junctions instead of one.
    def _rocket(radius):
        r = Rocket(
            radius=radius,
            mass=2.0,
            inertia=(0.1, 0.1, 0.002),
            power_off_drag=0.5,
            power_on_drag=0.5,
            center_of_mass_without_motor=0.0,
        )
        r.add_motor(
            PointMassMotor(
                thrust_source=150,
                dry_mass=0.2,
                propellant_initial_mass=0.3,
                burn_time=1.0,
            ),
            position=0.0,
        )
        return r

    bottom_rocket = _rocket(0.08)
    bottom_rocket.add_trapezoidal_fins(
        n=3, root_chord=0.08, tip_chord=0.03, span=0.06, position=-0.2
    )
    bottom = Stage(name="bottom", rocket=bottom_rocket, length=0.5)

    middle_rocket = _rocket(0.06)
    middle_rocket.add_trapezoidal_fins(
        n=3, root_chord=0.05, tip_chord=0.02, span=0.04, position=-0.1
    )
    middle = Stage(name="middle", rocket=middle_rocket, length=0.4)

    top_rocket = _rocket(0.045)
    top_rocket.add_nose(length=0.15, kind="conical", position=0.2)
    top = Stage(name="top", rocket=top_rocket, length=0.6)

    vehicle = MultiStageRocket(
        stages=[bottom, middle, top], interstage_lengths=[0.03, 0.03]
    )

    vehicle.draw(filename=None)
    ax = plt.gca()

    stage_spans, _ = vehicle.plots._stage_and_deployable_positions(
        vehicle.stages, vehicle.deployables
    )
    assert [name for name, _, _ in stage_spans] == ["bottom", "middle", "top"]

    assert _lines_crossing_stage_boundaries(ax, stage_spans) == []

    # middle's own undrawn (nose-less) side must still be filled.
    gap = vehicle._undrawn_body_gap(middle)
    assert gap is not None


def test_rail_buttons_on_a_stage_do_not_break_draw():
    # RailButtons are a "point" surface in axial_extent()'s own model
    # (not Nose/Tail/Fins) - confirms they at least don't crash draw()
    # for a multistage vehicle, combined with normal surfaces.
    booster_rocket = Rocket(
        radius=0.08,
        mass=4.0,
        inertia=(0.2, 0.2, 0.005),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0.0,
    )
    booster_rocket.add_motor(
        PointMassMotor(
            thrust_source=300, dry_mass=0.3, propellant_initial_mass=0.5, burn_time=1.0
        ),
        position=0.0,
    )
    booster_rocket.add_trapezoidal_fins(
        n=3, root_chord=0.08, tip_chord=0.03, span=0.06, position=-0.2
    )
    booster_rocket.set_rail_buttons(
        upper_button_position=0.1, lower_button_position=-0.15
    )
    booster = Stage(name="booster", rocket=booster_rocket, length=0.6)

    sustainer_rocket = Rocket(
        radius=0.045,
        mass=2.0,
        inertia=(0.1, 0.1, 0.002),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0.0,
    )
    sustainer_rocket.add_motor(
        PointMassMotor(
            thrust_source=150, dry_mass=0.2, propellant_initial_mass=0.3, burn_time=1.0
        ),
        position=0.0,
    )
    sustainer_rocket.add_nose(length=0.15, kind="conical", position=0.2)
    sustainer = Stage(name="sustainer", rocket=sustainer_rocket, length=0.6)

    vehicle = MultiStageRocket(stages=[booster, sustainer], interstage_lengths=[0.03])

    assert vehicle.draw(filename=None) is None


def test_draw_renders_hybrid_motor_at_a_non_bottom_stage(hybrid_motor):
    # _draw_other_stages_motors() reuses draw_motor() for every stage
    # past the bottom one - confirms it works for a real HybridMotor
    # (tank patches, not just SolidMotor grains), not just the
    # SolidMotor case already covered elsewhere.
    booster_rocket = Rocket(
        radius=0.15,
        mass=6.0,
        inertia=(1.0, 1.0, 0.02),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0.0,
    )
    booster_rocket.add_motor(
        PointMassMotor(
            thrust_source=3000, dry_mass=1.0, propellant_initial_mass=2.0, burn_time=1.0
        ),
        position=0.0,
    )
    booster_rocket.add_trapezoidal_fins(
        n=3, root_chord=0.15, tip_chord=0.05, span=0.1, position=-0.3
    )
    booster = Stage(name="booster", rocket=booster_rocket, length=1.0)

    sustainer_rocket = Rocket(
        radius=0.15,
        mass=8.0,
        inertia=(1.0, 1.0, 0.02),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0.0,
    )
    sustainer_rocket.add_motor(hybrid_motor, position=0.0)
    sustainer_rocket.add_nose(length=0.3, kind="conical", position=0.5)
    sustainer = Stage(name="sustainer", rocket=sustainer_rocket, length=1.5)

    vehicle = MultiStageRocket(stages=[booster, sustainer], interstage_lengths=[0.05])

    vehicle.draw(filename=None)
    ax = plt.gca()

    # HybridMotor's own tank(s) get drawn via _generate_positioned_tanks
    # (scatter markers for tank centers) - at least one must appear at
    # the sustainer's own stacked position, distinct from the booster's
    # region.
    offset = vehicle._stack_position_of(sustainer)
    tank_scatter_x = [
        artist.get_offsets()[0][0]
        for artist in ax.collections
        if artist.get_offsets().shape[0] == 1
    ]
    booster_top = vehicle._stage_extent(booster)[1]
    assert any(x > booster_top + offset * 0 and x > booster_top for x in tank_scatter_x)


def test_stage_rejects_a_negative_ignition_delay():
    booster, _ = _two_stage_vehicle()

    with pytest.raises(ValueError, match="ignition_delay"):
        Stage(name="sustainer", rocket=booster.rocket, ignition_delay=-0.5)


@pytest.mark.parametrize("mass", [0.0, -1.0, float("nan")])
def test_deployable_rejects_a_mass_that_is_not_positive(mass):
    with pytest.raises(ValueError, match="mass"):
        Deployable(name="payload", mass=mass, inertia=(0.1, 0.1, 0.01), position=1.0)


def test_deployable_rejects_a_position_that_is_not_finite():
    with pytest.raises(ValueError, match="position"):
        Deployable(
            name="payload", mass=1.0, inertia=(0.1, 0.1, 0.01), position=float("nan")
        )


def test_deployable_rejects_a_free_rocket_of_another_mass():
    # The vehicle carries ``mass``, and the payload flies on as free_rocket:
    # if they differed, mass would appear or vanish at the ejection.
    _, sustainer = _two_stage_vehicle()
    free_mass = sustainer.rocket.total_mass(0)

    with pytest.raises(ValueError, match="free_rocket"):
        Deployable(
            name="payload",
            mass=free_mass + 1.0,
            inertia=(0.1, 0.1, 0.01),
            position=1.0,
            free_rocket=sustainer.rocket,
        )


def test_deployable_accepts_a_free_rocket_of_its_own_mass():
    _, sustainer = _two_stage_vehicle()

    Deployable(
        name="payload",
        mass=sustainer.rocket.total_mass(0),
        inertia=(0.1, 0.1, 0.01),
        position=1.0,
        free_rocket=sustainer.rocket,
    )


def test_vehicle_rejects_two_stages_with_one_name():
    booster, sustainer = _two_stage_vehicle()
    sustainer.name = booster.name

    with pytest.raises(ValueError, match="booster"):
        MultiStageRocket(stages=[booster, sustainer])


@pytest.mark.parametrize("name", ["sustainer", "payload"])
def test_add_deployable_rejects_a_name_already_in_the_vehicle(name):
    vehicle = MultiStageRocket(stages=list(_two_stage_vehicle()))
    vehicle.add_deployable("payload", mass=1.0, inertia=(0.1, 0.1, 0.01), position=1)

    with pytest.raises(ValueError, match=name):
        vehicle.add_deployable(name, mass=1.0, inertia=(0.1, 0.1, 0.01), position=1)


def test_vehicle_rejects_a_separation_on_its_top_stage():
    booster, sustainer = _two_stage_vehicle()
    sustainer.separation = at_time(5)

    with pytest.raises(ValueError, match="top stage"):
        MultiStageRocket(stages=[booster, sustainer])


@pytest.mark.parametrize("interstage_lengths", [[], [0.1, 0.1]])
def test_vehicle_rejects_interstage_lengths_of_the_wrong_count(interstage_lengths):
    with pytest.raises(ValueError, match="interstage_lengths"):
        MultiStageRocket(
            stages=list(_two_stage_vehicle()), interstage_lengths=interstage_lengths
        )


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


def test_vehicle_takes_its_deployables_like_its_stages():
    # Built and passed in like the stages, a deployable rides the stage it
    # names, or the top stage when it names none.
    booster, sustainer = _two_stage_vehicle()
    payload = Deployable(
        "payload", mass=1.0, inertia=(0.1, 0.1, 0.01), position=1.0, stage="booster"
    )
    probe = Deployable("probe", mass=0.5, inertia=(0.05, 0.05, 0.005), position=2.0)

    vehicle = MultiStageRocket(
        stages=[booster, sustainer], deployables=[payload, probe]
    )

    assert vehicle.deployables == [payload, probe]
    assert payload.stage is booster
    assert probe.stage is sustainer


def test_add_deployable_gives_the_same_vehicle_as_passing_it_in():
    booster, sustainer = _two_stage_vehicle()
    payload = {"mass": 1.0, "inertia": (0.1, 0.1, 0.01), "position": 1.0}
    passed_in = MultiStageRocket(
        stages=[booster, sustainer],
        deployables=[Deployable("payload", stage="booster", **payload)],
    )
    added = MultiStageRocket(stages=[booster, sustainer])
    added.add_deployable("payload", stage="booster", **payload)

    passed_stack, added_stack = (
        vehicle.flight_rocket((booster, sustainer), tuple(vehicle.deployables))
        for vehicle in (passed_in, added)
    )
    assert passed_stack.total_mass(0) == added_stack.total_mass(0)
    assert passed_stack.center_of_mass(0) == added_stack.center_of_mass(0)
    assert passed_in.deployables[0].stage is added.deployables[0].stage is booster


@pytest.mark.parametrize("name", ["sustainer", "payload"])
def test_vehicle_rejects_a_deployable_whose_name_is_taken(name):
    deployables = [
        Deployable("payload", mass=1.0, inertia=(0.1, 0.1, 0.01), position=1),
        Deployable(name, mass=1.0, inertia=(0.1, 0.1, 0.01), position=1),
    ]

    with pytest.raises(ValueError, match=name):
        MultiStageRocket(stages=list(_two_stage_vehicle()), deployables=deployables)


def test_vehicle_rejects_a_deployable_that_is_not_one():
    with pytest.raises(TypeError, match="Deployable"):
        MultiStageRocket(stages=list(_two_stage_vehicle()), deployables=["payload"])


def _copy_of(rocket, motor=None, **changes):
    """A Rocket like ``rocket``, with the given constructor arguments
    changed, and its motor or ``motor``."""
    arguments = {
        "radius": rocket.radius,
        "mass": rocket.mass,
        "inertia": (
            rocket.I_11_without_motor,
            rocket.I_22_without_motor,
            rocket.I_33_without_motor,
        ),
        "power_off_drag": 0.9,
        "power_on_drag": 0.9,
        "center_of_mass_without_motor": rocket.center_of_mass_without_motor,
        "coordinate_system_orientation": rocket.coordinate_system_orientation,
    }
    arguments.update(changes)
    copy_ = Rocket(**arguments)
    copy_.add_motor(motor or rocket.motor, rocket.motor_position)
    return copy_


def test_a_stage_alone_is_its_free_rocket_and_stacked_is_its_rocket():
    booster, sustainer = _two_stage_vehicle()
    alone = _copy_of(sustainer.rocket)
    sustainer = Stage(name="sustainer", rocket=sustainer.rocket, free_rocket=alone)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    assert vehicle.flight_rocket((sustainer,)) is alone
    stack = vehicle.flight_rocket((booster, sustainer))
    assert stack.power_off_drag(0.3) != pytest.approx(alone.power_off_drag(0.3))


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"mass": 6.0}, "mass"),
        ({"center_of_mass_without_motor": 2.5}, "center of"),
        ({"coordinate_system_orientation": "nose_to_tail"}, "orientation"),
        ({"inertia": (5.0, 5.0, 0.05)}, "inertia"),
    ],
)
def test_a_stage_free_rocket_must_be_the_same_stage(changes, message):
    _, sustainer = _two_stage_vehicle()

    with pytest.raises(ValueError, match=f"sustainer.*{message}"):
        Stage(
            name="sustainer",
            rocket=sustainer.rocket,
            free_rocket=_copy_of(sustainer.rocket, **changes),
        )


def test_a_stage_free_rocket_must_have_the_same_motor():
    _, sustainer = _two_stage_vehicle()
    other_motor = _copy_of(
        sustainer.rocket,
        motor=PointMassMotor(
            thrust_source=50, dry_mass=0.5, propellant_initial_mass=1.0, burn_time=2.0
        ),
    )

    with pytest.raises(ValueError, match="sustainer.*motor"):
        Stage(name="sustainer", rocket=sustainer.rocket, free_rocket=other_motor)


def test_a_stage_free_rocket_must_start_its_burn_when_the_rocket_does():
    # 100 N from 0.5 s to 1 s gives the same impulse and burnout as the
    # sustainer's 50 N from 0 to 1 s, but a different burn.
    _, sustainer = _two_stage_vehicle()
    late_burn = _copy_of(
        sustainer.rocket,
        motor=PointMassMotor(
            thrust_source=100,
            dry_mass=0.5,
            propellant_initial_mass=1.0,
            burn_time=(0.5, 1.0),
        ),
    )

    with pytest.raises(ValueError, match="sustainer.*motor"):
        Stage(name="sustainer", rocket=sustainer.rocket, free_rocket=late_burn)


def test_a_stage_free_rocket_must_be_the_same_class_as_its_rocket():
    _, sustainer = _two_stage_vehicle()
    rocket = sustainer.rocket
    point_mass = PointMassRocket(
        radius=rocket.radius,
        mass=rocket.mass,
        center_of_mass_without_motor=rocket.center_of_mass_without_motor,
        power_off_drag=0.9,
        power_on_drag=0.9,
    )
    point_mass.add_motor(rocket.motor, rocket.motor_position)

    with pytest.raises(ValueError, match="sustainer.*class"):
        Stage(name="sustainer", rocket=rocket, free_rocket=point_mass)


def test_draw_shows_a_lone_stage_as_its_rocket(calisto_robust):
    # The free_rocket has no surfaces, so the drawing must come from the
    # rocket, the stage as it sits on the pad.
    alone = _copy_of(calisto_robust)
    vehicle = MultiStageRocket(
        stages=[Stage(name="only", rocket=calisto_robust, free_rocket=alone)]
    )

    assert vehicle.draw(filename=None) is None


def test_a_stage_free_rocket_must_be_a_rocket():
    _, sustainer = _two_stage_vehicle()

    with pytest.raises(TypeError, match="sustainer.*free_rocket"):
        Stage(name="sustainer", rocket=sustainer.rocket, free_rocket="sustainer")
