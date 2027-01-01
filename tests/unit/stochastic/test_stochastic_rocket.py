import inspect
from numbers import Real

import numpy as np
import pytest

from rocketpy import (
    Accelerometer,
    AirBrakes,
    Barometer,
    ContinuousController,
    ControlFins,
    Controller,
    Event,
    FreeFormFins,
    GenericSurface,
    StochasticNoseCone,
    TrapezoidalFin,
)
from rocketpy.exceptions import StochasticTypeError, StochasticValueError
from rocketpy.rocket.aero_surface import RailButtons
from rocketpy.rocket.multistage import Deployable
from rocketpy.rocket.parachute import Parachute
from rocketpy.rocket.rocket import Rocket
from rocketpy.stochastic import (
    StochasticAirBrakes,
    StochasticFreeFormFins,
    StochasticParachute,
    StochasticRailButtons,
    StochasticRocket,
    StochasticSolidMotor,
    StochasticTrapezoidalFins,
)


def test_str(stochastic_calisto):
    assert isinstance(str(stochastic_calisto), str)


def test_create_object(stochastic_calisto):
    """Test create object method of StochasticRocket class.

    This test checks if the create_object method of the StochasticCalisto
    class creates a StochasticCalisto object from the randomly generated
    input arguments.

    Parameters
    ----------
    stochastic_calisto : StochasticCalisto
        StochasticCalisto object to be tested.

    Returns
    -------
    None
    """
    obj = stochastic_calisto.create_object()
    assert isinstance(obj, Rocket)


def test_zero_dispersion_keeps_the_full_drag_and_the_stability_phase(
    calisto_robust, cesaroni_m1670
):
    """A drag that depends on more than Mach, the stability phase and a generic
    surface on the rocket survive the stochastic mirror unchanged, and the
    drag factor scales the whole coefficient."""

    rocket = calisto_robust
    table = [[a, m, 0.4 + a**2 + 0.1 * m] for a in (-0.3, 0, 0.3) for m in (0, 1, 2)]
    rocket.power_off_drag = (table, ["alpha", "mach"])
    rocket.stability_phase = "power_on"
    rocket.add_surfaces(
        GenericSurface(rocket.area, 2 * rocket.radius, {"cN": lambda alpha: alpha}), 0.5
    )
    state = (0.3, 0, 1.0, 0, 0, 0, 0)

    stochastic = StochasticRocket(rocket=rocket)
    stochastic.add_motor(cesaroni_m1670, position=(-1.255, 0))
    created = stochastic.create_object()
    assert created.power_off_drag_7d(*state) == rocket.power_off_drag_7d(*state)
    assert created.stability_phase == "power_on"
    # exactly a GenericSurface: every other surface on the rocket is a subclass
    plain = [s for s, _ in created.aerodynamic_surfaces if type(s) is GenericSurface]  # pylint: disable=unidiomatic-typecheck
    assert plain

    scaled = StochasticRocket(rocket=rocket, power_off_drag_factor=(1.2, 0))
    scaled.add_motor(cesaroni_m1670, position=(-1.255, 0))
    created = scaled.create_object()
    assert created.power_off_drag_7d(*state) == 1.2 * rocket.power_off_drag_7d(*state)


def test_surfaces_with_no_stochastic_version_are_carried_over():
    """Free-form fins, individual fins and generic surfaces have no stochastic
    version; each generated rocket keeps them, at their position."""

    rocket = Rocket(
        radius=0.0635,
        mass=14.4,
        inertia=(6.3, 6.3, 0.034),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0,
        coordinate_system_orientation="tail_to_nose",
    )
    nose = rocket.add_nose(length=0.5, kind="vonKarman", position=1.2)
    rocket.add_surfaces(
        FreeFormFins(
            n=4,
            shape_points=[(0, 0), (0.05, 0.1), (0.12, 0.1), (0.12, 0)],
            rocket_radius=0.0635,
        ),
        -1.0,
    )
    for angle in (0, 120, 240):
        rocket.add_surfaces(
            TrapezoidalFin(
                angular_position=angle,
                root_chord=0.1,
                tip_chord=0.05,
                span=0.08,
                rocket_radius=0.0635,
            ),
            -0.9,
        )
    rocket.add_surfaces(
        GenericSurface(rocket.area, 2 * rocket.radius, {"cN": 0.1}), 0.3
    )
    stochastic = StochasticRocket(rocket)
    stochastic.add_nose(StochasticNoseCone(nose), position=(1.2, 0))

    generated = stochastic.create_object()

    def surfaces(r):
        return sorted(
            (type(s).__name__, round(float(p.z), 6)) for s, p in r.aerodynamic_surfaces
        )

    assert surfaces(generated) == surfaces(rocket)
    assert generated.static_margin(0) == pytest.approx(rocket.static_margin(0))


def test_added_effectors_are_carried_over(
    stochastic_calisto, calisto_robust, push_effector, gimbal
):
    """Thrust and force effectors have no stochastic
    version; each generated rocket keeps them and their channels."""
    calisto_robust.motor.add_effector(gimbal)
    calisto_robust.add_effector(push_effector)
    obj = stochastic_calisto.create_object()
    assert obj.effectors.get_components() == [push_effector]
    assert obj.motor.effectors == [gimbal]
    assert obj.control_names[-2:] == ("push.on", "gimbal.pitch")


def test_air_brakes_are_dispersed_once(stochastic_calisto, calisto_air_brakes_clamp_on):
    """The base rocket's air brakes are a surface; the stochastic rocket
    replaces them with its dispersed copy rather than carrying both over."""
    (brakes,) = calisto_air_brakes_clamp_on.air_brakes
    (controller,) = calisto_air_brakes_clamp_on.controllers
    stochastic_calisto.add_air_brakes(brakes, controller)
    obj = stochastic_calisto.create_object()

    (dispersed,) = obj.air_brakes
    assert dispersed is not brakes
    assert obj._is_at_center_of_dry_mass(
        dispersed
    ) == calisto_air_brakes_clamp_on._is_at_center_of_dry_mass(brakes)
    assert obj.control_names == ("air_brakes.deployment_level",)
    assert len(obj.controllers) == 1 and obj.controllers[0] is not controller


def test_every_controller_is_carried_as_a_copy(stochastic_calisto, calisto_robust):
    """Each sampled rocket flies its own copy of every controller of the
    rocket, in the order they were added, with the surface they turn."""
    fin = TrapezoidalFin(
        angular_position=0,
        root_chord=0.08,
        tip_chord=0.04,
        span=0.06,
        rocket_radius=0.0635,
    )
    calisto_robust.add_surfaces(ControlFins(fin, n=4, name="Canards"), 0.8)
    first = Controller(lambda context: None, sampling_rate=10, name="Roll loop")
    second = Controller(lambda context: None, sampling_rate=50, name="Pitch loop")
    calisto_robust.add_controller(first)
    calisto_robust.add_controller(second)

    one = stochastic_calisto.create_object()
    other = stochastic_calisto.create_object()

    for sampled in (one, other):
        assert [c.name for c in sampled.controllers] == ["Roll loop", "Pitch loop"]
        assert [c.sampling_rate for c in sampled.controllers] == [10, 50]
        assert sampled.control_names[-4:] == calisto_robust.control_names[-4:]
    # Copies: a flight of one sample leaves the base rocket's and the other
    # sample's controllers as they were
    assert not {first, second} & {*one.controllers, *other.controllers}
    assert not set(one.controllers) & set(other.controllers)
    assert calisto_robust.controllers == (first, second)


def test_the_air_brakes_controller_is_carried_once(
    stochastic_calisto, calisto_air_brakes_clamp_on
):
    """The controller of the air brakes is one of the rocket's controllers:
    it is not added a second time for having been given to add_air_brakes."""
    (brakes,) = calisto_air_brakes_clamp_on.air_brakes
    (brakes_controller,) = calisto_air_brakes_clamp_on.controllers
    calisto_air_brakes_clamp_on.add_controller(
        Controller(lambda context: None, sampling_rate=20, name="Logger")
    )
    stochastic_calisto.add_air_brakes(brakes, brakes_controller)

    sampled = stochastic_calisto.create_object()

    assert [c.name for c in sampled.controllers] == [brakes_controller.name, "Logger"]


def test_air_brakes_not_on_the_rocket_fly_their_controller(stochastic_calisto):
    """Air brakes given only to the stochastic rocket fly the controller given
    with them, each sampled rocket its own copy."""
    brakes = AirBrakes(0.5, reference_area=0.01, name="Brakes")
    controller = Controller(lambda context: None, sampling_rate=10, name="Loop")
    stochastic_calisto.add_air_brakes(brakes, controller)

    one = stochastic_calisto.create_object()
    other = stochastic_calisto.create_object()

    for sampled in (one, other):
        assert [c.name for c in sampled.controllers] == ["Loop"]
        assert sampled.controllers[0] is not controller
    assert one.controllers[0] is not other.controllers[0]


def test_sensors_are_carried_as_copies(stochastic_calisto, calisto_robust):
    """Each sampled rocket has the rocket's sensors, at their positions, as
    its own copies. A sensor added in two positions stays one sensor."""
    barometer = Barometer(sampling_rate=50, name="Barometer")
    accelerometer = Accelerometer(sampling_rate=100, name="Accelerometer")
    calisto_robust.add_sensor(barometer, 0.5)
    calisto_robust.add_sensor(accelerometer, (0, 0.05, 0.2))
    calisto_robust.add_sensor(accelerometer, (0, -0.05, 0.2))
    barometer.measured_data.append((0.0, 101325.0))  # as after a flight

    one = stochastic_calisto.create_object()
    other = stochastic_calisto.create_object()

    for sampled in (one, other):
        copies = sampled.sensors.get_components()
        assert [type(sensor) for sensor in copies] == [
            Barometer,
            Accelerometer,
            Accelerometer,
        ]
        assert sampled.sensors.get_positions() == calisto_robust.sensors.get_positions()
        assert copies[1] is copies[2]
        assert copies[0] is not barometer and copies[1] is not accelerometer
        assert copies[0].sampling_rate == 50 and copies[0].measured_data == []
        # Each copy knows the sampled rocket alone
        assert copies[0]._attached_rockets == {sampled: 1}
        assert copies[1]._attached_rockets == {sampled: 2}
        assert len(sampled._sensor_events) == 3
    assert one.sensors.get_components()[0] is not other.sensors.get_components()[0]
    # The rocket's own sensors do not keep the sampled rockets
    assert barometer._attached_rockets == {calisto_robust: 1}
    assert accelerometer._attached_rockets == {calisto_robust: 2}
    assert barometer.measured_data == [(0.0, 101325.0)]


def test_air_brakes_not_given_are_carried_as_they_are(
    stochastic_calisto, calisto_air_brakes_clamp_on
):
    """Without add_air_brakes the sampled rocket still has the rocket's air
    brakes, so the controller carried with it has something to set."""
    (brakes,) = calisto_air_brakes_clamp_on.air_brakes

    sampled = stochastic_calisto.create_object()

    assert sampled.air_brakes == [brakes]
    assert sampled.control_names == ("air_brakes.deployment_level",)
    assert len(sampled.controllers) == 1
    assert sampled._is_at_center_of_dry_mass(
        brakes
    ) == calisto_air_brakes_clamp_on._is_at_center_of_dry_mass(brakes)


def test_a_plain_surface_is_accepted_and_wrapped(calisto_robust):
    """add_nose, add_tail and the fins take the surface itself as well as its
    stochastic version."""
    surfaces = {type(s).__name__: s for s, _ in calisto_robust.aerodynamic_surfaces}
    stochastic = StochasticRocket(calisto_robust)

    stochastic.add_nose(surfaces["NoseCone"], position=0.001)
    stochastic.add_trapezoidal_fins(surfaces["TrapezoidalFins"], position=0.001)
    stochastic.add_tail(surfaces["Tail"], position=0.001)

    wrapped = [
        type(s).__name__ for s in stochastic.aerodynamic_surfaces.get_components()
    ]
    assert wrapped == [
        "StochasticNoseCone",
        "StochasticTrapezoidalFins",
        "StochasticTail",
    ]


def test_sampled_parachute_geometry_reaches_the_created_rocket(
    stochastic_calisto, calisto_main_chute
):
    """The sampled Parachute used to be discarded and a second one built from
    six of its ten fields, so radius, height, porosity and the drag coefficient
    never left `last_rnd_dict`. Parachute re-derived radius from cd_s and the
    default drag coefficient, and height fell back to that radius.
    """
    stochastic_calisto.parachutes = []
    stochastic_calisto.add_parachute(
        StochasticParachute(
            parachute=calisto_main_chute,
            cd_s=0.1,
            radius=0.3,
            height=0.2,
            porosity=0.01,
            drag_coefficient=0.2,
        )
    )
    stochastic_calisto._set_stochastic(42)

    rocket = stochastic_calisto.create_object()

    built = rocket.parachutes[0]
    sampled = stochastic_calisto.last_rnd_dict["parachutes"][0]
    for field in ("cd_s", "radius", "height", "porosity", "drag_coefficient"):
        assert getattr(built, field) == sampled[field], (
            f"the rocket flies a {field} the run never sampled"
        )


def test_the_parachute_is_attached_exactly_once(
    stochastic_calisto, stochastic_main_parachute, stochastic_drogue_parachute
):
    """The control. Without it the test above would pass on a create_object
    that attaches nothing at all, which would silently fly every Monte Carlo
    rocket without its parachutes."""
    stochastic_calisto.parachutes = []
    for parachute in (stochastic_main_parachute, stochastic_drogue_parachute):
        stochastic_calisto.add_parachute(parachute)
    stochastic_calisto._set_stochastic(42)

    rocket = stochastic_calisto.create_object()

    assert len(rocket.parachutes) == 2
    assert [p.name for p in rocket.parachutes] == [
        stochastic_main_parachute.obj.name,
        stochastic_drogue_parachute.obj.name,
    ]


def test_a_parachute_is_built_once_per_simulation(
    stochastic_calisto, stochastic_main_parachute, monkeypatch
):
    """Building it twice drew the initial pressure noise from the global NumPy
    RNG twice, which is state no seed here controls. See #1091."""
    built = []
    real = Parachute.__init__

    def counting(self, *args, **kwargs):
        built.append(self)
        return real(self, *args, **kwargs)

    stochastic_calisto.parachutes = []
    stochastic_calisto.add_parachute(stochastic_main_parachute)
    stochastic_calisto._set_stochastic(42)
    monkeypatch.setattr(Parachute, "__init__", counting)

    stochastic_calisto.create_object()

    assert len(built) == 1


def test_configured_geometry_survives_without_being_randomized(calisto_robust):
    """The wider case. Dropping the four fields did not need anyone to
    randomize them: a parachute built with an explicit radius flew a radius
    re-derived from cd_s instead, in every Monte Carlo simulation."""
    chute = calisto_robust.add_parachute(
        "geometric",
        cd_s=10.0,
        trigger="apogee",
        sampling_rate=105,
        lag=1.5,
        radius=2.0,
        height=1.5,
        porosity=0.05,
        drag_coefficient=1.4,
    )
    stochastic = StochasticRocket(rocket=calisto_robust, mass=(14.426, 0.5))
    stochastic.parachutes = []
    stochastic.add_parachute(StochasticParachute(chute, cd_s=(10.0, 0.5)))
    stochastic._set_stochastic(42)

    flown = stochastic.create_object().parachutes[0]

    assert (flown.radius, flown.height, flown.porosity) == (2.0, 1.5, 0.05)


def test_a_deterministic_surface_is_wrapped_in_its_stochastic_model(
    calisto_robust, calisto_trapezoidal_fins
):
    """`_add_surfaces` used to wrap deterministic surfaces with a `component=`
    keyword none of the stochastic classes accept, so passing any plain
    aerodynamic surface raised a TypeError instead of being wrapped."""
    stochastic = StochasticRocket(rocket=calisto_robust)

    stochastic.add_trapezoidal_fins(calisto_trapezoidal_fins)

    added = stochastic.aerodynamic_surfaces.get_tuple_by_type(StochasticTrapezoidalFins)
    assert len(added) == 1
    assert added[0].component.obj is calisto_trapezoidal_fins


def test_add_free_form_fins_reaches_the_created_rocket(
    calisto_robust, stochastic_free_form_fins
):
    """The fin set added to the stochastic rocket must be the one the created
    rocket flies, with the outline randomized as a block."""
    stochastic = StochasticRocket(rocket=calisto_robust)
    stochastic.add_free_form_fins(stochastic_free_form_fins, position=(-1.04956, 0.001))
    stochastic._set_stochastic(42)

    rocket = stochastic.create_object()

    fin_sets = rocket.aerodynamic_surfaces.get_tuple_by_type(FreeFormFins)
    assert len(fin_sets) == 1
    flown = fin_sets[0].component
    nominal = np.asarray(stochastic_free_form_fins.obj.shape_points, dtype=float)
    sampled = np.asarray(flown.shape_points, dtype=float)
    assert sampled.shape == nominal.shape
    assert not np.allclose(sampled, nominal)


def test_add_free_form_fins_rejects_other_surfaces(calisto_robust, calisto_tail):
    stochastic = StochasticRocket(rocket=calisto_robust)

    with pytest.raises(AssertionError):
        stochastic.add_free_form_fins(calisto_tail)


def test_add_free_form_fins_wraps_a_deterministic_fin_set(calisto_robust):
    """A plain FreeFormFins must be wrapped in its own stochastic model, the
    same way the other surfaces are."""
    fins = calisto_robust.add_free_form_fins(
        n=4,
        shape_points=[(0, 0), (0.08, 0.1), (0.12, 0.1), (0.12, 0)],
        position=-1.04956,
    )
    stochastic = StochasticRocket(rocket=calisto_robust)

    stochastic.add_free_form_fins(fins)

    added = stochastic.aerodynamic_surfaces.get_tuple_by_type(StochasticFreeFormFins)
    assert len(added) == 1
    assert added[0].component.obj is fins


@pytest.mark.parametrize(
    "add_them, names",
    [
        (
            "add_cp_eccentricity",
            ("cp_eccentricity_x", "cp_eccentricity_y"),
        ),
        (
            "add_thrust_eccentricity",
            ("thrust_eccentricity_x", "thrust_eccentricity_y"),
        ),
    ],
)
def test_an_eccentricity_added_after_init_is_still_drawn(calisto, add_them, names):
    """``dict_generator`` walks the declared inputs, and these arrive later.

    The list is built in ``__init__``, so a distribution installed by an
    ``add_*`` method afterwards was never re-validated on a reseed and stayed
    bound to the unseeded generator: a fixed seed did not reproduce it.
    """
    stochastic = StochasticRocket(rocket=calisto, radius=0.0127 / 2)
    getattr(stochastic, add_them)(x=(0.0, 0.001), y=(0.0, 0.001))
    stochastic._set_stochastic(42)

    generated = next(stochastic.dict_generator())

    assert set(names) <= set(generated), f"{add_them} was set but never sampled"
    assert all(isinstance(generated[name], Real) for name in names)


def test_two_seeds_move_an_eccentricity_that_was_added_late(calisto):
    """Being present is not enough; it has to follow the seed."""
    stochastic = StochasticRocket(rocket=calisto, radius=0.0127 / 2)
    stochastic.add_cp_eccentricity(x=(0.0, 0.01), y=(0.0, 0.01))

    def drawn(seed):
        stochastic._set_stochastic(seed)
        return next(stochastic.dict_generator())["cp_eccentricity_x"]

    assert drawn(7) == drawn(7)
    assert drawn(7) != drawn(8)


def test_a_declared_eccentricity_is_not_drawn_a_second_time(calisto):
    """``create_object`` applies the draw ``dict_generator`` already made.

    A second draw spends another value out of the same stream, which moves
    every component position ``create_object`` places after it.
    """
    stochastic = StochasticRocket(rocket=calisto, radius=0.0127 / 2)
    stochastic.add_cp_eccentricity(x=(0.0, 0.01), y=(0.0, 0.01))
    stochastic.add_thrust_eccentricity(x=(0.0, 0.01), y=(0.0, 0.01))

    stochastic._set_stochastic(42)
    declared = next(stochastic.dict_generator())
    expected = {name: declared[name] for name in declared if "eccentricity" in name}
    assert len(expected) == 4

    stochastic._set_stochastic(42)
    rocket = stochastic.create_object()

    applied = {
        "cp_eccentricity_x": rocket.cp_eccentricity_x,
        "cp_eccentricity_y": rocket.cp_eccentricity_y,
        "thrust_eccentricity_x": rocket.thrust_eccentricity_x,
        "thrust_eccentricity_y": rocket.thrust_eccentricity_y,
    }
    assert applied == expected
    assert {name: stochastic.last_rnd_dict[name] for name in expected} == expected


def test_an_eccentricity_half_that_was_left_out_is_still_drawn(calisto):
    """Only a half that was given is a declared input, so the other is not.

    ``create_object`` has to keep drawing it, and keep reporting it, or the
    inputs it writes stop describing the rocket it built.
    """
    stochastic = StochasticRocket(rocket=calisto, radius=0.0127 / 2)
    stochastic.add_cp_eccentricity(x=(0.0, 0.01))

    stochastic._set_stochastic(42)
    rocket = stochastic.create_object()

    assert "cp_eccentricity_y" in stochastic.last_rnd_dict
    assert stochastic.last_rnd_dict["cp_eccentricity_y"] == rocket.cp_eccentricity_y


def test_a_continuous_controller_given_with_air_brakes_is_carried_once(
    stochastic_calisto, calisto_robust
):
    controller = ContinuousController(
        lambda states, controls, conditions: {}, name="Continuous"
    )
    calisto_robust.add_controller(controller)
    brakes = AirBrakes(0.5, reference_area=0.01, name="Brakes")
    stochastic_calisto.add_air_brakes(brakes, controller)

    sampled = stochastic_calisto.create_object()

    assert len(sampled.continuous_controllers) == 1


def test_a_created_rocket_carries_the_payloads_of_the_rocket_it_mirrors(
    calisto_robust, cesaroni_m1670
):
    payload_rocket = Rocket(
        radius=0.05,
        mass=2.0,
        inertia=(0.1, 0.1, 0.01),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0.0,
    )
    payload = Deployable("payload", payload_rocket, ejection=Event.at_apogee())
    calisto_robust.add_deployable(payload, 0.4)
    stochastic = StochasticRocket(rocket=calisto_robust, mass=(15.0, 1.0))
    stochastic.add_motor(cesaroni_m1670, position=(-1.255, 0))

    created = stochastic.create_object()

    assert created.deployables == [(payload, 0.4)]
    assert created.total_mass(0) == pytest.approx(
        created.mass + cesaroni_m1670.total_mass(0) + 2.0
    )


def test_create_object_keeps_the_input_rockets_eccentricities(calisto):
    """Eccentricities set on the nominal rocket are part of that rocket.

    ``create_object`` only applied them when they had been declared on
    the stochastic rocket, so wrapping a rocket that already carried
    offsets sampled a rocket without them, with no warning.
    """
    calisto.add_cp_eccentricity(0.25, -0.1)
    calisto.add_thrust_eccentricity(0.05, 0.02)
    stochastic = StochasticRocket(rocket=calisto, radius=0.0127 / 2)
    stochastic._set_stochastic(42)

    rocket = stochastic.create_object()

    assert rocket.cp_eccentricity_x == 0.25
    assert rocket.cp_eccentricity_y == -0.1
    assert rocket.thrust_eccentricity_x == 0.05
    assert rocket.thrust_eccentricity_y == 0.02


def test_create_object_keeps_the_input_rockets_cm_eccentricity(calisto):
    """The CM eccentricity has no stochastic counterpart to declare.

    It also implies CP and thrust eccentricities of ``-x, -y`` on the
    nominal rocket, and all three have to reach the sampled rocket.
    """
    calisto.add_cm_eccentricity(0.1, -0.2)
    stochastic = StochasticRocket(rocket=calisto, radius=0.0127 / 2)
    stochastic._set_stochastic(42)

    rocket = stochastic.create_object()

    assert rocket.cm_eccentricity_x == 0.1
    assert rocket.cm_eccentricity_y == -0.2
    assert rocket.cp_eccentricity_x == -0.1
    assert rocket.cp_eccentricity_y == 0.2
    assert rocket.thrust_eccentricity_x == -0.1
    assert rocket.thrust_eccentricity_y == 0.2


def test_declaring_one_eccentricity_keeps_the_other_nominal(calisto):
    """Sampling the CP eccentricity must not drop the thrust one."""
    calisto.add_thrust_eccentricity(0.05, 0.02)
    stochastic = StochasticRocket(rocket=calisto, radius=0.0127 / 2)
    stochastic.add_cp_eccentricity(x=[0.5], y=[0.25])
    stochastic._set_stochastic(42)

    rocket = stochastic.create_object()

    assert rocket.cp_eccentricity_x == 0.5
    assert rocket.cp_eccentricity_y == 0.25
    assert rocket.thrust_eccentricity_x == 0.05
    assert rocket.thrust_eccentricity_y == 0.02


def test_undeclared_eccentricities_are_recorded(calisto):
    """The Monte Carlo inputs log is written from ``last_rnd_dict``."""
    calisto.add_cm_eccentricity(0.1, -0.2)
    stochastic = StochasticRocket(rocket=calisto, radius=0.0127 / 2)
    stochastic.add_cp_eccentricity(x=[0.5], y=[0.25])

    stochastic.create_object()

    recorded = {k: v for k, v in stochastic.last_rnd_dict.items() if "eccentric" in k}
    assert recorded == {
        "cp_eccentricity_x": 0.5,
        "cp_eccentricity_y": 0.25,
        "thrust_eccentricity_x": -0.1,
        "thrust_eccentricity_y": 0.2,
        "cm_eccentricity_x": 0.1,
        "cm_eccentricity_y": -0.2,
    }


def test_undeclared_eccentricities_are_read_when_the_model_is_built(calisto):
    """Changing the input rocket afterwards does not move them, like its mass."""
    calisto.add_cm_eccentricity(0.1, -0.2)
    stochastic = StochasticRocket(rocket=calisto, radius=0.0127 / 2)
    calisto.add_cm_eccentricity(0.7, 0.8)
    stochastic._set_stochastic(42)

    rocket = stochastic.create_object()

    assert (rocket.cm_eccentricity_x, rocket.cm_eccentricity_y) == (0.1, -0.2)
    assert (rocket.cp_eccentricity_x, rocket.cp_eccentricity_y) == (-0.1, 0.2)
    assert (rocket.thrust_eccentricity_x, rocket.thrust_eccentricity_y) == (-0.1, 0.2)


def test_the_same_parachute_wrapper_cannot_be_added_twice(
    stochastic_calisto, calisto_main_chute
):
    """Stored twice, both entries are one object drawing in turn from one
    generator instead of independently, and the parachute pressure-noise
    seed (derived from the wrapper seed and name) is identical. See #1172."""
    stochastic_calisto.parachutes = []
    chute = StochasticParachute(parachute=calisto_main_chute, cd_s=0.1, lag=0.2)
    stochastic_calisto.add_parachute(chute)

    with pytest.raises(StochasticValueError, match="already added"):
        stochastic_calisto.add_parachute(chute)

    assert stochastic_calisto.parachutes == [chute]


def test_the_same_surface_wrapper_cannot_be_added_at_two_positions(
    calisto_robust, calisto_trapezoidal_fins
):
    """A positioned wrapper stored twice keeps only its second position,
    and both entries are reset from it. See #1172."""
    stochastic = StochasticRocket(rocket=calisto_robust, radius=0.0127 / 2)
    fins = StochasticTrapezoidalFins(calisto_trapezoidal_fins)
    stochastic.add_trapezoidal_fins(fins, position=-1.0)

    with pytest.raises(StochasticValueError, match="already added"):
        stochastic.add_trapezoidal_fins(fins, position=-0.5)

    assert len(stochastic.aerodynamic_surfaces) == 1
    # The rejected add left the rocket untouched: a reseed still places
    # the fins at the first position, not the rejected second one.
    stochastic._set_stochastic(99)
    (entry,) = stochastic.aerodynamic_surfaces
    assert entry.component is fins
    assert entry.position[1] == -1.0


def test_two_wrappers_around_one_parachute_are_seeded_independently(
    stochastic_calisto, calisto_main_chute
):
    """The supported way to fly two of one component: wrap it twice. Each
    wrapper is a separate entry and takes its own seed. See #1172."""
    stochastic_calisto.parachutes = []
    first = StochasticParachute(parachute=calisto_main_chute, cd_s=0.1, lag=0.2)
    second = StochasticParachute(parachute=calisto_main_chute, cd_s=0.1, lag=0.2)
    stochastic_calisto.add_parachute(first)
    stochastic_calisto.add_parachute(second)

    stochastic_calisto._set_stochastic(99)

    assert first._seed != second._seed


def test_setting_rail_buttons_again_replaces_them(
    stochastic_calisto, calisto_rail_buttons
):
    """set_rail_buttons is a setter, like Rocket.set_rail_buttons: the
    same wrapper can be set again to move the buttons, and a second
    wrapper replaces the first instead of appending a second set."""
    buttons = StochasticRailButtons(rail_buttons=calisto_rail_buttons)
    stochastic_calisto.set_rail_buttons(
        buttons, lower_button_position=(-1.0, 0.001, "normal")
    )
    stochastic_calisto.set_rail_buttons(
        buttons, lower_button_position=(-0.5, 0.001, "normal")
    )

    (entry,) = stochastic_calisto.rail_buttons
    assert entry.component is buttons
    assert entry.position[0] == -0.5

    other = StochasticRailButtons(rail_buttons=calisto_rail_buttons)
    stochastic_calisto.set_rail_buttons(
        other, lower_button_position=(-0.25, 0.001, "normal")
    )

    (entry,) = stochastic_calisto.rail_buttons
    assert entry.component is other
    assert entry.position[0] == -0.25


def test_rejected_air_brakes_add_keeps_the_controller(
    stochastic_calisto, calisto_air_brakes_clamp_on
):
    """A rejected duplicate add_air_brakes must not swap the controller."""
    brakes = StochasticAirBrakes(air_brakes=calisto_air_brakes_clamp_on.air_brakes[0])
    controller = calisto_air_brakes_clamp_on._controllers[0]
    stochastic_calisto.add_air_brakes(brakes, controller)

    with pytest.raises(StochasticValueError, match="already added"):
        stochastic_calisto.add_air_brakes(brakes, object())

    assert stochastic_calisto.air_brakes == [brakes]
    assert stochastic_calisto._air_brake_controllers == [controller]


@pytest.mark.parametrize("declared, expected", [(None, 0.02), ([0.03], 0.03)])
def test_rail_button_height_reaches_the_created_rocket(calisto, declared, expected):
    """The height used to be dropped, so sampled flights reported zero rail
    button bending moments.
    """
    buttons = calisto.set_rail_buttons(0.2, -0.5, button_height=0.02)
    stochastic = StochasticRocket(rocket=calisto)
    stochastic.set_rail_buttons(
        StochasticRailButtons(rail_buttons=buttons, button_height=declared),
        lower_button_position=0.001,
    )

    rocket = stochastic.create_object()

    assert rocket.rail_buttons[0].component.button_height == expected
    assert stochastic.last_rnd_dict["rail_buttons"][0]["button_height"] == expected


@pytest.mark.parametrize("declared", [0.002, (0.002, "normal")])
def test_rail_button_height_deviation_needs_a_nominal(calisto, declared):
    """Without a nominal height the deviation was accepted, and the first
    ``create_object`` failed with a ``TypeError``.
    """
    buttons = calisto.set_rail_buttons(0.2, -0.5)

    with pytest.raises(StochasticValueError, match="button_height"):
        StochasticRailButtons(rail_buttons=buttons, button_height=declared)


def test_rail_button_height_can_be_given_with_its_own_nominal(calisto):
    buttons = calisto.set_rail_buttons(0.2, -0.5)

    stochastic = StochasticRailButtons(
        rail_buttons=buttons, button_height=(0.02, 0.0001)
    )

    assert stochastic.create_object().button_height == pytest.approx(0.02, abs=0.002)


@pytest.mark.parametrize(
    "orientation, upper, lower",
    [("tail_to_nose", 0.2, -0.5), ("nose_to_tail", -0.2, 0.5)],
)
def test_logged_upper_button_position_follows_the_orientation(
    orientation, upper, lower
):
    """The distance used to be added for ``nose_to_tail`` rockets too, which
    logged an upper button below the lower one.
    """
    rocket = Rocket(
        radius=0.0635,
        mass=14.426,
        inertia=(6.321, 6.321, 0.034),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0,
        coordinate_system_orientation=orientation,
    )
    buttons = rocket.set_rail_buttons(upper, lower)
    stochastic = StochasticRocket(rocket=rocket)
    stochastic.set_rail_buttons(buttons, lower_button_position=[lower])

    sampled = stochastic.create_object()

    logged = stochastic.last_rnd_dict["rail_buttons"][0]
    assert logged["upper_button_position"] == pytest.approx(upper)
    assert sampled.rail_buttons[0].component.buttons_distance == pytest.approx(0.7)


def test_negative_buttons_distance_logs_the_upper_button_on_the_right_side(calisto):
    """The rocket only uses the size of the distance, so the log has to as well."""
    buttons = calisto.set_rail_buttons(0.2, -0.5)
    stochastic = StochasticRocket(rocket=calisto)
    stochastic.set_rail_buttons(
        StochasticRailButtons(rail_buttons=buttons, buttons_distance=[-0.7]),
        lower_button_position=[-0.5],
    )

    stochastic.create_object()

    logged = stochastic.last_rnd_dict["rail_buttons"][0]
    assert logged["upper_button_position"] == pytest.approx(0.2)


ECCENTRICITY_AXES = pytest.mark.parametrize(
    "add_them, axis, other",
    [
        ("add_cp_eccentricity", "x", "y"),
        ("add_cp_eccentricity", "y", "x"),
        ("add_thrust_eccentricity", "x", "y"),
        ("add_thrust_eccentricity", "y", "x"),
    ],
)


def _axis_name(add_them, axis):
    """The attribute one axis of an ``add_*_eccentricity`` method configures."""
    return f"{add_them.removeprefix('add_')}_{axis}"


@ECCENTRICITY_AXES
def test_none_takes_away_a_declared_eccentricity(calisto, add_them, axis, other):
    """An explicit ``None`` removes one axis, and a reseed must not restore it."""
    stochastic = StochasticRocket(rocket=calisto, radius=0.0127 / 2)
    getattr(stochastic, add_them)(**{axis: 0.001, other: 0.002})

    getattr(stochastic, add_them)(**{axis: None})
    before_reseed = next(stochastic.dict_generator())
    stochastic._set_stochastic(7)
    after_reseed = next(stochastic.dict_generator())

    for generated in (before_reseed, after_reseed):
        assert generated[_axis_name(add_them, axis)] == 0
        assert generated[_axis_name(add_them, other)] != 0


@ECCENTRICITY_AXES
def test_a_cleared_eccentricity_stays_cleared_when_left_out(
    calisto, add_them, axis, other
):
    """Configuring the other axis afterwards must not bring the first one back."""
    stochastic = StochasticRocket(rocket=calisto, radius=0.0127 / 2)
    getattr(stochastic, add_them)(**{axis: 0.001})
    getattr(stochastic, add_them)(**{axis: None})

    getattr(stochastic, add_them)(**{other: 0.002})
    stochastic._set_stochastic(7)
    generated = next(stochastic.dict_generator())

    assert generated[_axis_name(add_them, axis)] == 0
    assert generated[_axis_name(add_them, other)] != 0


@ECCENTRICITY_AXES
def test_leaving_out_an_eccentricity_axis_changes_nothing(
    calisto, add_them, axis, other
):
    """An omitted axis is not declared at first and keeps its value later on."""
    axis_name = _axis_name(add_them, axis)
    stochastic = StochasticRocket(rocket=calisto, radius=0.0127 / 2)

    getattr(stochastic, add_them)(**{other: 0.002})
    assert axis_name not in next(stochastic.dict_generator())

    getattr(stochastic, add_them)(**{axis: 0.001})
    getattr(stochastic, add_them)(**{other: 0.005})
    stochastic._set_stochastic(7)

    assert axis_name in next(stochastic.dict_generator())
    assert getattr(stochastic, axis_name)[1] == 0.001
    assert getattr(stochastic, _axis_name(add_them, other))[1] == 0.005


@ECCENTRICITY_AXES
def test_a_cleared_eccentricity_can_be_configured_again(calisto, add_them, axis, other):
    """Clearing is not final, and the next distribution is the one drawn."""
    axis_name = _axis_name(add_them, axis)
    stochastic = StochasticRocket(rocket=calisto, radius=0.0127 / 2)
    getattr(stochastic, add_them)(**{axis: 0.001, other: 0.002})
    getattr(stochastic, add_them)(**{axis: None})
    stochastic._set_stochastic(7)
    assert next(stochastic.dict_generator())[axis_name] == 0

    getattr(stochastic, add_them)(**{axis: (0.5, 0.003)})
    stochastic._set_stochastic(7)

    assert next(stochastic.dict_generator())[axis_name] != 0
    assert getattr(stochastic, axis_name)[:2] == (0.5, 0.003)


@ECCENTRICITY_AXES
def test_a_cleared_eccentricity_is_built_and_reported_as_a_constant(
    calisto, add_them, axis, other
):
    """The rocket's own value is what remains once the distribution is gone."""
    axis_name = _axis_name(add_them, axis)
    setattr(calisto, axis_name, 0.25)
    stochastic = StochasticRocket(rocket=calisto, radius=0.0127 / 2)
    getattr(stochastic, add_them)(**{axis: 0.001, other: 0.002})

    getattr(stochastic, add_them)(**{axis: None})
    stochastic._set_stochastic(7)
    rocket = stochastic.create_object()
    constants, _, _ = stochastic.visualize_attributes().partition(
        "Stochastic Attributes:"
    )

    assert getattr(rocket, axis_name) == 0.25
    assert stochastic.last_rnd_dict[axis_name] == 0.25
    assert axis_name in constants


@ECCENTRICITY_AXES
def test_a_refused_call_does_not_clear_an_eccentricity(calisto, add_them, axis, other):
    """Both axes change or neither does, and that includes a removal."""
    stochastic = StochasticRocket(rocket=calisto, radius=0.0127 / 2)
    getattr(stochastic, add_them)(**{axis: 0.001})

    with pytest.raises(StochasticTypeError):
        getattr(stochastic, add_them)(**{axis: None, other: object()})
    stochastic._set_stochastic(7)

    assert next(stochastic.dict_generator())[_axis_name(add_them, axis)] != 0


@ECCENTRICITY_AXES
def test_a_cleared_eccentricity_keeps_its_constant_when_left_out(
    calisto, add_them, axis, other
):
    """Leaving out a cleared axis must not read the rocket's value again."""
    axis_name = _axis_name(add_them, axis)
    setattr(calisto, axis_name, 0.25)
    stochastic = StochasticRocket(rocket=calisto, radius=0.0127 / 2)
    getattr(stochastic, add_them)(**{axis: None})

    setattr(calisto, axis_name, 0.9)
    getattr(stochastic, add_them)(**{other: 0.002})

    assert getattr(stochastic, axis_name) == [0.25]


@ECCENTRICITY_AXES
def test_declaring_a_cleared_eccentricity_again_draws_the_same_samples(
    calisto, add_them, axis, other
):
    """The same declarations and seed give the same samples after a removal."""
    stochastic = StochasticRocket(rocket=calisto, radius=0.0127 / 2)
    getattr(stochastic, add_them)(**{axis: 0.001, other: 0.002})
    stochastic._set_stochastic(7)
    expected = next(stochastic.dict_generator())

    getattr(stochastic, add_them)(**{axis: None})
    getattr(stochastic, add_them)(**{axis: 0.001})
    stochastic._set_stochastic(7)

    assert next(stochastic.dict_generator()) == expected


@pytest.mark.parametrize("add_them", ["add_cp_eccentricity", "add_thrust_eccentricity"])
def test_an_omitted_eccentricity_is_readable_in_the_signature(add_them):
    """The documentation shows the defaults through their ``repr``."""
    signature = str(inspect.signature(getattr(StochasticRocket, add_them)))

    assert signature == "(self, x=<omitted>, y=<omitted>)"


def test_rail_buttons_keep_their_position_when_none_is_given(calisto):
    """The default is the position of the input buttons, a ``Vector``, which
    used to raise a ``TypeError`` when the distance was added to it.
    """
    buttons = calisto.set_rail_buttons(0.2, -0.5)
    stochastic = StochasticRocket(rocket=calisto)
    stochastic.set_rail_buttons(buttons)

    sampled = stochastic.create_object()

    logged = stochastic.last_rnd_dict["rail_buttons"][0]
    assert logged["lower_button_position"] == pytest.approx(-0.5)
    assert logged["upper_button_position"] == pytest.approx(0.2)
    assert sampled.rail_buttons[0].position.z == pytest.approx(-0.5)


def test_custom_rail_button_radius_and_name_reach_the_created_rocket(calisto):
    """Both used to be dropped: the radius fell back to the body radius and
    the name to the default one.
    """
    buttons = RailButtons(buttons_distance=0.7, rocket_radius=0.05, name="My buttons")
    calisto.add_surfaces(buttons, -0.5)
    stochastic = StochasticRocket(rocket=calisto, radius=0.001)
    stochastic.set_rail_buttons(buttons, lower_button_position=[-0.5])

    component, position = stochastic.create_object().rail_buttons[0]

    assert component.rocket_radius == 0.05
    assert component.name == "My buttons"
    assert np.hypot(position.x, position.y) == pytest.approx(0.05)


def test_rail_buttons_on_the_body_follow_the_sampled_radius(calisto):
    buttons = calisto.set_rail_buttons(0.2, -0.5)
    stochastic = StochasticRocket(rocket=calisto, radius=[2 * calisto.radius])
    stochastic.set_rail_buttons(buttons, lower_button_position=[-0.5])

    rocket = stochastic.create_object()

    assert rocket.rail_buttons[0].component.rocket_radius == rocket.radius
    assert rocket.radius == 2 * calisto.radius


def test_rail_button_radius_equal_up_to_rounding_follows_the_sampled_radius(calisto):
    calisto.radius = 6 * 0.0254 / 2  # 0.07619999999999999
    buttons = calisto.set_rail_buttons(0.2, -0.5, radius=0.0762)
    stochastic = StochasticRocket(rocket=calisto, radius=[0.09])
    stochastic.set_rail_buttons(buttons, lower_button_position=[-0.5])

    rocket = stochastic.create_object()

    assert rocket.rail_buttons[0].component.rocket_radius == 0.09


def test_rail_buttons_follow_the_radius_kept_when_configured(calisto):
    """The body is sampled around the radius the rocket had when the stochastic
    rocket was made, so the buttons are compared with that one too.
    """
    buttons = calisto.set_rail_buttons(0.2, -0.5)
    stochastic = StochasticRocket(rocket=calisto, radius=0.001)
    stochastic.set_rail_buttons(buttons, lower_button_position=[-0.5])
    calisto.radius = 0.08

    rocket = stochastic.create_object()

    assert rocket.rail_buttons[0].component.rocket_radius == rocket.radius


@pytest.mark.parametrize("motor_fixture", ["hybrid_motor", "liquid_motor"])
def test_an_unsupported_motor_type_raises_a_typed_error(
    request, calisto_robust, motor_fixture
):
    """The error names the rejected class and the supported motor types."""
    motor = request.getfixturevalue(motor_fixture)
    stochastic = StochasticRocket(rocket=calisto_robust)

    with pytest.raises(StochasticTypeError) as excinfo:
        stochastic.add_motor(motor, position=-1.0)

    message = str(excinfo.value)
    assert type(motor).__name__ in message
    assert "SolidMotor" in message
    assert "GenericMotor" in message


@pytest.mark.parametrize("motor_fixture", ["hybrid_motor", "liquid_motor"])
def test_a_rejected_motor_keeps_the_existing_one(request, calisto, motor_fixture):
    """A rejected motor type or position leaves the stored motor in place."""
    motor = request.getfixturevalue(motor_fixture)
    stochastic = StochasticRocket(rocket=calisto)
    stochastic.add_motor(calisto.motor, position=-1.0)
    (original,) = stochastic.motors

    with pytest.raises(StochasticTypeError):
        stochastic.add_motor(motor, position=-1.0)
    with pytest.raises(StochasticTypeError):
        stochastic.add_motor(calisto.motor, position="aft")
    with pytest.raises(StochasticTypeError):
        stochastic.add_motor(original.component, position="aft")

    (kept,) = stochastic.motors
    assert kept.component is original.component


def test_adding_the_same_motor_wrapper_twice_replaces_the_motor(calisto):
    """``add_motor`` is documented to replace the existing motor, so the same
    wrapper must be accepted a second time and stored only once.
    """
    stochastic = StochasticRocket(rocket=calisto)
    wrapper = StochasticSolidMotor(solid_motor=calisto.motor)

    with pytest.warns(
        UserWarning,
        match="Only one motor can be added to the stochastic rocket",
    ):
        stochastic.add_motor(wrapper, position=-1.0)
        stochastic.add_motor(wrapper, position=-1.0)

    (stored,) = stochastic.motors
    assert stored.component is wrapper


@pytest.mark.parametrize("position", [(-1.25, 0.001), [-1.25]])
def test_a_nominal_motor_position_does_not_need_a_motor_on_the_rocket(
    calisto_motorless, cesaroni_m1670, position
):
    """The input rocket's motor is only read when the nominal position is missing."""
    stochastic = StochasticRocket(rocket=calisto_motorless)

    stochastic.add_motor(cesaroni_m1670, position=position)

    (stored,) = stochastic.motors
    assert stored.position[0] == -1.25


@pytest.mark.parametrize("position", [None, 0.001])
def test_a_missing_nominal_motor_position_needs_a_motor_on_the_rocket(
    calisto_motorless, cesaroni_m1670, position
):
    """Without a nominal position there is no motor to take it from."""
    stochastic = StochasticRocket(rocket=calisto_motorless)

    with pytest.raises(StochasticValueError):
        stochastic.add_motor(cesaroni_m1670, position=position)
