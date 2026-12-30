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
from rocketpy.rocket.multistage import Deployable
from rocketpy.rocket.parachute import Parachute
from rocketpy.rocket.rocket import Rocket
from rocketpy.stochastic import (
    StochasticFreeFormFins,
    StochasticParachute,
    StochasticRocket,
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
    calisto_robust.add_effector(gimbal)
    calisto_robust.add_effector(push_effector)
    obj = stochastic_calisto.create_object()
    assert obj.effectors.get_components() == [gimbal, push_effector]
    assert obj.control_names[-2:] == ("gimbal.pitch", "push.on")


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
