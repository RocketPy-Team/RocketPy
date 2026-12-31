import json
import logging
import os
import threading
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from rocketpy import (
    Barometer,
    Flight,
    Function,
    Rocket,
    TrapezoidalFin,
    TrapezoidalFins,
    utilities,
)
from rocketpy._encoders import RocketPyDecoder, RocketPyEncoder
from rocketpy.rocket.components import Components


@pytest.mark.parametrize(
    "terminal_velocity, rocket_mass, air_density, result",
    [
        (25, 15, 1.04, 0.4526146),
        (25, 18, 0.96, 0.5883990),
        (25, 21, 1.04, 0.6336605),
        (30, 15, 1.04, 0.3143157),
        (30, 18, 0.96, 0.4086104),
        (30, 21, 1.04, 0.4400420),
        (40, 15, 1.04, 0.1768026),
        (40, 18, 0.96, 0.2298434),
        (40, 21, 1.04, 0.2475236),
    ],
)
def test_compute_cd_s_from_drop_test(
    terminal_velocity, rocket_mass, air_density, result
):
    """Test if the function `compute_cd_s_from_drop_test` returns the correct
    value. It compares the returned value with the expected result in different
    scenarios.

    Parameters
    ----------
    terminal_velocity : float
        The terminal velocity of the body (rocket) in m/s.
    rocket_mass : float
        The mass of the body (rocket) in kg.
    air_density : float
        The air density in kg/m^3.
    result : float
        The expected result of the function.
    """
    cds = utilities.compute_cd_s_from_drop_test(
        terminal_velocity, rocket_mass, air_density, g=9.80665
    )
    assert abs(cds - result) < 1e-6


# Tests not passing in the CI, but passing locally due to
# different values in the ubuntu and windows machines


@pytest.mark.skip(
    reason="legacy tests"
)  # it is not working on CI and I don't have time
@patch("matplotlib.pyplot.show")
def test_apogee_by_mass(mock_show, flight):  # pylint: disable=unused-argument
    """Tests the apogee_by_mass function.

    Parameters
    ----------
    mock_show : mock
        Mock of the matplotlib.pyplot.show function.
    flight : rocketpy.Flight
        The flight object to be used in the tests.
    """
    f = utilities.apogee_by_mass(flight=flight, min_mass=5, max_mass=20, points=5)
    assert abs(f(5) - 3528.2072598) < 1e-6
    assert abs(f(10) - 3697.1896424) < 1e-6
    assert abs(f(15) - 3331.6521059) < 1e-6
    assert abs(f(20) - 2538.4542953) < 1e-6
    assert f.plot() is None


@pytest.mark.skip(reason="legacy tests")
@patch("matplotlib.pyplot.show")
def test_liftoff_by_mass(mock_show, flight):  # pylint: disable=unused-argument
    """Tests the liftoff_by_mass function.

    Parameters
    ----------
    mock_show : mock
        Mock of the matplotlib.pyplot.show function.
    flight : rocketpy.Flight
        The flight object to be used in the tests.
    """
    f = utilities.liftoff_speed_by_mass(
        flight=flight, min_mass=5, max_mass=20, points=5
    )
    assert abs(f(5) - 40.70236234988934) < 1e-6
    assert abs(f(10) - 31.07885818306235) < 1e-6
    assert abs(f(15) - 26.054819726081266) < 1e-6
    assert abs(f(20) - 22.703279913437058) < 1e-6
    assert f.plot() is None


@pytest.mark.parametrize(
    "by_mass, flight_value",
    [
        (utilities.apogee_by_mass, lambda f: f.apogee - f.env.elevation),
        (utilities.liftoff_speed_by_mass, lambda f: f.out_of_rail_velocity),
    ],
)
def test_by_mass_keeps_the_rocket_of_the_flight(
    by_mass, flight_value, cesaroni_m1670, example_plain_env
):
    """The caller's rocket keeps its mass, and each result equals the flight of
    a rocket built with that mass.

    Parameters
    ----------
    by_mass : function
        The utility under test.
    flight_value : function
        Returns the value of a Flight that the utility estimates.
    cesaroni_m1670 : rocketpy.SolidMotor
        Motor of the rocket. This is a pytest fixture.
    example_plain_env : rocketpy.Environment
        Environment of the flights. This is a pytest fixture.
    """

    def fly(mass):
        rocket = Rocket(
            radius=0.0635,
            mass=mass,
            inertia=(6.321, 6.321, 0.034),
            power_off_drag=0.5,
            power_on_drag=0.5,
            center_of_mass_without_motor=0,
            coordinate_system_orientation="tail_to_nose",
        )
        rocket.add_motor(cesaroni_m1670, position=-1.373)
        rocket.set_rail_buttons(0.082, -0.618)
        rocket.add_nose(length=0.55829, kind="vonKarman", position=1.278)
        rocket.add_trapezoidal_fins(
            n=4, root_chord=0.12, tip_chord=0.06, span=0.11, position=-1.04956
        )
        rocket.add_parachute("main", cd_s=10, trigger="apogee")
        return Flight(
            rocket=rocket,
            environment=example_plain_env,
            rail_length=5.2,
            inclination=85,
            heading=0,
            terminate_on_apogee=True,
        )

    flight = fly(14.426)
    rocket = flight.rocket
    before = (rocket.mass, rocket.total_mass(0), rocket.dry_mass)

    result = by_mass(flight, min_mass=10, max_mass=30, points=2, plot=False)

    assert (rocket.mass, rocket.total_mass(0), rocket.dry_mass) == before
    assert result(30) == pytest.approx(flight_value(fly(30)), rel=1e-6)


def _fly_to_apogee(rocket, environment, **settings):
    """Fly a rocket with the launch conditions that the by-mass tests share."""
    return Flight(
        rocket=rocket,
        environment=environment,
        rail_length=5.2,
        inclination=85,
        heading=0,
        terminate_on_apogee=True,
        **settings,
    )


def _apogee_at_own_mass(flight):
    """Return the apogee_by_mass result for the mass of the flight's rocket."""
    mass = flight.rocket.mass
    result = utilities.apogee_by_mass(
        flight, min_mass=mass, max_mass=mass + 1, points=2, plot=False
    )
    return result(mass)


@pytest.mark.parametrize("eccentricity_first", [True, False])
def test_apogee_by_mass_with_cm_eccentricity(
    eccentricity_first, calisto, example_plain_env
):
    """The center of mass eccentricity counts once, whether it was added before
    or after the aerodynamic surfaces.

    Parameters
    ----------
    eccentricity_first : bool
        Whether the eccentricity is added before the surfaces.
    calisto : rocketpy.Rocket
        Rocket without aerodynamic surfaces. This is a pytest fixture.
    example_plain_env : rocketpy.Environment
        Environment of the flights. This is a pytest fixture.
    """
    if eccentricity_first:
        calisto.add_cm_eccentricity(0.02, 0.02)
    calisto.set_rail_buttons(0.082, -0.618)
    calisto.add_nose(length=0.55829, kind="vonKarman", position=1.278)
    calisto.add_trapezoidal_fins(
        n=4, root_chord=0.12, tip_chord=0.06, span=0.11, position=-1.04956
    )
    if not eccentricity_first:
        calisto.add_cm_eccentricity(0.02, 0.02)
    flight = _fly_to_apogee(calisto, example_plain_env)
    before = dict(calisto.surfaces_cp_to_cdm)

    apogee = _apogee_at_own_mass(flight)

    assert apogee == pytest.approx(flight.apogee - flight.env.elevation, rel=1e-6)
    for surface, position in before.items():
        assert list(calisto.surfaces_cp_to_cdm[surface]) == list(position)


def test_apogee_by_mass_with_controller_holding_rocket_parts(
    calisto_robust, example_plain_env
):
    """A controller that reaches a sensor and the air brakes through a closure
    reads and moves those of the simulated rocket.

    Parameters
    ----------
    calisto_robust : rocketpy.Rocket
        Rocket with motor and aerodynamic surfaces. This is a pytest fixture.
    example_plain_env : rocketpy.Environment
        Environment of the flights. This is a pytest fixture.
    """

    def controller(time, sampling_rate, state, history, observed, brakes):
        # pylint: disable=unused-argument
        above_1500_m = time > 4 and barometer.measurement < pressure_at_1500_m
        air_brakes.deployment_level = 1 if above_1500_m else 0

    pressure_at_1500_m = example_plain_env.pressure(1500)
    barometer = Barometer(sampling_rate=50)
    calisto_robust.add_sensor(barometer, position=0)
    air_brakes = calisto_robust.add_air_brakes(
        drag_coefficient_curve=lambda deployment, mach: 1.5 * deployment,
        controller_function=controller,
        sampling_rate=10,
    )
    flight = _fly_to_apogee(calisto_robust, example_plain_env)

    apogee = _apogee_at_own_mass(flight)

    assert apogee == pytest.approx(flight.apogee - flight.env.elevation, rel=1e-6)


@pytest.mark.parametrize(
    "by_mass", [utilities.apogee_by_mass, utilities.liftoff_speed_by_mass]
)
def test_by_mass_with_trigger_of_unpicklable_object(
    by_mass, calisto_robust, example_plain_env
):
    """A parachute trigger may belong to an object that cannot be copied, such
    as one that holds a lock.

    Parameters
    ----------
    by_mass : function
        The utility under test.
    calisto_robust : rocketpy.Rocket
        Rocket with motor and aerodynamic surfaces. This is a pytest fixture.
    example_plain_env : rocketpy.Environment
        Environment of the flights. This is a pytest fixture.
    """

    class Computer:
        """Stands for a flight computer that keeps a connection open."""

        def __init__(self):
            self.lock = threading.Lock()

        def trigger(self, pressure, height, state):  # pylint: disable=unused-argument
            with self.lock:
                return state[5] < 0

    calisto_robust.add_parachute("main", cd_s=10, trigger=Computer().trigger)
    flight = _fly_to_apogee(calisto_robust, example_plain_env)
    mass = flight.rocket.mass

    result = by_mass(flight, min_mass=mass, max_mass=mass + 1, points=2, plot=False)

    assert result(mass) > 0


def test_by_mass_restores_the_mass_after_a_failed_simulation(
    calisto_robust, example_plain_env
):
    """The rocket gets its mass back when a simulation of the sweep raises.

    Parameters
    ----------
    calisto_robust : rocketpy.Rocket
        Rocket with motor and aerodynamic surfaces. This is a pytest fixture.
    example_plain_env : rocketpy.Environment
        Environment of the flights. This is a pytest fixture.
    """
    flight = _fly_to_apogee(calisto_robust, example_plain_env)
    rocket = flight.rocket
    before = (rocket.mass, rocket.total_mass(0), rocket.dry_mass)

    with patch("rocketpy.simulation.flight.Flight", side_effect=RuntimeError):
        with pytest.raises(RuntimeError):
            utilities.apogee_by_mass(flight, 10, 30, points=2, plot=False)

    assert (rocket.mass, rocket.total_mass(0), rocket.dry_mass) == before


@pytest.mark.parametrize(
    "settings",
    [
        {"time_overshoot": False},
        {"ode_solver": "RK45", "rtol": 1e-5, "atol": 1e-2, "max_time_step": 0.1},
        {"equations_of_motion": "solid_propulsion"},
        {"simulation_mode": "3 DOF"},
        {"initial_solution": [4, 0, 0, 500, 0, 0, 150, 1, 0, 0, 0, 0, 0, 0]},
    ],
    ids=", ".join,
)
def test_by_mass_keeps_the_settings_of_the_flight(
    settings, calisto_air_brakes_clamp_on, example_plain_env
):
    """At the mass of the flight's rocket, both utilities return the values of
    the flight, also when it does not use the default settings. The liftoff
    speed is the one of a start on the rail, also for a flight with an initial
    solution.

    Parameters
    ----------
    settings : dict
        Arguments of the Flight that differ from the default.
    calisto_air_brakes_clamp_on : rocketpy.Rocket
        Rocket with controlled air brakes. This is a pytest fixture.
    example_plain_env : rocketpy.Environment
        Environment of the flights. This is a pytest fixture.
    """
    flight = _fly_to_apogee(calisto_air_brakes_clamp_on, example_plain_env, **settings)
    launch = flight
    if "initial_solution" in settings:
        launch = _fly_to_apogee(calisto_air_brakes_clamp_on, example_plain_env)
    mass = flight.rocket.mass

    speed = utilities.liftoff_speed_by_mass(
        flight, min_mass=mass, max_mass=mass + 1, points=2, plot=False
    )
    apogee = _apogee_at_own_mass(flight)

    assert speed(mass) == pytest.approx(launch.out_of_rail_velocity, rel=1e-6)
    assert apogee == pytest.approx(flight.apogee - flight.env.elevation, rel=1e-6)


def test_apogee_by_mass_after_the_max_time_of_the_flight(
    calisto_robust, example_plain_env
):
    """A mass that reaches apogee after the max_time of the flight still gets
    its apogee.

    Parameters
    ----------
    calisto_robust : rocketpy.Rocket
        Rocket with motor and aerodynamic surfaces. This is a pytest fixture.
    example_plain_env : rocketpy.Environment
        Environment of the flights. This is a pytest fixture.
    """
    # Apogee is at 25.2 s for this rocket and at 25.6 s for one of 10 kg
    flight = _fly_to_apogee(
        calisto_robust, example_plain_env, max_time=25.3, max_time_step=0.1
    )
    mass = flight.rocket.mass

    result = utilities.apogee_by_mass(flight, 10, mass, points=2, plot=False)

    assert result(10) > result(mass) > 3000


def test_apogee_by_mass_of_a_loaded_flight(calisto_robust, example_plain_env):
    """A flight loaded without simulating it again lacks some settings, so the
    defaults apply.

    Parameters
    ----------
    calisto_robust : rocketpy.Rocket
        Rocket with motor and aerodynamic surfaces. This is a pytest fixture.
    example_plain_env : rocketpy.Environment
        Environment of the flights. This is a pytest fixture.
    """
    flight = _fly_to_apogee(calisto_robust, example_plain_env)
    data = json.dumps(flight, cls=RocketPyEncoder)
    loaded_flight = json.loads(data, cls=RocketPyDecoder, resimulate=False)

    apogee = _apogee_at_own_mass(loaded_flight)

    # Rounding alone moves the solver steps, and the apogee by up to 2e-5
    assert apogee == pytest.approx(flight.apogee - flight.env.elevation, rel=1e-4)


def test_fin_flutter_analysis(flight_calisto_custom_wind):
    """Tests the fin_flutter_analysis function. It tests the both options of
    the see_graphs parameter.
    Parameters
    ----------
    flight_calisto_custom_wind : Flight
        A Flight object with a rocket with fins. This flight object was created
        in the conftest.py file.
    """
    flutter_mach, safety_factor = utilities.fin_flutter_analysis(
        fin_thickness=2 / 1000,
        shear_modulus=10e9,
        flight=flight_calisto_custom_wind,
        see_prints=False,
        see_graphs=False,
    )
    assert np.isclose(flutter_mach(0), 0.7105402528165485, atol=5e-3)
    assert np.isclose(flutter_mach(10), 0.8070684525184567, atol=5e-3)
    assert np.isclose(flutter_mach(np.inf), 0.7105402542009626, atol=5e-3)
    assert np.isclose(safety_factor(0), 45.81369066265785, atol=5e-3)
    assert np.isclose(safety_factor(10), 1.551259626149162, atol=5e-3)
    assert np.isclose(safety_factor(np.inf), 43.61239947404799, atol=5e-3)


# Fin geometry in inches, shear modulus and pressure in psi, and the flutter
# Mach number Vf / a from John K. Bennett's reference calculator (Fin Flutter
# Boundary Calculator v1.3, github.com/jkb-git/Fin-Flutter-Velocity-Calculator).
# Each fin has its centroid at mid-root-chord, where the calculator reduces to
# Martin's equation (NACA TN 4197), with 24 * 0.25 * 1.4 * p0 / pi in place of
# its rounded 39.3 psi.
MARTIN_REFERENCE_CASES = [
    # thickness, sweep, tip chord, root chord, span, G, p, flutter Mach
    (1 / 8, 0.0, 4.0, 4.0, 4.0, 380000, 14.173548105504, 0.9581278421552433),
    (1 / 8, 2.5, 2.5, 7.5, 3.0, 600000, 11.474749839986, 1.2785504155701972),
    (1 / 8, 3.0, 0.0, 6.0, 2.5, 600000, 12.6957004220342, 1.2509974714673138),
    (3 / 16, 6.0, 4.0, 16.0, 5.0, 700000, 14.0274369504818, 0.9803746521458),
    (1 / 16, 1.0, 2.0, 4.0, 3.0, 90000, 8.81559972329207, 0.24137409108946878),
]


@pytest.mark.parametrize(
    "thickness, sweep, tip_chord, root_chord, span, shear_modulus, pressure, expected",
    MARTIN_REFERENCE_CASES,
    ids=["rectangular", "tapered", "triangular", "long-root", "thin"],
)
def test_fin_flutter_analysis_matches_martin(
    thickness, sweep, tip_chord, root_chord, span, shear_modulus, pressure, expected
):
    """The flutter Mach number must match Martin's equation. The form from
    Apogee Peak of Flight issue 291 used previously applied Martin's factor of
    1/2 twice and returned sqrt(2) times these values."""
    inch, psi = 0.0254, 6894.757293168361
    fins = TrapezoidalFins(
        n=4,
        root_chord=root_chord * inch,
        tip_chord=tip_chord * inch,
        span=span * inch,
        rocket_radius=0.05,
        sweep_length=sweep * inch,
    )
    flight = _constant_flight([fins], pressure * psi, 0.8)

    flutter_mach, safety_factor = utilities.fin_flutter_analysis(
        fin_thickness=thickness * inch,
        shear_modulus=shear_modulus * psi,
        flight=flight,
        see_prints=False,
        see_graphs=False,
    )

    assert flutter_mach(0) == pytest.approx(expected, rel=1e-9)
    assert safety_factor(0) == pytest.approx(expected / 0.8, rel=1e-9)


def test_fin_flutter_analysis_without_wind(flight_calisto_robust):
    """Without wind the Mach number is zero on the pad, where the safety factor
    is undefined. Those points are left out, and the rest is the ratio of the
    flutter and the freestream Mach numbers.

    Parameters
    ----------
    flight_calisto_robust : Flight
        A Flight object with a rocket with fins, in an atmosphere without wind.
    """
    mach = flight_calisto_robust.mach_number
    assert mach[0, 1] == 0

    flutter_mach, safety_factor = utilities.fin_flutter_analysis(
        fin_thickness=2 / 1000,
        shear_modulus=10e9,
        flight=flight_calisto_robust,
        see_prints=False,
        see_graphs=False,
    )

    time = safety_factor[:, 0]
    assert len(time) == np.count_nonzero(mach[:, 1] > 0)
    assert safety_factor[:, 1] == pytest.approx(
        np.array(flutter_mach(time)) / np.array(mach(time)), rel=1e-9
    )
    assert safety_factor(10) == pytest.approx(flutter_mach(10) / mach(10), rel=5e-3)
    # The interpolation should not take the curve below its lowest sample
    dense_time = np.linspace(0, time[-1], 20001)
    assert min(safety_factor(dense_time)) >= safety_factor[:, 1].min() * (1 - 1e-9)


@patch("matplotlib.pyplot.show")
def test_fin_flutter_analysis_without_wind_output(
    mock_show, flight_calisto_robust, capsys
):
    """Tests the prints and graphs for a flight without wind.

    Parameters
    ----------
    mock_show : mock
        Mock of matplotlib.pyplot.show function.
    flight_calisto_robust : Flight
        A Flight object with a rocket with fins, in an atmosphere without wind.
    """
    _, safety_factor = utilities.fin_flutter_analysis(
        fin_thickness=2 / 1000,
        shear_modulus=10e9,
        flight=flight_calisto_robust,
        see_prints=True,
        see_graphs=True,
    )

    min_safety_factor = safety_factor[:, 1].min()
    assert f"Min safety factor={min_safety_factor:.3f}" in capsys.readouterr().out
    mock_show.assert_called()


def test_flutter_safety_factor_with_different_time_samples():
    """The flutter Mach number is evaluated at the times of the freestream Mach
    number, so the two do not need to share the same samples."""
    flight = SimpleNamespace(mach_number=Function([(0, 0), (1, 0.5), (2, 1), (3, 0.5)]))
    flutter_mach = Function([(0, 2), (3, 5)], interpolation="linear")

    safety_factor = utilities._flutter_safety_factor(flight, flutter_mach)

    assert safety_factor[:, 0] == pytest.approx([1, 2, 3])
    assert safety_factor[:, 1] == pytest.approx([6, 4, 10])


@pytest.mark.parametrize("last_mach", [0, 0.1])
def test_flutter_safety_factor_needs_two_positive_mach_samples(last_mach):
    """A flight that stays on the pad has no safety factor to interpolate."""
    flight = SimpleNamespace(mach_number=Function([(0, 0), (1, 0), (2, last_mach)]))
    flutter_mach = Function([(0, 2), (1, 2), (2, 2)])

    with pytest.raises(ValueError, match="at least two time samples"):
        utilities._flutter_safety_factor(flight, flutter_mach)


def _constant_flight(fins, pressure, mach_number):
    """Minimal stand-in for a Flight with constant pressure and Mach number,
    whose rocket has the given fins added in order."""
    surfaces = Components()
    for fin in fins:
        surfaces.add(fin, 0)
    return SimpleNamespace(
        rocket=SimpleNamespace(aerodynamic_surfaces=surfaces),
        pressure=Function([(0, pressure), (1, pressure)]),
        mach_number=Function([(0, mach_number), (1, mach_number)]),
    )


def _individual_fins(root_chord, tip_chord, span):
    return [
        TrapezoidalFin(
            angular_position=angle,
            root_chord=root_chord,
            tip_chord=tip_chord,
            span=span,
            rocket_radius=0.05,
        )
        for angle in (0, 90, 180, 270)
    ]


def test_fin_flutter_analysis_with_individual_fins():
    """A rocket with only individual TrapezoidalFin objects must be analyzed,
    giving the same result as a fin set with the same geometry."""
    fin_set = TrapezoidalFins(
        n=4, root_chord=0.15, tip_chord=0.06, span=0.1, rocket_radius=0.05
    )
    results = []
    for fins in ([fin_set], _individual_fins(0.15, 0.06, 0.1)):
        flutter_mach, _ = utilities.fin_flutter_analysis(
            fin_thickness=0.003,
            shear_modulus=2.6e9,
            flight=_constant_flight(fins, 50000, 0.8),
            see_prints=False,
            see_graphs=False,
        )
        results.append(flutter_mach(0))

    assert results[1] == pytest.approx(results[0], rel=1e-12)


def _flutter_mach_at_liftoff(fins, **kwargs):
    flutter_mach, _ = utilities.fin_flutter_analysis(
        fin_thickness=0.003,
        shear_modulus=2.6e9,
        flight=_constant_flight(fins, 50000, 0.8),
        see_prints=False,
        see_graphs=False,
        **kwargs,
    )
    return flutter_mach(0)


@pytest.mark.parametrize("small_fin_first", [False, True])
def test_fin_flutter_analysis_uses_critical_fin_geometry(small_fin_first):
    """With fins of different geometries, the one with the lowest flutter Mach
    number must be analyzed and named in a warning, whatever the order in which
    the fins were added."""
    fin_set = TrapezoidalFins(
        n=4, root_chord=0.15, tip_chord=0.06, span=0.1, rocket_radius=0.05
    )
    small_fin = TrapezoidalFin(
        angular_position=45,
        root_chord=0.05,
        tip_chord=0.03,
        span=0.03,
        rocket_radius=0.05,
    )
    fins = [small_fin, fin_set] if small_fin_first else [fin_set, small_fin]

    with pytest.warns(UserWarning, match=r"root chord 0\.15 m, tip chord 0\.06 m"):
        flutter_mach = _flutter_mach_at_liftoff(fins)

    critical = _flutter_mach_at_liftoff([fin_set])
    assert flutter_mach == pytest.approx(critical, rel=1e-12)
    assert critical < _flutter_mach_at_liftoff([small_fin])


def test_fin_flutter_analysis_critical_geometry_ignores_order():
    """A geometry that appears again later must not change the result."""
    fin_a = _individual_fins(0.15, 0.06, 0.1)
    fin_b = _individual_fins(0.1, 0.05, 0.08)

    with pytest.warns(UserWarning, match="More than one fin geometry"):
        aba = _flutter_mach_at_liftoff([*fin_a[:2], *fin_b, *fin_a[2:]])
    with pytest.warns(UserWarning, match="More than one fin geometry"):
        ba = _flutter_mach_at_liftoff([*fin_b, *fin_a])

    expected = min(_flutter_mach_at_liftoff(fin_a), _flutter_mach_at_liftoff(fin_b))
    assert aba == pytest.approx(expected, rel=1e-12)
    assert ba == pytest.approx(expected, rel=1e-12)


def test_fin_flutter_analysis_does_not_warn_for_rounding_differences():
    """Fins whose dimensions differ only by rounding error are one geometry."""
    fin_set = TrapezoidalFins(
        n=4, root_chord=0.15, tip_chord=0.06, span=0.3, rocket_radius=0.05
    )
    fin = TrapezoidalFin(
        angular_position=45,
        root_chord=0.15,
        tip_chord=0.06,
        span=0.1 * 3,
        rocket_radius=0.05,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _flutter_mach_at_liftoff([fin_set, fin])


def test_calculate_stall_wind_velocity_returns_value(flight_calisto_custom_wind):
    """Regression: the stall wind velocity must be returned (it was previously
    only logged at INFO level and the method returned None, losing the value)."""
    w_v = utilities.calculate_stall_wind_velocity(flight_calisto_custom_wind, 5)
    assert isinstance(w_v, float)
    assert w_v > 0


def test_fin_flutter_analysis_with_prints(flight_calisto_custom_wind):
    """Test fin_flutter_analysis with see_prints=True to cover print branch.

    Parameters
    ----------
    flight_calisto_custom_wind : Flight
        A Flight object with a rocket with fins.
    """
    flutter_mach, safety_factor = utilities.fin_flutter_analysis(
        fin_thickness=2 / 1000,
        shear_modulus=10e9,
        flight=flight_calisto_custom_wind,
        see_prints=True,
        see_graphs=False,  # False = returns tuple!
        filename=None,
    )

    # Verify returns are valid
    assert flutter_mach is not None
    assert safety_factor is not None


@patch("matplotlib.pyplot.show")
def test_fin_flutter_analysis_with_graphs(mock_show, flight_calisto_custom_wind):
    """Test fin_flutter_analysis with see_graphs=True to cover plotting branch.

    Parameters
    ----------
    mock_show : mock
        Mock of matplotlib.pyplot.show function.
    flight_calisto_custom_wind : Flight
        A Flight object with a rocket with fins.
    """
    flutter_mach, safety_factor = utilities.fin_flutter_analysis(
        fin_thickness=2 / 1000,
        shear_modulus=10e9,
        flight=flight_calisto_custom_wind,
        see_prints=False,
        see_graphs=True,
        filename=None,
    )

    assert isinstance(flutter_mach, Function)
    assert isinstance(safety_factor, Function)
    mock_show.assert_called()


@patch("matplotlib.pyplot.show")
def test_fin_flutter_analysis_complete_output(mock_show, flight_calisto_custom_wind):
    """Test fin_flutter_analysis with both prints and graphs enabled.

    Parameters
    ----------
    mock_show : mock
        Mock of matplotlib.pyplot.show function.
    flight_calisto_custom_wind : Flight
        A Flight object with a rocket with fins.
    """
    flutter_mach, safety_factor = utilities.fin_flutter_analysis(
        fin_thickness=2 / 1000,
        shear_modulus=10e9,
        flight=flight_calisto_custom_wind,
        see_prints=True,
        see_graphs=True,
        filename=None,
    )

    # The flutter Mach number and safety factor are always returned, regardless
    # of see_prints/see_graphs, so the safety-critical results are never lost.
    assert isinstance(flutter_mach, Function)
    assert isinstance(safety_factor, Function)
    mock_show.assert_called()


def test_flutter_prints(flight_calisto_custom_wind):
    """Tests the _flutter_prints function.

    Parameters
    ----------
    flight_calisto_custom_wind : Flight
        A Flight object with a rocket with fins. This flight object was created
        in the conftest.py file.
    """
    flutter_mach = Function("tests/fixtures/utilities/flutter_mach.txt")
    safety_factor = Function("tests/fixtures/utilities/flutter_safety_factor.txt")
    assert (
        utilities._flutter_prints(
            fin_thickness=2 / 1000,
            shear_modulus=10e9,
            surface_area=0.009899999999999999,
            aspect_ratio=1.2222222222222223,
            lambda_=0.5,
            flutter_mach=flutter_mach,
            safety_factor=safety_factor,
            flight=flight_calisto_custom_wind,
        )
        is None
    ), "An error occurred while running the utilities._flutter_prints function."


@patch("matplotlib.pyplot.show")
def test_flutter_plots(mock_show, flight_calisto_custom_wind):  # pylint: disable=unused-argument
    """Tests the _flutter_plots function.

    Parameters
    ----------
    mock_show : mock
        Mock of the matplotlib.pyplot.show function. This is here so the plots
        are not shown during the tests.
    flight_calisto_custom_wind : Flight
        A Flight object with a rocket with fins. This flight object was created
        in the conftest.py file.
    """
    flutter_mach = Function("tests/fixtures/utilities/flutter_mach.txt")
    safety_factor = Function("tests/fixtures/utilities/flutter_safety_factor.txt")
    assert (
        utilities._flutter_plots(
            flight_calisto_custom_wind, flutter_mach, safety_factor
        )
        is None
    ), "An error occurred while running the utilities._flutter_plots function."


def test_get_instance_attributes_with_robust_flight(flight_calisto_robust):
    """Tests if get_instance_attributes returns the expected results for a
    robust flight object."""

    attributes = utilities.get_instance_attributes(flight_calisto_robust)
    for key, value in attributes.items():
        attr = getattr(flight_calisto_robust, key)
        if isinstance(attr, np.ndarray):
            assert np.allclose(attr, value)
        else:
            assert attr == value


def test_get_instance_attributes_with_flight_without_rail_buttons(flight_calisto):
    """Tests if get_instance_attributes returns the expected results for a
    flight object that contains a rocket object without rail buttons."""

    attributes = utilities.get_instance_attributes(flight_calisto)
    for key, value in attributes.items():
        attr = getattr(flight_calisto, key)
        if isinstance(attr, np.ndarray):
            assert np.allclose(attr, value)
        else:
            assert attr == value


@pytest.mark.parametrize(
    "f, eps, expected",
    [
        ([1.0, 1.0, 1.0, 2.0, 3.0], 1e-6, 0),
        ([1.0, 1.0, 1.0, 2.0, 3.0], 1e-1, 0),
        ([1.0, 1.1, 1.2, 2.0, 3.0], 1e-1, None),
        ([1.0, 1.0, 1.0, 1.0, 1.0], 1e-6, 0),
        ([1.0, 1.0, 1.0, 1.0, 1.0], 1e-1, 0),
        ([1.0, 1.0, 1.0], 1e-6, 0),
        ([1.0, 1.0], 1e-6, None),
        ([1.0], 1e-6, None),
        ([], 1e-6, None),
    ],
)
def test_check_constant(f, eps, expected):
    """Test if the function `check_constant` returns the correct index or None
    for different scenarios.

    Parameters
    ----------
    f : list or array
        A list or array of numerical values.
    eps : float
        The tolerance level for comparing the elements.
    expected : int or None
        The expected result of the function.
    """
    result = utilities.check_constant(f, eps)
    assert result == expected


def test_save_to_rpy(flight_calisto_robust):
    """Tests if the save_to_rpy function correctly saves the data to the
    correct file.

    Parameters
    ----------
    flight_calisto_custom_wind : Flight
        A Flight object with a rocket with fins. This flight object was created
        in the conftest.py file.
    """
    utilities.save_to_rpy(flight_calisto_robust, "flight_calisto_robust.rpy")
    assert os.path.splitext(os.path.basename("flight_calisto_robust.rpy")) == (
        "flight_calisto_robust",
        ".rpy",
    )
    assert os.path.getsize("flight_calisto_robust.rpy") > 0
    os.remove("flight_calisto_robust.rpy")


@patch("matplotlib.pyplot.show")
def test_load_from_rpy(mock_show):  # pylint: disable=unused-argument
    """Tests if the load_from_rpy function correctly loads the data into a
    flight object.

    Parameters
    ----------
    mock_show : mock
        Mock of the matplotlib.pyplot.show function. This is here so the plots
        are not shown during the tests.
    """
    loaded_flight = utilities.load_from_rpy(
        "tests/fixtures/utilities/flight_calisto_robust.rpy"
    )
    assert loaded_flight.info() is None
    assert loaded_flight.all_info() is None


def test_rpy_round_trip(flight_calisto_robust, tmp_path):
    """Tests that a flight saved with the current .rpy format loads back with
    its trajectory, its key flight events and its derived quantities intact.

    Parameters
    ----------
    flight_calisto_robust : Flight
        A Flight object with a rocket with fins, created in the conftest.py
        file.
    tmp_path : pathlib.Path
        Pytest fixture providing a temporary directory for the saved file.
    """
    file = tmp_path / "round_trip.rpy"
    utilities.save_to_rpy(flight_calisto_robust, str(file))
    loaded = utilities.load_from_rpy(str(file))

    assert np.allclose(
        loaded.solution.canonical_array,
        flight_calisto_robust.solution.canonical_array,
    )
    assert loaded.apogee == pytest.approx(flight_calisto_robust.apogee)
    assert loaded.t_final == pytest.approx(flight_calisto_robust.t_final)

    # Derived quantities survive the round trip as evaluable, tabulated
    # Functions rather than callables that would raise on use.
    for name in ("ax", "ay", "az", "net_thrust"):
        original = getattr(flight_calisto_robust, name)
        restored = getattr(loaded, name)
        assert restored(flight_calisto_robust.apogee_time) == pytest.approx(
            original(flight_calisto_robust.apogee_time)
        )


def test_opening_shock_coefficient_default_is_1_5():
    """Default opening_shock_coefficient must be 1.5."""
    force_default = utilities.calculate_simplified_opening_shock_force(10.0, 1.225, 10)
    force_1_5 = utilities.calculate_simplified_opening_shock_force(10.0, 1.225, 10, 1.5)
    assert force_default == force_1_5


def test_calculate_simplified_opening_shock_force_matches_formula():
    """calculate_simplified_opening_shock_force must return
    Cx * cd_s * 0.5 * rho * V^2."""
    cd_s = 10.0
    cx = 1.6
    air_density = 1.225
    velocity = 50.0

    expected_force = cx * cd_s * 0.5 * air_density * velocity**2
    assert utilities.calculate_simplified_opening_shock_force(
        cd_s, air_density, velocity, cx
    ) == pytest.approx(expected_force, rel=1e-9)


def test_calculate_simplified_opening_shock_force_scales_with_velocity_squared():
    """Doubling velocity must quadruple the opening shock force."""
    force_v = utilities.calculate_simplified_opening_shock_force(10.0, 1.225, 40.0)
    force_2v = utilities.calculate_simplified_opening_shock_force(10.0, 1.225, 80.0)
    assert force_2v == pytest.approx(4 * force_v, rel=1e-9)


def test_calculate_simplified_opening_shock_force_zero_velocity_is_zero():
    """No dynamic pressure means no opening shock force."""
    assert utilities.calculate_simplified_opening_shock_force(
        10.0, 1.225, 0.0
    ) == pytest.approx(0.0)


# --- Logging (rocketpy.utilities.enable_logging) ------------------------------


@pytest.fixture(autouse=True)
def reset_rocketpy_logger():
    """Reset the rocketpy logger to its original state after each test."""
    logger = logging.getLogger("rocketpy")
    original_level = logger.level
    original_handlers = logger.handlers[:]
    yield
    logger.handlers = original_handlers
    logger.setLevel(original_level)


def test_enable_logging_adds_stream_handler():
    """enable_logging() must attach a StreamHandler to the rocketpy logger."""
    utilities.enable_logging(level="INFO")

    logger = logging.getLogger("rocketpy")
    stream_handlers = [
        h for h in logger.handlers if isinstance(h, logging.StreamHandler)
    ]
    assert len(stream_handlers) >= 1


def test_enable_logging_sets_correct_level():
    """enable_logging() must set the requested level on the rocketpy logger."""
    utilities.enable_logging(level="DEBUG")
    assert logging.getLogger("rocketpy").level == logging.DEBUG

    utilities.enable_logging(level="WARNING")
    assert logging.getLogger("rocketpy").level == logging.WARNING


def test_enable_logging_no_duplicate_handlers():
    """Calling enable_logging() twice must not duplicate StreamHandlers."""
    utilities.enable_logging(level="INFO")
    utilities.enable_logging(level="INFO")

    logger = logging.getLogger("rocketpy")
    stream_handlers = [
        h for h in logger.handlers if isinstance(h, logging.StreamHandler)
    ]
    assert len(stream_handlers) == 1


def test_enable_logging_replaces_handler_on_level_change():
    """Calling enable_logging() with a new level must replace the old handler."""
    utilities.enable_logging(level="WARNING")
    utilities.enable_logging(level="DEBUG")

    logger = logging.getLogger("rocketpy")
    stream_handlers = [
        h for h in logger.handlers if isinstance(h, logging.StreamHandler)
    ]
    assert len(stream_handlers) == 1
    assert logger.level == logging.DEBUG


def test_enable_logging_invalid_level_raises():
    """enable_logging() must raise ValueError for an unrecognised level string."""
    with pytest.raises(ValueError, match="Invalid logging level"):
        utilities.enable_logging(level="INVALID")


def test_enable_logging_messages_are_captured(caplog):
    """After enable_logging(), internal rocketpy log messages must be visible."""
    utilities.enable_logging(level="DEBUG")

    with caplog.at_level(logging.DEBUG, logger="rocketpy"):
        logger = logging.getLogger("rocketpy.simulation.flight")
        logger.info("test message from flight")

    assert "test message from flight" in caplog.text


def _main_fins_and_canards():
    main_fins = TrapezoidalFins(
        n=4, root_chord=0.12, tip_chord=0.06, span=0.11, rocket_radius=0.05
    )
    canards = TrapezoidalFins(
        n=4, root_chord=0.05, tip_chord=0.03, span=0.05, rocket_radius=0.05
    )
    return main_fins, canards


def _flutter_mach(rocket_fins, fin_thickness, **kwargs):
    flutter_mach, _ = utilities.fin_flutter_analysis(
        fin_thickness=fin_thickness,
        shear_modulus=2.6e9,
        flight=_constant_flight(rocket_fins, 80000, 0.8),
        see_prints=False,
        see_graphs=False,
        **kwargs,
    )
    return flutter_mach(0)


def test_fin_flutter_analysis_fins_argument_selects_fin_set():
    """Fins of different thicknesses are analyzed one set at a time: thin
    canards flutter well before thicker main fins that look more critical
    for a shared thickness."""
    main_fins, canards = _main_fins_and_canards()
    rocket_fins = [main_fins, canards]

    with pytest.warns(UserWarning, match="analyze each of them with the 'fins'"):
        _flutter_mach(rocket_fins, 0.005)
    main_mach = _flutter_mach(rocket_fins, 0.005, fins=main_fins)
    canard_mach = _flutter_mach(rocket_fins, 0.001, fins=canards)

    assert main_mach == pytest.approx(1.44, abs=0.01)
    assert canard_mach == pytest.approx(0.45, abs=0.01)
    assert canard_mach == pytest.approx(_flutter_mach([canards], 0.001), rel=1e-12)


def test_fin_flutter_analysis_fins_argument_accepts_individual_fins():
    """A list of individual fins is one geometry, so no warning is issued."""
    fins = _individual_fins(0.15, 0.06, 0.1)
    other = _individual_fins(0.1, 0.05, 0.08)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        flutter_mach = _flutter_mach([*fins, *other], 0.003, fins=fins)

    assert flutter_mach == pytest.approx(_flutter_mach(fins, 0.003), rel=1e-12)


@pytest.mark.parametrize(
    "fins, error", [([], ValueError), ("fins", TypeError), ([object()], TypeError)]
)
def test_fin_flutter_analysis_fins_argument_validation(fins, error):
    main_fins, canards = _main_fins_and_canards()
    with pytest.raises(error):
        _flutter_mach([main_fins, canards], 0.005, fins=fins)
