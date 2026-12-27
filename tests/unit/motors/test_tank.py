from math import isclose
from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest
import scipy.integrate as spi

from rocketpy import (
    CylindricalTank,
    Fluid,
    LevelBasedTank,
    MassBasedTank,
    MassFlowRateBasedTank,
    UllageBasedTank,
)

BASE_PATH = Path("./data/rockets/berkeley/")


@pytest.mark.parametrize(
    "params",
    [
        (
            "real_mass_based_tank_seblm",
            BASE_PATH / "Test135LoxMass.csv",
            BASE_PATH / "Test135GasMass.csv",
        ),
        (
            "example_mass_based_tank_seblm",
            BASE_PATH / "ExampleTankLiquidMassData.csv",
            BASE_PATH / "ExampleTankGasMassData.csv",
        ),
    ],
)
def test_mass_based_tank_fluid_mass(params, request):
    """Test the fluid_mass property of the MassBasedTank subclass of Tank
    class.

    Parameters
    ----------
    params : tuple
        A tuple containing test parameters.
    request : _pytest.fixtures.FixtureRequest
        A pytest fixture request object.
    """
    tank, liq_path, gas_path = params
    tank = request.getfixturevalue(tank)

    expected_liquid_mass = np.loadtxt(
        liq_path,
        skiprows=1,
        delimiter=",",
    )

    expected_gas_mass = np.loadtxt(
        gas_path,
        skiprows=1,
        delimiter=",",
    )

    liquid_time = expected_liquid_mass[:, 0]
    gas_time = expected_gas_mass[:, 0]

    npt.assert_allclose(
        tank.liquid_mass(liquid_time),
        expected_liquid_mass[:, 1],
        rtol=1e-2,
        atol=1e-4,
    )

    npt.assert_allclose(
        tank.gas_mass(gas_time),
        expected_gas_mass[:, 1],
        rtol=1e-1,
        atol=1e-3,
    )


@pytest.mark.parametrize(
    "params",
    [
        (
            "real_mass_based_tank_seblm",
            BASE_PATH / "Test135LoxMass.csv",
            BASE_PATH / "Test135GasMass.csv",
        ),
        (
            "example_mass_based_tank_seblm",
            BASE_PATH / "ExampleTankLiquidMassData.csv",
            BASE_PATH / "ExampleTankGasMassData.csv",
        ),
    ],
)
def test_mass_based_tank_net_mass_flow_rate(params, request):
    """Test the net_mass_flow_rate property of the MassBasedTank
    subclass of Tank.

    Parameters
    ----------
    params : tuple
        A tuple containing test parameters.
    request : _pytest.fixtures.FixtureRequest
        A pytest fixture request object.
    """
    tank, liq_path, gas_path = params
    tank = request.getfixturevalue(tank)

    expected_liquid_mass = np.loadtxt(
        liq_path,
        skiprows=1,
        delimiter=",",
    )

    expected_gas_mass = np.loadtxt(
        gas_path,
        skiprows=1,
        delimiter=",",
    )

    # Noisy derivatives, assert integrals
    initial_mass = expected_liquid_mass[0, 1] + expected_gas_mass[0, 1]

    expected_mass_variation = (
        expected_liquid_mass[-1, 1] + expected_gas_mass[-1, 1] - initial_mass
    )

    time = tank.net_mass_flow_rate.x_array

    computed_final_mass = spi.simpson(
        tank.net_mass_flow_rate(time),
        x=time,
    )

    assert isclose(
        expected_mass_variation,
        computed_final_mass,
        rel_tol=1e-2,
    )


def test_variable_density_mass_tank(cylindrical_variable_density_oxidizer_tank):
    """Test variable-density mass, volume, and density consistency.

    Parameters
    ----------
    cylindrical_variable_density_oxidizer_tank : MassBasedTank
        The variable-density oxidizer tank to be tested.
    """
    tank = cylindrical_variable_density_oxidizer_tank
    time = np.linspace(*tank.flux_time, 75)

    liquid_density = tank._liquid_density(time)
    gas_density = tank._gas_density(time)

    assert np.all(liquid_density > 0)
    assert np.all(gas_density > 0)
    assert np.all(liquid_density < 1e5)
    assert np.all(gas_density < 1e5)

    npt.assert_allclose(
        tank.liquid_mass(time),
        tank.liquid_volume(time) * liquid_density,
        atol=1e-2,
    )
    npt.assert_allclose(
        tank.gas_mass(time),
        tank.gas_volume(time) * gas_density,
        atol=1e-2,
    )
    npt.assert_allclose(
        tank.gas_mass(time),
        0,
        atol=1e-4,
    )


def test_level_based_tank_liquid_level(real_level_based_tank_seblm):
    """Test the liquid_level property of LevelBasedTank
    subclass of Tank.

    Parameters
    ----------
    real_level_based_tank_seblm : LevelBasedTank
        The LevelBasedTank to be tested.
    """
    tank = real_level_based_tank_seblm

    level_data = np.loadtxt(
        BASE_PATH / "loxUllage.csv",
        delimiter=",",
    )

    time = level_data[:, 0]

    npt.assert_allclose(tank.liquid_height(time), level_data[:, 1], atol=1e-8)


def test_level_based_tank_mass(real_level_based_tank_seblm):
    """Test the mass property of LevelBasedTank subclass of Tank.

    Parameters
    ----------
    real_level_based_tank_seblm : LevelBasedTank
        The LevelBasedTank to be tested.
    """
    tank = real_level_based_tank_seblm

    mass_data = np.loadtxt(
        BASE_PATH / "loxMass.csv",
        delimiter=",",
    )

    time = mass_data[:, 0]

    computed_mass = tank.fluid_mass(time)

    # Soft tolerances for the whole curve
    npt.assert_allclose(
        computed_mass,
        mass_data[:, 1],
        rtol=1e-1,
        atol=6e-1,
    )

    # Tighter tolerances for middle of the curve
    npt.assert_allclose(
        computed_mass[100:401],
        mass_data[100:401, 1],
        rtol=5e-2,
        atol=1e-1,
    )


def test_mass_flow_rate_tank_mass_flow_rate(example_mass_flow_rate_based_tank_seblm):
    """Test the mass_flow_rate property of the MassFlowRateBasedTank
    subclass of Tank.

    Parameters
    ----------
    example_mass_flow_rate_based_tank_seblm : MassFlowRateBasedTank
        The MassFlowRateBasedTank to be tested.
    """
    tank = example_mass_flow_rate_based_tank_seblm

    expected_mass_flow_rate = 0.1 - 0.2 + 0.01 - 0.02

    time = tank.net_mass_flow_rate.x_array

    npt.assert_allclose(
        tank.net_mass_flow_rate(time),
        expected_mass_flow_rate,
        atol=1e-6,
    )


def test_mass_flow_rate_tank_fluid_mass(example_mass_flow_rate_based_tank_seblm):
    """Test the fluid_mass property of the MassFlowRateBasedTank
    subclass of Tank.

    Parameters
    ----------
    example_mass_flow_rate_based_tank_seblm : MassFlowRateBasedTank
        The MassFlowRateBasedTank to be tested.
    """
    tank = example_mass_flow_rate_based_tank_seblm

    expected_initial_liquid_mass = 5
    expected_initial_gas_mass = 0.1

    expected_initial_mass = expected_initial_liquid_mass + expected_initial_gas_mass

    expected_liquid_mass_flow = 0.1 - 0.2
    expected_gas_mass_flow = 0.01 - 0.02

    expected_total_mass_flow = expected_liquid_mass_flow + expected_gas_mass_flow

    time = np.linspace(0, 10, 11)

    npt.assert_allclose(
        tank.liquid_mass(time),
        expected_initial_liquid_mass + expected_liquid_mass_flow * time,
        atol=1e-6,
    )

    npt.assert_allclose(
        tank.gas_mass(time),
        expected_initial_gas_mass + expected_gas_mass_flow * time,
        atol=1e-6,
    )

    npt.assert_allclose(
        tank.fluid_mass(time),
        expected_initial_mass + expected_total_mass_flow * time,
        atol=1e-6,
    )


def test_mass_flow_rate_tank_liquid_height(
    example_mass_flow_rate_based_tank_seblm, lox_fluid_seblm, nitrogen_fluid_seblm
):
    """Test the liquid height properties of the MassFlowRateBasedTank
    subclass of Tank.

    Parameters
    ----------
    example_mass_flow_rate_based_tank_seblm : MassFlowRateBasedTank
        The MassFlowRateBasedTank to be tested.
    lox_fluid_seblm : Fluid
        The Fluid object representing liquid oxygen.
    nitrogen_fluid_seblm : Fluid
        The Fluid object representing nitrogen gas.
    """
    tank = example_mass_flow_rate_based_tank_seblm

    def expected_liquid_volume(t):
        return (5 + (0.1 - 0.2) * t) / lox_fluid_seblm.density

    def expected_gas_volume(t):
        return (0.1 + (0.01 - 0.02) * t) / nitrogen_fluid_seblm.density

    time = np.linspace(0, 10, 11)

    liquid_volume = expected_liquid_volume(time)
    gas_volume = expected_gas_volume(time)

    npt.assert_allclose(
        tank.liquid_volume(time),
        liquid_volume,
        atol=1e-6,
    )

    npt.assert_allclose(
        tank.liquid_height(time),
        liquid_volume / tank.geometry.area(0),
        atol=1e-8,
    )

    npt.assert_allclose(tank.gas_volume(time), gas_volume, atol=1e-6)

    npt.assert_allclose(
        tank.gas_height(time),
        (gas_volume + liquid_volume) / tank.geometry.area(0),
        atol=1e-8,
    )


def test_mass_flow_rate_tank_center_of_mass(
    example_mass_flow_rate_based_tank_seblm, lox_fluid_seblm, nitrogen_fluid_seblm
):
    """Test the center of mass properties of the MassFlowRateBasedTank
    subclass of Tank.

    Parameters
    ----------
    example_mass_flow_rate_based_tank_seblm : MassFlowRateBasedTank
        The MassFlowRateBasedTank to be tested.
    lox_fluid_seblm : Fluid
        The Fluid object representing liquid oxygen.
    nitrogen_fluid_seblm : Fluid
        The Fluid object representing nitrogen gas.
    """
    # TODO: improve code context and repetition
    tank = example_mass_flow_rate_based_tank_seblm

    def expected_liquid_center_of_mass(t):
        liquid_height = (5 + (0.1 - 0.2) * t) / lox_fluid_seblm.density / np.pi

        return liquid_height / 2

    def expected_gas_center_of_mass(t):
        liquid_height = (5 + (0.1 - 0.2) * t) / lox_fluid_seblm.density / np.pi

        gas_height = (0.1 + (0.01 - 0.02) * t) / nitrogen_fluid_seblm.density / np.pi

        return gas_height / 2 + liquid_height

    def expected_center_of_mass(t):
        liquid_mass = 5 + (0.1 - 0.2) * t
        gas_mass = 0.1 + (0.01 - 0.02) * t

        return (
            liquid_mass * expected_liquid_center_of_mass(t)
            + gas_mass * expected_gas_center_of_mass(t)
        ) / (liquid_mass + gas_mass)

    time = np.linspace(0, 10, 11)

    npt.assert_allclose(
        tank.liquid_center_of_mass(time),
        expected_liquid_center_of_mass(time),
        atol=1e-4,
        rtol=1e-3,
    )

    npt.assert_allclose(
        tank.gas_center_of_mass(time),
        expected_gas_center_of_mass(time),
        atol=1e-4,
        rtol=1e-3,
    )

    npt.assert_allclose(
        tank.center_of_mass(time),
        expected_center_of_mass(time),
        atol=1e-4,
        rtol=1e-3,
    )


def test_mass_flow_rate_tank_inertia(
    example_mass_flow_rate_based_tank_seblm, lox_fluid_seblm, nitrogen_fluid_seblm
):
    """Test the inertia properties of the MassFlowRateBasedTank
    subclass of Tank.

    Parameters
    ----------
    example_mass_flow_rate_based_tank_seblm : MassFlowRateBasedTank
        The MassFlowRateBasedTank to be tested.
    lox_fluid_seblm : Fluid
        The Fluid object representing liquid oxygen.
    nitrogen_fluid_seblm : Fluid
        The Fluid object representing nitrogen gas.
    """
    # TODO: improve code context and repetition
    tank = example_mass_flow_rate_based_tank_seblm

    def expected_center_of_mass(t):
        liquid_mass = 5 + (0.1 - 0.2) * t
        gas_mass = 0.1 + (0.01 - 0.02) * t

        liquid_height = liquid_mass / lox_fluid_seblm.density / np.pi

        gas_height = gas_mass / nitrogen_fluid_seblm.density / np.pi

        return (
            liquid_mass * liquid_height / 2
            + gas_mass * (gas_height / 2 + liquid_height)
        ) / (liquid_mass + gas_mass)

    def expected_liquid_inertia(t):
        r = 1

        liquid_mass = 5 + (0.1 - 0.2) * t

        liquid_height = liquid_mass / lox_fluid_seblm.density / np.pi

        liquid_com = liquid_height / 2

        return (
            1 / 4 * liquid_mass * r**2
            + 1 / 12 * liquid_mass * liquid_height**2
            + liquid_mass * (liquid_com - expected_center_of_mass(t)) ** 2
        )

    def expected_gas_inertia(t):
        r = 1

        liquid_mass = 5 + (0.1 - 0.2) * t
        gas_mass = 0.1 + (0.01 - 0.02) * t

        liquid_height = liquid_mass / lox_fluid_seblm.density / np.pi

        gas_height = gas_mass / nitrogen_fluid_seblm.density / np.pi

        gas_com = gas_height / 2 + liquid_height

        return (
            1 / 4 * gas_mass * r**2
            + 1 / 12 * gas_mass * (gas_height - liquid_height) ** 2
            + gas_mass * (gas_com - expected_center_of_mass(t)) ** 2
        )

    time = np.linspace(0, 10, 11)

    liquid_inertia = expected_liquid_inertia(time)
    gas_inertia = expected_gas_inertia(time)

    npt.assert_allclose(
        tank.liquid_inertia(time),
        liquid_inertia,
        atol=1e-3,
        rtol=1e-2,
    )

    npt.assert_allclose(
        tank.gas_inertia(time),
        gas_inertia,
        atol=1e-3,
        rtol=1e-2,
    )

    npt.assert_allclose(
        tank.inertia(time),
        liquid_inertia + gas_inertia,
        atol=1e-3,
        rtol=1e-2,
    )


def test_mass_flow_rate_tank_exact_depletion():
    """Regression test for a tank drained to exact zero mass via a constant
    (linear) mass flow rate.

    Before the fix, floating-point roundoff caused the computed liquid mass
    to land marginally below zero (e.g. -1e-15 kg) at the instant of exact
    depletion, which incorrectly tripped the tank's underfill check and/or
    the downstream height/volume `Function.compose` domain check, raising a
    spurious ValueError even though the tank is simply empty.
    """
    liquid = Fluid(name="water", density=1000)
    gas = Fluid(name="air", density=1.225)

    geometry = CylindricalTank(radius_function=0.1, height=1.2, spherical_caps=False)

    flux_time = 5.0
    initial_liquid_mass = 32.0  # chosen to reliably reproduce the roundoff

    tank = MassFlowRateBasedTank(
        name="linear drain tank",
        geometry=geometry,
        flux_time=flux_time,
        initial_liquid_mass=initial_liquid_mass,
        initial_gas_mass=0,
        liquid_mass_flow_rate_in=0,
        # Constant drain rate: mass hits exactly 0 at t = flux_time
        liquid_mass_flow_rate_out=initial_liquid_mass / flux_time,
        gas_mass_flow_rate_in=0,
        gas_mass_flow_rate_out=0,
        liquid=liquid,
        gas=gas,
    )

    time_points = np.array([0.0, 2.5, flux_time, flux_time + 1.0, flux_time + 5.0])

    # Should not raise, and should read as ~0 (not negative) at/after depletion
    liquid_mass = tank.liquid_mass(time_points)
    npt.assert_allclose(liquid_mass[-2:], 0, atol=1e-6)
    assert np.all(liquid_mass > -1e-6)

    # Height/volume properties must also remain well-defined past depletion
    liquid_height = tank.liquid_height(time_points)
    assert np.all(np.isfinite(liquid_height))

    gas_height = tank.gas_height(time_points)
    assert np.all(np.isfinite(gas_height))


def _tank_with_error(tank_type, error):
    """Build a 1.2 m tall, 0.1 m radius tank whose input is off by ``error``.

    The error is a mass of liquid drained beyond empty (kg), a gas volume
    beyond the tank volume (m³), a liquid level above the tank top (m) or a
    liquid mass beyond a full tank (kg), depending on the tank type.
    """
    geometry = CylindricalTank(radius_function=0.1, height=1.2, spherical_caps=False)
    fluids = {
        "liquid": Fluid(name="water", density=1000),
        "gas": Fluid(name="air", density=1.225),
    }
    if tank_type == "mass_flow_rate":
        return MassFlowRateBasedTank(
            name="tank",
            geometry=geometry,
            flux_time=5.0,
            initial_liquid_mass=32.0,
            initial_gas_mass=0,
            liquid_mass_flow_rate_in=0,
            liquid_mass_flow_rate_out=(32.0 + error) / 5.0,
            gas_mass_flow_rate_in=0,
            gas_mass_flow_rate_out=0,
            **fluids,
        )
    if tank_type == "ullage":
        ullage = [[0.0, 0.0], [5.0, geometry.total_volume + error]]
        return UllageBasedTank(
            name="tank",
            geometry=geometry,
            flux_time=5.0,
            ullage=np.array(ullage),
            discretize=11,
            **fluids,
        )
    if tank_type == "level":
        level = [[0.0, geometry.top + error], [5.0, 0.0]]
        return LevelBasedTank(
            name="tank",
            geometry=geometry,
            flux_time=5.0,
            liquid_height=np.array(level),
            discretize=11,
            **fluids,
        )
    full_mass = geometry.total_volume * 1000
    return MassBasedTank(
        name="tank",
        geometry=geometry,
        flux_time=5.0,
        liquid_mass=np.array([[0.0, full_mass + error], [5.0, 0.0]]),
        gas_mass=0,
        discretize=11,
        **fluids,
    )


@pytest.mark.parametrize(
    "tank_type, error",
    [("mass_flow_rate", 5e-7), ("ullage", 5e-7), ("level", 5e-5), ("mass", 5e-4)],
)
def test_tank_accepts_the_error_its_own_checks_accept(tank_type, error):
    """An input off by less than the tank checks accept (1e-6 m³ of volume,
    1e-4 m of height) builds the tank. It used to pass those checks and then
    stop at the domain check of ``Function.compose``."""
    tank = _tank_with_error(tank_type, error)

    assert np.all(np.isfinite(tank.liquid_height.y_array))
    assert np.all(np.isfinite(tank.liquid_volume.y_array))
    assert np.all(np.isfinite(tank.gas_height.y_array))


@pytest.mark.parametrize(
    "tank_type, error",
    [("mass_flow_rate", 1e-2), ("ullage", 1e-4), ("level", 1e-3), ("mass", 1.0)],
)
def test_tank_names_itself_when_the_error_is_too_large(tank_type, error):
    """A larger error is reported as an underfilled or overfilled tank, not as
    a value outside the domain of a Function."""
    with pytest.raises(ValueError, match="underfilled|overfilled"):
        _tank_with_error(tank_type, error)


def _sampled_flow_rate_tank(flux_time=3, **flow_rates):
    """MassFlowRateBasedTank that uses the time steps of its flow rate data."""
    params = {
        "liquid_mass_flow_rate_in": 0,
        "gas_mass_flow_rate_in": 0,
        "liquid_mass_flow_rate_out": 0,
        "gas_mass_flow_rate_out": 0,
        **flow_rates,
    }
    return MassFlowRateBasedTank(
        name="Sampled Tank",
        geometry=CylindricalTank(radius=0.1, height=1.2),
        flux_time=flux_time,
        liquid=Fluid(name="LOX", density=1141),
        gas=Fluid(name="N2", density=200),
        initial_liquid_mass=20,
        initial_gas_mass=0.5,
        discretize=None,
        **params,
    )


@pytest.mark.parametrize("flow_in", [0, [(0, 0), (0.5, 0), (2, 0), (3, 0)]])
def test_mass_flow_rate_tank_without_discretization(flow_in):
    """With discretize=None the masses are the integrals of the sampled flow
    rates at their own time steps, also when other flow rates are constants."""
    # Arrange
    time = np.array([0, 0.5, 2, 3])
    liquid_out = np.array([5, 4, 3, 1])

    # Act
    tank = _sampled_flow_rate_tank(
        liquid_mass_flow_rate_in=flow_in,
        gas_mass_flow_rate_in=flow_in,
        liquid_mass_flow_rate_out=np.column_stack((time, liquid_out)),
        gas_mass_flow_rate_out=0.1,
    )

    # Assert
    drained = spi.cumulative_trapezoid(liquid_out, time, initial=0)
    npt.assert_allclose(tank.liquid_mass.x_array, time)
    npt.assert_allclose(tank.liquid_mass.y_array, 20 - drained)
    npt.assert_allclose(tank.gas_mass.y_array, 0.5 - 0.1 * time)
    npt.assert_allclose(tank.net_mass_flow_rate.y_array, -liquid_out - 0.1)
    volume = tank.geometry.volume
    for t in time:
        npt.assert_allclose(
            volume(tank.liquid_height(t)), tank.liquid_mass(t) / 1141, rtol=1e-3
        )


def test_mass_flow_rate_tank_without_discretization_needs_sampled_data():
    """discretize=None has no time steps to use if no flow rate is sampled."""
    with pytest.raises(ValueError, match="'Sampled Tank' needs at least one"):
        _sampled_flow_rate_tank(liquid_mass_flow_rate_out=5)


def test_mass_flow_rate_tank_without_discretization_between_data_points():
    """Few and uneven data points must not make the masses overshoot."""
    tank = _sampled_flow_rate_tank(
        flux_time=5.1,
        liquid_mass_flow_rate_out=[(0, 0), (0.1, 3), (5, 3), (5.1, 0)],
    )

    assert tank.liquid_mass(4) == pytest.approx(20 - 0.15 - 3.9 * 3)


@pytest.mark.parametrize("data", [[(0, 0.5), (1, 0)], [(1, 0.5), (3, 0)]])
def test_mass_flow_rate_tank_without_discretization_needs_the_flux_time(data):
    """Data that ends early or starts late would silently stop the flow."""
    with pytest.raises(ValueError, match="'Sampled Tank' goes from"):
        _sampled_flow_rate_tank(
            liquid_mass_flow_rate_in=data, liquid_mass_flow_rate_out=2
        )


def test_mass_flow_rate_tank_without_discretization_stops_at_the_flux_time():
    """Data outside of the flux time is not integrated."""
    tank = _sampled_flow_rate_tank(
        liquid_mass_flow_rate_out=[(-1, 2), (2, 2), (6, 6)],
        gas_mass_flow_rate_out=0.1,
    )

    assert tank.liquid_mass(0) == pytest.approx(20)
    assert tank.liquid_mass(3) == pytest.approx(20 - 4 - 2.5)
    assert tank.liquid_mass(5) == pytest.approx(20 - 4 - 2.5)
    assert tank.gas_mass(5) == pytest.approx(0.2)
    assert tank.net_mass_flow_rate(3) == pytest.approx(-3.1)
    assert tank.net_mass_flow_rate(5) == 0


def test_mass_flow_rate_tank_without_discretization_different_time_steps():
    """Flow rates with different time steps are combined on all of them."""
    tank = _sampled_flow_rate_tank(
        liquid_mass_flow_rate_in=[(0, 0), (3, 3)],
        liquid_mass_flow_rate_out=[(0, 5), (1, 3), (2, 3), (3, 1)],
    )

    npt.assert_allclose(tank.liquid_mass.x_array, [0, 1, 2, 3])
    npt.assert_allclose(tank.liquid_mass.y_array, [20, 16.5, 15, 15.5])


@pytest.mark.parametrize("step_end", [1, 1 + 1e-13])
def test_mass_flow_rate_tank_without_discretization_step(step_end):
    """A repeated time stamp is a step in the flow rate."""
    tank = _sampled_flow_rate_tank(
        liquid_mass_flow_rate_out=[(0, 0), (1, 0), (step_end, 3), (3, 3)],
        gas_mass_flow_rate_out=[(0, 0.1), (3, 0.1)],
    )

    npt.assert_allclose(tank.liquid_mass.x_array, [0, 1, 3])
    npt.assert_allclose(tank.liquid_mass.y_array, [20, 20, 14])
    npt.assert_allclose(tank.gas_mass.y_array, [0.5, 0.4, 0.2])
    assert tank.net_mass_flow_rate(0.5) == pytest.approx(-0.1)
    assert tank.net_mass_flow_rate(1.5) == pytest.approx(-3.1)


def test_mass_flow_rate_tank_without_discretization_callable():
    """Coarse data in one flow rate does not make a callable one coarse."""
    tank = _sampled_flow_rate_tank(
        liquid_mass_flow_rate_in=[(0, 0), (3, 0)],
        liquid_mass_flow_rate_out=lambda t: 5 * np.exp(-t),
    )

    assert tank.liquid_mass(3) == pytest.approx(20 - 5 * (1 - np.exp(-3)), abs=1e-3)


@pytest.mark.parametrize(
    "attribute, gas_flow_out",
    [
        ("liquid_center_of_mass", 0),
        ("gas_center_of_mass", 1e-4),
        # Leaves 5e-6 kg of gas: the total mass is clamped, the gas volume is not
        ("center_of_mass", 0.995e-4),
    ],
)
def test_tank_center_of_mass_source_matches_clamped_values(attribute, gas_flow_out):
    """The clamped centers of mass of a drained tank must be stored in the
    Function source, not only in its evaluation, so that serialization and
    Functions rebuilt from the source give the same values."""
    tank = MassFlowRateBasedTank(
        name="draining tank",
        geometry=CylindricalTank(0.1, 1 / np.pi),
        flux_time=(0, 10),
        initial_liquid_mass=9,
        initial_gas_mass=0.001,
        liquid=Fluid("water", 1000),
        gas=Fluid("air", 1),
        liquid_mass_flow_rate_in=0,
        liquid_mass_flow_rate_out=0.9,
        gas_mass_flow_rate_in=0,
        gas_mass_flow_rate_out=gas_flow_out,
    )
    center_of_mass = getattr(tank, attribute)

    assert center_of_mass.source[-1, 1] == pytest.approx(center_of_mass(10))
    npt.assert_allclose(
        center_of_mass.source[:, 1], center_of_mass(center_of_mass.source[:, 0])
    )


@pytest.mark.parametrize(
    "attribute", ["liquid_center_of_mass", "gas_center_of_mass", "center_of_mass"]
)
def test_tank_center_of_mass_without_discretization_stays_in_tank(attribute):
    """With discretize=None the centers of mass use the few, uneven time steps
    of the flow data, so they are interpolated linearly: a spline would go
    far below the tank bottom between them."""
    tank = MassFlowRateBasedTank(
        name="sparse tank",
        geometry=CylindricalTank(0.1, 1 / np.pi),
        flux_time=(0, 10),
        initial_liquid_mass=9,
        initial_gas_mass=0.001,
        liquid=Fluid("water", 1000),
        gas=Fluid("air", 1),
        liquid_mass_flow_rate_in=0,
        liquid_mass_flow_rate_out=[(0, 0), (0.1, 1), (9, 1), (9.1, 0), (10, 0)],
        gas_mass_flow_rate_in=0,
        gas_mass_flow_rate_out=0,
        discretize=None,
    )
    center_of_mass = getattr(tank, attribute)
    values = center_of_mass(np.linspace(0, 10, 10001))

    assert min(values) >= tank.geometry.bottom - 1e-12
    assert max(values) <= tank.geometry.top + 1e-12


@pytest.mark.parametrize("discretize", [None, 50])
def test_level_based_tank_keeps_final_state_after_flux_time(discretize):
    """LevelBasedTank keeps its initial/final volume and mass outside flux_time
    instead of inheriting extrapolation='zero' from TankGeometry.volume."""
    tank = LevelBasedTank(
        name="level based",
        geometry=CylindricalTank(radius_function=0.06, height=0.8),
        flux_time=3.9,
        liquid=Fluid("liquid", 1100),
        gas=Fluid("gas", 2.0),
        liquid_height=[(0, 0.24), (2, -0.04), (3.9, -0.38)],
        discretize=discretize,
    )

    assert tank.liquid_volume.get_extrapolation_method() == "constant"
    for attr in ("liquid_volume", "liquid_mass", "fluid_mass", "fluid_volume"):
        func = getattr(tank, attr)
        assert func(-1.0) == pytest.approx(func(0.0))
        assert func(3.91) == pytest.approx(func(3.9))
        assert func(10.0) == pytest.approx(func(3.9))
    assert tank.fluid_volume(10.0) == pytest.approx(tank.geometry.total_volume)
    assert tank.net_mass_flow_rate(-1.0) == 0.0
    assert tank.net_mass_flow_rate(3.91) == 0.0
    assert tank.net_mass_flow_rate(10.0) == 0.0


@pytest.mark.parametrize("tank_type", ["ullage", "level", "mass"])
def test_tank_net_mass_flow_rate_zero_outside_flux_time(tank_type):
    """UllageBasedTank, LevelBasedTank, and MassBasedTank report zero net mass
    flow rate before and after flux_time instead of extrapolating a constant
    derivative."""
    tank = _tank_with_error(tank_type, 0.0)
    assert tank.net_mass_flow_rate(-1.0) == 0.0
    assert tank.net_mass_flow_rate(5.01) == 0.0
    assert tank.net_mass_flow_rate(10.0) == 0.0


def test_level_based_tank_without_discretization_stays_in_tank():
    """With discretize=None and unevenly spaced liquid levels, liquid_volume
    and gas_volume stay within [0, total_volume] instead of overshooting via
    spline interpolation."""
    geometry = CylindricalTank(radius_function=0.06, height=0.8)
    tank = LevelBasedTank(
        name="sparse level tank",
        geometry=geometry,
        flux_time=5.0,
        liquid=Fluid("liquid", 1100),
        gas=Fluid("gas", 2.0),
        liquid_height=[(0, 0.38), (1, 0.37), (1.2, -0.37), (5, -0.38)],
        discretize=None,
    )
    times = np.linspace(0.0, 5.0, 5001)
    liquid_vol = tank.liquid_volume(times)
    gas_vol = tank.gas_volume(times)
    assert np.min(liquid_vol) >= -1e-12
    assert np.max(liquid_vol) <= geometry.total_volume + 1e-12
    assert np.min(gas_vol) >= -1e-12
    assert np.max(gas_vol) <= geometry.total_volume + 1e-12
