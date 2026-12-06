import numpy as np
import pytest

from rocketpy import GenericMotor, Rocket
from rocketpy.rocket.multistage import MultiStageRocket, Stage, at_apogee
from rocketpy.simulation.mission import Mission

_PAYLOAD_INERTIA = (0.01, 0.01, 0.002)


@pytest.fixture
def carrier_and_payload():
    """Build two bodies with independent parachutes and a short carrier burn."""
    carrier = Rocket(
        radius=0.06,
        mass=3.0,
        inertia=(0.8, 0.8, 0.02),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0,
    )
    carrier.add_motor(
        GenericMotor(
            thrust_source=240,
            burn_time=1,
            chamber_radius=0.03,
            chamber_height=0.24,
            chamber_position=0,
            propellant_initial_mass=0.5,
            nozzle_radius=0.03,
            nozzle_position=-0.12,
            dry_mass=0.5,
            dry_inertia=(0.01, 0.01, 0.001),
            reference_pressure=101325,
        ),
        position=-0.3,
    )
    carrier.set_rail_buttons(upper_button_position=0.2, lower_button_position=-0.2)
    carrier.add_trapezoidal_fins(
        n=4, root_chord=0.1, tip_chord=0.05, span=0.04, position=-0.5
    )
    carrier.add_parachute("main", cd_s=0.8, trigger="apogee", lag=0.2)

    payload = Rocket(
        radius=0.04,
        mass=0.75,
        inertia=_PAYLOAD_INERTIA,
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0,
    )
    payload.add_parachute("main", cd_s=0.4, trigger="apogee", lag=0.2)
    return carrier, payload


@pytest.mark.parametrize("wind_east", [6, -6], ids=["eastbound", "westbound"])
def test_deployable_mission_recovers_both_bodies_downwind(
    example_plain_env, carrier_and_payload, wind_east
):
    """Both bodies drift with the wind and land at parachute descent speeds."""
    carrier, payload = carrier_and_payload
    example_plain_env.set_atmospheric_model(
        type="custom_atmosphere", wind_u=wind_east, wind_v=0
    )
    vehicle = MultiStageRocket([Stage("carrier", carrier)])
    vehicle.add_deployable(
        name="payload",
        mass=payload.mass,
        inertia=_PAYLOAD_INERTIA,
        position=0.6,
        free_rocket=payload,
        ejection=at_apogee(),
    )

    mission = Mission(
        vehicle, example_plain_env, rail_length=1.5, inclination=90, max_time=40
    )

    ascent, carrier_descent = mission.flights["carrier"]
    payload_ascent, payload_descent = mission.flights["payload"]
    assert payload_ascent is ascent
    assert len(mission.all_flights) == 3
    events = {event: time for time, event in mission.timeline}
    np.testing.assert_allclose(
        [events["ejection:payload"], ascent.t_final],
        ascent.apogee_time,
        rtol=0,
        atol=1e-6,
    )

    descents = (carrier_descent, payload_descent)
    assert all(len(flight.impact_state) > 1 for flight in descents)
    touchdown_times = [flight.t_final for flight in descents]
    touchdown_speeds = [-flight.impact_velocity for flight in descents]
    drift = np.array(
        [
            flight.impact_state[:2] - np.asarray(flight.solution[0][1:3])
            for flight in descents
        ]
    )

    # Near sea level, sqrt(2*m*g/(rho*CdS)) gives 8.4 and 5.5 m/s.
    # A roughly 110 m descent after a 5 s ascent gives touchdown near 18 and 25 s.
    np.testing.assert_allclose(touchdown_speeds, [8.4, 5.5], rtol=0.1)
    np.testing.assert_allclose(touchdown_times, [18, 25], rtol=0, atol=4)
    np.testing.assert_array_less(0, np.sign(wind_east) * drift[:, 0])
    np.testing.assert_allclose(drift[:, 1], 0, atol=0.2)
