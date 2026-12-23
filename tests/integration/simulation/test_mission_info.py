import matplotlib.pyplot as plt

from rocketpy import Rocket
from rocketpy.motors.point_mass_motor import PointMassMotor
from rocketpy.rocket.multistage import MultiStageRocket, Stage, after_burnout
from rocketpy.simulation.mission import Mission


def _stage_rocket(radius, mass, position, thrust):
    """A stage with its structure and motor at ``position``."""
    rocket = Rocket(
        radius=radius,
        mass=mass,
        inertia=(mass / 10, mass / 10, mass / 1000),
        power_off_drag=0.5,
        power_on_drag=0.6,
        center_of_mass_without_motor=position,
    )
    rocket.add_motor(
        PointMassMotor(
            thrust_source=thrust,
            dry_mass=mass / 10,
            propellant_initial_mass=mass / 5,
            burn_time=1.0,
        ),
        position=position,
    )
    return rocket


def test_mission_info_prints_the_summary_and_all_info_adds_every_plot(
    example_plain_env, capsys
):
    # info() and all_info() follow Flight's: info() prints, all_info() also
    # draws each of the mission's four plots.
    vehicle = MultiStageRocket(
        stages=[
            Stage(
                "booster",
                _stage_rocket(0.1, 10.0, 0.0, thrust=400),
                separation=after_burnout(0.5),
            ),
            Stage("sustainer", _stage_rocket(0.08, 5.0, 2.0, thrust=200)),
        ]
    )
    mission = Mission(
        vehicle, example_plain_env, rail_length=1.0, inclination=90, heading=0
    )
    mission.prints.all()
    summary = capsys.readouterr().out

    mission.info()
    assert capsys.readouterr().out == summary

    plt.close("all")
    mission.all_info()
    assert capsys.readouterr().out.startswith(summary)
    assert len(plt.get_fignums()) == 4
    plt.close("all")
