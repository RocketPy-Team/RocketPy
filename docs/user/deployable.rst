.. _deployable_payload:

Deployable Payload
==================

A rocket can carry payloads that leave it during the flight. Each payload is
described by a :class:`rocketpy.Rocket` of its own and put aboard with a
:class:`rocketpy.rocket.multistage.Deployable`, which says when it is ejected. A
:class:`rocketpy.simulation.mission.Mission` flies the rocket, ejects the
payload and flies both to the ground.

.. jupyter-execute::

    from rocketpy import Environment, Event, Rocket, SolidMotor
    from rocketpy.rocket.multistage import Deployable
    from rocketpy.simulation.mission import Mission

The Launch Site and the Motor
-----------------------------

The launch site is 1400 m above sea level, with a wind that grows with altitude.

.. jupyter-execute::

    env = Environment(latitude=32.990254, longitude=-106.974998, elevation=1400)
    env.set_atmospheric_model(
        type="custom_atmosphere",
        wind_u=[(0, 2.0), (3000, 6.0), (10000, 12.0)],
        wind_v=[(0, -1.0), (3000, -3.0), (10000, -5.0)],
    )

    motor = SolidMotor(
        thrust_source="../data/motors/cesaroni/Cesaroni_M1670.eng",
        dry_mass=1.815,
        dry_inertia=(0.125, 0.125, 0.002),
        nozzle_radius=33 / 1000,
        grain_number=5,
        grain_density=1815,
        grain_outer_radius=33 / 1000,
        grain_initial_inner_radius=15 / 1000,
        grain_initial_height=120 / 1000,
        grain_separation=5 / 1000,
        grains_center_of_mass_position=0.397,
        center_of_dry_mass_position=0.317,
        nozzle_position=0,
        burn_time=3.9,
        throat_radius=11 / 1000,
        coordinate_system_orientation="nozzle_to_combustion_chamber",
    )

.. seealso::

    See :ref:`First Simulation <firstsimulation>` for more details on how to
    build a rocket and its motor.

The Rocket
----------

The rocket is defined without the payload. Its ``mass`` is the 14.426 kg of the
loaded rocket without its motor, less the 4.5 kg of the payload.

.. jupyter-execute::

    payload_mass = 4.5

    rocket = Rocket(
        radius=127 / 2000,
        mass=14.426 - payload_mass,
        inertia=(6.321, 6.321, 0.034),
        power_off_drag="../data/rockets/calisto/powerOffDragCurve.csv",
        power_on_drag="../data/rockets/calisto/powerOnDragCurve.csv",
        center_of_mass_without_motor=0,
        coordinate_system_orientation="tail_to_nose",
    )
    rocket.add_motor(motor, position=-1.255)
    rocket.set_rail_buttons(
        upper_button_position=0.0818,
        lower_button_position=-0.618,
        angular_position=45,
    )
    rocket.add_nose(length=0.55829, kind="von karman", position=1.278)
    rocket.add_trapezoidal_fins(
        n=4,
        root_chord=0.120,
        tip_chord=0.060,
        span=0.110,
        position=-1.04956,
        cant_angle=0.5,
    )
    rocket.add_tail(
        top_radius=0.0635, bottom_radius=0.0435, length=0.060, position=-1.194656
    )
    rocket.add_parachute("Main", cd_s=7.2, trigger=800, sampling_rate=105, lag=1.5)
    rocket.add_parachute(
        "Drogue", cd_s=0.72, trigger="apogee", sampling_rate=105, lag=1.5
    )

The Payload
-----------

The payload's ``Rocket`` has no motor and no fins. It has a drag coefficient and
two parachutes, which it uses once it flies alone. It is lighter than the rocket
and its drogue is larger, so it falls slower and the wind carries it further.

.. jupyter-execute::

    payload_rocket = Rocket(
        radius=127 / 2000,
        mass=payload_mass,
        inertia=(0.1, 0.1, 0.001),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0,
    )
    payload_rocket.add_parachute(
        "Drogue", cd_s=1.0, trigger="apogee", sampling_rate=105, lag=1.5
    )
    payload_rocket.add_parachute(
        "Main", cd_s=4.0, trigger=500, sampling_rate=105, lag=1.5
    )

A ``Deployable`` names the payload and gives the :class:`rocketpy.Event` that
ejects it. ``Event.at_apogee()`` ejects it at the highest point of the flight.
Any other Event works, see :ref:`readymadeevents`.

``add_deployable`` puts the payload aboard. ``position`` is where the origin of
the payload's coordinate system sits in the rocket's, in meters, as for a motor.
From then on the rocket counts the payload's mass and inertia.

.. jupyter-execute::

    payload = Deployable(
        name="payload", rocket=payload_rocket, ejection=Event.at_apogee()
    )
    rocket.add_deployable(payload, position=0.5)

    payload.info()

.. jupyter-execute::

    print(f"Rocket mass with the payload, without motor: {rocket.mass:.3f} kg")
    print(f"Static margin at ignition: {rocket.static_margin(0):.2f} c")

.. note::

    ``ejection_delta_v`` on the ``Deployable`` is the speed, in m/s, that the
    ejection adds between the payload and the rocket. A positive value pushes
    the payload toward the nose. The default is 0.

The Mission
-----------

``Mission`` takes the launch arguments of a :class:`rocketpy.Flight`. It flies
the rocket with the payload aboard, ejects the payload when its Event fires, and
then flies the rocket and the payload each to the ground.

.. jupyter-execute::

    mission = Mission(
        vehicle=rocket,
        environment=env,
        rail_length=5.2,
        inclination=85,
        heading=25,
    )

    mission.info()

.. note::

    A ``Flight`` of this same ``Rocket`` keeps the payload aboard for the whole
    flight. Only a ``Mission`` ejects it.

Reading the Results
-------------------

``mission.summary`` holds single values for the rocket and for the payload, by
name. The rocket of a ``Mission`` given a single ``Rocket`` is named
``"rocket"``.

.. jupyter-execute::

    for name in ("rocket", "payload"):
        values = mission.summary[name]
        print(
            f"{name}: landed at {values['t_final']:.0f} s, "
            f"{values['x_impact']:.0f} m East and {values['y_impact']:.0f} m North, "
            f"at {values['impact_velocity']:.2f} m/s"
        )

    print(f"Payload ejected at {mission.summary['payload']['ejection_time']:.2f} s")

Each part of the mission is an ordinary ``Flight``. ``mission.flights_of`` gives
the Flights the rocket or the payload flew in, in time order, so the last one is
the Flight in which it landed.

.. jupyter-execute::

    payload_flight = mission.flights_of("payload")[-1]

    print(f"Flight: {payload_flight.name}")
    print(f"Parachutes: {[p.name for _, p in payload_flight.parachute_events]}")

Plots
-----

``mission.plots`` draws the Flights of the mission together. The rocket keeps
one color from liftoff to landing, and the payload starts a curve of another
color where it is ejected.

.. jupyter-execute::

    mission.plots.trajectories_3d()

.. jupyter-execute::

    mission.plots.positions()

.. jupyter-execute::

    mission.plots.velocities()

``mission.compare()`` gives every other comparison plot, see
:doc:`compare_flights`.

.. jupyter-execute::

    mission.compare().accelerations()

.. jupyter-execute::

    mission.compare().aerodynamic_forces()

.. seealso::

    :ref:`multistage` shows payloads aboard the stages of a multistage rocket,
    and everything else a ``Mission`` gives.
