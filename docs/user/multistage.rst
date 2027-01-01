.. _multistage:

Multistage Rockets
==================

RocketPy simulates rockets with several stages, with or without payloads. Three
classes do it.

- Each stage is a :class:`rocketpy.Rocket`, built as for a single-stage rocket.
- A :class:`rocketpy.rocket.multistage.MultiStageRocket` is the vehicle, which
  is the stages from the bottom to the top.
- A :class:`rocketpy.simulation.mission.Mission` simulates the flight of the
  vehicle, and of every stage and payload after it leaves the vehicle.

This page builds and flies a rocket with two stages and one payload. It is
127 mm in diameter and 3.5 m long.

.. list-table::
   :header-rows: 1

   * - Part
     - Description
     - Motor
     - Parachutes
   * - First stage, ``booster``
     - 1.5 m, with fins and a tail
     - Cesaroni M1670
     - one, at its apogee
   * - Second stage, ``sustainer``
     - 1.9 m, with a nose cone and fins
     - Cesaroni L1350
     - a drogue at apogee and a main at 450 m
   * - Payload
     - 1.5 kg, inside the second stage
     - none
     - one, at 600 m

The flight goes as follows.

1. The first stage ignites on the rail.
2. It separates 1 s after its motor burns out.
3. The second stage ignites 1.5 s after the separation.
4. The payload is ejected at the apogee of the second stage.
5. The two stages and the payload each land under their own parachutes.

.. jupyter-execute::

    from rocketpy import Environment, Event, Rocket, SolidMotor
    from rocketpy.rocket.multistage import Deployable, MultiStageRocket, Stage
    from rocketpy.simulation.mission import Mission

Environment
-----------

The whole mission uses one :class:`rocketpy.Environment`. This one is 1400 m
above sea level, with a wind that grows with altitude.

.. jupyter-execute::

    env = Environment(latitude=32.990254, longitude=-106.974998, elevation=1400)
    env.set_atmospheric_model(
        type="custom_atmosphere",
        wind_u=[(0, 2.0), (3000, 6.0), (10000, 12.0)],
        wind_v=[(0, -1.0), (3000, -3.0), (10000, -5.0)],
    )

Motors
------

Each stage has its own motor, defined as for a single-stage rocket.

.. jupyter-execute::

    booster_motor = SolidMotor(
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

    sustainer_motor = SolidMotor(
        thrust_source="../data/motors/cesaroni/Cesaroni_4263L1350-P.eng",
        dry_mass=1.546,
        dry_inertia=(0.06, 0.06, 0.001),
        nozzle_radius=30 / 1000,
        grain_number=3,
        grain_density=1815,
        grain_outer_radius=33 / 1000,
        grain_initial_inner_radius=15 / 1000,
        grain_initial_height=137 / 1000,
        grain_separation=5 / 1000,
        grains_center_of_mass_position=0.25,
        center_of_dry_mass_position=0.22,
        nozzle_position=0,
        throat_radius=11 / 1000,
        coordinate_system_orientation="nozzle_to_combustion_chamber",
    )

The Rocket of Each Stage
------------------------

Each stage is a ``Rocket`` with its own coordinate system. Here both use
``tail_to_nose``, with the origin at the bottom of the stage.

The first stage has fins and a tail. It has no nose cone, since the second stage
sits on top of it.

.. jupyter-execute::
    :hide-output:

    radius = 127 / 2000

    booster_rocket = Rocket(
        radius=radius,
        mass=5.5,
        inertia=(1.0, 1.0, 0.022),
        power_off_drag=0.45,
        power_on_drag=0.35,
        center_of_mass_without_motor=0.65,
        coordinate_system_orientation="tail_to_nose",
    )
    booster_rocket.add_motor(booster_motor, position=0.0)
    booster_rocket.add_tail(
        top_radius=radius, bottom_radius=0.0435, length=0.06, position=0.06
    )
    booster_rocket.add_trapezoidal_fins(
        n=4, root_chord=0.20, tip_chord=0.08, span=0.14, position=0.28
    )
    booster_rocket.set_rail_buttons(
        upper_button_position=1.1, lower_button_position=0.15
    )
    booster_rocket.add_parachute("booster_chute", cd_s=2.2, trigger="apogee", lag=1.0)

The second stage has the nose cone, smaller fins and two parachutes.

.. jupyter-execute::
    :hide-output:

    sustainer_rocket = Rocket(
        radius=radius,
        mass=5.0,
        inertia=(1.4, 1.4, 0.02),
        power_off_drag="../data/rockets/calisto/powerOffDragCurve.csv",
        power_on_drag="../data/rockets/calisto/powerOnDragCurve.csv",
        center_of_mass_without_motor=0.95,
        coordinate_system_orientation="tail_to_nose",
    )
    sustainer_rocket.add_motor(sustainer_motor, position=0.0)
    sustainer_rocket.add_nose(length=0.55, kind="vonKarman", position=1.9)
    sustainer_rocket.add_trapezoidal_fins(
        n=4, root_chord=0.14, tip_chord=0.06, span=0.10, position=0.14
    )
    sustainer_rocket.add_parachute(
        "sustainer_drogue", cd_s=1.0, trigger="apogee", lag=1.5
    )
    sustainer_rocket.add_parachute("sustainer_main", cd_s=10.0, trigger=450)

.. note::

    The parachutes of a stage can only open after the stage has separated from
    the others. On the rail, the vehicle uses the rail buttons of its lowest
    stage that has any.

Payload
-------

A payload is also a ``Rocket``, with or without a motor. Inside a stage, it adds
its mass and inertia to that stage. After its ejection, it flies as that
``Rocket``, with its own drag and parachutes.

A :class:`rocketpy.rocket.multistage.Deployable` gives the payload a name and
says when it is ejected.

- ``ejection`` is the :class:`rocketpy.Event` that ejects the payload.
- ``ejection_delta_v`` is the speed, in m/s, that the ejection adds between the
  payload and the stage. A positive value pushes the payload toward the nose.

``add_deployable`` puts the payload in a stage. Its ``position`` is given in the
coordinate system of that stage, as the position of a motor is.

.. jupyter-execute::

    payload_rocket = Rocket(
        radius=0.05,
        mass=1.5,
        inertia=(0.012, 0.012, 0.002),
        power_off_drag=0.6,
        power_on_drag=0.6,
        center_of_mass_without_motor=0.0,
    )
    payload_rocket.add_parachute("payload_chute", cd_s=2.5, trigger=600, lag=0.5)

    payload = Deployable(
        name="payload",
        rocket=payload_rocket,
        ejection=Event.at_apogee(),
        ejection_delta_v=1.0,
    )
    sustainer_rocket.add_deployable(payload, position=1.15)

.. seealso::

    A single rocket that ejects a payload needs no stages. See
    :ref:`deployable_payload`.

.. _stagingevents:

Stages
------

A :class:`rocketpy.rocket.multistage.Stage` takes the ``Rocket`` of a stage and
says where it sits in the vehicle, when it separates and when it ignites.

- ``name`` identifies the stage in the results.
- ``position`` is where the origin of the stage's coordinate system sits in the
  vehicle, in meters. The first stage keeps the default 0, so the vehicle's
  coordinate system is that of the first stage. The second stage sits 1.6 m
  above, which is the 1.5 m first stage and a 0.1 m coupler.
- ``separation`` is the :class:`rocketpy.Event` that separates this stage from
  the stages above it. ``Event.after_burnout(1.0)`` fires 1 s after the motor of
  this stage burns out. The top stage needs none.
- ``separation_delta_v`` is the speed, in m/s, that the separation adds between
  the two parts. Momentum is conserved, so the lighter part gets the larger
  share.
- ``ignition_delay`` is the time, in seconds, between the separation of the
  stage below and the ignition of this stage. The default is 0.
- ``ignition`` is a :class:`rocketpy.Event` that ignites this stage, used in
  place of ``ignition_delay``. Until it fires, the stage flies with no thrust.

The first stage ignites at liftoff, so it takes neither ``ignition`` nor
``ignition_delay``.

.. jupyter-execute::

    booster_stage = Stage(
        name="booster",
        rocket=booster_rocket,
        separation=Event.after_burnout(1.0),
        separation_delta_v=0.5,
    )
    sustainer_stage = Stage(
        name="sustainer", rocket=sustainer_rocket, position=1.6, ignition_delay=1.5
    )

    sustainer_stage.info()

``separation``, ``ignition`` and ``ejection`` take any :class:`rocketpy.Event`.
The ready-made ones are listed in :ref:`readymadeevents`.

- ``Event.after_burnout(delay)`` given as a ``separation`` counts from the
  burnout of the motor of that stage. Given as an ``ignition`` or an
  ``ejection``, it counts from the burnout of the motor that is burning, or of
  the last one that burned.
- For a controller or a parachute of a stage, ``"burnout"`` and
  ``Event.after_burnout`` also mean the burnout of the motor of that stage.
- A stage or payload whose Event never fires stays attached. ``Mission`` warns
  and names the Event.

Vehicle
-------

``MultiStageRocket`` takes the stages from the bottom to the top. The payloads
are the ones added to the Rockets of the stages.

.. jupyter-execute::

    vehicle = MultiStageRocket(
        stages=[booster_stage, sustainer_stage], name="Two-stage rocket"
    )

    vehicle.draw()

Aerodynamics
^^^^^^^^^^^^

A configuration is a set of stages that fly together. This vehicle flies in
three configurations, which are both stages together, the second stage alone
and the first stage alone.

By default, a stage alone flies with the aerodynamics of its own ``Rocket``.
Stages together fly with the aerodynamic surfaces of all of them and the sum of
their drag.

``set_aerodynamics`` replaces the drag of one configuration. Here the two stages
together get a drag coefficient measured on the whole vehicle. The first stage
alone gets a higher drag, since it flies with an open top. The drag can be
anything a ``Rocket`` accepts, which is a number, a file or a function of the
Mach number.

.. jupyter-execute::

    vehicle.set_aerodynamics(
        "booster", "sustainer", power_off_drag=0.45, power_on_drag=0.40
    )
    vehicle.set_aerodynamics("booster", power_off_drag=0.85, power_on_drag=0.75)

    vehicle.info()

Checking a Configuration
^^^^^^^^^^^^^^^^^^^^^^^^

``configuration`` returns the ``Rocket`` of a configuration, with the payloads
its stages carry. It is a normal ``Rocket``, so it can be checked as a
single-stage rocket is. Here are the mass and the static margin of the whole
vehicle.

.. jupyter-execute::

    whole_vehicle = vehicle.configuration("booster", "sustainer")
    burn_out_time = whole_vehicle.motor.burn_out_time

    print(f"Mass at liftoff: {whole_vehicle.total_mass(0):.2f} kg")
    print(f"Static margin at ignition: {whole_vehicle.static_margin(0):.2f} c")
    print(
        f"Static margin at burnout: {whole_vehicle.static_margin(burn_out_time):.2f} c"
    )

Mission
-------

``Mission`` takes the vehicle and the launch arguments of a
:class:`rocketpy.Flight`. The simulation runs when the ``Mission`` is created.
``max_time`` is the time, in seconds after liftoff, at which the simulation
stops for everything that is still flying.

.. jupyter-execute::

    mission = Mission(
        vehicle=vehicle,
        environment=env,
        rail_length=5.2,
        inclination=85,
        heading=45,
        max_time=900,
    )

Results
-------

``info()`` prints the events of the mission in time order, the Flights that were
simulated, and a table of values for each stage and payload. ``all_info()`` also
shows the main plots.

.. jupyter-execute::

    mission.info()

Timeline
^^^^^^^^

``mission.timeline`` lists every event as ``(time, name)``, sorted by time.

.. list-table::
   :header-rows: 1

   * - Name
     - Event
   * - ``"liftoff"``, ``"rail_departure"``
     - the vehicle starts to move, and leaves the rail
   * - ``"ignition:<name>"``, ``"burnout:<name>"``
     - the motor of a stage or payload ignites, and burns out
   * - ``"separation:<stage>"``
     - a stage separates from the stages above it
   * - ``"ejection:<payload>"``
     - a payload is ejected
   * - ``"apogee:<flight>"``
     - a Flight reaches its apogee. It is named after the Flight
   * - ``"parachute:<parachute>:<name>"``
     - the trigger of a parachute of a stage or payload fires. The parachute is
       fully open its ``lag`` later
   * - ``"impact:<name>"``
     - a stage or payload lands
   * - ``"end:<name>"``
     - a stage or payload is still in the air at ``max_time``

.. jupyter-execute::

    for time, name in mission.timeline:
        if name.startswith(("separation", "ignition", "ejection")):
            print(f"{time:7.2f} s  {name}")

Values for Each Stage and Payload
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``mission.summary`` gives single values for each stage and payload, by name.

.. jupyter-execute::

    for name, values in mission.summary.items():
        print(
            f"{name}: apogee {values['apogee_agl']:.0f} m above ground, "
            f"Mach {values['max_mach_number']:.2f}, "
            f"landed at {values['t_final']:.0f} s with "
            f"{values['impact_velocity']:.1f} m/s"
        )

.. list-table::
   :header-rows: 1

   * - Value
     - Meaning
   * - ``apogee_agl``, ``apogee_time``
     - the highest altitude it reached, in meters above ground level, and when
   * - ``max_speed``, ``max_mach_number``, ``max_dynamic_pressure``,
       ``max_acceleration``
     - the largest value it reached during the mission
   * - ``t_final``
     - when it landed, or ``max_time`` if it was still in the air
   * - ``x_impact``, ``y_impact``, ``impact_velocity``
     - where it landed, in meters East and North of the launch point, and its
       vertical speed there
   * - ``ignition_time``, ``burn_out_time``
     - when its motor ignited and burned out
   * - ``separation_time`` or ``ejection_time``
     - when a stage separated, or when a payload was ejected

A value that does not exist is ``nan``. That is the time of an event that never
happened, and the landing values of what was still in the air at ``max_time``.

Flights
^^^^^^^

Every time the vehicle splits, each part continues in a new ``Flight``. These
are normal ``Flight`` objects, so everything a ``Flight`` gives is available.
Each is named after the stages and payloads in it, joined by ``+``.

``mission.flights`` holds them all. ``mission.flights_of`` gives the Flights
that a stage or payload took part in, in time order.

.. jupyter-execute::

    for flight in mission.flights_of("sustainer"):
        print(f"{flight.name}: {flight.t_initial:.2f} s to {flight.t_final:.2f} s")

The last Flight of a stage is the one in which it lands.

.. jupyter-execute::

    booster_alone = mission.flights_of("booster")[-1]

    print(f"Parachutes: {[p.name for _, p in booster_alone.parachute_events]}")
    print(f"Landing speed: {booster_alone.impact_velocity:.2f} m/s")

Plots
^^^^^

``mission.plots`` draws all the Flights of the mission together. Each stage and
payload has one color. A stage keeps its color from liftoff to landing, and what
separates from it starts a curve of another color. The trajectory and the
altitude plots mark the events of the timeline.

.. jupyter-execute::

    mission.plots.trajectory_events()

.. jupyter-execute::

    mission.plots.timeline()

The plots over time are ``positions``, ``velocities``, ``accelerations``,
``stability_margin``, ``angles_of_attack``, ``aerodynamic_forces`` and
``fluid_mechanics``. The stability margin, the angle of attack and the
aerodynamic forces are shown up to the last apogee of the mission. Give
``x_lim=None`` to see the whole mission.

.. jupyter-execute::

    mission.plots.stability_margin()

``mission.plots.trajectories_3d()`` draws the trajectories without the events,
and ``mission.plots.all()`` draws every plot above.

``mission.compare()`` gives every other comparison plot (see
:doc:`compare_flights`). With names, it compares only the Flights of those
stages and payloads.

.. jupyter-execute::

    mission.compare("sustainer").angles_of_attack(x_lim=[0, 30])

Plotting Only the Ascent
^^^^^^^^^^^^^^^^^^^^^^^^

The descents under parachute take minutes, so the events of the ascent are
close together at the left of ``mission.plots.timeline()``. A mission with a
small ``max_time`` shows the ascent alone.

.. jupyter-execute::

    ascent = Mission(
        vehicle=vehicle,
        environment=env,
        rail_length=5.2,
        inclination=85,
        heading=45,
        max_time=40,
    )

    ascent.plots.timeline()

More Than Two Stages
--------------------

A vehicle takes any number of stages. Every stage but the top one needs a
``separation``. The ``position`` of every stage is given in the coordinate
system of the vehicle.

.. code-block:: python

    booster_stage = Stage(
        "booster", booster_rocket, separation=Event.after_burnout(1.0)
    )
    sustainer_stage = Stage(
        "sustainer",
        sustainer_rocket,
        position=1.6,
        ignition_delay=1.0,
        separation=Event.after_burnout(1.5),
    )
    third_stage = Stage(
        "third", third_rocket, position=3.0, ignition=Event.at_time(24.0)
    )

    vehicle = MultiStageRocket(stages=[booster_stage, sustainer_stage, third_stage])
    mission = Mission(vehicle, env, rail_length=5.2, inclination=85, heading=45)

A few things to know.

- A payload can be added to any stage. It stays with its stage when the stage
  separates, and it can be ejected before or after that.
- Stages can separate in any order. A stage that separates while stages below
  it are still attached leaves together with them.
- A stage with an ``ignition`` Event has two Flights with the same name, one
  before its ignition and one after.
- A stage below the top one flies with an open top after the stages above it
  have separated. Give it the drag of that shape with ``set_aerodynamics``, as
  done for the first stage above.

Controllers, Effectors and Sensors
----------------------------------

Each stage keeps the controllers, effectors and sensors of its ``Rocket``
(:ref:`controllers`). They work in every ``Flight`` the stage is in.

- The controllers of every stage run from liftoff. After a split, each goes on
  as it was, enabled or not, with its memory and its outputs. The control
  inputs and the states of the controllables also keep their values.
- A thrust effector acts on the motor it was added to. What a controller
  writes to it has no effect until that motor burns.
- With a ``full_body`` model given to ``set_aerodynamics``, the control
  surfaces of the stages do nothing while that configuration flies, unless the
  model has a surface with the same name and controls.
- Stages that fly together need different names for their sensors and for
  their parts with controls. ``Mission`` raises an error otherwise.

Not Supported Yet
-----------------

- A split while the vehicle is still on the launch rail.
- Two stages of the same configuration burning at once.
- A payload that carries payloads of its own.
- Stages that fly together with different sideways offsets of the center of
  pressure (``add_cp_eccentricity``).
- Saving a ``Mission`` or a ``MultiStageRocket`` to a file.
- Monte Carlo simulations of a ``Mission``.
- Drawing a configuration other than the whole vehicle with ``draw()``.

.. seealso::

    :ref:`multistage_technical` describes what the simulation does at each
    split, with its equations.
