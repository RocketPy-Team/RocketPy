.. _stagingevents:

Staging Events
==============

A :class:`rocketpy.simulation.mission.Mission` splits a vehicle into separate
flights at three kinds of moment:

- a stage's ``separation``, when it comes apart from the stages above it,
- a stage's ``ignition``, for a stage that coasts unlit after the stage below
  separates,
- a deployable's ``ejection``, when it leaves the vehicle carrying it.

Each is given as a :class:`rocketpy.Event`. For how Events work in general, see
:ref:`eventusage`. The
:doc:`two-stage <../notebooks/multistage_two_stage>` and
:doc:`N-stage <../notebooks/multistage_n_stage>` notebooks use these Events on
complete vehicles, including a custom Event.

Ready-made Events
-----------------

:class:`rocketpy.Event` builds the Event of each common moment. Each is a plain
Event that fires once, exactly where its condition is met. They work wherever
an Event is taken, also in the ``custom_events`` of a single
:class:`rocketpy.Flight` (see :ref:`readymadeevents`).

.. list-table::
   :header-rows: 1

   * - Method
     - Fires
   * - ``Event.after_burnout(delay)``
     - ``delay`` seconds after a motor burns out. As a ``separation``, the
       stage's own motor. Otherwise the motor of the stage that is firing
   * - ``Event.at_altitude(height)``
     - at ``height`` metres above ground
   * - ``Event.at_time(time)``
     - at mission time ``time`` seconds after liftoff
   * - ``Event.at_apogee()``
     - at apogee

Each also takes ``callback``, a function ``callback(context)`` run when the
event fires, and ``name``.

.. code-block:: python

    from rocketpy import Event
    from rocketpy.rocket.multistage import Deployable, MultiStageRocket, Stage

    booster = Stage(
        name="booster",
        rocket=booster_rocket,
        separation=Event.after_burnout(0.5),
    )
    sustainer = Stage(
        name="sustainer", rocket=sustainer_rocket, ignition=Event.at_time(12.0)
    )
    payload = Deployable(
        name="payload", rocket=payload_rocket, ejection=Event.at_apogee()
    )
    sustainer_rocket.add_deployable(payload, position=1.8)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

A payload is put aboard the Rocket of the stage that carries it, with
``position`` in that Rocket's coordinate system, as for a motor. It leaves with
its stage at a separation. A single Rocket carrying payloads needs no
``MultiStageRocket``: ``Mission(vehicle=rocket, ...)`` flies it and releases
them. A ``Flight`` of that Rocket keeps them aboard for the whole flight.

Any other Event works too. Give it an ``exact_time_function`` so it fires at the
moment its condition is met. Otherwise it fires at the end of the solver step in
which its trigger turned true.

.. code-block:: python

    from rocketpy import Event

    def speed_past_mach_one(context):
        return context.mach - 1.0

    supersonic = Event(
        lambda context: None,
        trigger=lambda context: speed_past_mach_one(context) >= 0,
        exact_time_function=speed_past_mach_one,
        name="Mach 1",
    )

Which Event fires first
-----------------------

Every Event pending in a configuration races in the same flight. That means
the separation of every stage that has a stage above it, the bottom stage's
ignition while it coasts unlit, and the ejection of each deployable aboard. The
first to fire splits the vehicle there. A deployable whose ejection fires before
the stage below separates leaves the full stack.

Stages do not have to separate from the bottom up. When the ``separation`` of a
stage fires while stages below it are still attached, the vehicle splits above
that stage into two parts, and both fly on. The lower part continues as it was.
The bottom stage of the upper part ignites as its ``ignition`` or
``ignition_delay`` says. A ``separation`` given with ``Event.after_burnout``
counts from its own stage's motor, so it cannot fire before that stage has
ignited.

Events that fire in the same solver step are all applied at that instant, in a
fixed order:

1. the bottom stage's ignition,
2. the stages' separations, from the bottom stage up,
3. deployables, in the order they were added.

The callback of every Event that fired runs once, in that same order.

When a configuration starts, its first instant is never checked. An Event whose
condition is already true then fires after the first solver step, e.g. an upper
stage's ``Event.at_altitude(5.0)`` when the stage separates at 10 m.

Ignition
--------

A stage with an ``ignition`` Event coasts after the stage below separates. Until
the Event fires, the stage flies as inert cargo at its full mass, with no
thrust. Then its motor starts from its own time zero. During the coast,
``Event.after_burnout`` counts from the burnout of the stage that fired last,
e.g. ``ignition=Event.after_burnout(4.0)`` ignites 4 s after the stage below
burned out. For an ignition a fixed time after the separation, use the stage's
``ignition_delay`` instead. A stage takes an ignition Event or an
``ignition_delay``, not both.

The first stage ignites at liftoff and cannot take an ignition Event.

What Mission does with your Event
---------------------------------

``Mission`` never modifies your Event. It flies a copy that ends the flight
where it fires. So:

- your Event's ``triggered_times`` stay empty. ``Mission.timeline`` lists the
  time of every split by name, for example ``"separation:booster"``,
- the functions your Event calls are not copied: an object its callback
  closes over, or the object a method callback belongs to, is your own, and
  changes made to it in the callback are seen outside,
- your callback runs once for each split your Event causes, as soon as the
  flight ends there and before the next flights start. Its ``context`` describes
  the moment the Event fired, as it would inside the flight. The flight is
  already over, so requests made through ``context.commands`` change nothing,
- a stage or deployable whose Event never fires stays where it is: ``Mission``
  warns, naming the Event, and the vehicle flies on with it until it lands or
  reaches ``max_time``, as any vehicle would. A payload whose
  ``Event.at_altitude`` is never reached is a result of the flight, not an
  error, so a Monte Carlo run goes on.
