.. _multistage_technical:

===================
Multistage Missions
===================

A ``Mission`` simulates a vehicle that splits in flight into several parts.
This page says what the simulation does at each split, and with which
equations. For how to set up a mission, see :ref:`multistage`.

Words and symbols
-----------------

* A **stage** is one ``Rocket`` of the vehicle. The stages sit on top of each
  other, and the first stage is the bottom one.
* A **payload** is a ``Rocket`` carried by a stage until it is ejected.
* A **stack** is the stages and payloads that fly together at one moment. It
  flies as one ``Rocket`` in one ``Flight``.
* A **split** is the moment a stack becomes two, at a separation between two
  stages or at the ejection of a payload.

The symbols are those of :ref:`eqsv0`.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Symbol
     - Meaning
   * - :math:`\mathbf{r}`, :math:`\mathbf{v}`
     - position and velocity of the center of dry mass of the Rocket that
       flies, in the inertial frame
   * - :math:`e_0` to :math:`e_3`
     - Euler parameters, which give the attitude
   * - :math:`\boldsymbol{\omega}`
     - angular velocity, in the body frame
   * - :math:`\mathbf{K}`
     - matrix that turns body components into inertial ones
   * - :math:`\mathbf{b}_3 = [0, 0, 1]`
     - body axis, which points to the nose

A tree of Flights
-----------------

The mission starts with one stack, the whole vehicle. Its Flight runs until
the first of its pending events fires. The stack then becomes the stacks in the
table below, and each one starts a new Flight from the state at which that
Flight ended. A stack with no pending event flies until it lands or until
``max_time``.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Event
     - Stacks that fly on
   * - Separation
     - Two. The stage that separates with every stage below it, and the stages
       above it. Each payload stays with the stage that carries it.
   * - Ejection
     - Two. The carrier without the payload, and the payload alone.
   * - Ignition
     - One. The same stack, with the motor of its bottom stage now burning.

All Flights run in mission time. A Flight that follows an event starts at the
time of that event, and every Flight stops at ``max_time``.

Which event splits a stack
--------------------------

Pending events
~~~~~~~~~~~~~~

All pending events of a stack are checked in the same Flight. They are, in this
order,

#. the ignition of the bottom stage, when that stage has an ``ignition`` Event
   that has not fired,
#. the separation of each stage that has a stage above it, from the bottom up,
#. the ejection of each payload aboard, in the order the payloads are carried.

A separation given as ``Event.after_burnout`` counts from the burnout of its
own stage, so it can only fire while that stage is the bottom stage of the
stack and has ignited. The same holds for ``"burnout"`` in a controller or a
parachute of a stage.

When the Flight ends
~~~~~~~~~~~~~~~~~~~~

The first event to fire ends the Flight, and the stack splits at the last state
of that Flight. The time of that state depends on the Event.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Event
     - The Flight ends
   * - with an ``exact_time_function``
     - at the moment that function crosses zero, found inside the solver step
   * - with a ``sampling_rate``
     - at the sampling time where the trigger was found true
   * - any other
     - at the end of the solver step where the trigger was found true

The ready-made Events, listed in :ref:`readymadeevents`, are of the first kind.

If no pending event fires before the stack lands, it lands whole and Mission
warns. An event that fires at ``max_time`` is listed in the timeline and splits
nothing.

Events at the same moment
~~~~~~~~~~~~~~~~~~~~~~~~~

Several pending events can fire at the state where the Flight ended. All are
applied at that moment, in the order of the list above. The first one splits
the stack. Each stack that results then applies the others that belong to it
before it flies, so no time passes between them.

A stack also applies, before it flies, a pending event whose trigger is already
true at its start. This happens with an Event set for a moment the stack has
already passed. It is checked for an Event that is on from the start, has no
``sampling_rate`` and no ``disable_on``, and whose trigger reads only the time
and the state.

The Rocket of a stack
---------------------

A stage flies as its own ``Rocket`` when it flies alone with all its payloads
aboard, its motor ignites at its own time zero, and no aerodynamics were set
for it with ``MultiStageRocket.set_aerodynamics``. A payload that flies alone
and has no motor flies as its own ``Rocket`` too.

Every other stack flies as a new ``Rocket`` built from its parts, in the
coordinate system of its bottom stage. The Rockets of the stages are never
changed. ``MultiStageRocket.configuration`` returns this Rocket for a group of
stages.

Where each part sits
~~~~~~~~~~~~~~~~~~~~

Each stage and payload has a coordinate system of its own, and the two
``coordinate_system_orientation`` options may be mixed. All positions are first
turned into one measure, the distance towards the nose from the origin of the
first stage.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Symbol
     - Meaning
   * - :math:`c`
     - :math:`1` for a Rocket with ``tail_to_nose``, :math:`-1` for one with
       ``nose_to_tail``
   * - :math:`P_i`
     - ``position`` of stage :math:`i`, given in the orientation of the first
       stage
   * - :math:`q`
     - position of a payload in the coordinate system of the stage that
       carries it
   * - :math:`p`
     - distance towards the nose from the origin of the first stage to the
       origin of a stage or payload

The origins of stage :math:`i` and of a payload it carries sit at

.. math::

   p_i = c_1 \left(P_i - P_1\right), \qquad p_{\text{payload}} = p_i + c_i\, q.

A point at :math:`z` in the coordinate system of stage :math:`i` sits at
:math:`z'` in a stack whose bottom stage is :math:`b`,

.. math::

   z' = c_i c_b\, z + c_b \left(p_i - p_b\right).

With two ``tail_to_nose`` stages, the first at ``position=0`` and the second at
``position=1.5``, a fin at :math:`z = 0.2` m in the second stage sits at
:math:`z' = 1.7` m in the full stack.

Mass, center of mass and inertia
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The stack is a set of pieces on one axis. Piece :math:`i` has a mass
:math:`m_i`, a center of mass at :math:`z_i` and an inertia about that center.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Piece
     - Counts with
   * - The bottom stage, once it has ignited
     - the mass, center of mass and inertia of its Rocket without motor. Its
       motor is added to the new Rocket, so its propellant burns as in any
       Flight.
   * - Every stage above it, and the bottom stage while it is unlit
     - the total mass, center of mass and inertia of its Rocket at its own
       :math:`t = 0`, with all its propellant. It rides as inert mass.
   * - Each payload aboard
     - the same as an inert stage.

A stage always counts without its payloads. Each payload still aboard is a
piece of its own, so the mass of the stack drops when a payload is ejected.

A Rocket gives :math:`I_{11}` and :math:`I_{22}` about its center of dry mass
:math:`z_d`. An inert piece needs them about its center of mass, which is

.. math::

   I_{11,i} = I_{11}(0) - m_i \left(z_i - z_d\right)^2.

The pieces are then combined with the parallel axis theorem,

.. math::

   m = \sum_i m_i, \qquad z_{cm} = \frac{1}{m} \sum_i m_i z_i, \qquad
   I_{11} = \sum_i \left[ I_{11,i} + m_i \left(z_{cm} - z_i\right)^2 \right],

and the same for :math:`I_{22}`. The other components of the inertia are the
sums of those of the pieces. The results are the mass, the center of mass and
the inertia without motor of the new Rocket.

The other parts
~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Part
     - In the new Rocket
   * - Radius
     - that of the widest stage. It gives the reference area and length of the
       aerodynamic coefficients.
   * - Motor
     - that of the bottom stage, at its place. The motors of the stages above
       never burn in the stack. While the bottom stage is unlit, the stack has
       an empty motor.
   * - Aerodynamic surfaces
     - every surface of every stage, at its place :math:`z'`. A model of the
       whole stack given to ``set_aerodynamics`` as ``full_body`` replaces them
       all but the air brakes, and acts at the center of dry mass.
   * - Rail buttons
     - those of the lowest stage that has any.
   * - Parachutes
     - those of the stage, only when the stack has one stage.
   * - Sensors, controllers and effectors
     - those of every stage, each at its place. They are the same objects
       that were added to the stages. Two stages with a sensor of the same
       name, or with parts whose control inputs have the same name, cannot fly
       together.
   * - Thrust effectors
     - those of the motor of the bottom stage act on its thrust. Those of the
       other motors, and of an unlit bottom stage, act on nothing. Their
       control inputs and states are kept, since their controllers go on
       running.
   * - Control surfaces under a ``full_body`` model
     - replaced with the other surfaces. Their control inputs and states are
       kept, unless the model has a surface with the same name and controls.

The center of mass of the stack sits off its center line at the mean of the
``cm_eccentricity`` of its stages, each weighted by its total mass at its own
:math:`t = 0` with the payloads it still carries. The thrust acts where the
thrust of the bottom stage acts. The centers of pressure of all stages must sit
at the same distance from the center line.

A stack of one stage keeps the length, the drag and the eccentricities of that
stage. A stack whose stages are all ``PointMassRocket`` flies as one, so it
flies with 3 degrees of freedom as its stages do alone.

Drag of a stack
---------------

A stack of one stage keeps the drag coefficient of that stage. A stack of
several stages gets the sum of the coefficients of its stages. Each one is
weighted by the cross-section area of its stage, :math:`A_i = \pi R_i^2`,
relative to the area of the widest stage, :math:`A = \pi R^2`.

.. math::

   C_D\left(\alpha, \beta, M, Re, \hat{\boldsymbol{\omega}}\right) =
   \sum_i \frac{A_i}{A}\, C_{D,i}\left(\alpha, \beta, M,
   \frac{R_i}{R} Re, \frac{R_i}{R} \hat{\boldsymbol{\omega}}\right)

Here :math:`\alpha` and :math:`\beta` are the angle of attack and the sideslip
angle, :math:`M` is the Mach number, :math:`Re = \rho V\, 2R / \mu` is the
Reynolds number and :math:`\hat{\boldsymbol{\omega}} = \boldsymbol{\omega} R /
V` are the reduced rates. Flight works out the last two on the diameter of the
stack. The factor :math:`R_i / R` turns them into the values on the diameter of
stage :math:`i`, so the coefficient of each stage is read as if that stage flew
alone.

The same sum is made for the power-on and for the power-off coefficient. A
stack whose bottom stage is unlit has its power-off drag at all times.

The sum leaves out the interference between the stages. A drag given for the
stack with ``set_aerodynamics`` replaces it. When ``set_aerodynamics`` gives a
``full_body`` model, the drag is the one given with it, or zero when none is
given.

Velocity change at a split
--------------------------

A split pushes the two parts apart along the body axis with a relative speed
:math:`\Delta v`. Part :math:`a` is the lower one, and part :math:`b` is the
upper one. Their velocity changes are

.. math::

   \Delta v_a = -\frac{m_b}{m_a + m_b}\, \Delta v, \qquad
   \Delta v_b = \frac{m_a}{m_a + m_b}\, \Delta v.

They give :math:`\Delta v_b - \Delta v_a = \Delta v` and
:math:`m_a \Delta v_a + m_b \Delta v_b = 0`, so momentum is conserved. A
positive :math:`\Delta v` pushes part :math:`b` towards the nose.

.. list-table::
   :header-rows: 1
   :widths: 16 28 28 28

   * - Split
     - :math:`\Delta v`
     - :math:`m_a`
     - :math:`m_b`
   * - Separation
     - ``separation_delta_v`` of the stage that separates
     - total mass of the lower part at the time of the split
     - total mass of the upper part with all its propellant, since its bottom
       stage has not ignited yet
   * - Ejection
     - ``ejection_delta_v`` of the payload
     - total mass of the carrier at the time of the split
     - total mass of the payload with all its propellant

An ignition changes no velocity.

State handed to the next Flight
-------------------------------

The position and the velocity of a Flight are those of the center of dry mass
of the Rocket it flies. A stack and the stacks it becomes are different
Rockets, with different centers of dry mass. The position and the velocity are
therefore moved from one point to the other.

Write :math:`s` for the stack that ended and :math:`k` for a stack that
starts. For each, :math:`p` is the measure of its bottom stage, or of the
payload when it flies alone, :math:`z_d` is the center of dry mass of its
Rocket in its own coordinate system, and :math:`c` is the sign of that
coordinate system. The center of dry mass of :math:`k` sits a distance
:math:`d` towards the nose from that of :math:`s`.

.. math::

   d = p_k - p_s + c_k\, z_{d,k} - c_s\, z_{d,s}

The new Flight starts at the position :math:`\mathbf{r}'` with the velocity
:math:`\mathbf{v}'`.

.. math::

   \mathbf{r}' = \mathbf{r} + \mathbf{K}\, d\, \mathbf{b}_3, \qquad
   \mathbf{v}' = \mathbf{v} + \mathbf{K} \left(\boldsymbol{\omega} \times
   d\, \mathbf{b}_3 + \Delta v_k\, \mathbf{b}_3\right)

The term :math:`\boldsymbol{\omega} \times d\, \mathbf{b}_3` is the velocity a
rotating rocket has at one point relative to another, and :math:`\Delta v_k`
is the velocity change of the split. The time, the Euler parameters and the
angular velocity are handed on unchanged. An ignition uses the same equations
with :math:`\Delta v_k = 0`.

A parachute descent does not integrate the attitude or the angular velocity,
which keep the values they had when the parachute deployed. When the Flight
ended under a parachute, the angular velocity handed on is set to zero, so the
term :math:`\boldsymbol{\omega} \times d\, \mathbf{b}_3` is zero too.

A motor igniting in mission time
--------------------------------

A motor describes its burn in its own time, which is zero at ignition. For a
motor that ignites at the mission time :math:`t_{ign}`, every function of time
:math:`f` of the motor is replaced by

.. math:: f_{\text{mission}}(t) = f\left(t - t_{ign}\right).

These are the thrust, the exhaust velocity, the mass flow rate, the total and
propellant mass, the centers of mass and the inertias. The burn start, the
burnout and the time of maximum thrust are moved by :math:`t_{ign}` as well.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Motor of
     - :math:`t_{ign}`
   * - a stage with an ``ignition`` Event
     - the time that Event fired
   * - the first stage without one
     - zero, so the motor is not shifted
   * - any other stage without one
     - the time of the separation below it plus its ``ignition_delay``
   * - a payload
     - the time of its ejection

A stack whose bottom stage is unlit coasts with an empty motor. The burn start
and the burnout of that motor are both set to the burnout of the stack it came
from. An Event that reads the burnout during the coast therefore reads that of
the stage that fired last.

Parachutes across a split
-------------------------

A stage has its parachutes only while it is the only stage of its stack, so no
parachute opens while stages fly stacked. A payload that flies alone has its
own parachutes.

A stage flying alone can still eject a payload, or ignite, after one of its
parachutes deployed. The stack that flies on with that stage keeps the
parachute. A parachute is fully open at :math:`t_{open}`, the time its trigger
fired plus its lag. After an event at time :math:`t`,

* the last parachute with :math:`t_{open} \le t` deploys again
  :math:`10^{-6}` s after the event, with no lag,
* a parachute with :math:`t_{open} > t` deploys again at that moment, with the
  lag that makes it open at :math:`t_{open}`,
* a parachute that opened before the last one never deploys again,
* every other parachute keeps its trigger.

The timeline and the summary
----------------------------

``Mission.timeline`` lists the events below, sorted by time. Events at the same
time are listed in the order they were applied.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Entry
     - Time
   * - ``liftoff``
     - start of the first Flight
   * - ``rail_departure``
     - when the first Flight left the rail
   * - ``ignition:<name>``
     - :math:`t_{ign}` of the motor of a stage or payload
   * - ``burnout:<name>``
     - burnout of that motor, in mission time
   * - ``separation:<name>``, ``ejection:<name>``
     - time of the state at which the Flight ended
   * - ``apogee:<flight>``
     - apogee of a Flight that reached an apogee of its own
   * - ``parachute:<parachute>:<name>``
     - when the trigger of a parachute of a stage or payload fired
   * - ``impact:<name>``
     - end of a Flight that landed, for each stage and payload in it
   * - ``end:<name>``
     - end of a Flight that did not land, for each stage and payload in it

The liftoff, the rail departure, the burnouts, the apogees, the parachutes and
the landings are read from each Flight. The mission lists them under the name
of the Flight, stage or payload they belong to, and adds the ignitions, the
separations and the ejections.

A mission that starts in flight has no ``liftoff`` and no ``rail_departure``.
An ignition or a burnout is listed once, and only when the stage or payload has
a motor. A parachute that was open at a split deploys again in the Flight that
follows, and is listed once, at the time its trigger first fired. A Flight that
did not land either reached ``max_time`` in the air or stopped before it
because the solver failed, and Mission warns in the second case.

A Flight has an apogee of its own when its apogee comes after its start and
was not handed on by the Flight before it. A stack that starts at the apogee of
the Flight before it has a vertical speed that is zero only to within a
numerical error. If that error points up, its Flight finds the same apogee
again. The apogee counts as handed on when it is less than 1 mm above the
start of the Flight and the timeline already holds an apogee within
:math:`10^{-5}` s of that start.

``Mission.summary`` takes each value of a stage or payload over all the
Flights it flew in, stacked or alone.

* The apogee is the highest among its Flights that reached an apogee of their
  own.
* Each maximum is the largest over its Flights.
* The final time and the landing values come from its last Flight.
* The times of its events come from the timeline.

A value that does not exist is ``nan``.

What the model leaves out
-------------------------

* The interference drag between stacked stages.
* The forces between the parts during a split. The velocity changes at one
  moment, along the body axis only, and the angular velocity does not change.
  After the split the parts fly in separate Flights and do not act on each
  other.
* A split while the vehicle is still on the launch rail, which raises an error.
* Two stages of one stack burning at once. Only the motor of the bottom stage
  of a stack burns. The motors above it are carried as mass, and each can
  ignite once its stage has become the bottom of its stack.
* The rotation of a rocket under a parachute, so a split there hands on no
  angular velocity.

The two cases below raise ``NotImplementedError``.

* A payload that carries payloads of its own.
* Stacked stages with different sideways offsets of the center of pressure
  (``add_cp_eccentricity``). All the stages of a stack need the same offset, or
  none.
