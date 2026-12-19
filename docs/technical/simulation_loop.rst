Simulation Loop
===============

This page describes how a ``Flight`` advances the simulation: how the flight is
split into phases, how the solver is driven inside each phase, when events are
checked, and what happens when an event changes the course of the flight. It
documents the loop in ``rocketpy/simulation/flight.py`` and its helpers in
``rocketpy/simulation/helpers/``. For how to write an event, see
:ref:`eventusage`.

Overview
--------

A flight is integrated one **phase** at a time. A phase is a stretch of the
flight flown with one set of equations of motion (on the rail, powered ascent,
free flight, parachute descent, ...). Inside a phase the solver runs from one
**time node** to the next: the moments where it must stop so that events can
be checked exactly there. Between two nodes the solver takes as many steps as
it likes, and events are checked after every step.

Events observe the flight and, when they fire, queue **commands**: enable or
disable events, add events, switch the equations of motion, start a new phase,
or end the flight. The loop applies those commands.

The events of a flight run in the order of the moments they happen at, so a
callback never runs at a moment the flight does not reach, and nothing is ever
undone. The flight keeps no list of time nodes either: each event answers for
its own sampling times, and the next node is worked out from the events as
they are at that moment.

The structure is three nested loops::

    for phase in flight_phases:           # one solver per phase
        while the phase is not over:      # solver runs up to the next node
            while solver.status == "running":
                solver.step()
                run the step's events, in time order
                store the control inputs with the step's rows
            run the events sampled at the node

Building blocks
---------------

``Flight``
    Owns everything: builds the phase list and the event set, runs the loops
    above, and stores the result in ``flight.solution``.

``_FlightPhases`` / ``_FlightPhase`` (``helpers/flight_phase.py``)
    The ordered list of phases and one phase. A phase has a start time ``t``,
    its ``dynamics``, a ``time_bound`` (the start of the next phase), and, once
    running, its ``solver``, the last ``node`` the solver reached and whether
    an event ended the phase (``over``). The list always ends with a sentinel
    phase at ``max_time`` that is never flown; it only closes the last real
    phase. Iterating over ``_FlightPhases`` skips that sentinel.

``_PhaseDynamics`` (``helpers/dynamics.py``)
    The equations of motion of a phase and the list of states they integrate.
    Every phase can report the full 13-state canonical vector, so events and
    outputs never need to know which states a phase actually integrates.
    Bound to a flight (``dynamics.bind(flight)``) it is callable as ``(t, u)``,
    which is what the SciPy solver expects; the equations themselves take
    ``(flight, t, u, controls)``, where ``u`` is the state and ``controls``
    the flight's control inputs, a dictionary from control input name to value.
    ``controls`` is built from the rocket's controllables with controls
    (``rocket.controllables``) at the start of every flight and kept by the
    flight (``flight._controls``, private), written by events through
    ``context.controls``, and a copy is stored with every row, so a row worked
    out again after the flight reads its own controls.

``Event`` and ``Commands`` (``events/``)
    An event is a trigger and a callback. Calling it evaluates the trigger and,
    if it fires, runs the callback, which queues commands on ``event.commands``.
    The loop reads those commands right after the callback. The flight uses
    the two halves on their own: ``Event._call_trigger`` evaluates the trigger
    and finds when the event happened, and ``Event._call_callback`` runs the
    callback.

``Solution`` (``solution.py``)
    The stored rows ``[t, *state]`` of the flight, grouped by phase, with the
    control inputs in force at each row and the sensor readings.

Setting up
----------

``Flight.__init__`` collects the events: the three core events (rail exit,
apogee, impact), the parachute events, the controller events, the sensor events,
and the user's ``custom_events``. How an event is checked follows from the
event itself (``split_events`` in ``events/event_execution.py``):

- **every step**: an event with no ``sampling_rate`` is checked after every
  solver step.
- **stepped over**: a sampled event with ``time_overshootable=True`` (the
  default). The solver steps past its sampling times and it is checked on
  interpolated states afterwards (see :ref:`time_overshoot_processing`).
- **stopped at**: a sampled event with ``time_overshootable=False``, and every
  sampled event of a flight with ``time_overshoot=False``. The solver stops
  exactly at its sampling times.

An event that is off is not checked, unless it has an ``enable_on``, which is
then checked in its place. Turning an event on or off only sets a flag on the
event.

The phase list starts with the initial phase (the rail, or whatever
``initial_dynamics`` the flight was built with) and the sentinel at
``max_time``. Later phases are added by events while the flight runs.

Running a phase
---------------

``__simulate_phase`` does the following for each phase:

1. **Seed the state.** For every phase after the first, the canonical state that
   ended the previous phase is turned into the new phase's own state through
   ``dynamics.initial_state``, and a new phase is opened in the solution.
2. **Create the solver.** A fresh SciPy solver (LSODA by default) is built for
   the phase's dynamics, starting at the phase's ``t`` and bounded by its
   ``time_bound``.
3. **Fly to the end** (``__fly_phase``). The events sampled at the phase's
   start are run, except in a phase created with ``clear=True`` (the initial
   phase), so nothing is checked at ``t = 0`` on an incomplete state. Then,
   until the phase is over, the solver's ``t_bound`` is set to the next node,
   the solver is stepped until it reaches it, and the events sampled at that
   node are run. A node is run once: the events of a node on the phase's end
   are left to the start of the next phase, or run right there in the flight's
   last phase, and a phase that one of a node's events starts does not run
   that node again.

The next node (``__next_node``) is the earliest of the phase's end, the next
sampling time of each event the solver stops at, and the motor's burn times
that fall inside the phase: the time of maximum thrust and, for a motor that
ignites after ``t = 0``, its ignition and burnout. Times within a rounding
error of each other are one node. It is worked out again after every step, so
an event that was turned on or off, added, or that moved the phase's end is
taken into account without any bookkeeping.

After every solver step (``__execute_solver_step``), the new row
``[solver.t, *solver.y]`` is appended to the solution and ``flight.t`` /
``flight.y_sol`` are updated. Then ``__process_events`` runs, and finally
``__save_controls_to_last_row`` stores a copy of the control inputs with the
step's last row. It does the same for the flight's first row, and again after
the events of a time node, which may change the controls.

Checking events after a step
----------------------------

``__process_events`` runs the events of the step in the order of the moments
they happened at (``run_step_events`` in ``events/event_execution.py``):

1. **Exact-time events.** The events checked at every step that have an
   ``exact_time_function`` are checked at the end of the step without running
   their callbacks (``Event._call_trigger``). Each one that fires finds the
   exact time it happened.
2. **In time order.** The events found to have happened inside the step, and
   the stepped-over events that had a sampling time inside it, run earliest
   first. At the same moment a sampling time runs first, then the events by
   ``priority`` (lower first). A sampling time is checked on the solver's
   dense output (see the next section). An event found at an exact time runs
   its callback with the context at that time.
3. **A cut.** After each event that fires, its commands are applied
   (``apply_event_commands``). When they change the trajectory before the end
   of the step, or turn on or add an event, the step is cut at the event's
   time (``cut_step``): the flight stands at that time and the stored rows
   after it are dropped. Nothing after that time runs. Since nothing after it
   has run either, there is nothing else to undo. An event turned on or added
   is thus checked from that moment on, not from the end of the step.
4. **The step's end.** One ``EventContext`` is built for the end of the step,
   or for the cut. The events checked at every step that have not run are
   handled there, sorted by ``priority``: the exact-time events found right at
   the end run their callbacks, and the others are checked and run. After a
   cut, all of them are checked again there, since their first check was of a
   moment that never came. An event checked at this point happens at this
   point, even if it has an ``exact_time_function``: found earlier, it could
   come before an event that already ran.
5. **Restart the solver.** If the flight now stands before the solver, the
   solver is rebuilt from the flight's current state and runs on to the next
   node. That happens after a step was cut. An event that only moved the next
   node (a new phase after a lag, an event turned on) moves the solver's bound
   instead. A control write or a surface switch at the step's end does not
   rebuild it: the solver is already at that time and meets the new derivative
   on its next step. A rebuilt solver begins again with a tiny step, so
   rebuilding on every write would make an event that writes a control at
   every step cripple the integration.

Two things follow from checking before running:

- An exact-time event's trigger is checked before the sampling times of the
  step run, so it reads sensor measurements and event outputs from before
  them.
- A trigger may be evaluated at a moment the flight does not keep, the old end
  of a step that was cut, as an ``exact_time_function`` is at every candidate
  time. A trigger should only test a condition, and leave writing to the
  callback.

.. _time_overshoot_processing:

Time-overshoot processing
-------------------------

A sampled event with ``time_overshootable=True`` does not force the solver to
stop at its sampling times. Instead, after each step, ``sampling_moments``
lists the sampling times that fell inside the step, each with its events. The
states at all of them are interpolated with the solver's dense output in one
call, and at each one the events are run on its state (``call_event``). If
the trigger is true, the
callback runs right there on the interpolated state. If the commands it queued
change the trajectory (a new phase, new dynamics, termination, a surface
switch, a change to the rocket or a control write), or turn on or add an
event, the step is first cut at the interpolated point so the commands apply
from the crossing rather than from the overshot step end. The other events of the same sampling time still
run there. Sampling times later in the same step are not checked: they will be
reached again after the restart.

This is why ``time_overshootable=True`` is the default and much faster: the
solver keeps its natural step size, and only the rare step that contains a
trigger is redone.

Applying commands
-----------------

``apply_event_commands`` (``events/event_execution.py``) reads the commands an
event queued and applies them, in this order:

1. **Exact time.** If the event solved its exact time, the exact row is written
   into the solution. When the event changes the trajectory, or turns on or
   adds an event, the step is cut there: the rows after it are dropped and the
   flight continues from it.
   Otherwise it is inserted among the step's rows, in time order, and the step
   stands as flown.
2. **Surfaces.** Surface switches are recorded with their time, so the
   post-processing replays them.
3. **New phase or dynamics.** ``set_dynamics`` and ``start_flight_phase`` add a
   phase to the list right after the current one, starting at the trigger time
   (plus ``lag``, if any) with the requested dynamics or, if none was given,
   the current ones, and the step is cut at the trigger. Without a lag the
   current phase is over (``phase.over``) and its solver is marked finished,
   so the outer loop picks up the new phase. With a lag the current phase
   keeps flying its own equations until the new phase begins, which is where
   it now ends, and its solver is restarted from the trigger (a parachute
   keeps falling freely while it opens).
   A phase that would begin at or after the end of the flight is not flown,
   and a warning says so.
4. **Termination.** ``terminate_flight`` truncates the phase list after the
   current phase and inserts a final phase at the trigger time. The current
   phase is over, so the outer loop ends there.
5. **Event list changes.** ``add_event`` adds a new event to the flight's
   events. ``enable``/``disable`` commands, including ``trigger_only_once``
   and the ``enable_on``/``disable_on`` gates, set the event's flag. Either
   way the event is checked, or not, from then on.

Post-process variables
----------------------

The accelerations, aerodynamic forces and moments, and net thrust are not
integrated; they are computed from a stored row by evaluating the equations of
motion again with ``post_processing=True``. That is done once, after the
simulation, over all stored rows.

Each row is computed with the control inputs stored with it. Surface switches
are recorded with their time (``flight._surface_switches``), so the replay
turns each surface on or off for the rows it was on or off in the flight.

Where to look
-------------

- ``Flight.__simulate``, ``__simulate_phase``, ``__fly_phase``,
  ``__next_node``, ``__process_events``, ``__restart_phase_solver``.
- ``events/event_context.py``: ``EventContext``, the values a trigger and
  callback are given, and ``build_event_kwargs``, which builds one.
  ``helpers/state.py``: the private ``_State`` and ``_StateDot``, what
  ``context.state`` and ``context.state_dot`` are.
- ``events/event_execution.py``: ``run_step_events``, which runs the events
  of a solver step in time order, ``split_events`` and ``sampling_moments``,
  which say which events are checked and when, ``call_event``, which runs one
  event, and ``apply_event_commands`` with the ``apply_*`` functions it calls,
  which carry out what the event asked for.
- ``helpers/flight_phase.py``: ``_FlightPhases``, ``_FlightPhase``.
- ``helpers/dynamics.py``: ``_PhaseDynamics`` and the built-in phases.
