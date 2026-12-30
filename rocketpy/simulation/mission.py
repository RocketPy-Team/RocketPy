"""Mission – orchestrates one Flight per vehicle configuration."""

import warnings
from copy import copy, deepcopy
from typing import NamedTuple

import numpy as np

from rocketpy.mathutils.function import Function
from rocketpy.mathutils.vector_matrix import Matrix, Vector
from rocketpy.motors.empty_motor import EmptyMotor
from rocketpy.plots.mission_plots import _MissionPlots
from rocketpy.prints.mission_prints import _MissionPrints
from rocketpy.rocket.multistage import MultiStageRocket, Stage
from rocketpy.rocket.multistage.composition import Part, compose
from rocketpy.rocket.rocket import Rocket
from rocketpy.simulation.events.commands import Commands
from rocketpy.simulation.events.event import PRESETS, Event
from rocketpy.simulation.events.event_context import EventContext
from rocketpy.simulation.events.views import output_events
from rocketpy.simulation.flight import Flight
from rocketpy.simulation.helpers.dynamics import PARACHUTE_DYNAMICS

# Motor attributes that are Functions of the motor's own local time and
# must be re-anchored when a stage ignites later than its own local t=0.
# Constants (nozzle_position, dry inertia, center_of_dry_mass_position,
# ...) don't vary with time and are left untouched.
_MOTOR_TIME_FUNCTIONS = (
    "thrust",
    "vacuum_thrust",
    "exhaust_velocity",
    "total_mass",
    "propellant_mass",
    "total_mass_flow_rate",
    "center_of_mass",
    "center_of_propellant_mass",
    "I_11",
    "I_22",
    "I_33",
    "I_12",
    "I_13",
    "I_23",
    "propellant_I_11",
    "propellant_I_22",
    "propellant_I_33",
    "propellant_I_12",
    "propellant_I_13",
    "propellant_I_23",
)


class Mission:
    """Simulates a whole multistage mission: a vehicle that splits into
    several bodies in flight, each flown until it lands or until
    ``max_time``.

    The vehicle flies as one body until its first staging Event fires: a
    stage separates, an upper stage ignites, or a payload is ejected. At
    that moment it splits, and each part flies on as its own Flight,
    starting from the position, velocity and attitude the vehicle had.
    This repeats at every staging Event, for any number of stages and
    payloads, so ``Mission`` creates every Flight itself.

    When two staging Events fire at the same moment, both are applied,
    separations and ignitions first, then ejections in the order the
    payloads were added. ``Mission`` flies copies of the Events and never
    changes the ones the user passed in.

    Parachutes:

    - A stage's parachutes can only open once that stage flies alone,
      with or without payloads still aboard. While stages fly stacked
      together, none of their parachutes open.
    - A parachute that opened before a split stays open on the body that
      keeps its stage, and finishes opening when it would have.
    - While a parachute is open, RocketPy does not compute the attitude,
      so a split during that time hands on no rotation to the parts.

    Attributes
    ----------
    Mission.vehicle : MultiStageRocket
        The vehicle that was flown. A plain Rocket passed in is wrapped
        in a single-stage MultiStageRocket.
    Mission.environment : Environment
        The launch site and atmosphere every Flight uses.
    Mission.name : str
        Name of the mission, used in plot titles.
    Mission.rail_length : float
        Length of the launch rail, in meters.
    Mission.inclination : float
        Rail inclination relative to the ground, in degrees.
    Mission.heading : float
        Heading of the rail relative to North, in degrees.
    Mission.max_time : float
        Time, in seconds after liftoff, at which every Flight stops.
    Mission.rtol : float, array
        Relative error tolerance of the solver of every Flight.
    Mission.atol : float, array or None
        Absolute error tolerance of the solver of every Flight; None for
        Flight's default.
    Mission.time_overshoot : bool
        Whether the solver of every Flight may step past the moments when
        parachute triggers and controllers are checked.
    Mission.ode_solver : str or scipy.integrate.OdeSolver
        Solver of every Flight.
    Mission.verbose : bool
        Whether every Flight reports its progress.
    Mission.flights : list of Flight
        Every Flight of the mission, each once, in the order they were
        simulated. At a separation, the stage that falls away is flown to
        the end before the rest flies on; at an ejection, the carrier is
        flown to the end before the payload. The list works with
        :class:`~rocketpy.plots.compare.compare_flights.CompareFlights`,
        e.g. ``CompareFlights(mission.flights).velocities()``.
    Mission.flights_by_body : dict
        Maps each body's name (a stage or a payload) to the list of
        Flights it took part in, in time order. A Flight that carried
        several bodies appears under each of them; for example the first
        Flight of a two-stage rocket appears under both stages.
    Mission.timeline : list of (float, str)
        Every event of the mission as ``(time, name)``, sorted by time.
        The names are:

        - ``"liftoff"`` and ``"rail_departure"``;
        - ``"ignition:<body>"`` and ``"burnout:<body>"``, for each stage,
          and for each payload whose ``rocket`` has a motor (it
          ignites when the payload is ejected);
        - ``"separation:<stage>"`` and ``"ejection:<payload>"``;
        - ``"apogee:<flight>"``, named after the Flight that reached it,
          e.g. ``"apogee:booster+sustainer"`` for the full stack;
        - ``"impact:<body>"`` when a body lands;
        - ``"end:<body>"`` when a body is still flying at ``max_time``,
          or when its Flight stopped early because the solver failed
          (that Flight warns about it).

        If ``max_time`` comes before a staging Event fires, the mission
        ends there with the vehicle still whole. A staging Event that never
        fires before the vehicle lands leaves it whole too: Mission warns,
        and every body aboard gets its ``"impact:<body>"``.
    Mission.fired_events : list of (float, str, Event)
        ``(time, name, event)`` for every split, sorted by time. ``event``
        is the Event the user gave the Stage or Deployable, and ``name``
        matches the timeline entry.
    Mission.plots : _MissionPlots
        The mission's plots, e.g. ``mission.plots.timeline()``.
    Mission.prints : _MissionPrints
        The mission's printed summaries, e.g. ``mission.prints.timeline()``.
    """

    def __init__(
        self,
        vehicle,
        environment,
        rail_length,
        inclination=80.0,
        heading=90.0,
        name="Mission",
        max_time=600,
        rtol=1e-6,
        atol=None,
        time_overshoot=True,
        ode_solver="LSODA",
        verbose=False,
    ):
        """Flies the whole mission. Every Flight is simulated here, so the
        results are ready as soon as the Mission is created.

        Parameters
        ----------
        vehicle : MultiStageRocket or Rocket
            The vehicle to fly. A plain Rocket flies as a single stage named
            "rocket": one Flight, or one for it and one for each payload it
            releases, each payload added with ``Rocket.add_deployable``.
        environment : Environment
            The launch site and atmosphere.
        rail_length : int, float
            Length of the launch rail, in meters: the vehicle moves only
            along the rail until it has left it. Must be positive.
        inclination : int, float, optional
            Rail inclination relative to the ground, in degrees: 90 is
            vertical. Default 80.
        heading : int, float, optional
            Heading of the rail relative to North, in degrees: 0 points
            North and 90 East. Default 90.
        name : str, optional
            Name of the mission, used in plot titles. Default "Mission".
        max_time : int, float, optional
            Time, in seconds after liftoff, at which every Flight stops,
            whether or not it has landed. Default 600.
        rtol : float, array, optional
            Maximum relative error tolerance of the solver, passed to every
            Flight. Default 1e-6.
        atol : float, array, optional
            Maximum absolute error tolerance of the solver, passed to every
            Flight. Default None, which uses Flight's default.
        time_overshoot : bool, optional
            If True, the solver may step past the moments when parachute
            triggers and controllers are checked, and their inputs are
            interpolated, which is usually faster. Passed to every Flight.
            Default True.
        ode_solver : str, scipy.integrate.OdeSolver, optional
            Method every Flight integrates its equations of motion with: one
            of "RK23", "RK45", "DOP853", "Radau", "BDF" and "LSODA", the
            methods of ``scipy.integrate.solve_ivp``, or a custom
            ``scipy.integrate.OdeSolver``. Default "LSODA", which suits
            most flights.
        verbose : bool, optional
            If True, every Flight reports its progress. Default False.

        Returns
        -------
        None
        """
        if isinstance(vehicle, Rocket):
            vehicle = MultiStageRocket([Stage("rocket", vehicle)], name="rocket")
        elif not isinstance(vehicle, MultiStageRocket):
            raise TypeError(
                f"Mission flies a MultiStageRocket or a Rocket, got {vehicle!r}."
            )
        # Payloads may have been put aboard after the vehicle was built
        vehicle._check()
        self.vehicle = vehicle
        self.environment = environment
        self.rail_length = rail_length
        self.inclination = inclination
        self.heading = heading
        self.name = name
        self.max_time = max_time
        self.rtol = rtol
        self.atol = atol
        self.time_overshoot = time_overshoot
        self.ode_solver = ode_solver
        self.verbose = verbose

        self.flights = []
        self.flights_by_body = {}
        self.timeline = []
        self.fired_events = []
        self._recorded_motor_events = set()
        self._simulate()

        self.plots = _MissionPlots(self)
        self.prints = _MissionPrints(self)

    def _simulate(self):
        first_stage = self.vehicle.stages[0]
        self._warn_about_inexact_events()

        self._record_motor_event(first_stage, "ignition", 0.0)
        self.timeline.append((0.0, "liftoff"))
        self._walk(
            tuple(self.vehicle.stages),
            tuple(self.vehicle.deployables),
            initial_solution=None,
            is_root=True,
        )
        self.timeline.sort(key=lambda entry: entry[0])
        self.fired_events.sort(key=lambda entry: entry[0])

    def _warn_about_inexact_events(self):
        """Warn about each staging Event the Flight cannot locate exactly.

        Mission never changes a user's Event, so it warns instead: without
        an exact_time_function (or the "apogee" trigger, checked at every
        step from the start), an event fires at the end of the solver step
        in which its trigger turned true.
        """
        stages = self.vehicle.stages
        staging_events = [
            *(_PendingEvent("separation", s, s.separation) for s in stages[:-1]),
            *(_PendingEvent("ignition", s, s.ignition) for s in stages[1:]),
            *(
                _PendingEvent("ejection", d, d.ejection)
                for d in self.vehicle.deployables
            ),
        ]
        for staging_event in staging_events:
            event = staging_event.event
            if (
                event is not None
                and event.exact_time_function is None
                and not _is_exact_apogee_event(event)
            ):
                warnings.warn(
                    f"The {_describe(staging_event)} has no "
                    "exact_time_function, so it fires at the end of the "
                    "solver step in which its trigger turned true, not at "
                    "the moment it did. The ready-made events in "
                    "rocketpy.rocket.multistage fire exactly.",
                    UserWarning,
                    stacklevel=2,
                )

    def _walk(
        self,
        active_stages,
        carried_deployables,
        initial_solution,
        is_root,
        rocket=None,
        fired_at_handoff=(),
        unlit=False,
        deployed_parachutes=(),
    ):
        """Run one configuration to its next event (or natural
        completion) and recurse into whatever children result.

        Every event pending in the configuration races in one Flight: the
        bottom stage's separation, when a stage sits above it, and the
        ejection of each deployable aboard. The first to fire ends the
        Flight, and the vehicle splits at that state.

        ``rocket`` lets a caller pass an already-composed Rocket (e.g.
        one whose bottom stage's motor was just time-shifted by
        _shift_motor_ignition) instead of recomposing it here.
        ``fired_at_handoff`` holds the events that fired in the same
        instant as the one that split the parent configuration. An
        ``unlit`` configuration's bottom stage coasts until its ignition
        Event fires, which races in place of a separation.
        ``deployed_parachutes`` holds the ``(index, open_time)`` of each
        parachute of the bottom stage that an earlier configuration already
        deployed (see :func:`_deployed_parachutes`); they stay deployed here.
        """
        if initial_solution is not None and self._reached_max_time(initial_solution[0]):
            return
        if rocket is None:
            rocket = self.vehicle._flight_rocket(
                active_stages, carried_deployables, unlit=unlit
            )
        if deployed_parachutes:
            rocket = _with_deployed_parachutes(
                rocket, deployed_parachutes, initial_solution[0]
            )

        pending = _pending_events(active_stages, carried_deployables, unlit)
        if not pending:
            self._walk_terminal(
                active_stages, carried_deployables, rocket, initial_solution, is_root
            )
            return

        fired, ending_state, deployed_parachutes = self._run_to_first_event(
            pending,
            active_stages,
            carried_deployables,
            rocket,
            initial_solution,
            is_root,
            fired_at_handoff,
            deployed_parachutes,
        )
        if not fired:
            return
        if self._reached_max_time(ending_state[0]):
            # The split falls exactly at max_time: nothing flies on, and the
            # flight already ended every body there. Record each event that
            # fired, as its callback has run.
            self._record_fired_at_max_time(fired, ending_state[0])
            return
        first, *fired_with_it = fired
        self.fired_events.append(
            (ending_state[0], f"{first.kind}:{first.body.name}", first.event)
        )
        if first.kind == "separation":
            self._separate(
                active_stages,
                carried_deployables,
                rocket,
                ending_state,
                fired_with_it,
                deployed_parachutes,
            )
        elif first.kind == "ignition":
            self._ignite(
                active_stages,
                carried_deployables,
                rocket,
                ending_state,
                fired_with_it,
                deployed_parachutes,
            )
        else:
            self._eject(
                active_stages,
                carried_deployables,
                first.body,
                rocket,
                ending_state,
                fired_with_it,
                unlit,
                deployed_parachutes,
            )

    def _record_fired_at_max_time(self, fired, time):
        for pending in fired:
            name = f"{pending.kind}:{pending.body.name}"
            self.fired_events.append((time, name, pending.event))
            if pending.kind == "ignition":
                self._record_motor_event(pending.body, "ignition", time)
            else:
                self.timeline.append((time, name))

    def _run_to_first_event(
        self,
        pending,
        active_stages,
        carried_deployables,
        rocket,
        initial_solution,
        is_root,
        fired_at_handoff,
        deployed_parachutes,
    ):
        """Fly a configuration until the first of its pending events fires.

        Returns the pending events that fired, in the order they are
        applied, the state they fired at, and the bottom stage's parachutes
        deployed by then (``deployed_parachutes`` and those this flight
        deployed). Events that fired in the same solver step all fire at
        that state, so they are applied one after another at the same
        instant: each child configuration gets the rest as
        ``fired_at_handoff`` and applies them at its first instant, without
        flying again.
        """
        if initial_solution is not None:
            # Everything due at this first instant fires here, in the order
            # of ``pending``: the events handed on from the parent and those
            # whose condition already holds.
            handed_on = {
                id(event)
                for event in pending
                if _fires_at_handoff(event, fired_at_handoff)
            }
            already_due = {
                id(event)
                for event in self._already_due(
                    [event for event in pending if id(event) not in handed_on],
                    rocket,
                    initial_solution,
                )
            }
            due = [event for event in pending if id(event) in handed_on | already_due]
            if due:
                return due, initial_solution, deployed_parachutes

        name = _configuration_name(active_stages, carried_deployables)
        staging_events = [_wrap_event(event.event) for event in pending]
        flight = self._run_flight(
            rocket,
            name=name,
            initial_solution=initial_solution,
            terminate_on_apogee=_ends_on_apogee(pending, initial_solution),
            custom_events=staging_events,
        )
        fired_pairs = [
            (event, staging_event)
            for event, staging_event in zip(pending, staging_events)
            if staging_event.triggered_times
        ]
        fired = [event for event, _ in fired_pairs]
        left_rail = len(flight.out_of_rail_state) > 1
        if not fired:
            # Nothing split this configuration: it flies whole to its end.
            bodies = (*active_stages, *carried_deployables)
            self._register_flight(bodies, flight)
            if not self._reached_max_time(flight.t_final):
                self._warn_never_fired(pending, flight)
            self._end_if_stopped_early(bodies, flight)
            if is_root and left_rail:
                self.timeline.append((flight.out_of_rail_time, "rail_departure"))
            return [], None, deployed_parachutes
        # The lower rail button leaves the rail at the end of tip-off, or with
        # the upper one when the Flight has no tip-off phase.
        off_the_rail = len(flight.tip_off_end_state) > 1
        if is_root and not off_the_rail:
            described = ", ".join(_describe(event) for event, _ in fired_pairs)
            raise ValueError(
                f"The {described} fired at t={flight.t_final:.3f} s, while the "
                "vehicle was still on the launch rail. Mission cannot split a "
                "vehicle on the rail: make the event fire after rail departure."
            )
        # Only now is it known which events the flight really ended on: run
        # their callbacks, each once, in the order they are applied.
        for _, staging_event in fired_pairs:
            staging_event.run_user_callback()
        self._register_flight((*active_stages, *carried_deployables), flight)
        if is_root and left_rail:
            self.timeline.append((flight.out_of_rail_time, "rail_departure"))
        # The context of the event that ended the Flight, which describes
        # this instant, is handed on with the state
        ending_state = _HandoffState(flight.solution[-1], fired_pairs[0][1].context)
        if _ends_under_parachute(flight):
            # A parachute descent integrates neither the attitude nor the
            # angular velocity: both keep the values they had at deployment.
            # Hand on no rotation rather than that stale rate, which would
            # also add a velocity at the children's offsets.
            ending_state[11:14] = [0.0, 0.0, 0.0]
        return (
            fired,
            ending_state,
            _deployed_parachutes(flight, deployed_parachutes),
        )

    def _already_due(self, pending, rocket, initial_solution):
        """The ``pending`` events whose condition already holds where the
        configuration starts, with their callbacks run there.

        An Event set for a moment the body has already passed, such as
        ``at_time(4)`` for a stage that separates at 6 s, or
        ``at_altitude(h)`` for a body already above ``h``, fires at the
        configuration's first instant. In a Flight, it would only be found
        at the end of the first solver step, with no crossing to locate it
        by. Every Event checked at every step from the start, and not turned
        off by a ``disable_on``, is checked here, whether it has an
        ``exact_time_function`` or not, so that all the events due at this
        instant fire together, in the documented order. It is checked only if
        its trigger can be worked out from the time and the state: one that
        reads ``previous_state`` or ``previous_time``, or anything else only
        a Flight has, is flown.

        The trigger is checked on the time, state and Rocket the
        configuration starts with. The callback is given the context the
        Flight that ended at this instant built there, as the callbacks of
        the events that fired with it are, so that it reads the sensors,
        controls, outputs and derivatives of that moment.
        """
        time = initial_solution[0]
        state = np.array(initial_solution[1:14], dtype=float)
        due = []
        for pending_event in pending:
            event = pending_event.event
            if event.sampling_rate is not None:
                continue
            if not event._initial_enabled or event.disable_on is not None:
                continue
            staging_event = _wrap_event(event)
            # As a Flight does with each of its events when it starts
            staging_event.reset()
            context = _HandoffContext(
                time=time,
                canonical_state=state,
                raw_state=state,
                phase_names=(),
                rocket=rocket,
                environment=self.environment,
                height_agl=state[2] - self.environment.elevation,
            )
            context.bind(staging_event)
            try:
                holds = bool(staging_event.trigger(context))
            except Exception:  # pylint: disable=broad-exception-caught
                # It reads something only a Flight has, such as its previous
                # check (see _HandoffContext): let the Flight check it
                holds = False
            if holds:
                due.append((pending_event, staging_event))
        for _, staging_event in due:
            staging_event.run_user_callback(
                _context_for(staging_event, initial_solution.context)
            )
        return [pending_event for pending_event, _ in due]

    @staticmethod
    def _warn_never_fired(pending, flight):
        """Warn that the ``pending`` events never fired before ``flight``,
        which carried the vehicle whole, landed or stopped early."""
        described = ", ".join(_describe(event) for event in pending)
        ending = (
            "landed"
            if len(flight.impact_state) > 1
            else "stopped before max_time without landing"
        )
        warnings.warn(
            f"The {described} never fired: the flight of {flight.name!r} "
            f"{ending} at t={flight.t_final:.3f} s with every body still aboard.",
            UserWarning,
            stacklevel=4,
        )

    def _separate(
        self,
        active_stages,
        carried_deployables,
        rocket,
        ending_state,
        fired_with_it,
        deployed_parachutes,
    ):
        """Split off the bottom stage at ``ending_state``, then recurse
        into the departing stage (falling away on its own) and the
        remaining stack (continuing, possibly with its new bottom stage's
        motor ignition time-shifted).
        """
        bottom = active_stages[0]
        separation_time = ending_state[0]
        self.timeline.append((separation_time, f"separation:{bottom.name}"))

        split = self._split_at_separation(
            active_stages, carried_deployables, bottom, separation_time
        )
        (
            departing_deployables,
            remaining_stages,
            remaining_deployables,
            departing_rocket,
            departing_delta_v,
            remaining_delta_v,
        ) = split

        departing_initial = self._handoff_state(
            ending_state, rocket, departing_rocket, departing_delta_v
        )  # both in the bottom stage's coordinate system
        self._walk(
            (bottom,),
            departing_deployables,
            departing_initial,
            is_root=False,
            rocket=departing_rocket,
            fired_at_handoff=fired_with_it,
            deployed_parachutes=deployed_parachutes,
        )

        # The rest of the stack flies in the coordinate system of its own
        # bottom stage, ``frame_shift`` up from the one that separated
        frame_shift = remaining_stages[0].position - bottom.position
        if remaining_stages[0].ignition is not None:
            unlit_rocket = self._unlit_rocket(
                remaining_stages,
                remaining_deployables,
                bottom._motor.burn_out_time,
            )
            remaining_initial = self._handoff_state(
                ending_state,
                rocket,
                unlit_rocket,
                remaining_delta_v,
                frame_shift=frame_shift,
            )
            self._walk(
                remaining_stages,
                remaining_deployables,
                remaining_initial,
                is_root=False,
                rocket=unlit_rocket,
                fired_at_handoff=fired_with_it,
                unlit=True,
            )
            return

        ignition_time = separation_time + remaining_stages[0].ignition_delay
        shifted_stages = self._shift_motor_ignition(remaining_stages, ignition_time)
        ignited_rocket = self.vehicle._flight_rocket(
            shifted_stages, remaining_deployables
        )
        remaining_initial = self._handoff_state(
            ending_state,
            rocket,
            ignited_rocket,
            remaining_delta_v,
            frame_shift=frame_shift,
        )
        self._walk(
            shifted_stages,
            remaining_deployables,
            remaining_initial,
            is_root=False,
            rocket=ignited_rocket,
            fired_at_handoff=fired_with_it,
        )

    def _ignite(
        self,
        active_stages,
        carried_deployables,
        rocket,
        ending_state,
        fired_with_it,
        deployed_parachutes,
    ):
        """Ignite the unlit bottom stage at ``ending_state``: its motor is
        time-shifted to start there, and the now burning configuration
        continues from the same state.
        """
        bottom = active_stages[0]
        ignition_time = ending_state[0]
        self._record_motor_event(bottom, "ignition", ignition_time)
        shifted_stages = self._shift_motor_ignition(active_stages, ignition_time)
        ignited_rocket = self.vehicle._flight_rocket(
            shifted_stages, carried_deployables
        )
        ignited_initial = self._handoff_state(ending_state, rocket, ignited_rocket, 0.0)
        self._walk(
            shifted_stages,
            carried_deployables,
            ignited_initial,
            is_root=False,
            rocket=ignited_rocket,
            fired_at_handoff=fired_with_it,
            deployed_parachutes=deployed_parachutes,
        )

    def _unlit_rocket(self, active_stages, carried_deployables, last_burn_out_time):
        """The composed Rocket of a stack coasting unlit, whose EmptyMotor
        reports the burnout of the stage that fired last.

        An Event reads the burnout from ``context.rocket.motor``, e.g.
        ``after_burnout``. During the coast that is the burnout of the stage
        that last fired, not the EmptyMotor's own placeholder. Flight reads
        it too, to tell whether the motor burns: the EmptyMotor's burn
        starts and ends at that burnout, and the stack, which never fires,
        has its power-off drag throughout.
        """
        rocket = self.vehicle._flight_rocket(
            active_stages, carried_deployables, unlit=True
        )
        rocket.motor.burn_start_time = last_burn_out_time
        rocket.motor.burn_out_time = last_burn_out_time
        rocket.power_on_drag_7d = rocket.power_off_drag_7d
        return rocket

    def _split_at_separation(
        self, active_stages, carried_deployables, bottom, separation_time
    ):
        """Everything _separate needs about the two children of a
        separation: which deployables go with which body, the departing
        body's own composed Rocket, and the momentum-conserving
        separation_delta_v split between the two (the departing stage at
        its mass at ``separation_time``, its dry mass unless it separates
        before burning out; the remaining stack hasn't ignited its new
        bottom stage yet - full total_mass at that stage's own t=0).
        """
        # By name: after an earlier separation the bottom stage is a copy
        # with its motor time-shifted, not the Stage carrying the deployable.
        departing_deployables = tuple(
            d
            for d in carried_deployables
            if self.vehicle._carrier(d).name == bottom.name
        )
        remaining_deployables = tuple(
            d for d in carried_deployables if d not in departing_deployables
        )
        remaining_stages = active_stages[1:]

        departing_rocket = self.vehicle._flight_rocket((bottom,), departing_deployables)
        remaining_rocket = self.vehicle._flight_rocket(
            remaining_stages, remaining_deployables
        )
        departing_delta_v, remaining_delta_v = self._momentum_split(
            departing_rocket.total_mass(separation_time),
            remaining_rocket.total_mass(0),
            bottom.separation_delta_v,
        )
        return (
            departing_deployables,
            remaining_stages,
            remaining_deployables,
            departing_rocket,
            departing_delta_v,
            remaining_delta_v,
        )

    def _eject(
        self,
        active_stages,
        carried_deployables,
        deployable,
        rocket,
        ending_state,
        fired_with_it,
        unlit,
        deployed_parachutes,
    ):
        """Release ``deployable`` at ``ending_state``, then recurse into the
        carrier (continuing without it, still ``unlit`` if it was) and fly
        the deployable on its own Rocket.
        """
        ejection_time = ending_state[0]
        self.timeline.append((ejection_time, f"ejection:{deployable.name}"))
        if self._reached_max_time(ejection_time):
            return

        remaining_deployables = tuple(
            d for d in carried_deployables if d is not deployable
        )
        carrier_rocket = (
            self._unlit_rocket(
                active_stages, remaining_deployables, rocket.motor.burn_out_time
            )
            if unlit
            else self.vehicle._flight_rocket(active_stages, remaining_deployables)
        )
        payload_rocket = deployable.rocket
        powered = not isinstance(payload_rocket.motor, EmptyMotor)
        if powered:
            # Flight runs in mission time: the deployable's motor ignites
            # at the ejection, not at its own t=0 long before it.
            payload_rocket = compose(
                [
                    Part(
                        payload_rocket,
                        0.0,
                        self._motor_igniting_at(payload_rocket.motor, ejection_time),
                    )
                ],
                lone=True,
            )
        carrier_delta_v, deployable_delta_v = self._momentum_split(
            carrier_rocket.total_mass(ejection_time),
            payload_rocket.total_mass(ejection_time),
            deployable.ejection_delta_v,
        )

        carrier_initial = self._handoff_state(
            ending_state, rocket, carrier_rocket, carrier_delta_v
        )
        self._walk(
            active_stages,
            remaining_deployables,
            carrier_initial,
            is_root=False,
            rocket=carrier_rocket,
            fired_at_handoff=fired_with_it,
            unlit=unlit,
            deployed_parachutes=deployed_parachutes,
        )

        # The deployable's Flight follows its center of dry mass: where it
        # sits in the carrier's coordinate system, that of its bottom stage.
        payload_dry_center = (
            self.vehicle._deployable_origin(deployable)
            + payload_rocket.center_of_dry_mass_position
            - active_stages[0].position
        )
        deployable_initial = self._handoff_state(
            ending_state,
            rocket,
            payload_rocket,
            deployable_delta_v,
            axial_offset=rocket._csys
            * (payload_dry_center - rocket.center_of_dry_mass_position),
        )
        deployable_flight = self._run_flight(
            payload_rocket,
            name=deployable.name,
            initial_solution=deployable_initial,
        )
        self._register_flight((deployable,), deployable_flight)
        self._end_if_stopped_early((deployable,), deployable_flight)
        if powered:
            self._record_motor_event(deployable, "ignition", ejection_time)
            burn_out_time = payload_rocket.motor.burn_out_time
            if burn_out_time <= deployable_flight.t_final:
                self._record_motor_event(deployable, "burnout", burn_out_time)

    def _reached_max_time(self, time):
        """Whether ``time`` is at or past max_time. Flight takes times that
        agree to 7 decimals as one (see ``Flight.__next_node``), so a Flight
        a rounding error short of max_time has reached it, and so here."""
        return round(time, 7) >= round(self.max_time, 7)

    def _end_if_stopped_early(self, bodies, flight):
        """End ``bodies`` where their last Flight stopped, when it neither
        landed nor reached max_time.

        The solver can give up and end a Flight early with only its own
        warning (an event can end one too). Nothing flies these bodies
        after it, so they get "end:<body>" at its t_final, with a warning.
        Only for a body's last Flight: an earlier one ends at a split.
        """
        if len(flight.impact_state) > 1 or self._reached_max_time(flight.t_final):
            return
        warnings.warn(
            f"The flight of {flight.name!r} stopped at t={flight.t_final:.3f} s, "
            "before max_time and without landing; its bodies end there. "
            "See that Flight's warnings for why (e.g. its solver failed).",
            UserWarning,
            stacklevel=3,
        )
        for body in bodies:
            self.timeline.append((flight.t_final, f"end:{body.name}"))

    def _walk_terminal(
        self, active_stages, carried_deployables, rocket, initial_solution, is_root
    ):
        """No more separations or ejections pending: fly to impact (or
        max_time) and stop recursing.

        The solver can also give up and end the Flight early, with only its
        own warning. The bodies then end there: they get "end:<body>" at
        that time, and a warning says the flight neither landed nor reached
        max_time.
        """
        name = _configuration_name(active_stages, carried_deployables)
        flight = self._run_flight(rocket, name=name, initial_solution=initial_solution)
        bodies = (*active_stages, *carried_deployables)
        self._register_flight(bodies, flight)
        self._end_if_stopped_early(bodies, flight)
        if is_root and len(flight.out_of_rail_state) > 1:
            self.timeline.append((flight.out_of_rail_time, "rail_departure"))

    def _register_flight(self, bodies, flight):
        for body in bodies:
            self.flights_by_body.setdefault(body.name, []).append(flight)
        # Flight's built-in apogee event sets apogee_time only when vz
        # crosses from positive to non-positive within this flight, which
        # needs at least one step after its first instant. Otherwise
        # apogee_time keeps its default 0. That happens to a flight cut
        # short while still climbing (its apogee belongs to a later
        # flight), and to a body handed off at or past the peak, e.g.
        # after a deployable ejects at apogee. A real apogee is therefore
        # always strictly after this flight's own start; testing that,
        # rather than the sign of the final vz, does not depend on which
        # side of zero the root-found apogee row lands.
        if self._reached_own_apogee(flight):
            self.timeline.append((flight.apogee_time, f"apogee:{flight.name}"))
        if len(flight.impact_state) > 1:
            for body in bodies:
                self.timeline.append((flight.t_final, f"impact:{body.name}"))
        elif self._reached_max_time(flight.t_final):
            for body in bodies:
                self.timeline.append((flight.t_final, f"end:{body.name}"))
        stage = bodies[0]
        if isinstance(stage, Stage) and not isinstance(flight.rocket.motor, EmptyMotor):
            for kind, time in (
                ("ignition", stage._ignition_time),
                ("burnout", stage._motor.burn_out_time),
            ):
                if flight.solution[0][0] <= time <= flight.t_final:
                    self._record_motor_event(stage, kind, time)

    def _reached_own_apogee(self, flight):
        """Whether ``flight`` reached an apogee of its own: one after its
        start that is not its parent's, handed on to it."""
        return flight.apogee_time > flight.solution[0][0] and not (
            self._apogee_handed_on(flight)
        )

    def _apogee_handed_on(self, flight):
        """Whether the apogee ``flight`` found is the one its parent already
        reached at the handoff.

        A body handed off on the parent's root-found apogee row starts with
        a vertical speed zero only to within a residual. When that residual
        is above zero, the body's own Flight finds the same apogee again
        shortly after its start. The test is by height, not time: a tiny
        residual can still take a noticeable time to cancel late in a
        flight, but it barely lifts the body.
        """
        start_time, start_height = flight.solution[0][0], flight.solution[0][3]
        return flight.apogee - start_height < _HANDED_ON_APOGEE_RISE and any(
            name.startswith("apogee:")
            and abs(time - start_time) < _HANDOFF_TIME_TOLERANCE
            for time, name in self.timeline
        )

    def _record_motor_event(self, body, kind, time):
        """List ``body``'s ignition or burnout once, and never for a body
        without a motor, whatever made it "ignite"."""
        if isinstance(body.rocket.motor, EmptyMotor):
            return
        name = f"{kind}:{body.name}"
        if name not in self._recorded_motor_events:
            self._recorded_motor_events.add(name)
            self.timeline.append((time, name))

    def _run_flight(
        self,
        rocket,
        name,
        initial_solution=None,
        max_time=None,
        terminate_on_apogee=False,
        custom_events=None,
    ):
        """Run one Flight in absolute mission time.

        The single choke point through which every Flight Mission creates
        is constructed, so this is also where ``flights`` collects them,
        in execution order, each exactly once. ``name`` distinguishes
        each Flight in plots such as CompareFlights, which otherwise
        labels every line "Flight" (Flight's own default).
        """
        with warnings.catch_warnings():
            # A stage flying its own Rocket carries that Rocket's payloads, and
            # Mission releases them itself: Flight's warning about them is not
            # for a Mission
            warnings.filterwarnings(
                "ignore", message=r"The payloads .* have an ejection Event"
            )
            flight = self._new_flight(
                rocket,
                name,
                initial_solution,
                max_time,
                terminate_on_apogee,
                custom_events,
            )
        _drop_repeated_last_row(flight)
        self.flights.append(flight)
        return flight

    def _new_flight(
        self,
        rocket,
        name,
        initial_solution,
        max_time,
        terminate_on_apogee,
        custom_events,
    ):
        return Flight(
            rocket=rocket,
            environment=self.environment,
            rail_length=self.rail_length,
            inclination=self.inclination,
            heading=self.heading,
            initial_solution=initial_solution,
            terminate_on_apogee=terminate_on_apogee,
            max_time=max_time if max_time is not None else self.max_time,
            rtol=self.rtol,
            atol=self.atol,
            time_overshoot=self.time_overshoot,
            ode_solver=self.ode_solver,
            verbose=self.verbose,
            name=name,
            custom_events=custom_events,
        )

    @staticmethod
    def _momentum_split(mass_a, mass_b, delta_v):
        """Momentum-conserving split of a relative separation_delta_v
        between two children of masses mass_a and mass_b: returns
        (delta_v_a, delta_v_b) such that delta_v_b - delta_v_a == delta_v
        and mass_a * delta_v_a + mass_b * delta_v_b == 0 (momentum is
        conserved about the common pre-separation velocity).
        """
        total_mass = mass_a + mass_b
        delta_v_a = -(mass_b / total_mass) * delta_v
        delta_v_b = (mass_a / total_mass) * delta_v
        return delta_v_a, delta_v_b

    @staticmethod
    def _handoff_state(
        state,
        parent_rocket,
        child_rocket,
        delta_v,
        *,
        frame_shift=0.0,
        axial_offset=None,
    ):
        """Transform a flight's ending state into a child's
        initial_solution.

        Flight's state vector tracks the CDM of its own rocket
        configuration, so this converts between parent and child CDM:
        position gets the body-frame offset rotated into the inertial
        frame; velocity additionally picks up omega x offset and this
        child's share of separation_delta_v (both along the stack axis,
        in the body frame). Quaternion, angular velocity and time are
        unchanged - same body frame, same instant, absolute mission time.
        ``axial_offset`` is a displacement along the Flight body axis in
        meters. If omitted, it is worked out from both CDMs, with the
        origin of the child's coordinate system ``frame_shift`` up the
        parent's, the difference of their bottom stages' positions.
        """
        t, x, y, z, vx, vy, vz, e0, e1, e2, e3, w1, w2, w3 = state
        position = Vector([x, y, z])
        velocity = Vector([vx, vy, vz])
        omega = Vector([w1, w2, w3])
        rotation = Matrix.transformation((e0, e1, e2, e3))

        if axial_offset is None:
            axial_offset = parent_rocket._csys * (
                child_rocket.center_of_dry_mass_position
                + frame_shift
                - parent_rocket.center_of_dry_mass_position
            )
        d = Vector([0, 0, axial_offset])

        child_position = position + rotation @ d
        body_frame_velocity_delta = omega.cross(d) + Vector([0, 0, delta_v])
        child_velocity = velocity + rotation @ body_frame_velocity_delta

        return _HandoffState(
            [t, *child_position, *child_velocity, e0, e1, e2, e3, w1, w2, w3],
            getattr(state, "context", None),
        )

    @staticmethod
    def _shift_motor_ignition(active_stages, ignition_time):
        """``active_stages`` with its bottom stage's motor time-shifted
        so it ignites at ``ignition_time`` (absolute mission time)
        instead of its own local t=0.

        Returns a new active_stages tuple - the bottom stage replaced by
        a copy that fires the shifted motor, everything else unchanged. The
        copy shares the stage's Rocket, which is not changed. Callers must
        use this returned tuple for the rest of that configuration's life
        (not the original active_stages), or a later recomposition (e.g. a
        deployable ejecting afterwards) would silently lose the shift.
        """
        bottom = active_stages[0]
        shifted_stage = copy(bottom)
        shifted_stage._shifted_motor = Mission._motor_igniting_at(
            bottom.rocket.motor, ignition_time
        )
        shifted_stage._ignition_time = ignition_time
        return (shifted_stage,) + active_stages[1:]

    @staticmethod
    def _motor_igniting_at(motor, ignition_time):
        """A copy of ``motor`` time-shifted so it ignites at
        ``ignition_time`` (absolute mission time) instead of its own local
        t=0. ``motor`` itself is left unchanged, but for the values it
        works out when first read, which are read here.

        Each value is read from ``motor``, not from the copy: a motor that
        works one value out from others when first read would otherwise
        work it out on the copy from values already shifted.
        """
        shifted = deepcopy(motor)
        for attr_name in _MOTOR_TIME_FUNCTIONS:
            if attr_name == "vacuum_thrust" and attr_name not in vars(motor):
                # Not computed yet: built from the shifted thrust when first
                # read. Reading it here would warn about an unset reference
                # pressure for every motor without one.
                continue
            original = getattr(motor, attr_name)
            setattr(
                shifted, attr_name, Function(Mission._shifted(original, ignition_time))
            )
        Mission._shift_mass_flow_rate(motor, shifted, ignition_time)
        shifted.burn_time = (
            motor.burn_time[0] + ignition_time,
            motor.burn_time[1] + ignition_time,
        )
        shifted.burn_start_time = motor.burn_start_time + ignition_time
        shifted.burn_out_time = motor.burn_out_time + ignition_time
        shifted.max_thrust_time = motor.max_thrust_time + ignition_time
        return shifted

    @staticmethod
    def _shift_mass_flow_rate(motor, shifted, ignition_time):
        """Give ``shifted`` the mass flow rate of ``motor``, time-shifted to
        ``ignition_time``. A motor that cannot work one out, such as a
        PointMassMotor, has none to shift."""
        try:
            original = motor.mass_flow_rate
        except AttributeError:
            return
        mass_flow_rate = Function(Mission._shifted(original, ignition_time))
        # On a SolidMotor, setting mass_flow_rate works the grain geometry
        # out again, so the shifted curve goes where the property keeps it
        if isinstance(getattr(type(motor), "mass_flow_rate", None), property):
            shifted._mass_flow_rate = mass_flow_rate
        else:
            shifted.mass_flow_rate = mass_flow_rate

    @staticmethod
    def _shifted(function, offset):
        return lambda t: function(t - offset)

    def info(self):
        """Prints out a summary of the data available about the Mission."""
        self.prints.all()

    def all_info(self):
        """Prints out all data and graphs available about the Mission."""
        self.info()
        self.plots.all()


def _configuration_name(active_stages, carried_deployables):
    return "+".join(body.name for body in (*active_stages, *carried_deployables))


class _PendingEvent(NamedTuple):
    """A staging event a configuration is waiting on."""

    kind: str  # "separation", "ignition" or "ejection"
    body: object  # the Stage that separates or ignites, or the Deployable
    event: Event  # the user's Event


def _pending_events(active_stages, carried_deployables, unlit=False):
    """The events a configuration races, in the order ties are applied:
    the bottom stage's ignition if it is unlit, or else its separation,
    first; then each deployable's ejection, in the order the deployables
    are carried.
    """
    pending = []
    bottom = active_stages[0]
    if unlit:
        pending.append(_PendingEvent("ignition", bottom, bottom.ignition))
    elif len(active_stages) > 1 and bottom.separation is not None:
        pending.append(_PendingEvent("separation", bottom, bottom.separation))
    pending.extend(
        _PendingEvent("ejection", deployable, deployable.ejection)
        for deployable in carried_deployables
        if deployable.ejection is not None
    )
    return pending


def _fires_at_handoff(pending_event, fired_at_handoff):
    """Whether ``pending_event`` fired together with the event that split
    the parent configuration, so it applies at this one's first instant.
    """
    return any(
        pending_event.kind == fired.kind and pending_event.body is fired.body
        for fired in fired_at_handoff
    )


def _ends_on_apogee(pending, initial_solution):
    """Whether the Flight racing ``pending`` runs with terminate_on_apogee,
    so that an apogee event among them fires at the exact apogee.

    Not when the flight starts at or past its apogee, e.g. a departing stage
    slowed by its separation_delta_v: Flight's apogee search needs the
    flight to start out ascending. The apogee event then already holds, and
    fires at the handoff, like any condition already true there (see
    ``Mission._already_due``).
    """
    starts_descending = initial_solution is not None and initial_solution[6] <= 0
    return not starts_descending and any(
        _is_exact_apogee_event(e.event) for e in pending
    )


def _is_exact_apogee_event(event):
    """Whether ``event`` fires on the Flight's exact apogee row.

    Only an ``"apogee"`` Event checked at every solver step from the start
    is sure to be checked on that row. A sampled Event, or one not enabled
    yet, may not be, and stopping the Flight there would keep it from ever
    firing: it is flown like any other Event, and fires at its next check.
    """
    return (
        _is_apogee_event(event)
        and event.sampling_rate is None
        and event._initial_enabled
    )


def _describe(pending_event):
    body_kind = "deployable" if pending_event.kind == "ejection" else "stage"
    return f"{body_kind} '{pending_event.body.name}' {pending_event.kind} event"


# How long after a split a parachute deployed before it deploys again: not at
# the split itself, where its phase would start together with the flight's
# first one, which Flight warns about.
_REDEPLOY_DELAY = 1e-6


def _never_deploy(_context):
    """The trigger of a parachute that a later parachute already replaced."""
    return False


def _ends_under_parachute(flight):
    """Whether ``flight`` ended in a parachute descent."""
    phases = [phase for phase in flight.flight_phases.list if phase.t < flight.t_final]
    dynamics = getattr(phases[-1].dynamics, "dynamics", None) if phases else None
    return dynamics is PARACHUTE_DYNAMICS


def _deployed_parachutes(flight, earlier):
    """``earlier`` with the parachutes ``flight`` deployed added to it.

    Each entry is ``(index, open_time)``: the parachute's index in the
    flying Rocket's ``parachutes``, which every configuration with the same
    bottom stage lists in the same order, and the mission time at which it
    finished opening (its deployment time plus its lag). A parachute that
    an earlier configuration deployed keeps its original ``open_time``.
    """
    deployed = dict(earlier)
    parachutes = flight.rocket.parachutes
    for time, parachute in flight.parachute_events:
        index = next(i for i, chute in enumerate(parachutes) if chute is parachute)
        deployed.setdefault(index, time + parachute.lag)
    return tuple(deployed.items())


def _with_deployed_parachutes(rocket, deployed, time):
    """A shallow copy of ``rocket`` whose parachutes in ``deployed`` stay
    deployed from ``time`` on.

    The last parachute fully open by ``time`` deploys again right away
    (``_REDEPLOY_DELAY`` later), and each one still opening deploys with the
    lag it had left, so it opens when it would have. One already replaced by
    a later parachute never deploys again. The others keep their triggers.
    """
    open_times = dict(deployed)
    opened = [(open_time, index) for index, open_time in deployed if open_time <= time]
    active = max(opened)[1] if opened else None
    deploy_time = time + _REDEPLOY_DELAY
    parachutes = []
    for index, parachute in enumerate(rocket.parachutes):
        if index == active or open_times.get(index, time) > time:
            lag = max(open_times[index] - deploy_time, 0)
            parachute = parachute._deployed_copy(deploy_time, lag)
        elif index in open_times:
            parachute = parachute._copy_for_flight(trigger=_never_deploy)
        parachutes.append(parachute)
    continued = copy(rocket)
    continued.parachutes = parachutes
    # A sensor keeps count of the Rockets it is on, and Flight looks the
    # copy up there when it starts
    for sensor in {sensor for sensor, _ in continued.sensors}:
        sensor._attached_rockets[continued] = sensor._attached_rockets[rocket]
    return continued


def _wrap_event(event):
    """A copy of a user's staging Event that also ends the Flight it fires in.

    This is the only place Mission builds on the Event system, so a change to
    Events upstream is absorbed here. When the copy fires, it keeps a snapshot
    of the context and asks the Flight to stop there, so Mission can split the
    vehicle at that state. The user's Event is never modified: its
    ``triggered_times`` stay empty, and the copy's record the firing instead.

    The user's callback is not run inside the Flight. Events found true in
    the same solver step each run at their own exact time, in order of
    priority, and one that ends the Flight earlier undoes the others, but
    cannot undo what their callbacks did. So the copy's
    ``run_user_callback()`` runs it, with the snapshot, once Mission knows the
    event really ended the Flight, or with the context it is given, for an
    event that already holds where a configuration starts. Mission warns if
    the callback asks anything of the Flight or records a value, as neither
    can reach it any more.

    The Flight ends exactly at the event only when the event can be located
    within a solver step: it has an ``exact_time_function``, or its trigger is
    ``"apogee"`` and the Flight runs with ``terminate_on_apogee=True``.
    Otherwise it ends at the end of the step in which the trigger became true.
    For an ``"apogee"`` trigger the copy fires on the root-found apogee row
    (see :func:`_at_root_found_apogee`).

    Parameters
    ----------
    event : rocketpy.Event
        The user's Event, e.g. a Stage's ``separation``.

    Returns
    -------
    rocketpy.Event
        A copy whose callback terminates the Flight, with a
        ``run_user_callback()`` method. The functions the user's Event
        calls are shared with it, not copied.
    """
    # The functions an Event calls are the user's, and so are the objects a
    # bound method or a callable object carries: share them, copy the rest.
    shared = {
        id(function): function
        for function in (
            event.callback,
            event.trigger,
            event.exact_time_function,
            event.enable_on,
            event.disable_on,
        )
        if function is not None
    }
    staging_event = deepcopy(event, shared)
    if _is_apogee_event(event):
        staging_event.trigger = _at_root_found_apogee
    user_callback = staging_event.callback
    fired_at = {}

    def callback(context):
        fired_at["context"] = staging_event.context = _snapshot(context)
        context.commands.terminate_flight()

    def run_user_callback(context=None):
        # The Flight has ended: nothing the callback asks of it, writes or
        # records can reach it any more, so say so instead of dropping it
        context = fired_at["context"] if context is None else context
        commands = staging_event.commands
        commands.reset()
        records = staging_event.records
        outputs = deepcopy(staging_event._output_history)
        controls = deepcopy(context.get("controls"))
        user_callback(context)
        used = [
            name
            for name, changed in (
                ("context.commands", vars(commands) != vars(Commands())),
                ("context.controls", not _same(controls, context.get("controls"))),
                ("context.outputs", not _same(outputs, staging_event._output_history)),
                ("context.record", staging_event.records != records),
            )
            if changed
        ]
        if used:
            warnings.warn(
                f"The callback of the staging Event '{staging_event.name}' "
                f"used {' and '.join(used)}. Mission runs it once the Flight "
                "has ended, at the split, so what it asks of the Flight, "
                "writes or records there is not kept.",
                UserWarning,
                stacklevel=2,
            )
        commands.reset()

    staging_event.callback = callback
    staging_event.run_user_callback = run_user_callback
    staging_event.context = None
    return staging_event


def _same(before, after):
    """Whether two copies of what a callback may write hold the same
    values: nested dictionaries and lists of numbers, arrays or other
    objects."""
    if isinstance(before, dict) and isinstance(after, dict):
        return before.keys() == after.keys() and all(
            _same(before[key], after[key]) for key in before
        )
    if isinstance(before, (list, tuple)) and isinstance(after, (list, tuple)):
        return len(before) == len(after) and all(map(_same, before, after))
    try:
        return bool(np.array_equal(before, after))
    except (TypeError, ValueError):
        return before is after


def _context_for(staging_event, context):
    """A copy of ``context``, the context a Flight built at the instant it
    ended, for the callback of ``staging_event``, which was not one of that
    Flight's events: it reads its own memory and outputs."""
    outputs = dict(context._output_events or {})
    outputs.update(output_events([staging_event]))
    moved = EventContext(
        context, solution=context._solution, phase=context._phase, output_events=outputs
    )
    moved.bind(staging_event)
    return moved


class _ReadsPreviousCheck(Exception):
    """Raised when a trigger checked at a handoff reads its previous check."""


class _HandoffContext(EventContext):
    """The context an Event is checked on where a configuration starts.

    Nothing there stands for the Event's previous check: the Flight that
    ended at this instant checked Mission's copy of it, not this one. A
    trigger that reads ``previous_state`` or ``previous_time`` raises
    :class:`_ReadsPreviousCheck`, which ``Mission._already_due`` takes as a
    trigger to leave to the Flight. It is not a ``KeyError``, so
    ``context.get`` does not turn it into ``None``.
    """

    def __missing__(self, key):
        if key in ("previous_state", "previous_time"):
            raise _ReadsPreviousCheck(key)
        return super().__missing__(key)


class _HandoffState(list):
    """The state a configuration starts from, as a list Flight takes as
    its ``initial_solution``, with the context the Flight that ended at
    that instant built there (``None`` if it has none)."""

    def __init__(self, values, context):
        super().__init__(values)
        self.context = context


def _snapshot(context):
    """A copy of an Event's context that keeps describing its moment.

    The Flight rewrites the context it gives every event as the solver step
    goes on. The copy keeps the values of this moment, works out now the
    derivatives that need the flight's current phase, and works out again
    from the copied values those that need only them (``state``,
    ``conditions``). The flight's solution and phase it points to stay
    valid: the copy is only used when the Flight ended at this moment.
    """
    context.get("canonical_state_dot")
    context.get("phase_name")
    values = {
        key: deepcopy(value) if isinstance(value, (np.ndarray, dict)) else value
        for key, value in context.items()
        if key not in ("state", "state_dot", "conditions")
    }
    return EventContext(
        values,
        solution=context._solution,
        phase=context._phase,
        output_events=context._output_events,
    )


def _drop_repeated_last_row(flight):
    """Remove a Flight's last row when it is an exact copy of the one before.

    When the solver gives up (e.g. LSODA's "Repeated convergence failures"),
    Flight stores the failed step as such a copy. Two rows at one time break
    the spline fit behind ``flight.x``, ``y`` and ``z``, so every position
    plot of the mission would fail. The copy holds nothing new, so dropping
    it loses no data. The cause is in Flight, which stores the copy: once
    RocketPy-Team/RocketPy#1261 (end a Flight where its solver fails) is in
    this branch, Flight stores no copy and this guard can go.
    """
    if len(flight.solution) < 2:
        return
    last, before = flight.solution.raw_row(-1), flight.solution.raw_row(-2)
    if len(last) == len(before) and np.array_equal(last, before):
        flight.solution._drop_last()


def _is_apogee_event(event):
    """Whether ``event`` fires at apogee through the ``"apogee"`` trigger.

    The Flight carrying such an event runs with ``terminate_on_apogee=True``:
    its own apogee search then ends the solver step at the exact apogee, and
    the event fires on that row instead of at the end of a later step.
    """
    # Event replaces the "apogee" string by its preset condition when built,
    # and a deep copy keeps that same function object.
    return event.trigger is PRESETS["apogee"]


# The Flight's apogee search (brentq, rtol 1e-8) leaves the time of the exact
# apogee row off by about 3e-8 s near t = 3 s, so the row's vz is zero only to
# within about 3e-7 m/s, and of either sign. A threshold 30 times that still
# fires on that row, and fires early only if a solver step ends within about
# 1e-6 s before apogee.
_APOGEE_VZ_TOLERANCE = 1e-5

# A body handed off at its parent's apogee with a vertical speed vz climbs
# about vz**2 / (2 g) more. Root-finding residuals reach about 4e-4 m/s, a rise
# near 1e-8 m. A 1 mm rise needs about 0.14 m/s upward: a push that adds less,
# such as one along a nearly level axis, leaves the body at the same apogee,
# so an apogee less than 1 mm above such a handoff is listed only once.
_HANDED_ON_APOGEE_RISE = 1e-3

# How close the time of the parent's apogee entry must be to the start of a
# Flight handed off there. Both come from the same root-found row.
_HANDOFF_TIME_TOLERANCE = 1e-5


def _at_root_found_apogee(context):
    """The ``"apogee"`` preset, tolerant of the sign of vz on the exact row.

    The preset fires when vz <= 0 above the ground. On the row where the
    Flight's own apogee search ends the step, vz can come out slightly
    positive, and the preset would then miss the apogee entirely in a Flight
    that terminates there.
    """
    return context.state.vz <= _APOGEE_VZ_TOLERANCE and context.height_agl > 0
