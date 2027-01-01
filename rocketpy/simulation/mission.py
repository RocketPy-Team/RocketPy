import warnings
from copy import copy, deepcopy
from functools import cached_property

import numpy as np

from rocketpy.motors.empty_motor import EmptyMotor
from rocketpy.plots.compare.compare_flights import CompareFlights
from rocketpy.plots.mission_plots import _MissionPlots
from rocketpy.prints.mission_prints import _MissionPrints
from rocketpy.rocket.multistage import MultiStageRocket, Stage
from rocketpy.rocket.rocket import Rocket
from rocketpy.simulation.events.event_context import EventContext
from rocketpy.simulation.flight import Flight
from rocketpy.simulation.helpers.staging import (
    context_moved_to,
    context_snapshot,
    deployed_parachute,
    describe_events,
    ends_under_parachute,
    handoff_state,
    momentum_split,
    replaced_parachute,
    rocket_igniting_at,
    shift_motor_ignition,
    warn_never_fired,
)
from rocketpy.simulation.helpers.state import CANONICAL_STATE_NAMES


class Mission:
    """Simulates a whole multistage mission, in which a vehicle splits into
    several bodies in flight and each is flown until it lands or until
    ``max_time``.

    The vehicle flies as one body until its first staging Event fires,
    when a stage separates, an upper stage ignites, or a payload is ejected.
    At that moment it splits, and each part flies on as its own Flight,
    starting from the position, velocity and attitude the vehicle had.
    This repeats at every staging Event, for any number of stages and
    payloads, so ``Mission`` creates every Flight itself.

    When two staging Events fire at the same moment, both are applied,
    separations and ignitions first, then ejections in the order the
    payloads were added. ``Mission`` flies copies of the Events and never
    changes the ones the user passed in.

    Parachutes behave as follows.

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
    Mission.rail_length : float
        Length of the launch rail, in meters.
    Mission.inclination : float
        Rail inclination relative to the ground, in degrees.
    Mission.heading : float
        Heading of the rail relative to North, in degrees.
    Mission.initial_solution : list, dict, Flight or None
        The state the mission starts at, as given. None when the vehicle
        starts at rest on the rail.
    Mission.max_time : float
        Mission time, in seconds, at which every Flight stops.
    Mission.max_time_step : float
        Largest time step the solver of every Flight may take, in seconds.
    Mission.min_time_step : float
        Smallest time step the solver of every Flight may take, in seconds.
    Mission.rtol : float, array
        Relative error tolerance of the solver of every Flight.
    Mission.atol : float, array or None
        Absolute error tolerance of the solver of every Flight; None for
        Flight's default.
    Mission.time_overshoot : bool
        Whether the solver of every Flight may step past the moments when
        parachute triggers and controllers are checked.
    Mission.verbose : bool
        Whether every Flight reports its progress.
    Mission.name : str
        Name of the mission, used in plot titles.
    Mission.equations_of_motion : str
        Equations of motion every Flight uses, "standard" or
        "solid_propulsion".
    Mission.ode_solver : str or scipy.integrate.OdeSolver
        Solver of every Flight.
    Mission.simulation_mode : str
        Degrees of freedom every Flight is asked to use, "6DOF" or "3DOF".
        Each Flight's own ``simulation_mode`` says what it flew with.
    Mission.flights : list of Flight
        Every Flight of the mission, each once, in the order they were
        simulated. At a separation, the stage that falls away is flown to
        the end before the rest flies on; at an ejection, the carrier is
        flown to the end before the payload. :meth:`compare` plots them
        together.
    Mission.timeline : list of (float, str)
        Every event of the mission as ``(time, name)``, sorted by time.
        The names used are listed below.

        - ``"liftoff"`` and ``"rail_departure"``, when the mission starts on
          the rail;
        - ``"ignition:<body>"`` and ``"burnout:<body>"``, for each stage,
          and for each payload whose ``rocket`` has a motor (its
          ``burn_time`` counts from the ejection);
        - ``"separation:<stage>"`` and ``"ejection:<payload>"``;
        - ``"apogee:<flight>"``, named after the Flight that reached it,
          e.g. ``"apogee:booster+sustainer"`` for the full stack;
        - ``"parachute:<parachute>:<body>"``, when the trigger of a parachute
          of that body fired. The parachute is fully open its ``lag`` later;
        - ``"impact:<body>"`` when a body lands;
        - ``"end:<body>"`` when a body is still flying at ``max_time``,
          or when its Flight stopped early because the solver failed
          (that Flight warns about it).

        If ``max_time`` comes before a staging Event fires, the mission
        ends there with the vehicle still whole. A staging Event that never
        fires before the vehicle lands leaves it whole too. Mission then
        warns, and every body aboard gets its ``"impact:<body>"``.
    Mission.summary : dict
        Single values for each stage and payload, as
        ``mission.summary["sustainer"]["apogee_agl"]``. A stage or payload flies
        in several Flights, and each value is taken over all of them. Every
        stage and payload of the vehicle has an entry, and a value that does
        not exist is ``nan``. That is the time of an event that never fired,
        and the landing values of what was still in the air at ``max_time``.
        The values are listed below.

        - ``"apogee_agl"`` and ``"apogee_time"``, the highest altitude it
          reached, in meters above ground level, and when, in seconds;
        - ``"max_speed"`` in m/s, ``"max_mach_number"``,
          ``"max_dynamic_pressure"`` in Pa and ``"max_acceleration"`` in
          m/s², each the largest of its Flights;
        - ``"t_final"``, when its last Flight ended, in seconds;
        - ``"x_impact"`` and ``"y_impact"``, in meters East and North of the
          launch point, and ``"impact_velocity"`` in m/s, negative
          downwards, where it landed;
        - ``"ignition_time"`` and ``"burn_out_time"`` of its motor, in
          seconds;
        - ``"separation_time"`` for a stage and ``"ejection_time"`` for a
          payload, in seconds.
    Mission.plots : _MissionPlots
        The mission's plots, e.g. ``mission.plots.timeline()``.
    Mission.prints : _MissionPrints
        The mission's printed summaries, e.g. ``mission.prints.timeline()``.
    """

    # A body handed off at its parent's apogee with a vertical speed vz climbs
    # about vz**2 / (2 g) more. Root-finding residuals reach about 4e-4 m/s, a
    # rise near 1e-8 m. A 1 mm rise needs about 0.14 m/s upward. A push that
    # adds less, such as one along a nearly level axis, leaves the body at the
    # same apogee, so an apogee less than 1 mm above such a handoff is listed
    # only once.
    _HANDED_ON_APOGEE_RISE = 1e-3
    # How close the time of the parent's apogee entry must be to the start of
    # a Flight handed off there. Both come from the same root-found row.
    _HANDOFF_TIME_TOLERANCE = 1e-5

    def __init__(  # pylint: disable=too-many-arguments
        self,
        vehicle,
        environment,
        rail_length,
        inclination=80.0,
        heading=90.0,
        initial_solution=None,
        max_time=600,
        max_time_step=np.inf,
        min_time_step=0,
        rtol=1e-6,
        atol=None,
        time_overshoot=True,
        verbose=False,
        name="Mission",
        equations_of_motion="standard",
        ode_solver="LSODA",
        simulation_mode="6DOF",
    ):
        """Flies the whole mission. Every Flight is simulated here, so the
        results are ready as soon as the Mission is created.

        Parameters
        ----------
        vehicle : MultiStageRocket or Rocket
            The vehicle to fly. A plain Rocket flies as a single stage named
            "rocket", in one Flight, or in one Flight for it and one for each
            payload it releases, each payload added with
            ``Rocket.add_deployable``.
        environment : Environment
            The launch site and atmosphere.
        rail_length : int, float
            Length of the launch rail, in meters. The vehicle moves only
            along the rail until it has left it. Must be positive. With an
            ``initial_solution``, it also tells whether the vehicle starts on
            the rail.
        inclination : int, float, optional
            Rail inclination relative to the ground, in degrees, where 90 is
            vertical. Default 80.
        heading : int, float, optional
            Heading of the rail relative to North, in degrees, where 0 points
            North and 90 East. Default 90.
        initial_solution : array, dict, Flight, optional
            The state of the whole vehicle when the mission starts.

            An array holds 14 values,
            ``[t, x, y, z, vx, vy, vz, e0, e1, e2, e3, w1, w2, w3]``, as in
            ``Flight``. These are the time, in seconds, the position East,
            North and above sea level, in meters, the velocity, in m/s, the
            attitude as Euler parameters, and the angular velocity, in rad/s.
            The vehicle starts on the rail when that position is closer to
            the launch point than the rail is long, and in flight otherwise.

            A dict gives the same 14 values by name, with the keys ``"t"``,
            ``"x"``, ``"y"``, ``"z"``, ``"vx"``, ``"vy"``, ``"vz"``, ``"e0"``,
            ``"e1"``, ``"e2"``, ``"e3"``, ``"w1"``, ``"w2"`` and ``"w3"``, as
            in ``Flight``. It can also give the control inputs and the
            controllables' states the vehicle starts with, by their names.
            With ``"out_of_rail": True`` the vehicle starts in flight
            whatever its position.

            With a Flight, the mission goes on in flight from where that
            Flight ended, and the control inputs keep the values they had
            at its end.

            Motors and staging Events still count time from zero. A mission
            that starts at 5 s finds the first stage's motor 5 s into its
            burn. Default None, which starts the vehicle at rest on the rail
            at time zero.
        max_time : int, float, optional
            Mission time, in seconds, at which every Flight stops, whether or
            not it has landed. Mission time is zero at liftoff, unless
            ``initial_solution`` starts it elsewhere. Default 600.
        max_time_step : int, float, optional
            Largest time step the solver of every Flight may take, in
            seconds. Default ``numpy.inf``, which sets no limit.
        min_time_step : int, float, optional
            Smallest time step the solver of every Flight may take, in
            seconds. Default 0, which sets no limit.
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
        verbose : bool, optional
            If True, every Flight reports its progress. Default False.
        name : str, optional
            Name of the mission, used in plot titles. Default "Mission".
        equations_of_motion : str, optional
            Equations of motion every Flight uses, either "standard" or
            "solid_propulsion". "standard" is valid for every motor.
            "solid_propulsion" is a more restricted set that is only valid
            when every motor of the vehicle is a solid motor. Default
            "standard".
        ode_solver : str, scipy.integrate.OdeSolver, optional
            Method every Flight integrates its equations of motion with,
            either one of "RK23", "RK45", "DOP853", "Radau", "BDF" and
            "LSODA", the methods of ``scipy.integrate.solve_ivp``, or a custom
            ``scipy.integrate.OdeSolver``. Default "LSODA", which suits
            most flights.
        simulation_mode : str, optional
            Degrees of freedom every Flight is integrated with, either "6DOF"
            (translation and rotation) or "3DOF" (translation only, as a
            point mass). Stages that are all ``PointMassRocket`` fly in
            "3DOF" whichever is given here. Default "6DOF".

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
        self.vehicle = vehicle
        self.environment = environment
        self.rail_length = rail_length
        self.inclination = inclination
        self.heading = heading
        self.initial_solution = initial_solution
        self.name = name
        self.max_time = max_time
        self.max_time_step = max_time_step
        self.min_time_step = min_time_step
        self.rtol = rtol
        self.atol = atol
        self.time_overshoot = time_overshoot
        self.verbose = verbose
        self.equations_of_motion = equations_of_motion
        self.ode_solver = ode_solver
        self.simulation_mode = simulation_mode

        self.flights = []
        # The Flights each stage and payload flew in, by its name, in time
        # order. Read through flights_of.
        self._flights_by_name = {}
        self.timeline = []
        self._recorded_once = set()
        self._simulate()

        self.plots = _MissionPlots(self)
        self.prints = _MissionPrints(self)

    def _simulate(self):
        # The stacks still to fly
        whole_vehicle = _Stack(
            self.vehicle, tuple(self.vehicle.stages), tuple(self.vehicle.deployables)
        )
        whole_vehicle.initial_solution = self.initial_solution
        to_fly = [whole_vehicle]
        while to_fly:
            parts = self._fly_stack(to_fly.pop())
            to_fly.extend(reversed(parts))
        self.timeline.sort(key=lambda entry: entry[0])

    def _fly_stack(self, stack):
        """Fly one stack to its next event, or to its end, and
        return the stacks it splits into, each set to start where this one
        ended.

        Every event pending in the stack races in one Flight. These
        are the separation of each stage with a stage above it, and the
        ejection of each deployable aboard. The first to fire ends the
        Flight, and the vehicle splits at that state. A stack with
        no stages is a deployable flying free, on its own Rocket.
        """
        pending = stack.pending_events()
        if not pending:
            self._fly_to_landing(stack)
            return []

        fired, ending_state, context, row = self._run_to_first_event(pending, stack)
        if not fired:
            return []
        time = ending_state[0]
        if self._reached_max_time(time):
            # The stack is not split there, so no later Flight lists these
            for kind, body, _ in fired:
                self._record_fired(kind, body, time)
            return []
        (kind, body, _), *due_events = fired
        self._record_fired(kind, body, time)
        if kind == "separation":
            parts = stack.separate(body, time)
        elif kind == "ignition":
            parts = stack.ignite(time)
        else:
            parts = stack.eject(body, time)
        # Each part flies in the coordinate system of its first body, whose
        # origin sits this far towards the nose from that of the
        # stack that split
        positions = self.vehicle._axial_positions
        origin = positions[stack.bodies[0].name]
        for part, delta_v in parts:
            part.initial_solution = handoff_state(
                ending_state,
                stack.rocket,
                part.rocket,
                delta_v,
                origin_offset=positions[part.bodies[0].name] - origin,
            )
            part.handoff_row = row
            part.due_events = due_events
            part.handoff_context = context
        return [part for part, _ in parts]

    def _run_to_first_event(self, pending, stack):
        """Fly a stack until the first of its pending events fires.

        Returns the pending events that fired, in the order they are
        applied, the state they fired at, the context of that moment, and the
        last row of the Flight that ended there, by name.
        Events that fired in the same solver step all fire at that state, so
        they are applied one after another at the same instant. Each child
        stack gets the rest as ``due_events`` and applies them at its first
        instant, without flying again. A stack that follows a split also
        applies there every event already true at its first instant.
        """
        if stack.handoff_context is not None:
            due = self._due_at_handoff(pending, stack)
            if due:
                return (
                    due,
                    stack.initial_solution,
                    stack.handoff_context,
                    stack.handoff_row,
                )

        staging_events = [stack.staging_event(*event) for event in pending]
        flight = self._run_flight(
            stack,
            custom_events=[staging_event.event for staging_event in staging_events],
        )
        fired_pairs = [
            (event, staging_event)
            for event, staging_event in zip(pending, staging_events)
            if staging_event.event.triggered_times
        ]
        fired = [event for event, _ in fired_pairs]
        if not fired:
            # Nothing split this stack, so it flies whole to its end.
            if not self._reached_max_time(flight.t_final):
                warn_never_fired(pending, flight)
            self._end_if_stopped_early(stack.bodies, flight)
            return [], None, None, None
        # Only the mission's first Flight can start on the rail. The lower rail
        # button leaves it at the end of tip-off, or with the upper one when
        # the Flight has no tip-off phase.
        off_the_rail = len(flight.tip_off_end_state) > 1
        if flight is self.flights[0] and not off_the_rail:
            described = describe_events(fired)
            raise ValueError(
                f"The {described} fired at t={flight.t_final:.3f} s, while the "
                "vehicle was still on the launch rail. Mission cannot split a "
                "vehicle on the rail, so make the event fire after rail "
                "departure."
            )
        # Only now is it known which events the flight really ended on, so
        # their callbacks run here, each once, in the order they are applied.
        for _, staging_event in fired_pairs:
            staging_event.run_user_callback()
        stack.keep_parachutes_of(flight)
        ending_state = list(flight.solution[-1])
        if ends_under_parachute(flight):
            # A parachute descent integrates neither the attitude nor the
            # angular velocity, which keep the values they had at deployment.
            # Hand on no rotation rather than that stale rate, which would
            # also add a velocity at the children's offsets.
            ending_state[11:14] = [0.0, 0.0, 0.0]
        # The context of the event that ended the Flight describes this moment
        return (
            fired,
            ending_state,
            fired_pairs[0][1].context,
            # The controllers of each part go on from where they are now
            {**flight.solution.at_index(-1), "events": flight._event_states},
        )

    def _due_at_handoff(self, pending, stack):
        """The ``pending`` events due where a stack starts after a split, in
        the order they are applied, which is that of ``pending``.

        These are the events that fired together with the one that split the
        parent stack, and those already true there. An Event set for a moment
        the body has already passed, like ``Event.at_time(4)`` for a stage
        that separates at 6 s, is already true at the stack's first instant.
        A Flight would only find it at the end of its first solver step, with
        no crossing to locate it by.

        The callback of an event already true runs here, with the context the
        Flight that ended at this instant built there. It reads the sensors,
        controls, outputs and derivatives of that moment, as the callbacks of
        the events that fired in that Flight did.
        """
        # By name, since Mission flies a copy of a stage it has ignited
        handed_on = [(kind, body.name) for kind, body, _ in stack.due_events]
        due = []
        for kind, body, event in pending:
            if (kind, body.name) in handed_on:
                due.append((kind, body, event))
                continue
            staging_event = stack.staging_event(kind, body, event)
            if staging_event.is_true_at(
                stack.initial_solution, stack.rocket, self.environment
            ):
                staging_event.run_user_callback(stack.handoff_context)
                due.append((kind, body, event))
        return due

    def _fly_to_landing(self, stack):
        """Fly to impact (or max_time), once no separation or ejection is
        pending. A released deployable flies this way from the start, on its
        own Rocket.

        The solver can also give up and end the Flight early, with only its
        own warning. The bodies then end there, each with "end:<body>" at
        that time, and a warning says the flight neither landed nor reached
        max_time.
        """
        flight = self._run_flight(stack)
        self._end_if_stopped_early(stack.bodies, flight)

    def _run_flight(self, stack, custom_events=None):
        """Run one Flight of ``stack`` in absolute mission time.

        Every Flight Mission creates is built here, so this is also where
        ``flights`` collects them, in the order they run, each once, and
        where each is listed in the timeline. The
        Flight is named after its bodies, e.g. "booster+sustainer", which
        tells the Flights apart in plots such as CompareFlights.
        """
        with warnings.catch_warnings():
            # A stage flying its own Rocket carries that Rocket's payloads, and
            # Mission releases them itself, so Flight's warning about them is
            # not for a Mission
            warnings.filterwarnings(
                "ignore", message=r"The payloads .* have an ejection Event"
            )
            flight = Flight(
                rocket=stack.rocket,
                environment=self.environment,
                rail_length=self.rail_length,
                inclination=self.inclination,
                heading=self.heading,
                initial_solution=stack.flight_start(),
                max_time=self.max_time,
                max_time_step=self.max_time_step,
                min_time_step=self.min_time_step,
                rtol=self.rtol,
                atol=self.atol,
                time_overshoot=self.time_overshoot,
                verbose=self.verbose,
                name="+".join(body.name for body in stack.bodies),
                equations_of_motion=self.equations_of_motion,
                ode_solver=self.ode_solver,
                simulation_mode=self.simulation_mode,
                custom_events=custom_events,
            )
        self.flights.append(flight)
        self._register_flight(stack.bodies, flight)
        return flight

    def _register_flight(self, bodies, flight):
        """File ``flight`` under each of its bodies, and list its events in
        the timeline, each under the name of the Flight, stage or payload it
        belongs to. An event outside the time span of the Flight is left
        out."""
        for body in bodies:
            self._flights_by_name.setdefault(body.name, []).append(flight)
        start, end = flight.solution[0][0], flight.t_final
        # The motor and the parachutes are those of the first body, a stage
        # or a free deployable
        first = bodies[0]
        motor = flight.rocket.motor
        if not isinstance(motor, EmptyMotor):
            # The ignition is the motor's own time zero in mission time, which
            # is how far Mission shifted the motor of the body's own Rocket.
            # Listed first, so that it comes before a liftoff at the same time.
            ignition_time = motor.burn_start_time - first.rocket.motor.burn_start_time
            if start <= ignition_time <= end:
                self._record_motor_event(first, "ignition", ignition_time)
            if start <= motor.burn_out_time <= end:
                self._record_motor_event(first, "burnout", float(motor.burn_out_time))
        # A Flight that starts in the air gives its start as its rail departure
        left_rail = len(flight.out_of_rail_state) > 1
        if not (left_rail and flight.out_of_rail_time == start):
            self.timeline.append((float(start), "liftoff"))
            if left_rail:
                self.timeline.append((float(flight.out_of_rail_time), "rail_departure"))
        # apogee_time stays at 0 when no apogee is found
        if start < flight.apogee_time <= end and not self._apogee_handed_on(flight):
            self.timeline.append((float(flight.apogee_time), f"apogee:{flight.name}"))
        for time, parachute in flight.parachute_events:
            if start <= time <= end:
                # A parachute already open at a split deploys again in the
                # Flight that follows
                self._record_once(
                    f"parachute:{parachute.name}:{first.name}", float(time)
                )
        landed = len(flight.impact_state) > 1
        if landed or self._reached_max_time(end):
            kind = "impact" if landed else "end"
            for body in bodies:
                self.timeline.append((float(end), f"{kind}:{body.name}"))

    def _reached_own_apogee(self, flight):
        """Whether ``flight`` reached an apogee of its own, after its start
        and other than the one its parent handed on to it.

        Flight leaves ``apogee_time`` at 0 when it finds no apogee. That
        happens to a Flight cut short while still climbing, and to one that
        starts at or past the peak. A real apogee is therefore always later
        than the Flight's start.
        """
        return flight.apogee_time > flight.solution[0][0] and not (
            self._apogee_handed_on(flight)
        )

    def _apogee_handed_on(self, flight):
        """Whether the apogee ``flight`` found is the one its parent already
        reached at the handoff.

        A body handed off on the parent's root-found apogee row starts with
        a vertical speed zero only to within a residual. When that residual
        is above zero, the body's own Flight finds the same apogee again
        shortly after its start. The test is by height, not time, because a
        tiny residual can still take a noticeable time to cancel late in a
        flight, but it barely lifts the body.
        """
        start_time, start_height = flight.solution[0][0], flight.solution[0][3]
        return flight.apogee - start_height < self._HANDED_ON_APOGEE_RISE and any(
            name.startswith("apogee:")
            and abs(time - start_time) < self._HANDOFF_TIME_TOLERANCE
            for time, name in self.timeline
        )

    def _record_motor_event(self, body, kind, time):
        """List ``body``'s ignition or burnout once, and never for a body
        without a motor, whatever made it "ignite"."""
        if isinstance(body.rocket.motor, EmptyMotor):
            return
        self._record_once(f"{kind}:{body.name}", time)

    def _record_once(self, name, time):
        """List ``name`` in the timeline at ``time``, unless it is already
        listed."""
        if name not in self._recorded_once:
            self._recorded_once.add(name)
            self.timeline.append((float(time), name))

    def _record_fired(self, kind, body, time):
        """List a staging event in the timeline as it is applied, so that
        events applied at the same instant are listed in that order."""
        if kind == "ignition":
            self._record_motor_event(body, "ignition", time)
        else:
            self.timeline.append((time, f"{kind}:{body.name}"))

    def _end_if_stopped_early(self, bodies, flight):
        """End ``bodies`` where their last Flight stopped, when it neither
        landed nor reached max_time.

        The solver can give up and end a Flight early with only its own
        warning (an event can end one too). Nothing flies these bodies
        after it, so they get "end:<body>" at its t_final, with a warning.
        Only for a body's last Flight, since an earlier one ends at a split.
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

    def _reached_max_time(self, time):
        """Whether ``time`` is at or past max_time. Flight takes times that
        agree to 7 decimals as one (see ``Flight.__next_node``), so a Flight
        a rounding error short of max_time has reached it, and so here."""
        return round(time, 7) >= round(self.max_time, 7)

    def flights_of(self, *names):
        """Return the Flights that the named stages and payloads flew in.

        A stage or payload flies in several Flights during a mission. The
        sustainer of a two-stage rocket flies first in the Flight of the full
        stack and then in the Flight of the sustainer alone.

        Parameters
        ----------
        *names : str
            Names of stages and payloads of the vehicle, in any order. A plain
            Rocket flown as a mission is named ``"rocket"``. With no names,
            every Flight of the mission is returned.

        Returns
        -------
        list of Flight
            The Flights that carried at least one of the named stages and
            payloads, each once, ordered by the time they start. A Flight
            that carried several of them appears once.

        Raises
        ------
        ValueError
            If a name is not a stage or payload of the mission's vehicle.

        Examples
        --------
        The Flight in which the booster lands is the last one it flew in.

        .. code-block:: python

            booster_alone = mission.flights_of("booster")[-1]
        """
        for name in names:
            if name not in self._flights_by_name:
                raise ValueError(
                    f"No stage or payload named {name!r} in this Mission. Its "
                    f"stages and payloads are {list(self._flights_by_name)}."
                )
        names = names or tuple(self._flights_by_name)
        chosen = {
            id(flight) for name in names for flight in self._flights_by_name[name]
        }
        return sorted(
            (flight for flight in self.flights if id(flight) in chosen),
            key=lambda flight: flight.t_initial,
        )

    @cached_property
    def summary(self):
        """Single values for each stage and payload of the mission. See the
        Mission attributes for the values it holds."""
        event_times = {name: time for time, name in self.timeline}
        elevation = self.environment.elevation
        stage_names = {stage.name for stage in self.vehicle.stages}
        summary = {}
        for name in self._flights_by_name:
            flights = self.flights_of(name)
            last = flights[-1]
            # A stage may fly in two Flights that each reach an apogee, when
            # it ignites after the stack below it has started to fall
            apogee_agl, apogee_time = max(
                (
                    (float(flight.apogee - elevation), float(flight.apogee_time))
                    for flight in flights
                    if self._reached_own_apogee(flight)
                ),
                default=(np.nan, np.nan),
            )
            maxima = {
                value: max(float(getattr(flight, value)) for flight in flights)
                for value in (
                    "max_speed",
                    "max_mach_number",
                    "max_dynamic_pressure",
                    "max_acceleration",
                )
            }
            landed = len(last.impact_state) > 1
            landing = {
                value: float(getattr(last, value)) if landed else np.nan
                for value in ("x_impact", "y_impact", "impact_velocity")
            }
            split = "separation" if name in stage_names else "ejection"
            summary[name] = {
                "apogee_agl": apogee_agl,
                "apogee_time": apogee_time,
                **maxima,
                "t_final": float(last.t_final),
                **landing,
                "ignition_time": event_times.get(f"ignition:{name}", np.nan),
                "burn_out_time": event_times.get(f"burnout:{name}", np.nan),
                f"{split}_time": event_times.get(f"{split}:{name}", np.nan),
            }
        return summary

    def compare(self, *names):
        """Return the comparison plots of the mission's Flights.

        Each Flight is drawn as its own curve over the mission time, so the
        curves branch where the vehicle splits. A Flight has the color of the
        top stage that flies in it, or of the payload when it flies alone, so
        a stage keeps one color from liftoff to landing. The legend names
        each stage and payload once.

        Parameters
        ----------
        *names : str
            Names of stages and payloads of the vehicle, in any order. Only
            the Flights they flew in are compared. A plain Rocket flown as a
            mission is named ``"rocket"``. With no names, every Flight of
            the mission is compared.

        Returns
        -------
        rocketpy.plots.compare.compare_flights.CompareFlights
            The plots of those Flights, ordered by the time they start.

        Raises
        ------
        ValueError
            If a name is not a stage or payload of the mission's vehicle.

        Examples
        --------
        .. code-block:: python

            mission.compare().accelerations()
            mission.compare("sustainer").angles_of_attack()
        """
        flights = self.flights_of(*names)
        styles = self.plots._flight_styles(flights)
        return CompareFlights(
            flights,
            labels=[style["label"] for style in styles],
            colors=[style["color"] for style in styles],
        )

    def info(self):
        """Prints out a summary of the data available about the Mission."""
        self.prints.all()

    def all_info(self):
        """Prints out all data and graphs available about the Mission."""
        self.info()
        self.plots.all()


class _Stack:
    """Stages and deployables that fly together as one Rocket, and what they
    split into.

    ``stages`` are the stages still attached, bottom first, and
    ``deployables`` the deployables still aboard. A stack with no
    stages is one deployable flying free. ``rocket`` is the Rocket the
    stack flies as, built from ``vehicle`` when it is not given.
    ``deployed_parachutes`` holds the ``open_time`` of each parachute of
    the bottom stage that an earlier stack already deployed, by its
    index. The index is the parachute's place in the Rocket's
    ``parachutes``, which every stack with the same bottom stage
    lists in the same order, and ``open_time`` is the mission time at which
    it finished opening (its deployment time plus its lag).

    Where the stack starts is set once it is known. ``initial_solution`` is
    the state it starts at. The mission's first stack starts at the
    mission's own, which may be None or a Flight. ``handoff_row`` is the
    last row, by name, of the Flight that ended at the split the stack came
    from. It holds the control inputs and the controllables' states the
    stack's own Flight starts with, and what its controllers go on with.
    ``due_events`` are the events that fired
    in the same instant as the one that split the stack it came from, and
    ``handoff_context`` is the context the Flight that ended at that instant
    built there. The first stack has none of the three.
    """

    # How long after a split a parachute deployed before it deploys again. Not
    # at the split itself, where its phase would start together with the
    # flight's first one, which Flight warns about.
    _REDEPLOY_DELAY = 1e-6

    def __init__(
        self, vehicle, stages, deployables, rocket=None, deployed_parachutes=()
    ):
        self.vehicle = vehicle
        self.stages = stages
        self.deployables = deployables
        self.deployed_parachutes = dict(deployed_parachutes)
        self.rocket = (
            rocket
            if rocket is not None
            else vehicle._flight_rocket(stages, deployables, unlit=self.unlit)
        )
        self.initial_solution = None
        self.handoff_row = None
        self.due_events = ()
        self.handoff_context = None

    @property
    def unlit(self):
        """Whether the bottom stage still waits for its ignition Event. It
        coasts until that Event fires, which races with the others."""
        bottom = self.stages[0]
        return bottom.ignition is not None and bottom._shifted_motor is None

    @property
    def bodies(self):
        """The stages and then the deployables, which name the Flight. The
        stack flies in the coordinate system of the first one."""
        return (*self.stages, *self.deployables)

    def flight_start(self):
        """What the stack's Flight is given as its ``initial_solution``. After
        a split it is ``handoff_row`` with the time and state the stack starts
        at in place of its own, so the Flight starts there with the control
        inputs and controllables' states the one before it ended with, and
        its controllers go on as they were there. It starts off the rail,
        which only the mission's first Flight can be on."""
        if self.handoff_row is None:
            return self.initial_solution
        start = dict(zip(("t", *CANONICAL_STATE_NAMES), self.initial_solution))
        return {**self.handoff_row, **start, "out_of_rail": True}

    def pending_events(self):
        """The events the stack races, in the order ties are applied,
        each as ``(kind, body, event)``. The kind is "separation", "ignition"
        or "ejection", the body is the Stage that separates or ignites or the
        Deployable that is ejected, and the event is the user's Event.

        The bottom stage's ignition comes first, if it is unlit. Then come
        the separations of the stages that have a stage above them, bottom
        first, and then each deployable's ejection, in the order the
        deployables are carried.

        A deployable flying free has no events pending.
        """
        if not self.stages:
            return []
        pending = []
        bottom = self.stages[0]
        unlit = self.unlit
        if unlit:
            pending.append(("ignition", bottom, bottom.ignition))
        pending.extend(
            ("separation", stage, stage.separation)
            for stage in self.stages[:-1]
            if stage.separation is not None
        )
        pending.extend(
            ("ejection", deployable, deployable.ejection)
            for deployable in self.deployables
            if deployable.ejection is not None
        )
        return pending

    def staging_event(self, kind, body, event):
        """The copy of the pending ``event`` that a Flight of this stack is
        given (see ``_StagingEvent``).

        The separation of a stage that has not ignited is listed in the
        Rocket with the other events of that stage, so that a burnout it
        waits for is the one of its own motor."""
        staging_event = _StagingEvent(event)
        if kind == "separation" and (body is not self.stages[0] or self.unlit):
            self.rocket._events_of_unlit_stages.append(staging_event.event)
        return staging_event

    def separate(self, stage, time):
        """Split the stack above ``stage`` at ``time``. Returns the
        lower part, ``stage`` and the stages below it, which flies on as it
        was, burning or still unlit, and the upper part, whose new bottom
        stage ignites as its ``ignition`` or ``ignition_delay`` says. Each
        comes with its velocity change along the vehicle's axis, in m/s, as
        ``(stack, delta_v)``.

        Each payload goes with the stage that carries it. The two parts
        share ``stage``'s ``separation_delta_v`` so that momentum is
        conserved. The lower part counts at its mass at the separation, and
        the upper part, whose bottom stage has not ignited yet, at its full
        mass.
        """
        joint = self.stages.index(stage) + 1
        lower_stages, upper_stages = self.stages[:joint], self.stages[joint:]
        aboard_lower = [
            deployable
            for lower_stage in lower_stages
            for deployable, _ in lower_stage.rocket.deployables
        ]
        lower_deployables = tuple(d for d in self.deployables if d in aboard_lower)
        upper_deployables = tuple(d for d in self.deployables if d not in aboard_lower)

        lower_rocket = self._flight_rocket(lower_stages, lower_deployables, self.unlit)
        lower_delta_v, upper_delta_v = momentum_split(
            lower_rocket.total_mass(time),
            self._flight_rocket(upper_stages, upper_deployables).total_mass(0),
            stage.separation_delta_v,
        )
        upper_unlit = upper_stages[0].ignition is not None
        if not upper_unlit:
            upper_stages = shift_motor_ignition(
                upper_stages, time + upper_stages[0].ignition_delay
            )
        upper_rocket = self._flight_rocket(upper_stages, upper_deployables, upper_unlit)
        return [
            (
                self._continued(lower_stages, lower_deployables, lower_rocket, time),
                lower_delta_v,
            ),
            (
                _Stack(self.vehicle, upper_stages, upper_deployables, upper_rocket),
                upper_delta_v,
            ),
        ]

    def ignite(self, time):
        """Ignite the unlit bottom stage at ``time``. Its motor is
        time-shifted to start there. Returns the now burning stack
        as ``(stack, delta_v)``, with no velocity change.
        """
        stages = shift_motor_ignition(self.stages, time)
        rocket = self._flight_rocket(stages, self.deployables)
        return [(self._continued(stages, self.deployables, rocket, time), 0.0)]

    def eject(self, deployable, time):
        """Release ``deployable`` at ``time``. Returns the carrier, which
        flies on without it, still unlit if it was, and the deployable,
        flying free on its own Rocket. Each comes with its velocity change
        along the vehicle's axis, in m/s, as ``(stack, delta_v)``.
        The two share the deployable's ``ejection_delta_v`` so that momentum
        is conserved.
        """
        remaining = tuple(d for d in self.deployables if d is not deployable)
        carrier_rocket = self._flight_rocket(self.stages, remaining, self.unlit)
        # Flight runs in mission time, so the deployable's motor ignites at
        # the ejection, not at its own t=0 long before it
        payload_rocket = rocket_igniting_at(deployable.rocket, time)
        carrier_delta_v, deployable_delta_v = momentum_split(
            carrier_rocket.total_mass(time),
            payload_rocket.total_mass(time),
            deployable.ejection_delta_v,
        )
        return [
            (
                self._continued(self.stages, remaining, carrier_rocket, time),
                carrier_delta_v,
            ),
            (
                _Stack(self.vehicle, (), (deployable,), payload_rocket),
                deployable_delta_v,
            ),
        ]

    def keep_parachutes_of(self, flight):
        """Add the parachutes that ``flight`` deployed to
        ``deployed_parachutes``. A parachute that an earlier stack
        deployed keeps its original ``open_time``.
        """
        parachutes = flight.rocket.parachutes
        for time, parachute in flight.parachute_events:
            self.deployed_parachutes.setdefault(
                parachutes.index(parachute), time + parachute.lag
            )

    def _continued(self, stages, deployables, rocket, time):
        """The stack that flies on from ``time`` with this one's
        bottom stage, as ``rocket``, keeping deployed the parachutes that are
        already deployed."""
        return _Stack(
            self.vehicle,
            stages,
            deployables,
            self._with_deployed_parachutes(rocket, time),
            self.deployed_parachutes,
        )

    def _flight_rocket(self, stages, deployables, unlit=False):
        """The Rocket of ``stages`` and ``deployables``. When ``unlit``, it
        coasts with an EmptyMotor that reports the burnout of the stage that
        fired last.

        An Event reads the burnout from ``context.rocket.motor``, e.g.
        ``Event.after_burnout``. During the coast that is the burnout of the
        stage that last fired, not the EmptyMotor's own placeholder. Flight reads
        it too, to tell whether the motor burns. The EmptyMotor's burn
        starts and ends at that burnout, and the stack, which never fires,
        has its power-off drag throughout.
        """
        rocket = self.vehicle._flight_rocket(stages, deployables, unlit=unlit)
        if unlit:
            last_burn_out_time = self.rocket.motor.burn_out_time
            rocket.motor.burn_start_time = last_burn_out_time
            rocket.motor.burn_out_time = last_burn_out_time
            rocket.power_on_drag_7d = rocket.power_off_drag_7d
        return rocket

    def _with_deployed_parachutes(self, rocket, time):
        """A shallow copy of ``rocket`` whose parachutes in
        ``deployed_parachutes`` stay deployed from ``time`` on, or ``rocket``
        itself when there are none.

        The last parachute fully open by ``time`` deploys again right away
        (``_REDEPLOY_DELAY`` later), and each one still opening deploys with
        the lag it had left, so it opens when it would have. One already
        replaced by a later parachute never deploys again. The others keep
        their triggers.
        """
        if not self.deployed_parachutes:
            return rocket
        open_times = self.deployed_parachutes
        opened = [
            (open_time, index)
            for index, open_time in open_times.items()
            if open_time <= time
        ]
        active = max(opened)[1] if opened else None
        deploy_time = time + self._REDEPLOY_DELAY
        parachutes = []
        for index, parachute in enumerate(rocket.parachutes):
            if index == active or open_times.get(index, time) > time:
                lag = max(open_times[index] - deploy_time, 0)
                parachute = deployed_parachute(parachute, deploy_time, lag)
            elif index in open_times:
                parachute = replaced_parachute(parachute)
            parachutes.append(parachute)
        continued = copy(rocket)
        continued.parachutes = parachutes
        # A sensor finds where it sits by the Rocket it was added to, so the
        # copy is filed under the same position
        for sensor, _ in continued.sensors:
            sensor._attached_rockets[continued] = sensor._attached_rockets[rocket]
        return continued


class _StagingEvent:
    """A copy of a user's staging Event that also ends the Flight it fires in.

    This is the only place Mission builds on the Event system, so a change to
    Events upstream is absorbed here. Mission gives the Flight the copy,
    ``event``. When it fires, it keeps a snapshot of the context and asks the
    Flight to stop there, so Mission can split the vehicle at that state. The
    user's Event is never modified, so its ``triggered_times`` stay empty, and
    the copy's record the firing instead.

    The user's callback is not run inside the Flight. Events found true in
    the same solver step each run at their own exact time, in order of
    priority, and one that ends the Flight earlier undoes the others, but
    cannot undo what their callbacks did. So :meth:`run_user_callback` runs
    it, with the snapshot, once Mission knows the event really ended the
    Flight. An event already true where a stack starts fires in no Flight,
    and its callback runs with the context of the Flight that ended there.
    Either way the Flight has ended by then, so what the callback asks of it,
    writes or records there is not kept.

    The Flight ends exactly at the event only when the event has an
    ``exact_time_function``. Otherwise it ends at the end of the step in which
    the trigger became true.

    Parameters
    ----------
    event : rocketpy.Event
        The user's Event, e.g. a Stage's ``separation``. The functions it
        calls are shared with the copy, not copied.
    """

    def __init__(self, event):
        # The functions an Event calls are the user's, and so are the objects
        # a bound method or a callable object carries, so these are shared and
        # the rest is copied.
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
        self.event = deepcopy(event, shared)
        self._user_callback = self.event.callback
        # The context of the moment the event fired in a Flight
        self.context = None
        self.event.callback = self._stop_flight

    def _stop_flight(self, context):
        self.context = context_snapshot(context)
        context.commands.terminate_flight()

    def is_true_at(self, initial_solution, rocket, environment):
        """Whether the event's trigger is already true at
        ``initial_solution``, the time and state a stack of ``rocket``
        starts with.

        Only an Event checked at every step from the start, and not turned
        off by a ``disable_on``, is checked. Its trigger has to be worked out
        from the time and the state alone. One that reads what only a Flight
        has, like the derivative of the state with respect to time or a
        sensor, is left to the Flight.
        """
        event = self.event
        if (
            event.sampling_rate is not None
            or not event._initial_enabled
            or event.disable_on is not None
        ):
            return False
        # As a Flight does with each of its events when it starts
        event.reset()
        state = np.array(initial_solution[1:14], dtype=float)
        context = EventContext(
            time=initial_solution[0],
            canonical_state=state,
            raw_state=state,
            phase_names=(),
            rocket=rocket,
            environment=environment,
            height_agl=state[2] - environment.elevation,
        )
        context.bind(event)
        try:
            return bool(event.trigger(context))
        except Exception:  # pylint: disable=broad-exception-caught
            return False

    def run_user_callback(self, handoff_context=None):
        """Run the user's callback with the context of the moment the event
        fired. An event that fired in no Flight is given ``handoff_context``,
        the context of the Flight that ended where it was found true."""
        if handoff_context is None:
            self._user_callback(self.context)
        else:
            self._user_callback(context_moved_to(self.event, handoff_context))
