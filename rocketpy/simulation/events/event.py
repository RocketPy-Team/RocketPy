import inspect
import keyword
import logging
import math
import warnings
from copy import deepcopy
from numbers import Real

from ...tools import copied_value
from . import event_presets
from .commands import Commands
from .event_context import EventContext, refresh_event_kwargs
from .exact_time_solvers import SOLVERS

logger = logging.getLogger(__name__)


class Event:
    """An action that runs when a condition is met during a flight.

    An event pairs a ``trigger``, the condition, with a ``callback``, the
    action. Each time the event is checked, the trigger is evaluated and, when
    it returns ``True``, the callback runs. Both receive the ``context``, a
    :class:`rocketpy.EventContext` with the time, the rocket's state, the
    sensor readings and the rest of what is known at that moment.

    A callback can keep data from one check to the next in
    ``context.memory``, record values to read after the flight with
    ``context.record``, share values with other events through
    ``context.outputs``, and change the course of the flight through
    ``context.commands``: start a new flight phase, change the equations of
    motion, add other events or end the flight.

    For the common moments of a flight there are ready-made events, built
    with :meth:`Event.at_time`, :meth:`Event.at_altitude_agl`,
    :meth:`Event.at_apogee` and :meth:`Event.after_burnout`. Each fires once,
    at the exact moment its condition is met. In a flight that starts after
    that moment, it fires at the first step.

    See :ref:`eventusage` for a full guide with runnable examples.

    Attributes
    ----------
    name : str
        Name of the event.
    enabled : bool
        Whether the event is currently checked.
    memory : dict
        The event's own data, as the last check left it.
    triggered_times : list of float
        The times the event fired in the last flight, in s.
    enabled_times, disabled_times : list of float
        The times the event was turned on and off in the last flight, in s.
    records : dict
        What the event recorded in the last flight.
    outputs : tuple of str
        Names of the values the event shares with other events.
    output_history : dict
        What the event wrote to its outputs in the last flight.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        callback,
        trigger=None,
        sampling_rate=None,
        memory=None,
        *,
        outputs=None,
        name="Custom Event",
        enabled=True,
        enable_on=None,
        disable_on=None,
        trigger_only_once=False,
        time_overshootable=True,
        exact_time_function=None,
        exact_time_config=None,
        priority=4,
        verbose=False,
    ):
        """Build an event.

        Parameters
        ----------
        callback : callable
            The action, ``callback(context)``, run when the event triggers.
            ``context`` is a :class:`rocketpy.EventContext`, read by attribute:
            ``context.time``, ``context.state.vz``, ``context.height_agl``,
            ``context.sensors.barometer.pressure``. What the callback returns
            is ignored.
        trigger : callable, str, float or Event, optional
            The condition that fires the event. One of:

            - a function ``trigger(context)`` that returns ``True`` when the
              event should fire, given the same ``context`` as ``callback``;
            - ``"apogee"`` (the rocket is coming down and above the ground)
              or ``"burnout"`` (the motor has burned out);
            - a number, the simulation time in s from which it fires;
            - another Event. This one then fires at the moment it names.

            ``"apogee"``, ``"burnout"`` and a time name the same moments as
            :meth:`Event.at_apogee`, ``Event.after_burnout(0)`` and
            :meth:`Event.at_time`. An event without a ``sampling_rate`` fires
            at the exact moment, as those do. The condition then stays
            ``True``, so the event fires again at every check after it. Set
            ``trigger_only_once=True`` to fire once.
            Default ``None``: the event fires every time it is checked.
        sampling_rate : float, optional
            How many times per second the event is checked, in Hz: with
            ``10``, every 0.1 s. Default ``None``: the event is checked at the
            end of every solver step.
        memory : dict, optional
            The event's own dictionary, kept from one check to the next and
            from trigger to callback. Read and write it as
            ``context.memory``. It starts every flight with the values given
            here. Defaults to an empty dictionary.
        outputs : sequence of str or dict, optional
            Values this event computes for other events to read. Give the name
            of each output. It is then written and read through
            ``context.outputs``, under the event's name in snake_case. For
            example, an event named ``"Guidance"`` with
            ``outputs=("pitch_setpoint",)`` writes its output in its callback,
            and any other event reads it:

            .. code-block:: python

                context.outputs.guidance.pitch_setpoint = 0.1  # in "Guidance"
                setpoint = context.outputs.guidance.pitch_setpoint  # elsewhere

            An output can hold any value: a number, a vector, a text. It keeps
            its value until it is written again, and only the event that
            declared it can write it. Every output starts each flight as
            ``None``, or at the value given with a dictionary, such as
            ``outputs={"pitch_setpoint": 0.05}``. After the flight,
            ``flight.event_outputs.guidance.pitch_setpoint`` is the list of
            ``(time, value)`` pairs written. Two events with outputs cannot
            have the same name. Default ``None``, no outputs.
        name : str, optional
            Name of the event. It names the event's records and outputs
            (``flight.records.<name in snake_case>``) and appears in the log
            messages. Defaults to ``"Custom Event"``.
        enabled : bool, optional
            Whether the event is checked from the start of the flight. An
            event that is not can be turned on later by its ``enable_on``, or
            by another event with ``context.commands.enable_event(event)``.
            It can be changed after the event is built, ``event.enabled =
            False``, and every flight from then on starts that way.
            Defaults to ``True``.
        enable_on : str, float, callable or Event, optional
            When a disabled event is turned on: ``"apogee"``, ``"burnout"``, a
            simulation time in s, a function ``f(context)`` that returns
            ``True`` when the event should be turned on, or another Event,
            whose condition is used and whose callback is not. The condition
            is read when the event is checked, so the event is turned on at
            the first check after the moment. The times it happens
            are kept in ``event.enabled_times``. An event is not turned on
            while its ``disable_on`` condition holds, so ``enable_on=10`` with
            ``disable_on=12`` runs it from 10 s to 12 s. Default ``None``,
            never.
        disable_on : str, float, callable or Event, optional
            When the event is turned off, in the same forms as ``enable_on``.
            The times it happens are kept in ``event.disabled_times``. Default
            ``None``, never.
        trigger_only_once : bool, optional
            If ``True``, the event turns itself off after the first time it
            fires. Defaults to ``False``.
        time_overshootable : bool, optional
            How the flight reaches each sample of a sampled event. When
            ``True`` (default) the solver may step past the sample and the
            event runs at the interpolated state; if its commands or control
            writes change the trajectory, the step is cut back to the sample
            and the solver restarted there. When ``False`` every sample is a
            point the solver stops at, so the event runs on the solver's own
            state and no restart follows a change. The default is the faster
            one, even for a controller that changes a control at every sample;
            ``False`` is for an event that must run on the solver's own state
            rather than an interpolated one. Always ``False`` for an event
            without a ``sampling_rate``. Ignored when the flight has
            ``time_overshoot=False``.
        exact_time_function : callable, optional
            Function that finds the exact moment the event happened, between
            two solver steps. It receives the same ``context`` as ``trigger``,
            worked out again at every moment the search tries, and returns a
            number that crosses zero (or the configured ``target``) at the
            event. For example, to fire exactly at 500 m above ground level:

            .. code-block:: python

                def altitude(context):
                    return context.height_agl - 500

            When a crossing is found, ``callback`` runs with the ``context``
            of that exact moment. Only for an event without a
            ``sampling_rate``.
        exact_time_config : dict, optional
            How the exact moment is searched for. The ``"solver"`` key selects
            the method: ``"brentq"`` (default), ``"linear"`` or
            ``"cubic_hermite"``. Every solver accepts ``target`` (float, default
            ``0.0``); ``"brentq"`` also accepts ``xtol``, ``rtol`` and
            ``maxiter``; ``"cubic_hermite"`` requires ``derivative_function``
            (the derivative of ``exact_time_function`` with respect to time,
            taking the same ``context``). Any other key raises a ``ValueError``. See
            :ref:`eventusage` for what each key does.
        priority : int, optional
            The order events are checked in when several are due at the same
            time: lower numbers first. RocketPy's own events use:

            - 0: out of rail, apogee and landing
            - 1: sensors
            - 2: parachutes
            - 3: controllers
            - 4: events given to the flight (default)
        verbose : bool, optional
            When ``True``, every check of the event is reported by RocketPy's
            logger at the ``INFO`` level instead of ``DEBUG``, which is shown
            with ``Flight(..., verbose=True)`` or ``rocketpy.enable_logging()``.
            Defaults to ``False``.

        Raises
        ------
        ValueError
            If ``callback``, ``trigger`` or ``exact_time_function`` is not a
            function of the context alone, if a name given to ``trigger``,
            ``enable_on`` or ``disable_on`` is not ``"apogee"`` or
            ``"burnout"``, if an output name cannot be used, if
            ``exact_time_config`` has a key its solver does not take, if
            ``exact_time_function`` is given with a ``sampling_rate``, or if
            ``sampling_rate`` is zero or negative.
        TypeError
            If ``enable_on`` or ``disable_on`` is not one of the accepted
            forms.

        See Also
        --------
        rocketpy.EventContext : The values a trigger and a callback are given.
        :ref:`eventusage` : User guide for building and using events.
        """
        self.callback = self.__validate_callback(callback)
        self.name = name
        self.trigger, exact_time_of_trigger = None, None
        if trigger is not None:
            self.trigger, exact_time_of_trigger = self.__validate_trigger(trigger)
        self.memory = memory if memory is not None else {}
        self._output_defaults = self.__validate_outputs(outputs)
        self._outputs = deepcopy(self._output_defaults)
        self._output_history = {}
        self.sampling_rate = self.__validate_sampling_rate(sampling_rate)
        self.trigger_only_once = trigger_only_once
        self.priority = priority
        self.time_overshootable = bool(time_overshootable)
        if self.time_overshootable and self.sampling_rate is None:
            self.time_overshootable = False
        self._initial_enabled = bool(enabled)
        self._enabled = bool(enabled)
        self.verbose = verbose
        self.triggered_times = []
        self._records = {}
        # What the event saw the last time it was checked: the canonical
        # state, time, raw state and phase names
        self._previous_check_values = (None, None, None, ())
        self._previous_state_cache = None

        self.is_discrete = self.sampling_rate is not None
        self.sampling_interval = (
            None if sampling_rate is None else 1.0 / float(sampling_rate)
        )

        # Track times when the event was enabled/disabled during a run.
        # These are lists of timestamps (floats) in simulation time.
        self.enabled_times = []
        self.disabled_times = []
        self._initial_memory = deepcopy(self.memory)

        self.commands = Commands()

        self.disable_on = self.__validate_gate_condition(disable_on, "disable_on")
        self.enable_on = self.__validate_gate_condition(enable_on, "enable_on")

        if exact_time_function is not None:
            self.exact_time_function = self.__validate_context_function(
                exact_time_function, "exact_time_function"
            )
        elif self.sampling_rate is None:
            # A trigger that names a moment brings the function that finds it
            self.exact_time_function = exact_time_of_trigger
        else:
            self.exact_time_function = None
        # Whether the trigger held at the last check. The exact time is looked
        # for when it turns true, not at each check while it stays true.
        self._trigger_held = False
        self.exact_time_config = dict(exact_time_config or {})
        self.__validate_exact_time_config(self.exact_time_config)

        if exact_time_function is not None and self.sampling_rate is not None:
            raise ValueError(
                "exact_time_function is only supported for an event without a "
                "sampling_rate."
            )

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(name={self.name!r}, enabled={self.enabled}, "
            f"sampling_rate={self.sampling_rate}, "
            f"time_overshootable={self.time_overshootable}, "
            f"trigger_only_once={self.trigger_only_once})"
        )

    def __str__(self):
        return (
            f"{self.__class__.__name__} '{self.name}' (enabled={self.enabled}, "
            f"sampling_rate={self.sampling_rate}, "
            f"time_overshootable={self.time_overshootable}, "
            f"trigger_only_once={self.trigger_only_once})"
        )

    # Running the event

    def __call__(self, context, trigger_only=False, callback_only=False):
        """Check the event: evaluate its trigger and, if it fires, run its
        callback.

        Parameters
        ----------
        context : EventContext
            The values the trigger and the callback are given. It is shared
            with the other events checked in this solver step, and points at
            this event until the next one is checked.
        trigger_only : bool, optional
            If ``True``, the trigger and ``enable_on`` are evaluated and the
            callback is not run. Defaults to ``False``.
        callback_only : bool, optional
            If ``True``, the callback is run without evaluating the trigger.
            ``exact_time_function`` and ``disable_on`` are still evaluated.
            Defaults to ``False``.

        Returns
        -------
        bool
            ``True`` if the event fired, ``False`` otherwise.
        """
        try:
            context.bind(self)
        except AttributeError:
            raise TypeError(
                "An event is checked with an EventContext, which the flight "
                f"builds, not with a {type(context).__name__}. To check an event "
                "by hand, build one: EventContext(time=0.0, "
                "canonical_state=state, raw_state=state, phase_names=())."
            ) from None

        if callback_only:
            self.commands.reset()
            if self._call_enable_on(context) is False:
                return False
            self._call_callback(self._call_exact_time(context), None)
            return True

        found = self._call_trigger(context, find_time=not trigger_only)
        if found is None:
            return False
        if trigger_only:
            self._previous_check_values = found[1]
        else:
            self._call_callback(*found)
        return True

    def _call_trigger(self, context, find_time=True):
        """Check the event without running its callback: evaluate its
        ``enable_on`` and its trigger, and find the moment it happened.

        The flight runs the callbacks of a solver step in the order of the
        moments their events happened at, so it checks the events first to
        learn those moments.

        Parameters
        ----------
        context : EventContext
            The values the trigger is given.
        find_time : bool, optional
            Whether an event with an ``exact_time_function`` looks for the
            exact time it happened. If ``False`` it happens at ``context``'s
            time. Default ``True``.

        Returns
        -------
        tuple or None
            ``None`` if the event did not fire. Otherwise the context at the
            moment it happened and what this check saw, both to hand to
            :meth:`_call_callback`.
        """
        context.bind(self)
        self.commands.reset()
        if not self._enabled and self._call_enable_on(context) is False:
            self._trigger_held = False
            return None
        # Kept for the next check, fired or not. Read from the context now,
        # since it is rewritten during the step, and before the trigger, so a
        # context that lacks them, which no flight builds, is refused before
        # the trigger is called.
        try:
            check = (
                context["canonical_state"],
                context["time"],
                context["raw_state"],
                context["phase_names"],
            )
        except KeyError as error:
            raise KeyError(
                f"The event context has no {error.args[0]!r}. During a flight "
                "the context is built by the flight. One built by hand needs "
                "'time', 'canonical_state' (the 13 states), 'raw_state' (the "
                "states of the flight phase being flown) and 'phase_names' "
                "(the names of the states the phase adds, or an empty tuple)."
            ) from None
        # An event without a trigger always fires
        if self.trigger is not None and not self.trigger(context):
            self._log(triggered=False, context=context)
            self._previous_check_values = check
            self._trigger_held = False
            return None
        # A trigger that already held at the last check turned true before
        # this step, so there is no moment to look for in it
        find_time = find_time and not self._trigger_held
        self._trigger_held = self.trigger is not None
        return (self._call_exact_time(context) if find_time else context), check

    def _call_callback(self, context, check):
        """Run the callback with ``context``, the moment the event happened,
        then keep ``check``, what its check saw, for the next check. ``check``
        is ``None`` when the trigger was not evaluated."""
        # Shared with the events checked since, so it may point at another one
        context.bind(self)
        self.callback(context)
        if check is not None:
            self._previous_check_values = check
        self.triggered_times.append(context.get("time"))

        if self.disable_on is not None and self._call_disable_on(context):
            self.commands.disable()

        if self.trigger_only_once:
            self.commands.disable()

        self._log(triggered=True, context=context)

    def _call_enable_on(self, context):
        """Return ``False`` if the event is disabled and stays so. If its
        ``enable_on`` condition is met, ask the flight to enable it."""
        if not self._enabled:
            # No enable_on function, or fired already and fires only once.
            # Event stays disabled
            if self.enable_on is None or (
                self.trigger_only_once and self.triggered_times
            ):
                self._log(triggered=False, context=context)
                return False
            try:
                turn_on = self.enable_on(context)
            except Exception as e:  # pylint: disable=W0718
                warnings.warn(
                    f"Error evaluating enable_on for event '{self.name}': {e}",
                    UserWarning,
                )
                turn_on = False
            # Not while its disable_on holds: it would run and be turned off
            # again at every check from then on
            if (
                not turn_on
                or self.disable_on is not None
                and self._call_disable_on(context)
            ):
                self._log(triggered=False, context=context)
                return False
            self.commands.enable()

    def _call_exact_time(self, context):
        """Return the context at the exact event time, or ``context`` unchanged
        if there is no exact-time function or no crossing was found."""
        if self.exact_time_function is None:
            return context
        try:
            return self._compute_exact_time(context)
        except (ValueError, RuntimeError) as error:
            warnings.warn(
                f"Event '{self.name}': the exact moment it happened could not be "
                f"found, so it fires at t = {context['time']:.6g} s, when its "
                f"trigger was checked.\n{error}",
                UserWarning,
            )
            return context

    def _compute_exact_time(self, context):
        """Search the last solver step for the exact event time.

        The step runs from the row it started at to the last stored row. At
        every candidate time the whole context is worked out again, so the
        exact-time function sees ``state``, ``height_agl`` and the rest as they
        were at that moment.

        Returns
        -------
        EventContext
            A copy of ``context`` at the event time, which the callback is given.
            ``context`` itself is shared with the other events of this step and
            is left as it is. ``context`` itself when there is no moment to
            find: the event fired before the first solver step, or its trigger
            may have turned true before the step.
        """
        solution = context._solution  # pylint: disable=protected-access
        if solution is None or len(solution) < 2:
            # Checked by hand or before the first solver step
            return context

        # From the row the step started at, not the row before its end: an
        # event checked earlier in this step may have inserted its own row
        start = solution._step_start  # pylint: disable=protected-access
        t0, *state0 = solution.raw_row(start)
        t1, *state1 = solution.raw_row(-1)
        # The ends of the step were stored, so they are read rather than
        # estimated. The start row belongs to the phase before when this is the
        # first step of a phase, and its states may not match this phase's.
        stored = {t1: state1}
        if start >= solution.phases[-1].start:
            stored[t0] = state0
        phase = context._phase  # pylint: disable=protected-access
        dense_output = phase.solver.dense_output()

        # A solver may ask for the value and its rate at the same moment, so the
        # last context built is kept.
        cached = {}

        def context_at(t):
            if t not in cached:
                raw_state = stored[t] if t in stored else dense_output(t)
                cached.clear()
                # A copy, since the other events of this step share ``context``
                moved = EventContext(
                    context,
                    solution=solution,
                    phase=phase,
                    output_events=context._output_events,  # pylint: disable=protected-access
                )
                cached[t] = refresh_event_kwargs(moved, t, raw_state)
            return cached[t]

        options = dict(self.exact_time_config)
        solver_name = options.pop("solver", "brentq")
        solver = SOLVERS[solver_name][0]
        target = options.pop("target", 0.0)
        function = self.exact_time_function
        derivative = options.pop("derivative_function", None)
        if derivative is not None:
            options["rate_at"] = lambda t: derivative(context_at(t))

        try:
            event_time = solver(
                lambda t: function(context_at(t)) - target, t0, t1, **options
            )
        except (ValueError, RuntimeError) as error:
            # The solver only says what went wrong. Add where, with which
            # values, and what the user can do about it.
            start = float(function(context_at(t0)))
            end = float(function(context_at(t1)))
            if min(start, end) <= target <= max(start, end):
                hint = (
                    "A smaller max_time_step on the Flight makes the solver steps "
                    "shorter, which usually avoids this."
                )
            elif self._previous_check_values[1] != t0:
                # No crossing, and the event was not checked at the start of
                # the step: this is its first check, or its first since it was
                # turned on. Its trigger may have turned true before the step.
                return context
            else:
                hint = (
                    "The trigger fired in a step where exact_time_function did "
                    "not cross its target: check that the trigger and "
                    "exact_time_function describe the same condition."
                )
            raise ValueError(
                f"Over the solver step from t = {t0:.6g} s to {t1:.6g} s, "
                f"exact_time_function went from {start:.6g} to {end:.6g}; its "
                f"target is {target:.6g}. The {solver_name!r} solver reports: "
                f"{error}.\n{hint}"
            ) from error

        exact_context = context_at(event_time)
        self.commands.exact_time = event_time
        self.commands.exact_state = exact_context["raw_state"]
        return exact_context

    def _call_disable_on(self, context):
        """Return whether the event's ``disable_on`` condition is met."""
        try:
            return bool(self.disable_on(context))
        except Exception as e:  # pylint: disable=W0718
            warnings.warn(
                f"Error evaluating disable_on for event '{self.name}': {e}",
                UserWarning,
            )
            return False

    def _log(self, triggered, context):
        """Report one check of the event to RocketPy's logger, at the ``INFO``
        level for a verbose event and ``DEBUG`` otherwise."""
        level = logging.INFO if self.verbose else logging.DEBUG
        # Asked first, since this runs at every check and is seldom wanted
        if logger.isEnabledFor(level):
            logger.log(
                level,
                "Event '%s' at t=%s: triggered=%s",
                self.name,
                context.get("time"),
                triggered,
            )

    # What the event keeps: its outputs and records

    @property
    def outputs(self):
        """The names of the values this event computes for other events to
        read, as ``context.outputs.<event name in snake_case>.<output>``.
        Empty for an event without outputs.

        Returns
        -------
        tuple of str
        """
        return tuple(self._output_defaults)

    @property
    def output_defaults(self):
        """The value each output starts every flight with, by name.

        Returns
        -------
        dict
        """
        return dict(self._output_defaults)

    @property
    def output_history(self):
        """What this event wrote to its outputs, by name.

        Each output is the list of ``(time, value)`` pairs written, with the
        value as it was when written. The list starts empty at every flight.
        ``flight.event_outputs`` holds the outputs of every event of a flight.

        Returns
        -------
        dict
            Output name to list of ``(time, value)``.
        """
        return {name: list(points) for name, points in self._output_history.items()}

    def _write_output(self, time, name, value):
        """Set an output at ``time``. The value is kept as given for the events
        that read it, and a copy is kept with its time, so a later change to
        the object does not change what was written."""
        self._outputs[name] = value
        self._output_history.setdefault(name, []).append((time, copied_value(value)))

    @property
    def records(self):
        """What this event recorded with ``context.record``, by name, exactly
        as recorded.

        Each record is the list of ``(time, value)`` pairs the event stored,
        with ``value`` the object passed to ``context.record``: a number, a
        vector, a text, a dictionary. Records exist only at the times the
        event ran, and start empty at every flight. ``flight.records`` holds
        the records of every event of a flight.

        Returns
        -------
        dict
            Record name to list of ``(time, value)``.
        """
        return {name: list(points) for name, points in self._records.items()}

    def _record(self, time, values):
        """Store named values at ``time``, as given: a number as it is,
        anything else as a copy, so a later change to the object does not
        change what was recorded."""
        for name, value in values.items():
            self._records.setdefault(name, []).append((time, copied_value(value)))

    # Starting a new flight

    @property
    def enabled(self):
        """Whether the event is checked.

        Before a flight it is how the event starts each flight. During a
        flight and after it, it is whether the event is on at that moment: a
        flight turns an event on or off through its ``enable_on`` and
        ``disable_on``, ``trigger_only_once`` and the commands of events.

        Setting it, ``event.enabled = False``, chooses how the event starts
        every flight from then on. Inside a callback, use
        ``context.commands.disable()`` or ``context.commands.enable_event``
        instead, which act on the flight being flown only.
        """
        return self._enabled

    @enabled.setter
    def enabled(self, value):
        # Set from outside a flight: also what the next flights start from.
        # A flight writes ``_enabled`` alone, which ``reset`` undoes
        self._enabled = self._initial_enabled = bool(value)

    def reset(self):
        """Prepare the event for a new flight.

        The event is enabled or not as it was built, or as ``enabled`` was
        set since, its memory and outputs are back at the values it was built
        with, and its records and the times it fired or was turned on and off
        are cleared. A flight calls this on each of its events when it starts.
        A flight that goes on from another then gives the event what it ended
        that one with (see ``initial_solution`` in :class:`rocketpy.Flight`).
        """
        self.commands.reset()
        self._enabled = self._initial_enabled
        self._records = {}
        self._outputs = deepcopy(self._output_defaults)
        self._output_history = {}
        self.triggered_times.clear()
        self.memory = deepcopy(self._initial_memory)

        self.enabled_times = []
        self.disabled_times = []
        # Dropped so this flight does not compare its first check against the
        # last check of the flight before
        self._previous_check_values = (None, None, None, ())
        self._previous_state_cache = None
        self._trigger_held = False

    def _ending_state(self):
        """Return what a flight that goes on from the one the event last flew
        in starts the event with: whether it is enabled, its memory and its
        outputs, as they are now.

        They are not copied. :meth:`reset` gives the event a new memory and
        new outputs, so these stay as they are, and :meth:`_start_with` copies
        them."""
        return {
            "enabled": self._enabled,
            "memory": self.memory,
            "outputs": self._outputs,
        }

    def _start_with(self, state):
        """Start a flight as ``state``, from :meth:`_ending_state`, says, in
        place of what :meth:`reset` set."""
        self._enabled = state["enabled"]
        self.memory = deepcopy(state["memory"])
        self._outputs = deepcopy(state["outputs"])

    # When the flight checks the event

    def _sampling_times(self, start, end):
        """The sampling times of the event after ``start`` and up to ``end``,
        included: the multiples of its sampling interval.

        ``start`` is left out so that, over solver steps that follow each
        other, every sampling time falls in exactly one step. The times
        themselves are compared, not their divisions by the interval, which
        can round to the other side of a step's end.
        """
        interval = self.sampling_interval
        times = [
            index * interval
            for index in range(
                math.floor(start / interval), math.ceil(end / interval) + 1
            )
        ]
        while times and times[0] <= start:
            del times[0]
        while times and times[-1] > end:
            del times[-1]
        return times

    def _next_sampling_time(self, time):
        """The first sampling time later than ``time`` by more than a rounding
        error."""
        interval = self.sampling_interval
        index = math.ceil(time / interval)
        if round(index * interval, 7) <= round(time, 7):
            index += 1
        return index * interval

    def _sampling_time_at(self, time):
        """The sampling time that ``time`` is, give or take a rounding error
        below it, or ``None`` if ``time`` is not one."""
        interval = self.sampling_interval
        nearest = round(time / interval) * interval
        if nearest >= time and round(nearest, 7) == round(time, 7):
            return nearest
        return None

    # Checks of the arguments given to the event

    def __validate_callback(self, callback):
        """Check that ``callback`` is a function of the context alone."""
        if not callable(callback):
            raise ValueError("Callback must be a callable.")

        # What it returns is ignored, so its return annotation is not checked
        return self.__validate_context_function(callback, "Callback function")

    def __validate_trigger(self, trigger):
        """Return the trigger as a function of the context, and the function
        that finds its exact time or ``None``. The trigger is the one given,
        the condition of the moment a string or a number names, or the
        condition of an Event. The last two bring their exact time."""
        if isinstance(trigger, str):
            if trigger not in event_presets.PRESETS:
                raise ValueError(
                    f"Unknown trigger preset: {trigger!r}. Supported presets: "
                    f"{list(event_presets.PRESETS)}"
                )
            return event_presets.PRESETS[trigger]()

        if isinstance(trigger, Real) and not isinstance(trigger, bool):
            return event_presets.at_time(float(trigger))

        if isinstance(trigger, Event):
            return trigger.trigger, trigger.exact_time_function

        if not callable(trigger):
            raise ValueError("Trigger must be a callable, preset string, or number.")

        # What it returns is read as true or false, so its return annotation
        # is not checked
        return self.__validate_context_function(trigger, "Trigger function"), None

    def __validate_sampling_rate(self, sampling_rate):
        """Check that ``sampling_rate`` is None or a positive number of Hz."""
        if sampling_rate is not None and not sampling_rate > 0:
            raise ValueError(
                f"The sampling rate of the event '{self.name}' must be a "
                f"positive number of Hz, got {sampling_rate!r}. Leave it as "
                "None to check the event at the end of every solver step."
            )
        return sampling_rate

    def __validate_outputs(self, outputs):
        """Return the event's outputs as a dictionary of name to the value
        each starts a flight with (``None`` unless given)."""
        if not outputs:
            return {}
        defaults = dict(outputs) if isinstance(outputs, dict) else {}
        names = tuple(outputs)
        for name in names:
            # Read as an attribute, ``context.outputs.<event>.<name>``
            if (
                not isinstance(name, str)
                or not name.isidentifier()
                or keyword.iskeyword(name)
                or name.startswith("_")
            ):
                raise ValueError(
                    f"The output name {name!r} of the event '{self.name}' cannot "
                    "be used: a name is made of letters, digits and underscores, "
                    "and starts with a letter."
                )
        if len(set(names)) != len(names):
            raise ValueError(
                f"The event '{self.name}' has two outputs with the same name."
            )
        return {name: defaults.get(name) for name in names}

    def __validate_gate_condition(self, condition, parameter_name):
        """Return an ``enable_on`` or ``disable_on`` condition as a function of
        the context, in the same forms as a trigger, or ``None``."""
        if condition is None:
            return None
        if isinstance(condition, str):
            if condition not in event_presets.PRESETS:
                raise ValueError(
                    f"Unknown disable_on or enable_on preset: {condition!r}. "
                    f"Supported presets: {list(event_presets.PRESETS)}"
                )
            return event_presets.PRESETS[condition]()[0]
        if isinstance(condition, Real) and not isinstance(condition, bool):
            return event_presets.at_time(float(condition))[0]
        if isinstance(condition, Event):
            # Its condition alone. One without a trigger always fires.
            return condition.trigger or (lambda context: True)
        if callable(condition):
            return self.__validate_context_function(condition, parameter_name)
        raise TypeError(
            f"{parameter_name} must be None, a string preset, a number, a "
            "callable or an Event"
        )

    def __validate_context_function(self, function, parameter_name):
        """Check that ``function`` is callable and takes the context as its one
        positional argument."""
        if not callable(function):
            raise ValueError(f"{parameter_name} must be callable or None.")
        try:
            inspect.signature(function).bind(None)
        except TypeError as error:
            raise ValueError(
                f"{parameter_name} must take the event context as its single "
                f"positional argument, like `def f(context): ...`."
            ) from error
        return function

    def __validate_exact_time_config(self, config):
        """Check the solver name and that every key belongs to that solver."""
        solver_name = config.get("solver", "brentq")
        if solver_name not in SOLVERS:
            raise ValueError(
                f"Unknown exact-time solver: {solver_name!r}. "
                f"Supported solvers: {sorted(SOLVERS)!r}."
            )
        _, accepted, required = SOLVERS[solver_name]
        unknown = set(config) - accepted - {"solver", "target"}
        if unknown:
            raise ValueError(
                f"Unknown exact_time_config keys for the {solver_name!r} solver: "
                f"{sorted(unknown)!r}. Accepted keys: "
                f"{sorted(accepted | {'solver', 'target'})!r}."
            )
        missing = required - set(config)
        if missing:
            raise ValueError(
                f"The {solver_name!r} exact-time solver requires "
                f"{sorted(missing)!r} in exact_time_config."
            )
        if "derivative_function" in config:
            self.__validate_context_function(
                config["derivative_function"], "derivative_function"
            )

    # Ready-made events for the common moments of a flight

    @classmethod
    def at_time(cls, time, callback=None, name="At time"):
        """Build an Event that fires at a given time of the flight.

        Parameters
        ----------
        time : float
            Time of the flight, in seconds. In a Mission, it is the mission
            time, counted from liftoff.
        callback : callable, optional
            ``callback(context)``, run when the event fires. Default is None,
            and the event then only marks the moment.
        name : str, optional
            The Event's name. Default is "At time".

        Returns
        -------
        rocketpy.Event
        """
        return cls._ready_made(event_presets.at_time(time), callback, name)

    @classmethod
    def at_altitude_agl(
        cls, height, callback=None, name="At altitude", *, descending=False
    ):
        """Build an Event that fires when the rocket passes ``height`` meters
        above ground level.

        By default it fires as the rocket climbs past ``height``, or as soon
        as the flight starts if the rocket is already higher, even on its way
        down. It does not fire if the rocket never gets that high.

        With ``descending=True`` it fires as the rocket comes down past
        ``height``, or as soon as the flight starts if the rocket is already
        coming down below it. A rocket that never gets that high fires it at
        its apogee.

        Parameters
        ----------
        height : float
            Height above ground level, in meters. Ground level is the
            elevation of the Environment.
        callback : callable, optional
            ``callback(context)``, run when the event fires. Default is None,
            and the event then only marks the moment.
        name : str, optional
            The Event's name. Default is "At altitude".
        descending : bool, optional
            Whether the event fires on the way down instead of on the way up.
            Must be given by name. Default is False.

        Returns
        -------
        rocketpy.Event
        """
        return cls._ready_made(
            event_presets.at_altitude_agl(height, descending), callback, name
        )

    @classmethod
    def at_altitude_asl(
        cls, altitude, callback=None, name="At altitude", *, descending=False
    ):
        """Build an Event that fires when the rocket passes ``altitude``
        meters above sea level.

        By default it fires as the rocket climbs past ``altitude``, or as
        soon as the flight starts if the rocket is already higher, even on
        its way down. It does not fire if the rocket never gets that high.

        With ``descending=True`` it fires as the rocket comes down past
        ``altitude``, or as soon as the flight starts if the rocket is
        already coming down below it. A rocket that never gets that high
        fires it at its apogee.

        Parameters
        ----------
        altitude : float
            Altitude above sea level, in meters. It is the ``z`` of the
            flight, which at the launch site equals the elevation of the
            Environment.
        callback : callable, optional
            ``callback(context)``, run when the event fires. Default is None,
            and the event then only marks the moment.
        name : str, optional
            The Event's name. Default is "At altitude".
        descending : bool, optional
            Whether the event fires on the way down instead of on the way up.
            Must be given by name. Default is False.

        Returns
        -------
        rocketpy.Event
        """
        return cls._ready_made(
            event_presets.at_altitude_asl(altitude, descending), callback, name
        )

    @classmethod
    def at_apogee(cls, callback=None, name="At apogee"):
        """Build an Event that fires at apogee, the highest point of the
        flight, found exactly.

        Parameters
        ----------
        callback : callable, optional
            ``callback(context)``, run when the event fires. Default is None,
            and the event then only marks the moment.
        name : str, optional
            The Event's name. Default is "At apogee".

        Returns
        -------
        rocketpy.Event
        """
        return cls._ready_made(event_presets.at_apogee(), callback, name)

    @classmethod
    def after_burnout(cls, delay, callback=None, name="After burnout"):
        """Build an Event that fires ``delay`` seconds after the motor burns
        out.

        The motor is the one of the rocket flying at that moment,
        ``context.rocket.motor``. In a Mission it depends on where the Event
        is given. As a stage's ``separation``, or as the trigger of a
        parachute or a controller of a stage, it is the stage's own motor, so
        the Event cannot fire before that stage has ignited. As a stage's
        ``ignition`` or a payload's ``ejection``, it is the motor of the
        bottom stage of what is flying at that moment, or the one that fired
        last while it coasts unlit.

        Parameters
        ----------
        delay : float
            Seconds after the motor's ``burn_out_time``. ``0`` fires at
            burnout.
        callback : callable, optional
            ``callback(context)``, run when the event fires. Default is None,
            and the event then only marks the moment.
        name : str, optional
            The Event's name. Default is "After burnout".

        Returns
        -------
        rocketpy.Event
        """
        return cls._ready_made(event_presets.after_burnout(delay), callback, name)

    @classmethod
    def _ready_made(cls, moment, callback, name):
        """Build an Event that fires once, at the exact time of ``moment``, a
        condition and the function that crosses zero when it turns true. With
        no ``callback`` it only marks the moment."""
        trigger, exact_time_function = moment
        return cls(
            callback or (lambda _context: None),
            trigger=trigger,
            exact_time_function=exact_time_function,
            trigger_only_once=True,
            name=name,
        )
