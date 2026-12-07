import logging

logger = logging.getLogger(__name__)


class _FlightPhases:
    """Class to handle flight phases. It is used to store the equations of
    motion and events for each flight phase. It is also used to handle the
    insertion of flight phases in the correct order, according to their
    initial time.

    Attributes
    ----------
    list : list
        A list of _FlightPhase objects. See _FlightPhase subclass.
    """

    def __init__(
        self,
        t_initial,
        initial_dynamics,
        max_time,
        verbose=False,
    ):
        self.list = []

        self.add_phase(
            t_initial,
            initial_dynamics,
            name="initial_phase",
            clear=True,
        )
        self.add_phase(max_time, name="max_time_stop")

        self.verbose = verbose

    def __getitem__(self, index):
        return self.list[index]

    def __len__(self):
        return len(self.list)

    def __iter__(self):
        """Iterate as (index, phase) pairs excluding the last phase. The
        last phase is serves as a sentinel for phase transitions and should
        not be processed as a normal phase."""
        index = 0
        while index < len(self.list) - 1:
            yield index, self.list[index]
            index += 1

    def __repr__(self):
        return str(self.list)

    def display_warning(self, instant, order):  # pragma: no cover
        """Print a contextual warning when phases conflict.

        Parameters
        ----------
        instant : str
            Human-readable description of when the collision occurs
            (for example: "together", "before", "after").
        order : str
            Human-readable positional hint (for example: "preceding",
            "proceeding").

        Notes
        -----
        The message is emitted through the ``"rocketpy"`` logger at WARNING
        level, so visibility is controlled by the logging configuration (or by
        passing ``verbose=True`` to ``Flight``). It exists to centralize the
        exact warning wording used across insertion helpers.
        """
        logger.warning(
            "Trying to add flight phase starting %s with the one %s it. This "
            "may be caused by multiple events being triggered simultaneously.",
            instant,
            order,
        )

    def _try_append_to_tail(self, flight_phase):
        """Attempt to append `flight_phase` at the timeline tail.

        Behavior matches original implementation exactly:
        - If the new phase time is strictly greater than the last phase,
          append and fix time bounds.
        - If the new phase time equals the last phase, emit a warning,
          nudge the new phase forward by 1e-7 and append.
        - Otherwise, do not modify the list and return False.

        Returns
        -------
        bool
            True if the phase was appended (possibly after a nudge), False
            otherwise.
        """
        tail = self.list[-1]
        if flight_phase.t > tail.t:
            self.list.append(flight_phase)
            self._link_to_next(len(self.list) - 2)
            self._link_to_next(len(self.list) - 1)
            return True

        if flight_phase.t == tail.t:
            self.display_warning("together", "preceding")
            flight_phase.t += 1e-7
            self.list.append(flight_phase)
            self._link_to_next(len(self.list) - 2)
            self._link_to_next(len(self.list) - 1)
            return True

        return False

    def _link_to_next(self, index):
        """Ensure `self.list[index].time_bound` matches the next phase time.

        If `index` refers to the last (tail) phase, `time_bound` is set to
        ``None``. For interior phases it is set to the next phase's start
        time. Invalid indexes are ignored (no exception raised).
        """
        if 0 <= index < len(self.list) - 1:
            self.list[index].time_bound = self.list[index + 1].t
        elif 0 <= index < len(self.list):
            # Tail phase: no upper bound.
            self.list[index].time_bound = None

    def _normalize_insertion_index(self, index):
        """Normalize an insertion hint into a valid index in [0, len].

        - Negative indexes are interpreted relative to the current list
          (Python-style), e.g. -1 becomes len(self.list) - 1; then the
          result is clamped into the inclusive range [0, len(self.list)].
        """
        if index < 0:
            index += len(self.list)
        # Clamp to valid insertion range: 0..len(self.list)
        return min(max(index, 0), len(self.list))

    def _get_neighbor_phases(self, index):
        """Return (previous_phase, next_phase) for a candidate insertion index.

        If there is no previous or next phase (edges), the corresponding
        value is ``None``. This mirrors the original behavior used by the
        insertion loop.
        """
        previous_phase = self.list[index - 1] if index > 0 else None
        next_phase = self.list[index] if index < len(self.list) else None
        return previous_phase, next_phase

    def _resolve_time_collisions(self, flight_phase, previous_phase, next_phase):
        """Detect equal-time collisions and nudge the new phase forward.

        Returns True when a nudge was performed and the caller should retry
        the insertion checks (because the candidate time changed). The
        nudge amount is the same small constant (1e-7) used originally.
        """
        if previous_phase is not None and flight_phase.t == previous_phase.t:
            self.display_warning("together", "preceding")
            flight_phase.t += 1e-7
            return True

        if next_phase is not None and flight_phase.t == next_phase.t:
            self.display_warning("together", "proceeding")
            flight_phase.t += 1e-7
            return True

        return False

    def _adjust_index_direction(self, flight_phase, index, previous_phase, next_phase):
        """If the candidate index is not correctly ordered, shift it.

        Returns the adjusted index (can be index-1, index+1, or the same
        index). This preserves the original behavior and warnings.
        """
        if previous_phase is not None and flight_phase.t < previous_phase.t:
            self.display_warning("before", "preceding")
            return index - 1

        if next_phase is not None and flight_phase.t > next_phase.t:
            self.display_warning("after", "proceeding")
            return index + 1

        return index

    def _find_insertion_index(self, flight_phase, start_index):
        """Find the correct insertion index for `flight_phase`.

        The loop here encapsulates the original while-loop logic and returns
        a stable index where the new phase can be inserted. The method
        mutates `flight_phase.t` when necessary (to nudge equal-times) to
        preserve the exact semantics of the original implementation.
        """
        index = self._normalize_insertion_index(start_index)
        while True:
            previous_phase, next_phase = self._get_neighbor_phases(index)

            # If we had an equal-time collision, _resolve_time_collisions
            # will nudge `flight_phase.t` and request another iteration.
            if self._resolve_time_collisions(flight_phase, previous_phase, next_phase):
                continue

            # If ordering is incorrect for this index, shift and retry.
            new_index = self._adjust_index_direction(
                flight_phase, index, previous_phase, next_phase
            )
            if new_index != index:
                index = new_index
                continue

            # Index is valid: previous.t < flight_phase.t < next.t (or edge)
            return index

    def add(self, flight_phase, index=None):
        """Insert `flight_phase` in chronological order preserving behavior.

        This method keeps the exact behavior of the previous implementation
        but delegates the searching logic to `_find_insertion_index` for
        clarity. Side effects (warnings, nudges, and time_bound updates)
        remain identical.
        """
        phases = self.list

        # Fast path: empty list -- the first phase becomes the start.
        if not phases:
            phases.append(flight_phase)
            self._link_to_next(0)
            return None

        # If caller provided no hint, prefer appending when possible.
        if index is None:
            if self._try_append_to_tail(flight_phase):
                return None
            # Start searching from the tail when append didn't apply.
            index = len(phases)

        # Find the final insertion position (this may nudge flight_phase.t).
        final_index = self._find_insertion_index(flight_phase, index)

        # Perform insertion and update only the local time bounds that
        # are affected, matching the original code's link updates.
        phases.insert(final_index, flight_phase)
        self._link_to_next(final_index - 1)
        self._link_to_next(final_index)

        return None

    def add_phase(
        self,
        t,
        dynamics=None,
        event=None,
        index=None,
        name=None,
        clear=False,
    ):
        """Add a new flight phase to the list, with the specified
        characteristics. This method creates a new _FlightPhase instance and
        adds it to the flight phases list, either at the specified index
        position or appended to the end. See _FlightPhases.add() for more
        information.

        Parameters
        ----------
        t : float
            The initial time of the new flight phase.
        dynamics : bound _PhaseDynamics, optional
            The equations of motion for the phase and the states it integrates,
            already attached to a flight. Callable as ``(t, u)``, which is what
            the solver needs. Default is None, meaning the phase is opened
            without equations and gets them later.
        event : list of functions, optional
            A list of events to be executed during the flight
            phase. Default is None. You can also pass an empty list.
        index : int, optional
            The index at which the new flight phase should be inserted.
            If not provided, the flight phase will be appended
            to the end of the list. Default is None.
        name : str, optional
            A descriptive name to identify the phase in logs and
            debug output. Default is None.
        clear : bool, optional
            If True, the events sampled at the start of this phase are not
            run there. Default is False.

        Returns
        -------
        None
        """
        self.add(
            _FlightPhase(
                t,
                dynamics=dynamics,
                events=event,
                name=name,
                clear=clear,
            ),
            index,
        )

    def flush_after(self, index):
        """This function deletes all flight phases after a given index.

        Parameters
        ----------
        index : int
            The index of the last flight phase to be kept.

        Returns
        -------
        None
        """
        del self.list[index + 1 :]

        # After flush, only the retained tail changes terminal state.
        if self.list:
            self._link_to_next(len(self.list) - 1)


class _FlightPhase:
    """Store a single flight phase with its equations of motion and events.

    This class encapsulates one discrete interval in the flight timeline.
    The `time_bound` is managed by _FlightPhases and marks the end time
    (upper boundary) of this phase in the overall simulation.

    Attributes
    ----------
    t : float
        Start time (in seconds) of this flight phase.
    dynamics : bound _PhaseDynamics, optional
        The equations of motion for this phase and the states it integrates,
        already attached to a flight. Callable as ``(t, u)``.
    events : list of callable, optional
        Events to be evaluated or triggered during this phase.
    name : str, optional
        Descriptive label for logging and debug output.
    time_bound : float, optional
        Upper time boundary of this phase.
    """

    def __init__(
        self,
        t,
        dynamics=None,
        events=None,
        name=None,
        clear=False,
    ):
        """Initialize a flight phase.

        Parameters
        ----------
        t : float
            Start time of the phase.
        dynamics : bound _PhaseDynamics, optional
            The equations of motion for this phase and the states it
            integrates, already attached to a flight. Callable as ``(t, u)``.
        events : list of callable, optional
            Event hooks to evaluate during this phase.
        name : str, optional
            Human-readable phase identifier.
        clear : bool, optional
            If True, the events sampled at the start of this phase are not
            run there. Useful for avoiding event checks at t=0 when state is
            incomplete. Default is False.
        """
        self.t = t
        self.dynamics = dynamics
        self.events = events
        self.name = name
        self.clear = clear
        self.time_bound = None
        # The last time node the solver stopped at while flying this phase, and
        # whether an event ended the phase before its ``time_bound``
        self.node = t
        self.over = False

    def __repr__(self):
        """Return compact machine-readable representation."""
        dynamics_name = getattr(
            self.dynamics, "__name__", self.dynamics.__class__.__name__
        )
        return (
            "_FlightPhase("
            f"t={self.t!r}, "
            f"name={self.name!r}, "
            f"dynamics={dynamics_name!r}, "
            f"time_bound={self.time_bound!r}"
            ")"
        )

    def __str__(self):
        """Return human-readable multi-line representation."""
        return self.__repr__()
