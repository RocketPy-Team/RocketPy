import logging
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from rocketpy.simulation.events import Event
from rocketpy.simulation.events.event_context import (
    EventContext,
    build_event_kwargs,
    refresh_event_kwargs,
)
from rocketpy.simulation.events.event_execution import (
    apply_event_commands,
    apply_event_list_updates,
    call_events,
    cut_step,
    run_step_events,
    split_events,
)
from rocketpy.simulation.helpers.dynamics import (
    CANONICAL_STATE_NAMES,
    SIX_DOF_DYNAMICS,
    _PhaseDynamics,
)
from rocketpy.simulation.helpers.flight_phase import _FlightPhases
from rocketpy.simulation.solution import Solution


def _canonical_solution(*rows):
    """Build a Solution holding the given canonical rows in one phase."""
    solution = Solution()
    solution._start_phase(
        SIX_DOF_DYNAMICS, start_canonical=tuple(rows[0][1:]) if rows else None
    )
    for row in rows:
        solution._append(list(row))
    return solution


def _context(**values):
    """Build the context an event is called with, from plain keyword values.

    ``state`` is the 13 canonical values, stored the way the simulation stores
    them, so that ``context.state`` is built from them when it is read.
    """
    if "state" in values:
        values["canonical_state"] = values.pop("state")
        values.setdefault("raw_state", values["canonical_state"])
    # What build_event_kwargs takes from the flight and its current phase
    flight = values.pop("flight", None)
    phase = values.pop("phase", None)
    if hasattr(flight, "env"):
        values.setdefault("environment", flight.env)
    if "phase_names" not in values:
        try:
            values["phase_names"] = flight.solution.phases[-1].dynamics.states
        except AttributeError:
            values["phase_names"] = CANONICAL_STATE_NAMES
    return EventContext(values, solution=getattr(flight, "solution", None), phase=phase)


def _always_true(_context):
    return True


def _true_from_1_s(context):
    return context["time"] >= 1.0


def _trigger_on_positive_vz(context):
    return context["state"][5] > 0


def _callback_record_kwargs(context):
    context.record(time=context["time"], vz=context["state"][5])


def _trigger_returns_numpy_bool(_context) -> np.bool_:
    return np.bool_(True)


def _trigger_annotated_as_text(_context) -> "np.bool_":
    return np.bool_(True)


def _enable_on_raises(_context):
    raise RuntimeError("enable gate failed")


def _disable_on_raises(_context):
    raise RuntimeError("disable gate failed")


def _exact_time_function(context):
    return context["state"][5]


def _linear_interpolator(time):
    return np.array(
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0 - 2.0 * time, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    )


class _FakePhase:
    def __init__(self, interpolator):
        self.solver = SimpleNamespace(dense_output=lambda: interpolator)
        self.dynamics = SIX_DOF_DYNAMICS


def _make_exact_time_flight(previous_state, current_state, interpolator):
    flight = SimpleNamespace(
        solution=_canonical_solution(previous_state, current_state),
        env=SimpleNamespace(elevation=0.0),
    )
    phase = _FakePhase(interpolator)
    return flight, phase


def _sample_state(time, vz):
    return np.array(
        [time, 0.0, 0.0, 0.0, 0.0, 0.0, vz, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    )


def test_initialization_sets_sampling_interval_and_gate_presets():
    """Event construction should normalize sampling and gate conditions."""

    event = Event(
        callback=_callback_record_kwargs,
        sampling_rate=2.0,
        time_overshootable=True,
        disable_on=3.0,
        enable_on="burnout",
        memory={"count": 1},
    )

    assert event.is_discrete is True
    assert event.sampling_interval == pytest.approx(0.5)
    assert event.time_overshootable is True
    assert event.disable_on({"time": 2.9}) is False
    assert event.disable_on({"time": 3.0}) is True
    assert (
        event.enable_on(
            {
                "time": 1.0,
                "rocket": SimpleNamespace(motor=SimpleNamespace(burn_out_time=2.0)),
            }
        )
        is False
    )
    assert (
        event.enable_on(
            {
                "time": 2.0,
                "rocket": SimpleNamespace(motor=SimpleNamespace(burn_out_time=2.0)),
            }
        )
        is True
    )

    continuous_event = Event(callback=_callback_record_kwargs)
    assert continuous_event.time_overshootable is False


def test_trigger_accepts_string_presets_and_numeric_thresholds():
    """Trigger should support apogee/burn out presets and numeric time gates."""

    apogee_event = Event(
        callback=_callback_record_kwargs,
        trigger="apogee",
    )
    burnout_event = Event(
        callback=_callback_record_kwargs,
        trigger="burnout",
    )
    time_event = Event(
        callback=_callback_record_kwargs,
        trigger=3.0,
    )

    burnout_flight = SimpleNamespace(motor=SimpleNamespace(burn_out_time=2.0))

    # Coming down and above the ground
    falling = {"state": _sample_state(1.0, -1.0)[1:], "height_agl": 100.0}
    assert apogee_event.trigger(_context(event=apogee_event, **falling))
    assert burnout_event.trigger(_context(time=2.0, rocket=burnout_flight))
    assert time_event.trigger(_context(time=3.0))
    assert time_event.trigger(_context(time=2.9)) is False


def test_trigger_rejects_unknown_preset():
    """Unknown trigger presets should fail fast during construction."""

    with pytest.raises(ValueError, match="Unknown trigger preset"):
        Event(callback=_callback_record_kwargs, trigger="unknown")


@pytest.mark.parametrize("sampling_rate", [0, -10])
def test_sampling_rate_must_be_positive(sampling_rate):
    """A zero or negative sampling rate cannot be checked in time."""

    with pytest.raises(ValueError, match="must be a positive"):
        Event(callback=_callback_record_kwargs, sampling_rate=sampling_rate)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"callback": 1}, "Callback must be a callable."),
        (
            {"callback": lambda time, state: None},
            "Callback function must take the event context as its single",
        ),
    ],
)
def test_callback_validation_rejects_invalid_callbacks(kwargs, message):
    """Invalid callbacks should fail fast during construction."""

    with pytest.raises(ValueError, match=message):
        Event(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {"trigger": [], "callback": _callback_record_kwargs},
            "Trigger must be a callable, preset string, or number.",
        ),
        (
            {"trigger": lambda: True, "callback": _callback_record_kwargs},
            "Trigger function must take the event context as its single",
        ),
    ],
)
def test_trigger_validation_rejects_invalid_triggers(kwargs, message):
    """Invalid triggers should fail fast during construction."""

    with pytest.raises(ValueError, match=message):
        Event(**kwargs)


@pytest.mark.parametrize(
    "trigger", [_trigger_returns_numpy_bool, _trigger_annotated_as_text]
)
def test_a_trigger_return_annotation_is_not_checked(trigger):
    """What a trigger returns is read as true or false, whatever its
    annotation says, as with NumPy booleans or postponed annotations."""
    event = Event(callback=_callback_record_kwargs, trigger=trigger)

    assert event.trigger is trigger


@pytest.mark.parametrize(
    ("exact_time_function", "message"),
    [
        (1, "exact_time_function must be callable or None."),
        (
            lambda time, state: state,
            "exact_time_function must take the event context as its single",
        ),
    ],
)
def test_exact_time_function_validation_rejects_invalid_signatures(
    exact_time_function,
    message,
):
    """Exact-time functions must follow the documented signature."""

    with pytest.raises(ValueError, match=message):
        Event(
            callback=_callback_record_kwargs,
            exact_time_function=exact_time_function,
        )


def test_exact_time_configuration_rejects_invalid_solver_and_sampling_mix():
    """Invalid exact-time configuration should be rejected."""

    with pytest.raises(ValueError, match="Unknown disable_on or enable_on preset"):
        Event(callback=_callback_record_kwargs, disable_on="invalid")

    with pytest.raises(
        TypeError,
        match="disable_on must be None, a string preset, a number, a callable or",
    ):
        Event(callback=_callback_record_kwargs, disable_on=[])

    with pytest.raises(ValueError, match="Unknown exact-time solver"):
        Event(
            callback=_callback_record_kwargs,
            exact_time_function=_exact_time_function,
            exact_time_config={"solver": "unknown"},
        )

    Event(
        callback=_callback_record_kwargs,
        exact_time_function=_exact_time_function,
        exact_time_config={
            "solver": "cubic_hermite",
            "derivative_function": lambda context: 0.0,
        },
    )

    with pytest.raises(ValueError, match="requires \\['derivative_function'\\]"):
        Event(
            callback=_callback_record_kwargs,
            exact_time_function=_exact_time_function,
            exact_time_config={"solver": "cubic_hermite"},
        )

    with pytest.raises(ValueError, match="Unknown exact_time_config keys"):
        Event(
            callback=_callback_record_kwargs,
            exact_time_function=_exact_time_function,
            exact_time_config={"solver": "linear", "xtol": 1e-9},
        )

    with pytest.raises(ValueError, match="must take the event context"):
        Event(
            callback=_callback_record_kwargs,
            exact_time_function=_exact_time_function,
            exact_time_config={
                "solver": "cubic_hermite",
                "derivative_function": lambda: 0.0,
            },
        )

    with pytest.raises(
        ValueError, match="only supported for an event without a sampling_rate"
    ):
        Event(
            callback=_callback_record_kwargs,
            trigger=_always_true,
            sampling_rate=1.0,
            exact_time_function=_exact_time_function,
        )


def test_reset_restores_initial_runtime_state():
    """Reset should restore the construction-time snapshot."""

    event = Event(
        callback=_callback_record_kwargs,
        memory={"count": 1},
        enabled=False,
        sampling_rate=2.0,
    )
    event.memory["count"] = 99
    event._record(1.0, {"time": 1.0})
    event.triggered_times.append(1.0)
    event.enabled_times.append(2.0)
    event.disabled_times.append(3.0)
    event.commands.disable()
    event._enabled = True  # as a flight turns it on

    event.reset()

    assert event.enabled is False
    assert event.memory == {"count": 1}
    assert event._records == {}
    assert event.triggered_times == []
    assert event.enabled_times == []
    assert event.disabled_times == []
    assert event.commands._disabled is None


def test_call_supports_trigger_only_callback_only_and_disable_commands():
    """Trigger-only calls should skip the callback, while callback-only calls
    should execute the callback and queue command results."""

    triggered = []

    def callback(context):
        triggered.append(context["time"])
        context["event"].commands.disable()
        context.record(time=context["time"])

    event = Event(
        callback=callback,
        trigger=_trigger_on_positive_vz,
        sampling_rate=5.0,
        trigger_only_once=True,
        disable_on=3.0,
    )

    trigger_only_result = event(
        _context(
            flight=SimpleNamespace(solution=[]),
            phase=SimpleNamespace(derivative=lambda *_args, **_kwargs: np.zeros(13)),
            time=1.0,
            state=np.array(
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            ),
        ),
        trigger_only=True,
    )

    assert trigger_only_result is True
    assert triggered == []
    assert event._records == {}

    callback_only_result = event(
        _context(
            flight=SimpleNamespace(solution=[]),
            phase=SimpleNamespace(derivative=lambda *_args, **_kwargs: np.zeros(13)),
            time=3.0,
            state=np.array(
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            ),
        ),
        callback_only=True,
    )

    assert callback_only_result is True
    assert triggered == [3.0]
    assert event._records["time"] == [(3.0, 3.0)]
    assert event.triggered_times == [3.0]
    assert event.commands._disabled is True


def test_an_event_is_not_turned_on_while_its_disable_on_holds():
    """Turned on, it would run and be turned off again at every check."""

    event = Event(
        callback=_callback_record_kwargs,
        trigger=_always_true,
        enabled=False,
        enable_on=_always_true,
        disable_on=_always_true,
    )

    assert event(_context(time=1.0, state=[0.0] * 13)) is False
    assert not event._records
    assert event.commands._disabled is None


@pytest.mark.parametrize("sampling_rate", [None, 1])
def test_enable_on_and_disable_on_bound_the_time_an_event_runs(sampling_rate):
    """``enable_on=10`` with ``disable_on=12`` runs the event from 10 s to
    12 s: it is turned on once, and off once."""
    ran = []
    event = Event(
        lambda context: ran.append(context.time),
        sampling_rate=sampling_rate,
        enabled=False,
        enable_on=10.0,
        disable_on=12.0,
        name="Window",
    )
    flight, phase, _ = _flight_in_a_step()
    flight.events = flight._events_by_priority = [event]

    for time in (9.0, 10.0, 11.0, 12.0, 13.0, 14.0):
        flight.t = time
        call_events(flight, [event], phase, 0, time, flight.y_sol)

    assert ran == [10.0, 11.0, 12.0]
    assert event.enabled_times == [10.0]
    assert event.disabled_times == [12.0]
    assert event.enabled is False


@pytest.mark.parametrize("sampling_rate", [None, 1])
def test_an_event_that_fires_once_is_not_turned_on_again(sampling_rate):
    """``enable_on=10`` holds from 10 s on, but the event fired already. A
    command can still turn it on, and it is ready again for the next flight."""
    ran = []
    event = Event(
        lambda context: ran.append(context.time),
        sampling_rate=sampling_rate,
        enabled=False,
        enable_on=10.0,
        trigger_only_once=True,
        name="Once",
    )
    flight, phase, _ = _flight_in_a_step()
    flight.events = flight._events_by_priority = [event]

    for time in (9.0, 10.0, 11.0, 12.0):
        flight.t = time
        call_events(flight, [event], phase, 0, time, flight.y_sol)
    assert ran == event.disabled_times == [10.0]

    event._enabled = True
    call_events(flight, [event], phase, 0, 13.0, flight.y_sol)
    assert ran == [10.0, 13.0]

    event.reset()
    call_events(flight, [event], phase, 0, 10.0, flight.y_sol)
    assert ran == [10.0, 13.0, 10.0]


def test_an_event_that_fired_once_leaves_the_schedule():
    """An event that fires only once is not checked again after it fired, even
    with an ``enable_on``, so the solver no longer stops at its sampling
    times. A command can still turn it on."""
    event = Event(
        lambda context: None,
        sampling_rate=1,
        time_overshootable=False,
        enabled=False,
        enable_on=10.0,
        trigger_only_once=True,
        name="Once",
    )
    flight, phase, _ = _flight_in_a_step()
    flight.events = flight._events_by_priority = [event]
    assert split_events(flight) == ([], [], [event])

    flight.t = 10.0
    call_events(flight, [event], phase, 0, 10.0, flight.y_sol)
    assert split_events(flight) == ([], [], [])

    event._enabled = True
    assert split_events(flight) == ([], [], [event])


def test_call_returns_false_when_enable_gate_is_absent_or_raises():
    """A disabled event should stay disabled when no enable gate exists, and
    gate exceptions should be handled without crashing."""

    disabled_event = Event(
        callback=_callback_record_kwargs,
        enabled=False,
    )
    assert (
        disabled_event(
            _context(
                flight=SimpleNamespace(solution=[]),
                phase=SimpleNamespace(
                    derivative=lambda *_args, **_kwargs: np.zeros(13)
                ),
                time=1.0,
                state=np.zeros(13),
            )
        )
        is False
    )

    gated_event = Event(
        callback=_callback_record_kwargs,
        enabled=False,
        enable_on=_enable_on_raises,
    )
    with pytest.warns(UserWarning, match="Error evaluating enable_on"):
        assert (
            gated_event._call_enable_on(
                _context(
                    time=1.0,
                    flight=SimpleNamespace(solution=[]),
                    phase=SimpleNamespace(
                        derivative=lambda *_args, **_kwargs: np.zeros(13)
                    ),
                    state=np.zeros(13),
                )
            )
            is False
        )

    enabled_gate_event = Event(
        callback=_callback_record_kwargs,
        enabled=False,
        enable_on=lambda context: True,
    )
    assert (
        enabled_gate_event._call_enable_on(
            _context(
                time=1.0,
                flight=SimpleNamespace(solution=[]),
                phase=SimpleNamespace(
                    derivative=lambda *_args, **_kwargs: np.zeros(13)
                ),
                state=np.zeros(13),
            )
        )
        is None
    )
    assert enabled_gate_event.commands._disabled is False

    blocked_gate_event = Event(
        callback=_callback_record_kwargs,
        enabled=False,
        enable_on=lambda context: False,
    )
    assert (
        blocked_gate_event._call_enable_on(
            _context(
                time=1.0,
                flight=SimpleNamespace(solution=[]),
                phase=SimpleNamespace(
                    derivative=lambda *_args, **_kwargs: np.zeros(13)
                ),
                state=np.zeros(13),
            )
        )
        is False
    )

    trigger_phase_blocked_event = Event(
        callback=_callback_record_kwargs,
        trigger=_always_true,
        enabled=False,
    )
    trigger_phase_blocked_event._call_enable_on = lambda _context: False
    assert (
        trigger_phase_blocked_event(
            _context(
                flight=SimpleNamespace(solution=[]),
                phase=SimpleNamespace(
                    derivative=lambda *_args, **_kwargs: np.zeros(13)
                ),
                time=1.0,
                state=np.zeros(13),
            )
        )
        is False
    )


def test_call_returns_false_when_trigger_fails_and_disable_gate_handles_errors():
    """Trigger failures and disable-gate exceptions should be handled locally."""

    event = Event(
        callback=_callback_record_kwargs,
        trigger=_always_true,
        disable_on=_disable_on_raises,
    )

    assert (
        event(
            _context(
                time=1.0,
                flight=SimpleNamespace(solution=[]),
                phase=None,
                state=np.zeros(13),
            ),
            trigger_only=True,
        )
        is True
    )

    false_trigger_event = Event(
        callback=_callback_record_kwargs,
        trigger=lambda context: False,
    )
    assert (
        false_trigger_event(
            _context(
                flight=SimpleNamespace(solution=[]),
                phase=SimpleNamespace(
                    derivative=lambda *_args, **_kwargs: np.zeros(13)
                ),
                time=1.0,
                state=np.zeros(13),
            )
        )
        is False
    )

    with pytest.warns(UserWarning, match="Error evaluating disable_on"):
        event._call_disable_on(
            _context(
                time=1.0,
                flight=SimpleNamespace(solution=[]),
                phase=None,
                state=np.zeros(13),
            )
        )


def test_call_refines_exact_time():
    """Successful exact-time solving should update callback kwargs with the
    refined time and state."""

    previous_state = _sample_state(0.0, 1.0)
    current_state = _sample_state(1.0, -1.0)
    flight, phase = _make_exact_time_flight(
        previous_state=previous_state,
        current_state=current_state,
        interpolator=_linear_interpolator,
    )

    event = Event(
        callback=_callback_record_kwargs,
        trigger=_always_true,
        exact_time_function=_exact_time_function,
        exact_time_config={"solver": "linear"},
    )

    result = event(
        _context(flight=flight, phase=phase, time=1.0, state=current_state[1:])
    )

    assert result is True
    assert event.triggered_times == [pytest.approx(0.5)]
    assert event._records["time"][0][1] == pytest.approx(0.5)
    assert event._records["vz"][0][1] == pytest.approx(0.0)
    assert event.commands.exact_time == pytest.approx(0.5)
    assert event.commands.exact_state[5] == pytest.approx(0.0)


def test_exact_time_searches_the_whole_step_past_an_inserted_row():
    """Another event of the step inserted its row after the crossing: the
    search still runs from the step's start and finds it."""
    solution = _canonical_solution(_sample_state(0.0, 1.0))
    solution._append_step(list(_sample_state(1.0, -1.0)))
    solution._insert_in_step(list(_sample_state(0.8, -0.6)))
    flight = SimpleNamespace(solution=solution, env=SimpleNamespace(elevation=0.0))
    phase = _FakePhase(_linear_interpolator)

    event = Event(
        callback=_callback_record_kwargs,
        trigger=_always_true,
        exact_time_function=_exact_time_function,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        event(
            _context(
                flight=flight,
                phase=phase,
                time=1.0,
                state=_sample_state(1.0, -1.0)[1:],
            )
        )

    assert event.commands.exact_time == pytest.approx(0.5)


def test_call_falls_back_to_sampled_time_when_exact_time_solver_fails():
    """If exact-time solving fails, the event should still fire at the sampled
    step time and emit warnings."""

    previous_state = _sample_state(0.0, 1.0)
    current_state = _sample_state(1.0, 1.0)
    flight, phase = _make_exact_time_flight(
        previous_state=previous_state,
        current_state=current_state,
        interpolator=_linear_interpolator,
    )

    event = Event(
        callback=_callback_record_kwargs,
        trigger=_true_from_1_s,
        exact_time_function=_exact_time_function,
        exact_time_config={"solver": "linear"},
    )
    # Checked at the start of the step, where its trigger does not hold yet
    event(_context(flight=flight, phase=phase, time=0.0, state=previous_state[1:]))

    with pytest.warns(UserWarning):
        result = event(
            _context(flight=flight, phase=phase, time=1.0, state=current_state[1:])
        )

    assert result is True
    assert event.triggered_times == [1.0]
    assert event._records["time"][0][1] == 1.0
    assert event.commands.exact_time is None
    assert event.commands.exact_state is None


def test_exact_time_failure_warning_says_where_and_why():
    """When no exact time is found, the warning names the event, the step that
    was searched, the values of exact_time_function there, its target, why
    the search failed and what to check."""

    flight, phase = _make_exact_time_flight(
        previous_state=_sample_state(0.0, 1.0),
        current_state=_sample_state(1.0, 2.0),
        interpolator=_linear_interpolator,
    )
    event = Event(
        callback=_callback_record_kwargs,
        trigger=_true_from_1_s,
        exact_time_function=_exact_time_function,
        exact_time_config={"solver": "linear", "target": 5.0},
        name="Vertical speed 5 m/s",
    )
    # Checked at the start of the step, where its trigger does not hold yet
    event(
        _context(
            flight=flight, phase=phase, time=0.0, state=_sample_state(0.0, 1.0)[1:]
        )
    )

    with pytest.warns(UserWarning) as record:
        event(
            _context(
                flight=flight, phase=phase, time=1.0, state=_sample_state(1.0, 2.0)[1:]
            )
        )

    message = next(
        str(w.message) for w in record if "Vertical speed 5 m/s" in str(w.message)
    )
    assert "fires at t = 1 s, when its trigger was checked" in message
    assert "from t = 0 s to 1 s" in message
    assert "went from 1 to 2; its target is 5" in message
    assert "'linear' solver reports: the value does not cross its target" in message
    assert "check that the trigger and exact_time_function describe" in message


def test_exact_time_falls_back_when_solution_history_is_short():
    """Without a stored step there is nothing to search, so the event fires at
    the sampled time. No warning: the moment is not in a step that was flown."""

    event = Event(
        callback=_callback_record_kwargs,
        trigger=_always_true,
        exact_time_function=_exact_time_function,
        exact_time_config={"solver": "linear"},
    )
    flight = SimpleNamespace(solution=[_sample_state(0.0, 1.0)])
    phase = _FakePhase(_linear_interpolator)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        event(_context(flight=flight, phase=phase, time=0.0, state=np.zeros(13)))

    assert event.triggered_times == [0.0]
    assert event.commands.exact_time is None


def test_repr_and_str_include_key_configuration():
    """The string representations should expose the user-facing settings."""

    event = Event(
        callback=_callback_record_kwargs,
        name="Example",
        sampling_rate=4.0,
        trigger_only_once=True,
        time_overshootable=False,
    )

    representation = repr(event)
    string_value = str(event)

    assert "Example" in representation
    assert "sampling_rate=4.0" in representation
    assert "trigger_only_once=True" in representation
    assert "Example" in string_value
    assert "sampling_rate=4.0" in string_value
    assert "trigger_only_once=True" in string_value
    # both close the parenthesis they open
    assert representation.endswith("trigger_only_once=True)")
    assert string_value.endswith("trigger_only_once=True)")


def test_key_errors_inside_a_trigger_are_reraised():
    """A KeyError raised by the user's own code reaches the user unchanged."""

    def trigger_accesses_missing_dict_key(_context):
        d = {}
        return d["some_user_key"]  # unrelated KeyError

    event = Event(
        callback=_callback_record_kwargs,
        trigger=trigger_accesses_missing_dict_key,
    )

    with pytest.raises(KeyError, match="some_user_key"):
        event._call_trigger(_context(time=0.0, state=np.zeros(13)))


# ---------------------------------------------------------------------------
# previous_state: comparing an event against its own previous check
# ---------------------------------------------------------------------------


def _build_event_call_kwargs(time, state):
    """Minimal kwargs for calling an Event directly, without a Flight."""
    return {
        "time": time,
        "canonical_state": state,
        "raw_state": state,
        "phase_names": CANONICAL_STATE_NAMES,
        "rocket": SimpleNamespace(),
        "environment": SimpleNamespace(),
        "height_agl": state[2],
        "sensors": {},
    }


def test_previous_state_is_none_on_first_check():
    seen = []

    def trigger(context):
        seen.append((context["previous_state"], context["previous_time"]))
        return False

    event = Event(callback=lambda context: None, trigger=trigger)
    event(EventContext(_build_event_call_kwargs(1.0, [0.0] * 13)))

    assert seen == [(None, None)]


def test_previous_state_tracks_the_previous_evaluation():
    seen = []

    def trigger(context):
        seen.append((context["previous_time"], context["previous_state"]))
        return False

    event = Event(callback=lambda context: None, trigger=trigger)
    first = [1.0] * 13
    second = [2.0] * 13
    event(EventContext(_build_event_call_kwargs(1.0, first)))
    event(EventContext(_build_event_call_kwargs(2.0, second)))

    assert seen[0] == (None, None)
    assert seen[1][0] == 1.0
    assert list(seen[1][1]) == first


def test_previous_state_records_even_when_trigger_is_false():
    """A check that does not fire is still part of the sequence.

    Otherwise a crossing could be compared against a state from much earlier.
    """
    seen = []

    def trigger(context):
        seen.append(context["previous_time"])
        return False

    event = Event(callback=lambda context: None, trigger=trigger)
    for t in (1.0, 2.0, 3.0):
        event(EventContext(_build_event_call_kwargs(t, [t] * 13)))

    assert seen == [None, 1.0, 2.0]


def test_previous_state_detects_a_crossing_across_checks():
    """The apogee pattern: vertical velocity turning from positive to negative."""
    fired = []

    def trigger(context):
        previous = context["previous_state"]
        if previous is None:
            return False
        return previous[5] > 0 >= context["state"][5]

    event = Event(
        callback=lambda context: fired.append(context["time"]),
        trigger=trigger,
    )
    for t, vz in ((1.0, 5.0), (2.0, 1.0), (3.0, -1.0), (4.0, -5.0)):
        state = [0.0] * 13
        state[5] = vz
        event(EventContext(_build_event_call_kwargs(t, state)))

    assert fired == [3.0]


def test_a_callback_sees_the_check_before_this_one():
    """The callback runs after the trigger, and still sees the previous
    check, not the one being made."""
    seen = []
    event = Event(
        callback=lambda context: seen.append(
            (context.time, context.previous_time, context.previous_state)
        )
    )
    for t in (1.0, 2.0):
        event(EventContext(_build_event_call_kwargs(t, [t] * 13)))

    assert seen[0] == (1.0, None, None)
    assert seen[1][:2] == (2.0, 1.0)
    assert list(seen[1][2]) == [1.0] * 13


def test_dt_is_the_time_since_the_previous_check():
    dts = []
    event = Event(callback=lambda context: dts.append(context.dt), sampling_rate=20)
    for t in (0.05, 0.1, 0.25):
        event(EventContext(_build_event_call_kwargs(t, [0.0] * 13)))

    assert dts == pytest.approx([0.05, 0.05, 0.15])


def test_dt_is_none_on_the_first_check_without_a_sampling_rate():
    dts = []
    event = Event(callback=lambda context: dts.append(context.dt))
    for t in (1.0, 1.5):
        event(EventContext(_build_event_call_kwargs(t, [0.0] * 13)))

    assert dts == [None, 0.5]


def test_a_verbose_event_reports_its_checks_at_info():
    messages = []
    handler = logging.Handler(logging.INFO)
    handler.emit = lambda record: messages.append(record.getMessage())
    rocketpy_logger = logging.getLogger("rocketpy")
    level = rocketpy_logger.level
    rocketpy_logger.addHandler(handler)
    rocketpy_logger.setLevel(logging.INFO)
    try:
        Event(callback=lambda context: None, name="Quiet")(
            _context(time=1.0, state=[0.0] * 13)
        )
        Event(callback=lambda context: None, name="Loud", verbose=True)(
            _context(time=1.0, state=[0.0] * 13)
        )
    finally:
        rocketpy_logger.removeHandler(handler)
        rocketpy_logger.setLevel(level)

    assert [message[:12] for message in messages] == ["Event 'Loud'"]


def test_what_a_callback_returns_is_ignored():
    event = Event(callback=lambda context: {"time": context.time})
    assert event(_context(time=1.0, state=[0.0] * 13)) is True
    assert event._records == {}


def _check_at(event, time, vz, height):
    """Check ``event`` once with the rocket at ``height`` above the ground,
    moving vertically at ``vz``. Returns whether it fired."""
    state = [0.0] * 13
    state[2], state[5] = height, vz
    return event(EventContext(_build_event_call_kwargs(time, state)))


def test_the_apogee_trigger_holds_from_the_first_check_past_apogee():
    """Whatever the time between checks: the check does not have to fall in
    the solver step where the apogee was crossed. Like the other named
    triggers it holds from then on. On the pad, at rest, it does not fire."""
    event = Event(lambda context: None, trigger="apogee", sampling_rate=1)
    checks = ((0, 0.0, 0.0), (1, 50.0, 30.0), (2, 5.0, 90.0), (3, -4.0, 91.0))

    fired = [_check_at(event, *check) for check in (*checks, (4, -9.0, 85.0))]

    assert fired == [False, False, False, True, True]


def test_the_apogee_trigger_fires_at_the_first_check_of_a_flight_past_apogee():
    """A flight that starts coming down, or at rest above the ground, has no
    climb to compare against: its first check is already past the apogee."""
    descending = Event(lambda context: None, trigger="apogee")
    dropped = Event(lambda context: None, trigger="apogee")

    assert _check_at(descending, 0.0, -3.0, 500.0) is True
    assert _check_at(dropped, 0.0, 0.0, 500.0) is True


def test_the_apogee_gates_hold_from_the_apogee_on():
    """``enable_on`` and ``disable_on`` are not checked at every check of the
    event, so they must hold at any check past the apogee, not only the
    first."""
    event = Event(
        lambda context: None, enabled=False, enable_on="apogee", disable_on="apogee"
    )

    def context_at(time, vz, height=100.0):
        state = [0.0] * 13
        state[2], state[5] = height, vz
        context = EventContext(_build_event_call_kwargs(time, state))
        context.bind(event)
        return context

    for gate in (event.enable_on, event.disable_on):
        assert gate(context_at(1.0, 50.0)) is False
        assert gate(context_at(3.0, -4.0)) is True
        assert gate(context_at(9.0, -30.0)) is True
        assert gate(context_at(0.0, 0.0, height=0.0)) is False


def test_previous_state_is_built_once_per_check():
    """Reading ``previous_state`` twice in a check gives the same object, and
    the next check gives a new one holding the new values."""
    seen = []

    def trigger(context):
        seen.append((context.previous_state, context.previous_state))
        return False

    event = Event(callback=lambda context: None, trigger=trigger)
    for t in (1.0, 2.0, 3.0):
        event(EventContext(_build_event_call_kwargs(t, [t] * 13)))

    assert seen[0] == (None, None)
    assert seen[1][0] is seen[1][1]
    assert seen[2][0] is seen[2][1]
    assert seen[1][0] is not seen[2][0]
    assert list(seen[1][0]) == [1.0] * 13
    assert list(seen[2][0]) == [2.0] * 13


def test_reset_clears_previous_state():
    event = Event(callback=lambda context: None, trigger=lambda context: False)
    event(EventContext(_build_event_call_kwargs(1.0, [1.0] * 13)))
    assert event._previous_check_values[0] is not None

    event.reset()

    assert event._previous_check_values == (None, None, None, ())


# ---------------------------------------------------------------------------
# Sampled checks on a step boundary
# ---------------------------------------------------------------------------


def test_sample_on_a_step_boundary_is_checked_exactly_once():
    """A sampled check landing on a step boundary must run once, in one step.

    Drives the flight's own step loop rather than restating what it is
    supposed to do: the step that ends on a sampling time runs it, and the
    step that starts there does not run it again.

    Uses a 4 Hz rate so the sampling times are exact in binary and the boundary
    genuinely coincides with a check.
    """
    checked = []

    def trigger(context):
        checked.append(round(context["time"], 7))
        return False

    event = Event(
        callback=lambda context: None,
        trigger=trigger,
        sampling_rate=4,  # a check every 0.25 s
    )

    def run_one_step(start, end):
        """Run the flight's events over a single solver step."""
        solution = Solution()
        solution._start_phase(
            SIX_DOF_DYNAMICS, tuple([0.0] * 13), t_start=0.0, name="test"
        )
        solution._append([start, *[start] * 13])
        solution._append_step([end, *[end] * 13])

        flight = SimpleNamespace(
            _events_by_priority=[event],
            time_overshoot=True,
            solution=solution,
            t=end,
            y_sol=[end] * 13,
            _sensors_by_key={},
            _controls={},
            _control_limits={},
            env=SimpleNamespace(elevation=0.0),
            rocket=SimpleNamespace(),
            out_of_rail_state=[0.0] * 13,  # already off the rail
        )
        phase = SimpleNamespace(
            dynamics=SIX_DOF_DYNAMICS,
            solver=SimpleNamespace(
                step_size=end - start,
                dense_output=lambda: lambda t: np.array([t] * 13),
            ),
        )
        run_step_events(flight, phase, 0)

    checked.clear()
    run_one_step(0.25, 0.5)
    earlier = list(checked)

    checked.clear()
    run_one_step(0.5, 0.75)
    later = list(checked)

    assert 0.5 in earlier, "boundary check lost by the step that ends on it"
    assert 0.5 not in later, "boundary check ran twice"
    assert earlier + later == [0.5, 0.75]


# ---------------------------------------------------------------------------
# Adding an event partway through the flight
# ---------------------------------------------------------------------------


def _flight_shell_for_added_events():
    """A stand-in Flight holding only what apply_event_list_updates reads."""
    return SimpleNamespace(
        solution=Solution(),
        events=[],
        custom_events=[],
        _events_by_priority=[],
        _output_events={},
        time_overshoot=False,
    )


def test_adding_an_ordinary_event_does_not_warn():
    flight = _flight_shell_for_added_events()
    added = Event(callback=lambda context: None, trigger=_always_true, name="Plain")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        apply_event_list_updates(flight, SimpleNamespace(new_events=[added]))

    assert flight.events == [added]
    assert split_events(flight)[0] == [added]


# ---------------------------------------------------------------------------
# The phase's own states, alongside the canonical ones
# ---------------------------------------------------------------------------


def test_state_is_read_by_name_or_by_position():
    """A canonical phase reports the thirteen, by name and by position."""
    solution = _canonical_solution([0.0, *range(13)], [1.0, *range(1, 14)])
    flight = SimpleNamespace(
        solution=solution,
        _sensors_by_key={},
        _controls={},
        _control_limits={},
        env=SimpleNamespace(elevation=0.0),
        rocket=None,
    )
    phase = SimpleNamespace(dynamics=lambda t, u: [2.0] * 13)
    context = build_event_kwargs(flight, 1.0, list(range(1, 14)), phase)

    assert context.state.vz == 6.0
    assert context.state[5] == 6.0
    assert context.state.names == CANONICAL_STATE_NAMES
    assert context.state_dot.az == 2.0
    # it still behaves like the plain sequence it wraps
    assert list(context.state) == list(range(1, 14))
    assert len(context.state) == 13
    assert np.linalg.norm(context.state[3:6]) == pytest.approx(np.sqrt(77.0))
    assert (context.state.values * 2)[5] == 12.0
    # brackets and attributes read the same context value
    assert context["state"] is context.state
    assert context.time == 1.0
    assert context.height_agl == 3.0


def test_state_carries_a_state_the_canonical_thirteen_cannot_hold():
    """A parafoil heading is read by name even though it has no position."""
    parafoil = _PhaseDynamics(
        "parafoil",
        lambda _flight, _t, u, post_processing=False: [0.0] * 6 + [0.5],
        ("x", "y", "z", "vx", "vy", "vz", "heading"),
        initial_state=lambda _flight, _t, canonical, _previous: [*canonical[:6], 0.0],
    )
    solution = Solution()
    solution._start_phase(parafoil, start_canonical=tuple([0.0] * 13))
    solution._append([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.25])
    flight = SimpleNamespace(
        solution=solution,
        _sensors_by_key={},
        _controls={},
        _control_limits={},
        env=SimpleNamespace(elevation=0.0),
        rocket=None,
    )
    phase = SimpleNamespace(dynamics=lambda t, u: [0.0] * 6 + [0.5])
    raw = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.25]
    context = build_event_kwargs(flight, 0.0, raw, phase)

    # the heading has no position among the thirteen but is present by name
    assert len(context.state) == 13
    assert context.state.heading == 0.25
    assert context.state_dot.heading_dot == 0.5
    assert context.state_dot.names[-1] == "heading_dot"
    assert context.state_dot.names[3:6] == ("ax", "ay", "az")
    # a rate is not read by the name of the state it is the rate of
    with pytest.raises(AttributeError, match="heading_dot"):
        _ = context.state_dot.heading
    assert context.state.names == CANONICAL_STATE_NAMES + ("heading",)
    # and the states it does share are still there
    assert context.state.vz == 6.0


def test_a_name_the_phase_does_not_have_says_which_names_exist():
    solution = _canonical_solution([0.0, *range(13)])
    flight = SimpleNamespace(
        solution=solution,
        _sensors_by_key={},
        _controls={},
        _control_limits={},
        env=SimpleNamespace(elevation=0.0),
        rocket=None,
    )
    context = build_event_kwargs(flight, 0.0, list(range(13)), SimpleNamespace())

    with pytest.raises(AttributeError, match="heading.*available.*vz"):
        _ = context.state.heading


def test_state_is_not_built_unless_read():
    """Only RocketPy's own plain array is written on every solver step."""
    solution = _canonical_solution([0.0, *range(13)])
    flight = SimpleNamespace(
        solution=solution,
        _sensors_by_key={},
        _controls={},
        _control_limits={},
        env=SimpleNamespace(elevation=0.0),
        rocket=None,
    )
    context = build_event_kwargs(flight, 0.0, list(range(13)), SimpleNamespace())

    assert "state" not in context
    assert context.state.vz == 5.0
    assert "state" in context  # kept for the other events of the step


def test_state_dot_is_not_computed_unless_read():
    """It costs a full evaluation of the equations of motion, so it waits."""
    solution = _canonical_solution([0.0, *range(13)])
    flight = SimpleNamespace(
        solution=solution,
        _sensors_by_key={},
        _controls={},
        _control_limits={},
        env=SimpleNamespace(elevation=0.0),
        rocket=None,
    )
    calls = []

    def dynamics(t, _u):
        calls.append(t)
        return [2.0] * 13

    phase = SimpleNamespace(dynamics=dynamics)
    context = build_event_kwargs(flight, 0.0, list(range(13)), phase)

    assert "state_dot" not in context
    assert calls == []  # the equations of motion were never evaluated
    assert context.state_dot.az == 2.0
    assert calls == [0.0]  # evaluated once, when first read
    assert "state_dot" in context  # and kept for the rest of the step


def test_reading_the_rates_twice_costs_one_evaluation():
    solution = _canonical_solution([0.0, *range(13)])
    flight = SimpleNamespace(
        solution=solution,
        _sensors_by_key={},
        _controls={},
        _control_limits={},
        env=SimpleNamespace(elevation=0.0),
        rocket=None,
    )
    calls = []

    def dynamics(t, _u):
        calls.append(t)
        return [2.0] * 13

    phase = SimpleNamespace(dynamics=dynamics)
    context = build_event_kwargs(flight, 0.0, list(range(13)), phase)

    assert context.state_dot.az == 2.0
    assert list(context.state_dot) == [2.0] * 13
    assert list(context["canonical_state_dot"]) == [2.0] * 13
    assert len(calls) == 1  # reading them again costs no more than reading once


def test_moving_the_context_drops_what_was_worked_out_for_the_old_moment():
    solution = _canonical_solution([0.0, *range(13)])
    flight = SimpleNamespace(
        solution=solution,
        _sensors_by_key={},
        _controls={},
        _control_limits={},
        env=SimpleNamespace(
            elevation=0.0, pressure=SimpleNamespace(get_value_opt=lambda z: 10.0 * z)
        ),
        rocket=None,
    )
    phase = SimpleNamespace(dynamics=lambda t, u: [t] * 13)
    context = build_event_kwargs(flight, 0.0, list(range(13)), phase)
    assert context.pressure == 20.0
    assert context["state_dot"][0] == 0.0

    moved = refresh_event_kwargs(
        EventContext(context, solution=solution, phase=phase), 1.0, [5.0] * 13
    )

    assert moved.pressure == 50.0
    assert moved["state_dot"][0] == 1.0
    assert moved.state.x == 5.0
    # the original is untouched
    assert context.pressure == 20.0


# ---------------------------------------------------------------------------
# The shared event context
# ---------------------------------------------------------------------------


def _tracking_event(name):
    return Event(
        callback=lambda context: None,
        trigger=lambda context: False,
        name=name,
    )


def test_binding_swaps_the_values_that_belong_to_one_event():
    """Two events at the same node must not read each other's history."""
    context = _context(time=1.0, state=[0.0] * 13)
    watcher = _tracking_event("watcher")
    watcher._previous_check_values = (None, 0.5, None, ())
    plain = _tracking_event("plain")

    context.bind(watcher)
    assert context["event"] is watcher
    assert context["previous_time"] == 0.5

    context.bind(plain)
    assert context["event"] is plain
    # the previous event's history is gone, not inherited
    assert context["previous_time"] is None
    assert "previous_time" not in context


def test_expanding_the_context_gives_the_event_exactly_its_own_keys():
    seen = {}

    def trigger(context):
        seen.update(context)
        return False

    event = Event(callback=lambda context: None, trigger=trigger, name="reader")
    context = _context(time=1.0, state=[0.0] * 13)
    event(context)

    assert seen["time"] == 1.0
    assert seen["event"] is event
    assert seen["sampling_rate"] is event.sampling_rate
    # answered by the event when read, never stored in the shared context
    assert "previous_time" not in seen


def test_an_exact_time_event_does_not_rewrite_the_shared_context():
    """The refined time belongs to one event; its neighbours still see the step."""
    solution = _canonical_solution(_sample_state(0.0, 1.0), _sample_state(1.0, -1.0))
    flight = SimpleNamespace(solution=solution, env=SimpleNamespace(elevation=0.0))
    phase = _FakePhase(_linear_interpolator)
    seen = {}

    event = Event(
        # a lambda: Event reads the signature, which dict.update does not have
        callback=lambda context: seen.update(context),  # pylint: disable=unnecessary-lambda
        trigger=_always_true,
        name="refined",
        exact_time_function=lambda context: context["state"][5],
    )
    context = _context(
        time=1.0, state=_sample_state(1.0, -1.0)[1:], flight=flight, phase=phase
    )
    event(context)

    # the callback saw the refined time
    assert seen["time"] == pytest.approx(0.5)
    # but the context the next event will be given is untouched
    assert context["time"] == 1.0


def test_exact_time_function_sees_the_context_of_each_candidate_time():
    """Values worked out from the state, such as height_agl, follow the search
    and reach the callback at the exact time."""

    def altitude_interpolator(time):
        state = np.zeros(13)
        state[2] = 10.0 - 20.0 * time
        return state

    solution = _canonical_solution(
        [0.0, *altitude_interpolator(0.0)], [1.0, *altitude_interpolator(1.0)]
    )
    flight = SimpleNamespace(solution=solution, env=SimpleNamespace(elevation=0.0))
    phase = _FakePhase(altitude_interpolator)
    seen = {}

    event = Event(
        # a lambda: Event reads the signature, which dict.update does not have
        callback=lambda context: seen.update(context),  # pylint: disable=unnecessary-lambda
        trigger=_always_true,
        exact_time_function=lambda context: context["height_agl"],
        exact_time_config={"target": 4.0},
    )
    event(
        _context(
            time=1.0,
            state=altitude_interpolator(1.0),
            height_agl=-10.0,
            flight=flight,
            phase=phase,
        )
    )

    assert seen["time"] == pytest.approx(0.3)
    assert seen["height_agl"] == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# Remembering the phase's own states between checks
# ---------------------------------------------------------------------------


def _phase_context(time, phase, heading):
    """A context carrying a phase and that phase's own states."""
    flight = SimpleNamespace(
        solution=SimpleNamespace(
            phases=[SimpleNamespace(dynamics=SimpleNamespace(states=("x", "heading")))]
        )
    )
    return _context(
        time=time,
        state=[0.0] * 13,
        raw_state=[0.0, heading],
        phase=phase,
        flight=flight,
    )


def test_previous_state_follows_the_phase_states():
    """A parafoil can watch its own heading the way vz is watched."""
    seen = []
    event = Event(
        callback=lambda context: None,
        trigger=lambda context: seen.append(context.previous_state) or False,
    )
    phase = SimpleNamespace(name="parafoil")
    for time, heading in ((0.0, 0.25), (1.0, 0.75)):
        event(_phase_context(time, phase, heading))

    assert seen[0] is None  # nothing to compare against on the first check
    assert seen[1].heading == 0.25
    assert seen[1].vz == 0.0


def test_previous_state_keeps_the_names_of_the_phase_it_was_taken_in():
    """After a phase change it still answers for the phase that came before."""
    seen = []
    event = Event(
        callback=lambda context: None,
        trigger=lambda context: seen.append(context.previous_state) or False,
    )
    event(_phase_context(0.0, SimpleNamespace(name="parafoil"), 0.25))
    canonical = _context(time=1.0, state=[1.0] * 13)
    event(canonical)
    event(_context(time=2.0, state=[2.0] * 13))

    # taken in the parafoil phase, read in the phase after it
    assert seen[1].heading == 0.25
    assert list(seen[1]) == [0.0] * 13
    # taken in a phase with no heading
    assert list(seen[2]) == [1.0] * 13
    with pytest.raises(AttributeError, match="heading"):
        _ = seen[2].heading


def test_resetting_an_event_forgets_the_phase_it_was_in():
    event = Event(
        callback=lambda context: None,
        trigger=lambda context: False,
    )
    phase = SimpleNamespace(name="ascent")
    event(_phase_context(0.0, phase, 0.25))
    assert event._previous_check_values[2] is not None
    assert event._previous_check_values[3] == ("x", "heading")

    event.reset()

    assert event._previous_check_values == (None, None, None, ())


# ---------------------------------------------------------------------------
# Exact-time solving on a state the canonical thirteen cannot hold
# ---------------------------------------------------------------------------


PARAFOIL_EXACT_STATES = ("x", "y", "z", "vx", "vy", "vz", "heading")


def _parafoil_phase():
    """A phase whose raw state carries a heading that turns through zero."""

    def raw_interpolator(t):
        # position and velocity hold still; the heading crosses zero at t = 1.5
        return [0.0, 0.0, 100.0, 0.0, 0.0, -1.0, 1.5 - t]

    def bound_dynamics(_t, _u):
        return [0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0]

    parafoil = _PhaseDynamics(
        "parafoil_exact",
        lambda _flight, t, u, post_processing=False: bound_dynamics(t, u),
        PARAFOIL_EXACT_STATES,
        initial_state=lambda _flight, _t, canonical, _previous: [*canonical[:6], 0.0],
    )
    solution = Solution()
    solution._start_phase(parafoil, start_canonical=tuple([0.0] * 13))
    solution._append([1.0, *raw_interpolator(1.0)])
    solution._append([2.0, *raw_interpolator(2.0)])

    flight = SimpleNamespace(solution=solution, env=SimpleNamespace(elevation=0.0))
    phase = SimpleNamespace(
        solver=SimpleNamespace(dense_output=lambda: raw_interpolator),
        dynamics=bound_dynamics,
    )
    return flight, phase


def test_exact_time_can_solve_on_a_phase_state():
    """A parafoil heading is not in ``state``, but it can still time an event."""
    event = Event(
        callback=lambda context: None,
        trigger=_always_true,
        name="Heading zero",
        exact_time_function=lambda context: context.state.heading,
    )
    flight, phase = _parafoil_phase()
    result = event._compute_exact_time(
        _context(time=2.0, state=[0.0] * 13, flight=flight, phase=phase)
    )

    assert result["time"] == pytest.approx(1.5, abs=1e-9)
    assert result.state.heading == pytest.approx(0.0, abs=1e-9)


def test_the_phase_view_moves_with_the_search():
    """A frozen snapshot would answer the same at every candidate time."""
    seen = []

    def heading(context):
        seen.append(context.state.heading)
        return context.state.heading

    event = Event(
        callback=lambda context: None,
        trigger=_always_true,
        name="Heading zero",
        exact_time_function=heading,
        exact_time_config={"solver": "brentq"},
    )
    flight, phase = _parafoil_phase()
    event._compute_exact_time(
        _context(time=2.0, state=[0.0] * 13, flight=flight, phase=phase)
    )

    assert len(set(seen)) > 2, "the heading did not follow the root finder"


def test_exact_time_rates_are_only_worked_out_when_read():
    """Their rates cost an evaluation of the equations of motion each time."""
    flight, phase = _parafoil_phase()
    calls = []
    bound_dynamics = phase.dynamics
    phase.dynamics = lambda t, u: calls.append(t) or bound_dynamics(t, u)

    without = Event(
        callback=lambda context: None,
        trigger=_always_true,
        exact_time_function=lambda context: context.state.heading,
    )
    without._compute_exact_time(
        _context(time=2.0, state=[0.0] * 13, flight=flight, phase=phase)
    )
    assert calls == []

    seen = []
    with_rates = Event(
        callback=lambda context: None,
        trigger=_always_true,
        exact_time_function=lambda context: (
            seen.append(context.state_dot.heading_dot) or context.state.heading
        ),
    )
    with_rates._compute_exact_time(
        _context(time=2.0, state=[0.0] * 13, flight=flight, phase=phase)
    )
    assert seen and all(rate == -1.0 for rate in seen)
    assert len(calls) == len(seen)


def test_the_ends_of_the_step_are_read_from_the_stored_rows():
    """The ends were flown and saved, so they are read rather than estimated."""
    seen = []

    def heading(context):
        seen.append(context.state.heading)
        return context.state.heading

    event = Event(
        callback=lambda context: None,
        trigger=_always_true,
        name="Heading zero",
        exact_time_function=heading,
        exact_time_config={"solver": "linear"},
    )
    flight, phase = _parafoil_phase()
    # make the interpolator disagree with what was stored, so the two sources
    # can be told apart
    stored = [
        row[-1] for row in (flight.solution.raw_row(-2), flight.solution.raw_row(-1))
    ]
    phase.solver.dense_output = lambda: (
        lambda t: [0.0, 0.0, 100.0, 0.0, 0.0, -1.0, 99.0]
    )

    event._compute_exact_time(
        _context(time=2.0, state=[0.0] * 13, flight=flight, phase=phase)
    )

    assert seen == stored, "the ends came from the interpolator, not the rows"


# ---------------------------------------------------------------------------
# context.state as a value: copies, comparisons and the names it keeps
# ---------------------------------------------------------------------------


def _state_view(values, heading=None):
    """The ``context.state`` of a moment with the given thirteen values, in a
    phase that also follows a ``heading`` of its own when one is given."""
    kwargs = _build_event_call_kwargs(0.0, values)
    if heading is not None:
        kwargs["phase_names"] = ("x", "y", "z", "vx", "vy", "vz", "heading")
        kwargs["raw_state"] = [*values[:6], heading]
    return EventContext(kwargs).state


def test_an_array_made_from_the_state_is_a_copy():
    """``np.array(context.state)`` can be changed without changing the state
    the solver is integrating."""
    solver_state = np.arange(13.0)
    state = _state_view(solver_state)

    copy = np.array(state)
    copy[2] -= 100.0

    assert solver_state[2] == 2.0
    assert state.z == 2.0
    assert np.array(state, dtype=int).dtype == int
    assert list(np.asarray(state)) == list(range(13))


def test_states_are_compared_by_their_values():
    values = np.arange(13.0)

    assert _state_view(values) == _state_view(values.copy())
    assert _state_view(values) == list(values)
    assert _state_view(values) != _state_view(values + 1.0)
    assert _state_view(values) != list(values[:6])
    assert _state_view(values) != "not a state"


def test_states_with_different_phase_states_are_not_equal():
    values = np.arange(13.0)

    assert _state_view(values, heading=0.25) == _state_view(values, heading=0.25)
    assert _state_view(values, heading=0.25) != _state_view(values, heading=0.5)
    assert _state_view(values, heading=0.25) != _state_view(values)


def test_a_state_is_not_equal_to_a_state_dot_with_the_same_numbers():
    values = np.arange(13.0)
    kwargs = _build_event_call_kwargs(0.0, values)
    kwargs["canonical_state_dot"] = values
    kwargs["raw_state_dot"] = values
    context = EventContext(kwargs)

    assert context.state != context.state_dot
    assert context.state_dot == list(values)


def test_a_state_cannot_be_hashed():
    """It compares by value and its values change, so it is no dictionary key."""
    with pytest.raises(TypeError, match="unhashable"):
        hash(_state_view(np.arange(13.0)))


@pytest.mark.parametrize("taken", ["names", "values"])
def test_a_phase_state_cannot_take_a_name_the_state_uses(taken):
    """``context.state.names`` and ``context.state.values`` are the names and
    the values of the state, so a phase's own state could not be read by them."""
    with pytest.raises(ValueError, match=f"cannot have a state called '{taken}'"):
        _PhaseDynamics("custom", None, ("x", "y", "z", taken))


# The flight's schedule: its phases, its events and which are enabled, its
# surface switches and its parachutes


class _Surface:
    """A stand-in for an aerodynamic surface."""

    name = "Canard"


def _flight_in_a_step(t=2.0):
    """A stand-in flight at the end of a solver step from 1 s to ``t``, in a
    phase that runs to 100 s, holding what an event's commands change. It has
    one event checked at every step, one sampled event the solver steps over
    and one it stops at, and one surface."""
    every_step = Event(lambda context: None, name="Every step")
    stepped_over = Event(lambda context: None, sampling_rate=10, name="Stepped over")
    stopped_at = Event(
        lambda context: None,
        sampling_rate=1,
        time_overshootable=False,
        enabled=False,
        enable_on=lambda context: False,
        name="Stopped at",
    )
    events = [every_step, stepped_over, stopped_at]
    phases = _FlightPhases(t_initial=0.0, initial_dynamics=None, max_time=100.0)
    phase = phases[0]
    phase.solver = SimpleNamespace(status="running")
    surface = _Surface()
    flight = SimpleNamespace(
        t=t,
        y_sol=_sample_state(t, 1.0)[1:],
        solution=_canonical_solution(_sample_state(1.0, 1.0), _sample_state(t, 1.0)),
        flight_phases=phases,
        events=list(events),
        custom_events=list(events),
        _events_by_priority=list(events),
        _output_events={},
        _surface_switches={},
        parachute_events=[],
        # Off the rail and past the tip-off, where a parachute may come out
        tip_off_end_state=_sample_state(1.0, 1.0),
        out_of_rail_state=_sample_state(1.0, 1.0),
        time_overshoot=True,
        _controls={},
        _control_limits={},
        _sensors_by_key={},
        env=SimpleNamespace(elevation=0.0),
        rocket=SimpleNamespace(aerodynamic_surfaces=[(surface, None)]),
    )
    return flight, phase, surface


def _schedule(flight, phase):
    """Everything of the flight's schedule, as plain values to compare."""
    return (
        [(kept.name, kept.t, kept.time_bound) for kept in flight.flight_phases.list],
        phase.over,
        phase.solver.status,
        [(event.name, event.enabled) for event in flight.events],
        [event.name for event in flight.custom_events],
        [[event.name for event in events] for events in split_events(flight)],
        dict(flight._output_events),
        {s.name: list(rows) for s, rows in flight._surface_switches.items()},
        list(flight.parachute_events),
    )


def _apply(flight, phase, time, queue, event=None):
    """Apply at ``time`` the commands ``queue`` puts on ``event`` (a new one
    by default), as the flight does once the event fired."""
    event = event or Event(lambda context: None, name=f"Event at {time}")
    event.commands.reset()
    queue(event.commands, flight)
    if event.commands.changes_trajectory and time < flight.t:
        cut_step(flight, time, flight.y_sol)
    apply_event_commands(flight, event, event.commands, phase, 0, time)
    return event


def _switch_the_surface(commands, flight):
    commands.surface_switches.append((flight.rocket.aerodynamic_surfaces[0][0], True))


def _start_a_phase(commands, _flight):
    commands.start_flight_phase("new_phase")


def _start_a_phase_after_a_lag(commands, _flight):
    commands.start_flight_phase("new_phase", lag=1.5)


def _deploy_a_parachute(commands, _flight):
    commands.start_flight_phase("descent", lag=1.5)
    commands.new_dynamics_kwargs["parachute"] = "Drogue"


def _end_the_flight(commands, _flight):
    commands.terminate_flight()


def _add_a_sampled_event(commands, _flight):
    commands.add_event(
        Event(lambda context: None, sampling_rate=5, outputs=("level",), name="Added")
    )


def _add_an_event_the_solver_stops_at(commands, _flight):
    commands.add_event(
        Event(
            lambda context: None,
            sampling_rate=0.1,
            time_overshootable=False,
            name="Added",
        )
    )


def _disable_another_event(commands, flight):
    commands.disable_event(flight.events[0])


def _enable_another_event(commands, flight):
    commands.enable_event(flight.events[2])


def _disable_itself(commands, _flight):
    commands.disable()


_SCHEDULE_CHANGES = [
    _switch_the_surface,
    _start_a_phase,
    _start_a_phase_after_a_lag,
    _deploy_a_parachute,
    _end_the_flight,
    _add_a_sampled_event,
    _add_an_event_the_solver_stops_at,
    _disable_another_event,
    _enable_another_event,
    _disable_itself,
]


@pytest.mark.parametrize(
    "change", _SCHEDULE_CHANGES, ids=lambda change: change.__name__
)
def test_what_an_event_asks_for_changes_the_schedule(change):
    flight, phase, _ = _flight_in_a_step()
    before = _schedule(flight, phase)
    event = flight.events[0] if change is _disable_itself else None

    _apply(flight, phase, 2.0, change, event)

    assert _schedule(flight, phase) != before


@pytest.mark.parametrize("lag", [0, 1.5])
def test_a_phase_that_would_begin_after_the_flight_ended_is_not_flown(lag):
    """The events of the moment the flight ends still run, but a phase one of
    them asks for has no flight left."""
    flight, phase, _ = _flight_in_a_step()
    _apply(flight, phase, 2.0, _end_the_flight)
    ended = _schedule(flight, phase)

    with pytest.warns(UserWarning, match="'late' would begin at .* it is not flown"):
        _apply(
            flight,
            phase,
            2.0,
            lambda commands, _: commands.start_flight_phase("late", lag=lag),
        )

    assert _schedule(flight, phase) == ended


def test_a_phase_that_would_begin_past_the_maximum_time_is_not_flown():
    flight, phase, _ = _flight_in_a_step()
    before = _schedule(flight, phase)

    with pytest.warns(UserWarning, match="it is not flown"):
        _apply(
            flight,
            phase,
            2.0,
            lambda commands, _: commands.start_flight_phase("late", lag=98),
        )

    assert _schedule(flight, phase) == before


def test_a_parachute_triggered_before_the_flight_ends_is_noted():
    """A parachute that would open after the flight ended is not flown, but it
    was triggered during the flight, so the flight lists it."""
    flight, phase, _ = _flight_in_a_step()

    def deploy_too_late(commands, _flight):
        commands.start_flight_phase("descent", lag=99)
        commands.new_dynamics_kwargs["parachute"] = "Drogue"

    with pytest.warns(UserWarning, match="'descent' would begin at .* not flown"):
        _apply(flight, phase, 2.0, deploy_too_late)

    assert flight.parachute_events == [[2.0, "Drogue"]]


def test_a_parachute_triggered_once_the_flight_ended_is_not_noted():
    """An event of the moment the flight ends runs after it ended. A parachute
    triggered there was not triggered during the flight."""
    flight, phase, _ = _flight_in_a_step()
    _apply(flight, phase, 2.0, _end_the_flight)

    with pytest.warns(UserWarning, match="'descent' would begin at .* not flown"):
        _apply(flight, phase, 2.0, _deploy_a_parachute)

    assert flight.parachute_events == []


def test_a_phase_keeps_the_equations_of_the_one_started_at_the_same_moment():
    """An event starts a phase, which ends the one being flown. A later event
    of the same moment that starts a phase with no equations of its own keeps
    those of the phase just started, not those of the phase that ended."""
    flight, phase, _ = _flight_in_a_step()
    phase.dynamics = "ended"
    _apply(flight, phase, 2.0, _start_a_phase)
    flight.flight_phases[1].dynamics = "started"

    _apply(flight, phase, 2.0, lambda commands, _: commands.start_flight_phase("next"))

    started = [(kept.name, kept.dynamics) for kept in flight.flight_phases[1:-1]]
    assert started == [("new_phase", "started"), ("next", "started")]


def test_an_event_inside_the_step_cuts_it_and_ends_the_phase():
    """An event at a sampling time the step went past cuts the step there and
    then starts its phase, which ends the one being flown."""
    flight, phase, surface = _flight_in_a_step()

    def switch_and_start(commands, flight):
        _switch_the_surface(commands, flight)
        _start_a_phase(commands, flight)

    _apply(flight, phase, 1.2, switch_and_start)

    assert flight.t == 1.2
    assert flight.solution.raw_row(-1)[0] == 1.2
    assert [kept.name for kept in flight.flight_phases.list] == [
        "initial_phase",
        "new_phase",
        "max_time_stop",
    ]
    assert flight._surface_switches == {surface: [(1.2, True)]}
    assert phase.over is True
    assert phase.solver.status == "finished"


# The events of a solver step run in time order


def _run_a_step(continuous, sampled=()):
    """Run the flight's event loop over the step from 1 s to 2 s of
    :func:`_flight_in_a_step`, with ``continuous`` checked at every step and
    ``sampled`` at their sampling times."""
    flight, phase, _ = _flight_in_a_step()
    flight.events = [*continuous, *sampled]
    flight._events_by_priority = [*continuous, *sampled]
    phase.solver.dense_output = lambda: _dense_output
    run_step_events(flight, phase, 0)
    return flight


def _dense_output(times):
    """As a solver's dense output: the state at one time, or the states at
    several, one per column."""
    if np.ndim(times) == 0:
        return _sample_state(times, 1.0)[1:]
    return np.array([_sample_state(time, 1.0)[1:] for time in times]).T


def _ends_the_flight_at(time, calls):
    return Event(
        lambda context: (
            calls.append((context.event.name, round(context.time, 9))),
            context.commands.terminate_flight(),
        ),
        trigger=lambda context: context.time >= time,
        exact_time_function=lambda context: context.time - time,
        name=f"Ends at {time}",
    )


def test_the_events_of_a_step_run_in_the_order_they_happened():
    """Two events found at exact times in the same step both end the flight.
    The later one is checked first, but only the earlier one runs: the flight
    never reaches the later one's time."""
    calls = []
    late, early = _ends_the_flight_at(1.8, calls), _ends_the_flight_at(1.5, calls)

    flight = _run_a_step([late, early])

    assert calls == [("Ends at 1.5", 1.5)]
    assert flight.t == pytest.approx(1.5)
    assert late.triggered_times == []


def test_a_sampled_event_does_not_run_past_an_event_found_before_it():
    """A sampled event is not run at the sampling times after an event that
    ends the flight at an exact time inside the step."""
    calls = []
    sampled = Event(
        lambda context: calls.append(round(context.time, 9)),
        sampling_rate=10,
        name="Sampled",
    )

    _run_a_step([_ends_the_flight_at(1.45, calls)], [sampled])

    assert calls == [1.1, 1.2, 1.3, 1.4, ("Ends at 1.45", 1.45)]


@pytest.mark.parametrize("how", ["enable_event", "add_event"])
def test_an_event_turned_on_inside_a_step_ends_the_step_there(how):
    """So it is checked from that moment on, not from the end of the step."""
    calls = []
    late = Event(
        lambda context: calls.append(("late", round(context.time, 9))),
        sampling_rate=10,
        enabled=how == "add_event",
        name="Late",
    )
    starter = Event(
        lambda context: (
            calls.append(("starter", round(context.time, 9))),
            getattr(context.commands, how)(late),
        ),
        sampling_rate=10,
        trigger=lambda context: context.time >= 1.2,
        trigger_only_once=True,
        name="Starter",
    )

    flight = _run_a_step([], [starter] if how == "add_event" else [starter, late])

    assert calls == [("starter", 1.2)]
    assert flight.t == pytest.approx(1.2)
    assert late.enabled and late in flight._events_by_priority


def test_the_events_of_a_node_run_once_when_one_of_them_starts_a_phase():
    """The phase begins at that same node, whose events already ran, even when
    its start is a rounding error away from the node."""
    # imported here only to keep Flight out of this module's import graph
    from rocketpy.simulation.flight import (  # pylint: disable=import-outside-toplevel
        Flight,
    )

    run_node_events = Flight._Flight__run_node_events
    flight, phase, _ = _flight_in_a_step()
    calls = []
    starter = Event(
        lambda context: (
            calls.append("starter"),
            context.commands.start_flight_phase("next"),
        ),
        sampling_rate=1,
        time_overshootable=False,
        priority=0,
        name="Starter",
    )
    other = Event(
        lambda context: calls.append("other"),
        sampling_rate=1,
        time_overshootable=False,
        priority=1,
        name="Other",
    )
    flight.events = flight._events_by_priority = [starter, other]
    flight._last_node_run = None
    flight._Flight__save_controls_to_last_row = lambda: None

    phase.node = 2.0
    run_node_events(flight, phase, 0)
    assert calls == ["starter", "other"]
    assert phase.over

    started = flight.flight_phases[1]
    assert started.name == "next"
    for start in (2.0, 2.0 + 1e-12):
        started.node = start
        run_node_events(flight, started, 1)
        assert calls == ["starter", "other"]

    # the next node is another one
    started.solver = SimpleNamespace(status="running")
    started.node = 3.0
    run_node_events(flight, started, 1)
    assert calls == ["starter", "other", "starter", "other"]


# ``enabled`` set by the user, and by a flight


def test_enabled_set_after_the_event_is_built_is_how_every_flight_starts():
    """A flight resets each of its events when it starts: what the user set
    stands, in both directions."""
    event = Event(lambda context: None, name="Logger")
    event.enabled = False
    event.reset()
    assert event.enabled is False

    event.enabled = True
    event.reset()
    assert event.enabled is True


def test_what_a_flight_did_to_enabled_is_undone_at_the_next_flight():
    """An event the flight turned off, by its own command or by another
    event's, starts the next flight as the user left it."""
    flight, phase, _ = _flight_in_a_step()
    every_step, _, stopped_at = flight.events

    _apply(flight, phase, 2.0, _disable_itself, every_step)
    _apply(flight, phase, 2.0, _enable_another_event)
    assert every_step.enabled is False and stopped_at.enabled is True

    every_step.reset()
    stopped_at.reset()
    assert every_step.enabled is True and stopped_at.enabled is False


# An event checked by hand


def test_an_event_checked_with_a_plain_dictionary_is_refused():
    event = Event(lambda context: None)
    with pytest.raises(
        TypeError, match="checked with an EventContext.*not with a dict"
    ):
        event({"time": 1.0})


@pytest.mark.parametrize("missing", ["canonical_state", "raw_state", "phase_names"])
def test_a_context_without_the_state_is_refused_before_the_trigger_runs(missing):
    """The error names what is missing, and none of the event's functions was
    called with the incomplete context."""
    called = []
    event = Event(
        lambda context: called.append("callback"),
        trigger=lambda context: called.append("trigger") or True,
    )
    state = [0.0] * 13
    values = {"canonical_state": state, "raw_state": state, "phase_names": ()}
    del values[missing]

    with pytest.raises(KeyError, match=f"has no '{missing}'.*built by the flight"):
        event(EventContext(time=1.0, **values))

    assert called == []


def test_a_context_built_by_hand_with_the_time_and_the_state_is_enough():
    seen = []
    event = Event(lambda context: seen.append(context.state.vz))
    state = [0.0] * 5 + [12.0] + [0.0] * 7

    fired = event(
        EventContext(time=1.0, canonical_state=state, raw_state=state, phase_names=())
    )

    assert fired is True and seen == [12.0]


@pytest.mark.parametrize(
    "sampling_rate, time_overshootable, kind",
    [(None, True, 0), (10, True, 1), (10, False, 2)],
    ids=["every step", "sampled, stepped over", "sampled, stopped at"],
)
def test_an_event_turned_off_stays_checked_for_its_enable_on(
    sampling_rate, time_overshootable, kind
):
    """An event turned off during a flight is still checked when it has an
    ``enable_on``, so that condition can turn it back on. Turning it back on
    warns nothing."""
    event = Event(
        lambda context: None,
        sampling_rate=sampling_rate,
        time_overshootable=time_overshootable,
        enable_on=6.0,
        name="Comes back",
    )
    flight, phase, _ = _flight_in_a_step()
    flight.events.append(event)
    flight._events_by_priority.append(event)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _apply(flight, phase, 2.0, lambda commands, _: commands.disable(), event)
        assert event.enabled is False
        assert event in split_events(flight)[kind]

        _apply(flight, phase, 2.0, lambda commands, _: commands.enable(), event)
        assert event.enabled is True
        assert event in split_events(flight)[kind]


def test_an_event_turned_off_for_good_is_no_longer_checked():
    flight, phase, _ = _flight_in_a_step()
    every_step = flight.events[0]

    _apply(flight, phase, 2.0, lambda commands, _: commands.disable(), every_step)

    assert every_step not in split_events(flight)[0]


def test_a_named_trigger_brings_its_exact_moment_only_without_a_sampling_rate():
    by_step = Event(callback=_callback_record_kwargs, trigger="apogee")
    sampled = Event(
        callback=_callback_record_kwargs, trigger="apogee", sampling_rate=10
    )

    assert by_step.trigger is Event.at_apogee().trigger
    assert by_step.exact_time_function is Event.at_apogee().exact_time_function
    assert sampled.exact_time_function is None


def test_an_exact_time_function_given_with_a_named_trigger_is_the_one_used():
    event = Event(
        callback=_callback_record_kwargs,
        trigger="apogee",
        exact_time_function=_exact_time_function,
    )

    assert event.exact_time_function is _exact_time_function


def test_an_event_given_as_a_trigger_gives_its_condition_and_exact_moment():
    moment = Event.at_altitude_agl(100.0, callback=lambda context: None)
    event = Event(callback=_callback_record_kwargs, trigger=moment)

    assert event.trigger is moment.trigger
    assert event.exact_time_function is moment.exact_time_function
    assert event.callback is _callback_record_kwargs


def test_an_event_given_as_a_gate_gives_its_condition():
    moment = Event.at_time(2.0)
    event = Event(callback=_callback_record_kwargs, enable_on=moment, disable_on=moment)

    assert event.enable_on is moment.trigger
    assert event.disable_on is moment.trigger


def test_an_event_without_a_trigger_given_as_a_gate_always_holds():
    always = Event(callback=_callback_record_kwargs)
    event = Event(callback=_callback_record_kwargs, enable_on=always)

    assert event.enable_on({}) is True
