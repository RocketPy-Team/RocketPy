"""Unit tests for the Parachute class, focusing on the radius and
drag_coefficient parameters introduced in PR #889."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from rocketpy import Event, Parachute, Rocket
from rocketpy.simulation.events.event_context import EventContext


def _make_parachute(**kwargs):
    defaults = {
        "name": "test",
        "cd_s": 10.0,
        "trigger": "apogee",
        "sampling_rate": 100,
    }
    defaults.update(kwargs)
    return Parachute(**defaults)


class TestParachuteRadiusEstimation:
    """Tests for auto-computed radius from cd_s and drag_coefficient."""

    def test_radius_auto_computed_from_cd_s_default_drag_coefficient(self):
        """When radius is not provided the radius is estimated using the
        default drag_coefficient of 1.4 and the formula R = sqrt(cd_s / (Cd * pi))."""
        cd_s = 10.0
        parachute = _make_parachute(cd_s=cd_s)
        expected_radius = np.sqrt(cd_s / (1.4 * np.pi))
        assert parachute.radius == pytest.approx(expected_radius, rel=1e-9)

    def test_radius_auto_computed_uses_custom_drag_coefficient(self):
        """When drag_coefficient is provided and radius is not, the radius
        must be estimated using the given drag_coefficient."""
        cd_s = 10.0
        custom_cd = 0.75
        parachute = _make_parachute(cd_s=cd_s, drag_coefficient=custom_cd)
        expected_radius = np.sqrt(cd_s / (custom_cd * np.pi))
        assert parachute.radius == pytest.approx(expected_radius, rel=1e-9)

    def test_explicit_radius_overrides_estimation(self):
        """When radius is explicitly provided, it must be used directly and
        drag_coefficient must be ignored for the radius calculation."""
        explicit_radius = 2.5
        parachute = _make_parachute(radius=explicit_radius, drag_coefficient=0.5)
        assert parachute.radius == explicit_radius

    def test_drag_coefficient_stored_on_instance(self):
        """drag_coefficient must be stored as an attribute regardless of
        whether radius is provided or not."""
        parachute = _make_parachute(drag_coefficient=0.75)
        assert parachute.drag_coefficient == 0.75

    def test_drag_coefficient_default_is_1_4(self):
        """Default drag_coefficient must be 1.4 for backward compatibility."""
        parachute = _make_parachute()
        assert parachute.drag_coefficient == pytest.approx(1.4)

    def test_drogue_radius_smaller_than_main(self):
        """A drogue (cd_s=1.0) must have a smaller radius than a main (cd_s=10.0)
        when using the same drag_coefficient."""
        main = _make_parachute(cd_s=10.0)
        drogue = _make_parachute(cd_s=1.0)
        assert drogue.radius < main.radius

    def test_drogue_radius_approximately_0_48(self):
        """For cd_s=1.0 and drag_coefficient=1.4, the estimated radius
        must be approximately 0.48 m (fixes the previous hard-coded 1.5 m)."""
        drogue = _make_parachute(cd_s=1.0)
        assert drogue.radius == pytest.approx(0.476, abs=1e-3)

    def test_main_radius_approximately_1_51(self):
        """For cd_s=10.0 and drag_coefficient=1.4, the estimated radius
        must be approximately 1.51 m, matching the old hard-coded value."""
        main = _make_parachute(cd_s=10.0)
        assert main.radius == pytest.approx(1.508, abs=1e-3)


class TestParachuteSerialization:
    """Tests for to_dict / from_dict round-trip including drag_coefficient."""

    def test_to_dict_includes_drag_coefficient(self):
        """to_dict must include the drag_coefficient key."""
        parachute = _make_parachute(drag_coefficient=0.75)
        data = parachute.to_dict()
        assert "drag_coefficient" in data
        assert data["drag_coefficient"] == 0.75

    def test_from_dict_round_trip_preserves_drag_coefficient(self):
        """A Parachute serialized to dict and restored must have the same
        drag_coefficient."""
        original = _make_parachute(cd_s=5.0, drag_coefficient=0.75)
        data = original.to_dict()
        restored = Parachute.from_dict(data)
        assert restored.drag_coefficient == pytest.approx(0.75)
        assert restored.radius == pytest.approx(original.radius, rel=1e-9)

    def test_from_dict_defaults_drag_coefficient_to_1_4_when_absent(self):
        """Dicts serialized before drag_coefficient was added (no key) must
        fall back to 1.4 for backward compatibility."""
        data = {
            "name": "legacy",
            "cd_s": 10.0,
            "trigger": "apogee",
            "sampling_rate": 100,
            "lag": 0,
            # no drag_coefficient key — simulates old serialized data
        }
        parachute = Parachute.from_dict(data)
        assert parachute.drag_coefficient == pytest.approx(1.4)


def test_a_context_trigger_is_called_without_a_wrapper():
    """The trigger the user wrote is the one the event calls, with no hop."""

    def my_trigger(context):
        return context["height_agl"] < 800

    parachute = Parachute(
        name="Main", cd_s=10.0, trigger=my_trigger, sampling_rate=100, lag=0
    )
    assert parachute.event.trigger is my_trigger
    assert parachute.triggerfunc is my_trigger


def test_a_built_in_height_trigger_is_called_without_a_wrapper():
    parachute = Parachute(name="Main", cd_s=10.0, trigger=800, sampling_rate=100, lag=0)
    assert parachute.event.trigger is parachute.triggerfunc
    # and it still answers correctly
    assert (
        parachute.event.trigger({"canonical_state": [0.0] * 13, "height_agl": 700})
        is False
    )
    descending = [0.0] * 5 + [-1.0] + [0.0] * 7
    assert (
        parachute.event.trigger({"canonical_state": descending, "height_agl": 700})
        is True
    )
    assert (
        parachute.event.trigger({"canonical_state": descending, "height_agl": 900})
        is False
    )


def test_a_legacy_positional_trigger_still_goes_through_the_adapter():
    """The deprecated form needs the wrapper, so it keeps one."""
    with pytest.warns(FutureWarning, match="Positional-argument"):
        parachute = Parachute(
            name="Drogue",
            cd_s=1.0,
            trigger=lambda p, h, y: h < 800,
            sampling_rate=100,
            lag=0,
        )
    assert parachute.event.trigger is not parachute.triggerfunc


def test_noise_warns_visibly_and_records_no_signal():
    """A noise different from zero is deprecated, and the user is told so with
    a warning that Python shows by default. The signals are not recorded."""
    with pytest.warns(FutureWarning, match="deprecated"):
        parachute = _make_parachute(noise=(0, 8.3, 0.5))

    assert parachute.noise == (0, 8.3, 0.5)
    assert parachute.noise_bias == 0
    assert parachute.noise_deviation == pytest.approx(8.3)
    assert parachute.noise_signal == []
    assert parachute.noisy_pressure_signal == []
    assert parachute.clean_pressure_signal == []
    assert not hasattr(parachute, "noise_function")


def test_noise_warning_is_raised_through_rocket_add_parachute():
    """The warning must also reach users who add the parachute through the
    rocket, which is where a DeprecationWarning used to be hidden."""
    rocket = Rocket(
        radius=0.0635,
        mass=14.4,
        inertia=(6.3, 6.3, 0.03),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0,
    )
    with pytest.warns(FutureWarning, match="deprecated"):
        rocket.add_parachute(
            name="main",
            cd_s=10.0,
            trigger="apogee",
            sampling_rate=100,
            noise=(0, 8.3, 0.5),
        )


def test_default_noise_does_not_warn():
    """The default noise of zero is the supported case and stays silent."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _make_parachute()
        _make_parachute(noise=(0, 0, 0))


def test_parachute_does_not_draw_from_the_global_random_generator():
    """Creating or resetting a parachute must not move numpy's global
    generator, with or without a noise given."""
    np.random.seed(1234)
    _, keys_before, position_before, *_ = np.random.get_state()

    parachute = _make_parachute()
    parachute._reset_signals()
    with pytest.warns(FutureWarning):
        noisy = _make_parachute(noise=(0, 8.3, 0.5))
    noisy._reset_signals()

    _, keys_after, position_after, *_ = np.random.get_state()
    assert position_after == position_before
    assert np.array_equal(keys_after, keys_before)


def _noise_context(pressure=90000.0, vz=-10.0):
    """A check with the rocket 500 m above the ground, in an atmosphere where
    the height above sea level is ``100000 - pressure``, in m."""
    state = [0.0] * 5 + [vz] + [0.0] * 7
    return EventContext(
        time=1.0,
        canonical_state=state,
        raw_state=state,
        phase_names=(),
        height_agl=500.0,
        conditions=SimpleNamespace(pressure=pressure),
        sensors={},
        environment=SimpleNamespace(
            barometric_height=SimpleNamespace(get_value_opt=lambda p: 100000.0 - p),
            elevation=9500.0,
        ),
    )


def test_noise_reaches_a_legacy_trigger_as_pressure_and_height():
    """``p`` carries the noise and ``h`` is the height that pressure gives."""
    seen = []

    def trigger(p, h, y):  # pylint: disable=unused-argument
        seen.append((p, h))
        return False

    with pytest.warns((FutureWarning, DeprecationWarning)):
        parachute = _make_parachute(trigger=trigger, noise=(50.0, 8.3, 0.5))

    for _ in range(200):
        parachute.event(_noise_context(), trigger_only=True)

    pressures = np.array([p for p, _ in seen])
    heights = np.array([h for _, h in seen])
    assert np.allclose(heights, 100000.0 - pressures - 9500.0)
    assert len(set(pressures)) == 200
    # The noise has a mean and a spread: neither the clean value nor a constant
    assert 90000.0 + 20.0 < pressures.mean() < 90000.0 + 120.0
    assert pressures.std() > 2.0


def test_no_noise_gives_a_legacy_trigger_the_values_of_the_context():
    seen = []

    def trigger(p, h, y):  # pylint: disable=unused-argument
        seen.append((p, h))
        return False

    with pytest.warns(FutureWarning, match="Positional-argument"):
        parachute = _make_parachute(trigger=trigger)

    parachute.event(_noise_context(), trigger_only=True)

    assert seen == [(90000.0, 500.0)]


def test_noise_reaches_a_trigger_given_as_a_height():
    """The height compared is the one the noisy pressure gives: with a mean
    noise of 200 Pa the rocket reads 300 m, not the 500 m it is at."""
    with pytest.warns(FutureWarning):
        noisy = _make_parachute(trigger=400.0, noise=(200.0, 0.0, 0.0))
    clean = _make_parachute(trigger=400.0)

    assert noisy.event(_noise_context(), trigger_only=True) is True
    assert clean.event(_noise_context(), trigger_only=True) is False
    # Still only on the way down
    assert noisy.event(_noise_context(vz=10.0), trigger_only=True) is False


def test_noise_does_not_reach_a_trigger_reading_the_context():
    seen = []

    def trigger(context):
        seen.append((context.pressure, context.height_agl))
        return False

    with pytest.warns(FutureWarning):
        parachute = _make_parachute(trigger=trigger, noise=(200.0, 8.3, 0.5))

    parachute.event(_noise_context(), trigger_only=True)

    assert seen == [(90000.0, 500.0)]


def test_noise_is_saved_with_the_parachute_but_no_signal_is():
    """The noise given is kept through saving and loading. The signals are
    not recorded, so they are not saved."""
    with pytest.warns(FutureWarning):
        data = _make_parachute(noise=(0, 8.3, 0.5)).to_dict(include_outputs=True)

    assert data["noise"] == (0, 8.3, 0.5)
    with pytest.warns(FutureWarning):
        assert Parachute.from_dict(data).noise == (0, 8.3, 0.5)
    for key in (
        "noise_signal",
        "noise_function",
        "noisy_pressure_signal",
        "clean_pressure_signal",
    ):
        assert key not in data


def _check_apogee_trigger(parachute, time, vz, height=100.0):
    """Check the parachute's event once, as the flight does, with the rocket
    ``height`` above the ground and moving vertically at ``vz``. Returns
    whether the trigger fired."""
    state = [0.0] * 5 + [vz] + [0.0] * 7
    context = EventContext(
        time=time,
        canonical_state=state,
        raw_state=state,
        phase_names=(),
        height_agl=height,
    )
    return parachute.event(context, trigger_only=True)


def test_the_apogee_trigger_holds_once_the_climb_turns_into_a_descent():
    """The trigger holds from the apogee on. The parachute deploys once
    because its event fires only once."""
    parachute = Parachute(
        name="Drogue", cd_s=1.0, trigger="apogee", sampling_rate=100, lag=0
    )

    fired = [
        _check_apogee_trigger(parachute, time, vz)
        for time, vz in ((1.0, 5.0), (2.0, 1.0), (3.0, -1.0), (4.0, -5.0))
    ]

    assert fired == [False, False, True, True]
    assert parachute.event.trigger_only_once is True


def test_the_apogee_trigger_fires_at_once_for_a_rocket_already_descending():
    """A flight that starts past its apogee has no climb to compare against,
    so the first check of a descending rocket deploys the parachute."""
    parachute = Parachute(
        name="Drogue", cd_s=1.0, trigger="apogee", sampling_rate=100, lag=0
    )

    assert _check_apogee_trigger(parachute, 0.0, -3.0) is True


def test_the_apogee_trigger_fires_at_once_for_a_rocket_dropped_from_rest():
    """Released at rest above the ground, as from a helicopter or a balloon,
    the rocket is at its apogee at the first check."""
    parachute = Parachute(
        name="Drogue", cd_s=1.0, trigger="apogee", sampling_rate=100, lag=0
    )

    assert _check_apogee_trigger(parachute, 0.0, 0.0, height=1000.0) is True


def test_the_apogee_trigger_does_not_fire_for_a_rocket_at_rest_on_the_pad():
    """On the pad the rocket is not moving and not above the ground, and
    nothing deploys."""
    parachute = Parachute(
        name="Drogue", cd_s=1.0, trigger="apogee", sampling_rate=100, lag=0
    )

    assert _check_apogee_trigger(parachute, 0.0, 0.0, height=0.0) is False
    assert _check_apogee_trigger(parachute, 0.1, 2.0, height=0.1) is False


def test_the_apogee_trigger_is_the_one_an_event_uses():
    parachute = Parachute(
        name="Drogue", cd_s=1.0, trigger="apogee", sampling_rate=100, lag=0
    )

    assert (
        parachute.triggerfunc is Event(lambda context: None, trigger="apogee").trigger
    )


def test_an_event_given_as_a_trigger_gives_the_parachute_its_condition():
    moment = Event.at_altitude_agl(300.0, descending=True)
    parachute = Parachute(
        name="Main", cd_s=1.0, trigger=moment, sampling_rate=100, lag=0
    )

    assert parachute.triggerfunc is moment.trigger


@pytest.mark.parametrize("allow_pickle", [True, False])
def test_a_parachute_given_an_event_is_saved(allow_pickle):
    parachute = Parachute(
        name="Main",
        cd_s=1.0,
        trigger=Event.at_altitude_agl(300.0, descending=True),
        sampling_rate=100,
        lag=0,
    )

    saved = parachute.to_dict(allow_pickle=allow_pickle)

    if allow_pickle:
        loaded = Parachute.from_dict(saved)
        assert loaded.triggerfunc({"height_agl": 200.0, "canonical_state": [0] * 13})
    else:
        assert saved["trigger"] == "Event"


@pytest.mark.parametrize(
    "trigger, expects_udot",
    [
        (lambda p, h, y: p < 900, False),
        (lambda p, h, y, sensors: p < 900, False),
        (lambda p, h, y, acceleration: acceleration is not None, True),
        (lambda p, h, y, sensors, u_dot: p < 900, True),
        (lambda *args: args[0] < 900, False),
    ],
)
def test_callable_trigger_arities_route_arguments(trigger, expects_udot):
    """Every supported trigger signature (3-arg, 4-arg sensors, 4-arg
    acceleration, 5-arg, and variadic ``*args``) builds a wrapper that runs
    without raising and sets ``_expects_udot`` correctly. Regression for the
    variadic trigger that raised ``TypeError`` in early v1.13."""
    parachute = _make_parachute(trigger=trigger)
    result = parachute.triggerfunc(800.0, 500.0, [0.0] * 6, [], [1.0] * 6)
    assert result is True
    assert parachute.triggerfunc._expects_udot is expects_udot


@pytest.mark.parametrize(
    "trigger",
    [800, 800.0, np.int64(800), np.int32(800), np.float64(800), np.float32(800)],
    ids=str,
)
def test_any_real_number_is_read_as_a_height(trigger):
    """A height is anything ``numbers.Real``, not just ``int`` and ``float``.

    The check used to be ``isinstance(trigger, (int, float))``. ``numpy.float64``
    subclasses ``float`` and passed, but ``numpy.int64`` and ``numpy.float32``
    subclass neither, so a height read out of a NumPy array raised even though
    it compares and arithmetics exactly like the value that worked."""
    parachute = _make_parachute(trigger=trigger)

    def check(height_agl, vz):
        state = [0.0] * 5 + [vz] + [0.0] * 7
        return parachute.event.trigger(
            {"canonical_state": state, "height_agl": height_agl}
        )

    # Truthiness rather than `is True`: comparing against a NumPy scalar gives
    # back a numpy.bool_, which is not the `True` singleton.
    # falling (vz < 0) and below the trigger height
    assert check(700.0, -1.0)
    # falling but still above it
    assert not check(900.0, -1.0)
    # below it but still ascending
    assert not check(700.0, 1.0)


@pytest.mark.parametrize(
    "trigger",
    [True, False, np.bool_(True), complex(800), np.complex64(800), "banana", None, {}],
    ids=str,
)
def test_what_is_not_a_height_is_still_refused(trigger):
    """Widening to ``numbers.Real`` must not turn the check into "anything".

    ``bool`` is the one that has to be excluded by hand, because it *is* an
    ``int``: ``True`` would otherwise be accepted and read as a height of one
    metre, firing the parachute a metre above the ground. ``numpy.bool_`` and
    the complex types need no special case, since neither is ``Real``."""
    with pytest.raises(ValueError, match="Unable to set the trigger"):
        _make_parachute(trigger=trigger)


class TestParachuteTimeTrigger:
    """Fixed-time parachute triggers: ``("time", t_deploy)`` (#437)."""

    @staticmethod
    def _fires_at(parachute, time, state=None):
        """Whether the parachute's event fires at ``time``."""
        return parachute.event.trigger(
            {"time": time, "canonical_state": state or [0.0] * 13}
        )

    def test_time_trigger_fires_at_and_after_deploy_time(self):
        parachute = _make_parachute(trigger=("time", 5.0))

        assert self._fires_at(parachute, 4.999) is False
        assert self._fires_at(parachute, 5.0) is True
        assert self._fires_at(parachute, 7.5) is True

    def test_time_trigger_list_form_and_case_insensitive_kind(self):
        parachute = _make_parachute(trigger=["TIME", 3])

        assert self._fires_at(parachute, 2.9) is False
        assert self._fires_at(parachute, 3.0) is True

    def test_time_trigger_does_not_require_descent_or_height(self):
        parachute = _make_parachute(trigger=("time", 1.0))

        # Ascending state at altitude well above any height trigger.
        ascending = [0.0, 0.0, 2000.0, 0.0, 0.0, 50.0] + [0.0] * 7
        assert self._fires_at(parachute, 1.0, ascending) is True

    def test_time_trigger_accepts_numpy_scalar_delay(self):
        parachute = _make_parachute(trigger=("time", np.float64(2.5)))
        assert self._fires_at(parachute, 2.5) is True

    @pytest.mark.parametrize(
        "trigger",
        [
            ("time", -1.0),
            ("time", True),
            ("time", "soon"),
            # float() would happily eat this one; the numeric boundary must not
            ("time", "3.0"),
            ("time",),
            ("burnout", 3.0),
            ("launch", 5.0),
        ],
        ids=str,
    )
    def test_invalid_time_triggers_are_refused(self, trigger):
        with pytest.raises(ValueError, match="Unable to set the trigger"):
            _make_parachute(trigger=trigger)

    @pytest.mark.parametrize("t_deploy", [0, 0.0, -0.5, -1.0], ids=str)
    def test_time_trigger_at_or_before_launch_is_refused(self, t_deploy):
        """A parachute that deploys at or before ignition cannot be simulated."""
        with pytest.raises(ValueError, match="must be positive"):
            _make_parachute(trigger=("time", t_deploy))

    def test_to_dict_round_trip_preserves_time_trigger(self):
        original = _make_parachute(trigger=("time", 4.0))
        restored = Parachute.from_dict(original.to_dict())
        assert restored.trigger == ("time", 4.0)
        assert self._fires_at(restored, 4.0) is True
