import numpy as np
import pytest

from rocketpy.rocket.parachute import Parachute
from rocketpy.simulation.flight import Flight


class _Check(dict):
    """The values a parachute's event reads at one check. A value that was not
    given fails when read, so a test can tell the trigger did not need it. The
    air pressure is read as ``context.pressure``, as on a real check."""

    pressure = 0.0

    def __missing__(self, key):
        raise AssertionError(f"the trigger read {key!r}, which it should not need")


def _check(**values):
    return _Check(
        {
            "time": 0.0,
            "height_agl": 0.0,
            "canonical_state": np.zeros(13),
            "sensors": {},
            **values,
        }
    )


def _legacy_parachute(name, trigger):
    with pytest.warns(DeprecationWarning, match="Positional-argument"):
        return Parachute(name=name, cd_s=1.0, trigger=trigger, sampling_rate=100)


def test_trigger_receives_u_dot():
    recorded = {}

    def user_trigger(_p, _h, _y, u_dot):
        recorded["u_dot"] = np.array(u_dot)
        return True

    parachute = _legacy_parachute("test", user_trigger)
    u_dot = np.array([0, 0, 0, 1.0, 2.0, 3.0, 0, 0, 0, 0, 0, 0, 0])

    assert parachute.event.trigger(_check(height_agl=10.0, canonical_state_dot=u_dot))
    assert np.allclose(recorded["u_dot"][3:6], [1.0, 2.0, 3.0])


def test_trigger_with_u_dot_only():
    """A trigger that expects u_dot and no sensors."""
    recorded = {}

    def user_trigger(_p, _h, _y, u_dot):
        recorded["u_dot"] = np.array(u_dot)
        return False

    parachute = _legacy_parachute("test_u_dot_only", user_trigger)
    u_dot = np.array([0, 0, 0, -1.0, -2.0, -3.0, 0, 0, 0, 0, 0, 0, 0])

    assert not parachute.event.trigger(
        _check(time=1.234, height_agl=5.0, canonical_state_dot=u_dot)
    )
    assert np.allclose(recorded["u_dot"][3:6], [-1.0, -2.0, -3.0])


def test_basic_trigger_does_not_compute_u_dot():
    called = {}

    def basic_trigger(_p, _h, _y):
        called["ok"] = True
        return True

    parachute = _legacy_parachute("basic", basic_trigger)

    # No canonical_state_dot is given, so reading it would fail
    assert parachute.event.trigger(_check())
    assert called.get("ok", False) is True


def test_parachute_trigger_evaluated_once_per_node(calisto_robust, example_plain_env):
    """Regression for #1086: each parachute trigger must run once per time node.

    A never-deploying counter trigger records heights; duplicate evaluations at
    the same node would produce duplicate rounded heights in ``calls``.
    """
    calls = []

    def counting_trigger(_p, h, _y):
        calls.append(round(float(h), 6))
        return False

    calisto_robust.parachutes.clear()
    calisto_robust.add_parachute(
        name="counter",
        cd_s=10.0,
        trigger=counting_trigger,
        sampling_rate=10,
        lag=0,
    )

    Flight(
        rocket=calisto_robust,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
        time_overshoot=False,
        max_time=30,
    )

    assert calls, "expected parachute trigger to be sampled during flight"
    assert len(calls) == len(set(calls)), (
        "parachute trigger evaluated more than once at some height/node; "
        f"duplicates among {len(calls)} calls"
    )


def test_time_trigger_reads_the_time_of_the_check():
    """A ``("time", t_deploy)`` trigger fires from ``t_deploy`` on (#437), and
    needs nothing else from the check."""
    parachute = Parachute(
        name="timer", cd_s=1.0, trigger=("time", 2.5), sampling_rate=100
    )

    assert parachute.event.trigger(_Check(time=2.4)) is False
    assert parachute.event.trigger(_Check(time=2.5)) is True
