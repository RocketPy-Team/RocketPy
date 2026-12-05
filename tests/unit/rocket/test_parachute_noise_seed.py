"""Determinism tests for seeded parachute pressure noise (#1091).

Pressure noise is drawn from a per-instance ``numpy.random.Generator`` instead
of the process-global ``numpy.random``. The seed is private: only
``StochasticParachute`` and ``from_dict`` set it, after construction.
"""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from rocketpy import Parachute
from rocketpy.stochastic import StochasticParachute


class _Check(dict):
    """A stand-in for the context of a trigger check, which gives the air
    pressure as ``context.pressure`` and the rest by name."""

    # The pressure of every check is zero, so the pressure the trigger is
    # given is the noise itself
    pressure = 0.0


_CHECK = _Check(
    environment=SimpleNamespace(
        barometric_height=SimpleNamespace(get_value_opt=lambda pressure: 0.0),
        elevation=0.0,
    ),
)


def _parachute(seed, noise=(0, 8.3, 0.5), name="main"):
    with warnings.catch_warnings():
        # The noise is deprecated, which is not what these tests are about
        warnings.simplefilter("ignore", FutureWarning)
        parachute = Parachute(
            name=name,
            cd_s=10.0,
            trigger="apogee",
            sampling_rate=100,
            noise=noise,
        )
    if seed is not None:
        parachute._set_noise_seed(seed)
    return parachute


def _noise_sequence(parachute, n=16):
    # Include the initial sample drawn at construction, then the noise each
    # trigger check adds to the pressure.
    samples = [parachute._last_noise]
    for _ in range(n):
        samples.append(parachute._noisy_pressure_and_height(_CHECK)[0])
    return samples


def test_same_seed_is_reproducible():
    assert _noise_sequence(_parachute(42)) == _noise_sequence(_parachute(42))


def test_different_seeds_decorrelate():
    assert _noise_sequence(_parachute(1)) != _noise_sequence(_parachute(2))


def test_default_unseeded_still_draws_noise():
    """seed=None keeps the default path working with non-zero noise."""
    parachute = _parachute(None)
    samples = _noise_sequence(parachute, n=8)
    assert any(sample != 0.0 for sample in samples)


def test_noise_independent_of_global_numpy_rng():
    np.random.seed(0)
    first = _noise_sequence(_parachute(7))
    np.random.seed(999)
    _ = [np.random.random() for _ in range(1000)]
    second = _noise_sequence(_parachute(7))
    assert first == second


def test_seeded_parachute_does_not_consume_global_rng():
    np.random.seed(0)
    position_before = np.random.get_state()[2]
    _noise_sequence(_parachute(7))
    position_after = np.random.get_state()[2]
    assert position_before == position_after


def test_zero_noise_still_returns_zero():
    parachute = _parachute(42, noise=(0, 0, 0))
    assert _noise_sequence(parachute, n=3) == [0.0] * 4


def test_seed_survives_serialization_round_trip():
    original = _parachute(11)
    restored = Parachute.from_dict(original.to_dict())
    assert restored.to_dict()["seed"] == 11
    assert _noise_sequence(restored) == _noise_sequence(_parachute(11))


def test_from_dict_defaults_seed_to_none_when_absent():
    data = _parachute(11).to_dict()
    del data["seed"]
    restored = Parachute.from_dict(data)
    assert restored.to_dict()["seed"] is None
    assert any(sample != 0.0 for sample in _noise_sequence(restored))


def test_seed_is_not_a_constructor_argument():
    with pytest.raises(TypeError, match="seed"):
        Parachute(  # pylint: disable=unexpected-keyword-arg
            name="main",
            cd_s=10.0,
            trigger="apogee",
            sampling_rate=100,
            seed=1,
        )


def test_set_noise_seed_redraws_the_initial_noise_sample():
    """The sample taken at construction came from an unseeded generator."""
    seeded = _parachute(5)
    assert seeded._last_noise == _parachute(5)._last_noise


def test_stochastic_parachute_threads_seed_into_created_object():
    template = _parachute(None, noise=(0, 8.3, 0.5))
    stochastic = StochasticParachute(template)
    stochastic._set_stochastic(seed=123)
    first = stochastic.create_object()
    stochastic._set_stochastic(seed=123)
    second = stochastic.create_object()
    assert first._seed is not None
    assert first._seed == second._seed
    assert _noise_sequence(first) == _noise_sequence(second)

    stochastic._set_stochastic(seed=456)
    other = stochastic.create_object()
    assert other._seed != first._seed
    assert _noise_sequence(other) != _noise_sequence(first)


# Noise seeds a StochasticParachute seeded with 123 derives, pinned so a change
# to the derivation shows up here.
_PINNED_SEEDS = {"main": 6639568465033922193, "drogue": 6152077226054995121}


def _expected_noise(seed, mean, deviation, correlation, n):
    """The AR(1) chain from a fresh generator, independent of NumPy's stream."""
    rng = np.random.default_rng(seed)
    samples = [rng.normal(mean, deviation)]
    for _ in range(n):
        samples.append(
            correlation * samples[-1]
            + (1 - correlation**2) ** 0.5 * rng.normal(mean, deviation)
        )
    return samples


@pytest.mark.parametrize("name", ["main", "drogue"])
def test_stochastic_parachute_noise_follows_the_pinned_seed(name):
    stochastic = StochasticParachute(_parachute(None, name=name))
    stochastic._set_stochastic(seed=123)

    built = stochastic.create_object()

    assert built._seed == _PINNED_SEEDS[name]
    assert _noise_sequence(built, n=6) == pytest.approx(
        _expected_noise(_PINNED_SEEDS[name], 0, 8.3, 0.5, n=6), rel=1e-12
    )
