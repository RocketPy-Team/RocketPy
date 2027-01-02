"""Determinism tests for seeded sensor noise (additive, isolated).

Sensor measurement noise is drawn from a per-instance ``numpy.random.Generator``
created from the new ``seed`` argument, instead of the process-global
``numpy.random``. A seed makes the noise reproducible for a given input and keeps
it independent of the global RNG state, so it stays deterministic under parallel
or forked execution. This addresses #1042.

The tests build sensors directly and do not touch the existing fixtures or the
inherited tests. Noise is sampled on a fixed grid, so a fixed number of
sequential draws is a faithful stand-in for a run of a given length.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from rocketpy._encoders import RocketPyDecoder, RocketPyEncoder
from rocketpy.mathutils.vector_matrix import Vector
from rocketpy.sensors.accelerometer import Accelerometer
from rocketpy.sensors.barometer import Barometer
from rocketpy.sensors.gnss_receiver import GnssReceiver
from rocketpy.sensors.gyroscope import Gyroscope


def _accelerometer(seed):
    # Non-zero white noise and random walk so the draws actually exercise the RNG.
    return Accelerometer(
        sampling_rate=10,
        noise_density=1.0,
        noise_variance=1.0,
        random_walk_density=0.5,
        random_walk_variance=1.0,
        seed=seed,
    )


def _noise_sequence(sensor, n=16):
    return [tuple(sensor.apply_noise(Vector([0.0, 0.0, 0.0]))) for _ in range(n)]


def test_same_seed_is_reproducible():
    assert _noise_sequence(_accelerometer(42)) == _noise_sequence(_accelerometer(42))


def test_different_seeds_decorrelate():
    assert _noise_sequence(_accelerometer(1)) != _noise_sequence(_accelerometer(2))


def test_noise_independent_of_global_numpy_rng():
    # Perturbing the process-global RNG must not change a seeded sensor's noise.
    # This is the regression guard for the original bug (noise drawn from the
    # global ``np.random``).
    np.random.seed(0)
    first = _noise_sequence(_accelerometer(7))
    np.random.seed(999)
    _ = [np.random.random() for _ in range(1000)]
    second = _noise_sequence(_accelerometer(7))
    assert first == second


def test_seeded_sensor_does_not_consume_global_rng():
    # A seeded sensor draws only from its own generator, leaving the global RNG
    # position untouched, so it cannot contaminate other code or a forked worker.
    np.random.seed(0)
    position_before = np.random.get_state()[2]
    _noise_sequence(_accelerometer(7))
    position_after = np.random.get_state()[2]
    assert position_before == position_after


def _gnss_measurements(seed, n=8):
    gnss = GnssReceiver(
        sampling_rate=1,
        position_accuracy=5.0,
        altitude_accuracy=5.0,
        seed=seed,
    )
    # Minimal launch-frame state: 100 m up with an identity attitude quaternion.
    state = np.array([0, 0, 100, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=float)
    environment = SimpleNamespace(latitude=0.0, longitude=0.0, earth_radius=6.371e6)
    measurements = []
    for _ in range(n):
        gnss.measure(
            0.0,
            u=state,
            relative_position=Vector([0.0, 0.0, 0.0]),
            environment=environment,
        )
        measurements.append(gnss.measurement)
    return measurements


def test_gnss_noise_is_seeded_and_reproducible():
    assert _gnss_measurements(5) == _gnss_measurements(5)
    assert _gnss_measurements(5) != _gnss_measurements(6)


def test_seed_survives_serialization_round_trip():
    """to_dict exposes the seed and from_dict restores it, across all sensor types.

    Sensors serialize through the JSON encoder, which turns the inertial sensors'
    Vector fields into lists, so this exercises the round trip the same way the
    library actually saves and loads them.
    """
    cases = [
        (
            Accelerometer(
                sampling_rate=10, noise_density=1.0, noise_variance=1.0, seed=11
            ),
            11,
        ),
        (
            Gyroscope(sampling_rate=10, noise_density=1.0, noise_variance=1.0, seed=22),
            22,
        ),
        (
            Barometer(sampling_rate=10, noise_density=1.0, noise_variance=1.0, seed=33),
            33,
        ),
        (
            GnssReceiver(
                sampling_rate=1, position_accuracy=5.0, altitude_accuracy=5.0, seed=44
            ),
            44,
        ),
    ]
    for sensor, seed in cases:
        assert sensor.to_dict()["seed"] == seed
        data = json.loads(json.dumps(sensor.to_dict(), cls=RocketPyEncoder))
        assert type(sensor).from_dict(data).to_dict()["seed"] == seed


@pytest.mark.parametrize(
    "seed",
    [11, np.int64(11), [1, 2], np.random.SeedSequence(11)],
    ids=["int", "numpy_int", "int_sequence", "seed_sequence"],
)
def test_round_trip_reproduces_the_noise_stream(seed):
    """The point of writing a seed down is that the sensor read back draws the
    same noise.

    Comparing only the stored value would still pass for a seed that survives
    JSON without naming the stream the original sensor used, which is exactly
    what a live generator would do, so this compares the draws themselves.
    """
    encoded = json.dumps(_accelerometer(seed).to_dict(), cls=RocketPyEncoder)
    restored = Accelerometer.from_dict(json.loads(encoded, cls=RocketPyDecoder))

    assert _noise_sequence(restored) == _noise_sequence(_accelerometer(seed))


def test_unserializable_seed_is_refused_before_it_can_be_stored():
    """Keep the failure at the constructor instead of at save time.

    ``default_rng`` accepts a ``Generator``, so the sensor builds successfully
    and only raises once ``to_dict()`` reaches ``json.dumps()``, by which point
    the call responsible for it is long gone. #1124 gave ``SeedSequence`` a
    serializable form; a live generator has none.
    """
    with pytest.raises(TypeError, match="seed"):
        Accelerometer(
            sampling_rate=10, noise_density=1.0, seed=np.random.default_rng(7)
        )


def test_numpy_int_seed_survives_serialization_round_trip():
    """``RocketPyEncoder`` writes numpy scalars out through ``.item()``, so a
    numpy int is a valid seed and has to keep round tripping."""
    sensor = Barometer(sampling_rate=10, noise_density=1.0, seed=np.int64(77))
    data = json.loads(json.dumps(sensor.to_dict(), cls=RocketPyEncoder))
    assert Barometer.from_dict(data).to_dict()["seed"] == 77


def test_from_dict_defaults_seed_to_none_when_absent():
    """Dicts serialized before this change (no seed key) still load, seed None."""
    data = GnssReceiver(
        sampling_rate=1, position_accuracy=5.0, altitude_accuracy=5.0, seed=44
    ).to_dict()
    del data["seed"]
    assert GnssReceiver.from_dict(data).to_dict()["seed"] is None


def test_seedsequence_sensor_seed_is_json_serializable():
    """SeedSequence seeds must serialize through RocketPyEncoder (#1087)."""
    seed = np.random.SeedSequence(0).spawn(1)[0]
    sensor = Accelerometer(sampling_rate=100, seed=seed)

    encoded = json.dumps(sensor.to_dict(), cls=RocketPyEncoder)
    decoded = json.loads(encoded, cls=RocketPyDecoder)

    assert isinstance(decoded["seed"], np.random.SeedSequence)
    assert decoded["seed"].state == seed.state
    restored = Accelerometer.from_dict(decoded)
    assert restored.to_dict()["seed"].state == seed.state


def _barometer_walk(seed, sampling_rate=100, density=0.01):
    return Barometer(
        sampling_rate=sampling_rate,
        noise_density=0,
        random_walk_density=density,
        seed=seed,
    )


def test_barometer_random_walk_accumulates():
    """A single barometer sums each random walk step into its own drift (#1317)."""
    sampling_rate = 100
    density = 0.01
    n = 16
    sensor = _barometer_walk(42, sampling_rate, density)

    samples = [sensor.apply_noise(0.0) for _ in range(n)]

    # Each measurement draws one white-noise normal and one random-walk normal.
    draws = np.random.default_rng(42).standard_normal((n, 2))[:, 1]
    expected = np.cumsum(draws) * density / np.sqrt(sampling_rate)
    np.testing.assert_allclose(samples, expected, atol=1e-15)


@pytest.mark.parametrize("placements", [2, 3])
def test_barometer_placements_have_independent_walks(placements):
    """A barometer added more than once keeps one random walk per placement.

    Flight measures every placement of the sensor at each sampling instant, in
    the order the sensor was added. Without a drift per placement, the same
    drift collects one step per placement and grows by sqrt(placements) (#1317).
    """
    sampling_rate = 100
    density = 0.01
    n = 8
    sensor = _barometer_walk(42, sampling_rate, density)
    rocket = object()
    sensor._attached_rockets[rocket] = placements
    rng = np.random.default_rng(42)

    for _ in range(2):
        sensor._counter = placements - 1  # as left by an interrupted flight
        sensor._reset(rocket)
        for _ in range(n):
            for _ in range(placements):
                sample = sensor.apply_noise(0.0)
                sensor._save_data((0.0, sample))
        draws = rng.standard_normal((n, placements, 2))[:, :, 1]
        expected = np.cumsum(draws, axis=0) * density / np.sqrt(sampling_rate)
        for placement in range(placements):
            got = [value for _, value in sensor.measured_data[placement]]
            np.testing.assert_allclose(got, expected[:, placement], atol=1e-15)


def test_barometer_placement_saved_without_noise_step():
    """A placement that saved a sample without apply_noise does not break the
    drift tracking of the other placements (#1317)."""
    sampling_rate = 100
    density = 0.01
    sensor = _barometer_walk(42, sampling_rate, density)
    rocket = object()
    sensor._attached_rockets[rocket] = 2
    sensor._reset(rocket)

    # The first placement records a dropout without calling apply_noise.
    sensor._save_data((0.0, float("nan")))
    # The second placement saves its first noisy sample; its drift starts at 0.
    first = sensor.apply_noise(0.0)
    sensor._save_data((0.0, first))
    # Both placements apply noise again and must not raise IndexError.
    second = sensor.apply_noise(0.0)
    sensor._save_data((0.0, second))
    third = sensor.apply_noise(0.0)
    sensor._save_data((0.0, third))

    placement_0 = [value for _, value in sensor.measured_data[0]]
    assert len(placement_0) == 2 and np.isnan(placement_0[0])
    assert placement_0[1] == second
    assert [value for _, value in sensor.measured_data[1]] == [first, third]
