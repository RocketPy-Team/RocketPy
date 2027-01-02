"""Shared metrics to compare simulated flights against measured flight data.

The definitions follow issue #1260.  Every function is pure: it takes the
simulated and the measured quantities and returns a :class:`Metric` holding
both values and the error.  Liftoff times and any filtering of the measured
data are passed explicitly by the caller, so that every acceptance test uses
the same definitions and the numbers are comparable between rockets.

References
----------
issue #1260: "TST: compare more flights, and more than apogee, against flight
data", table of metrics M1 to M8.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EARTH_RADIUS = 6371000.0  # mean Earth radius, in meters


def _format(value: float | str, unit: str) -> str:
    """Format a value, appending ``unit`` only to numbers."""
    if isinstance(value, (int, float, np.integer, np.floating)):
        return f"{float(value):.6g}{unit}"
    return str(value)


@dataclass(frozen=True)
class Metric:
    """One comparison between a simulated and a measured quantity.

    Attributes
    ----------
    name : str
        Metric name, starting with the M id used in issue #1260.
    simulated, measured : float or str
        Values the error was computed from.  Numbers are shown in ``unit``.
    error : float
        Error between the simulated and the measured quantity, in
        ``error_unit``.  An empty ``error_unit`` means the error is
        dimensionless (a relative error).
    unit : str
        Unit of the simulated and measured values, with a leading space.
    error_unit : str
        Unit of the error, with a leading space.
    note : str
        Optional context shown after the error.
    """

    name: str
    simulated: float | str
    measured: float | str
    error: float
    unit: str = ""
    error_unit: str = ""
    note: str = ""

    def __str__(self) -> str:
        text = (
            f"{self.name}: simulated={_format(self.simulated, self.unit)}, "
            f"measured={_format(self.measured, self.unit)}, "
            f"error={self.error:.6g}{self.error_unit}"
        )
        if self.note:
            text += f" ({self.note})"
        return text

    def check(self, limit: float) -> None:
        """Fail with simulated value, measured value, error and limit."""
        assert self.error <= limit, (
            f"{self.name}: simulated={_format(self.simulated, self.unit)}, "
            f"measured={_format(self.measured, self.unit)}, "
            f"error={self.error:.6g}{self.error_unit}, "
            f"limit={limit:.6g}{self.error_unit}"
            + (f" ({self.note})" if self.note else "")
        )


def _validate_series(
    name: str, time: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``time`` and ``values`` as float arrays, checking their shape."""
    t = np.asarray(time, dtype=float)
    v = np.asarray(values, dtype=float)
    if t.ndim != 1 or v.ndim != 1 or t.size != v.size:
        raise ValueError(f"{name} time and values must be 1D arrays of the same length")
    if t.size < 2:
        raise ValueError(f"{name} needs at least two samples")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(v))):
        raise ValueError(f"{name} series must be finite")
    if not np.all(np.diff(t) > 0):
        raise ValueError(f"{name} time must be strictly increasing")
    return t, v


def apogee(time: np.ndarray, altitude: np.ndarray) -> tuple[float, float]:
    """Return the time and the altitude of the maximum altitude sample.

    Parameters
    ----------
    time : array
        Time stamps of the altitude samples, in seconds.
    altitude : array
        Altitude samples above ground, in the same order as ``time``.

    Returns
    -------
    apogee_time, apogee_altitude : float
    """
    t, z = _validate_series("altitude", time, altitude)
    index = int(np.argmax(z))
    return float(t[index]), float(z[index])


# M1 -------------------------------------------------------------------------


def apogee_relative_error(
    simulated_apogee_agl: float, measured_apogee_agl: float
) -> Metric:
    """M1: apogee above ground, relative error.

    ``error = |simulated - measured| / measured``.
    """
    if measured_apogee_agl <= 0:
        raise ValueError("measured apogee must be positive")
    error = abs(simulated_apogee_agl - measured_apogee_agl) / measured_apogee_agl
    return Metric(
        "M1 apogee AGL",
        float(simulated_apogee_agl),
        float(measured_apogee_agl),
        float(error),
        unit=" m",
    )


# M2 -------------------------------------------------------------------------


def time_to_apogee_error(
    simulated_liftoff_time: float,
    simulated_apogee_time: float,
    measured_liftoff_time: float,
    measured_apogee_time: float,
) -> Metric:
    """M2: time from liftoff to apogee, error in seconds.

    ``error = |(t_apogee - t_liftoff)_simulated - (t_apogee - t_liftoff)_measured|``.
    The caller defines the liftoff time of the simulation and of the record.
    """
    simulated = simulated_apogee_time - simulated_liftoff_time
    measured = measured_apogee_time - measured_liftoff_time
    if simulated <= 0 or measured <= 0:
        raise ValueError("apogee time must be after the liftoff time")
    return Metric(
        "M2 time from liftoff to apogee",
        float(simulated),
        float(measured),
        float(abs(simulated - measured)),
        unit=" s",
        error_unit=" s",
    )


# M3 -------------------------------------------------------------------------


def altitude_curve_error(
    simulated_time: np.ndarray,
    simulated_altitude: np.ndarray,
    measured_time: np.ndarray,
    measured_altitude: np.ndarray,
    *,
    simulated_liftoff_time: float = 0.0,
    measured_liftoff_time: float = 0.0,
    step: float = 0.05,
) -> Metric:
    """M3: ascent altitude curve, root mean square error divided by apogee.

    Both curves are sampled on the same time grid, from liftoff up to the
    earlier of the two apogee times, with a spacing of ``step`` seconds (the
    final time is always included).  Both altitudes must be above ground and
    in the same unit.  The error is ``RMSE / measured apogee``; the simulated
    and measured values reported are the two apogee altitudes, and the note
    shows the RMSE in meters and the number of samples compared.
    """
    t_sim, z_sim = _validate_series(
        "simulated altitude", simulated_time, simulated_altitude
    )
    t_meas, z_meas = _validate_series(
        "measured altitude", measured_time, measured_altitude
    )
    if step <= 0:
        raise ValueError("step must be positive")

    # Work with time measured from liftoff.
    t_sim = t_sim - simulated_liftoff_time
    t_meas = t_meas - measured_liftoff_time

    sim_ascent = t_sim >= 0
    meas_ascent = t_meas >= 0
    if not np.any(sim_ascent) or not np.any(meas_ascent):
        raise ValueError("both series must cover the liftoff time")
    sim_apogee_index = int(np.flatnonzero(sim_ascent)[np.argmax(z_sim[sim_ascent])])
    meas_apogee_index = int(np.flatnonzero(meas_ascent)[np.argmax(z_meas[meas_ascent])])
    sim_apogee_time = float(t_sim[sim_apogee_index])
    meas_apogee_time = float(t_meas[meas_apogee_index])
    sim_apogee = float(z_sim[sim_apogee_index])
    meas_apogee = float(z_meas[meas_apogee_index])
    if meas_apogee <= 0:
        raise ValueError("measured apogee must be positive")

    window_end = min(sim_apogee_time, meas_apogee_time)
    grid = np.arange(0.0, window_end, step)
    if grid.size == 0 or grid[-1] < window_end:
        grid = np.append(grid, window_end)
    if grid[0] < t_sim[0] or grid[0] < t_meas[0]:
        raise ValueError("both series must start at or before the liftoff time")
    if grid[-1] > t_sim[-1] or grid[-1] > t_meas[-1]:
        raise ValueError("both series must reach their apogee time")

    z_sim_grid = np.interp(grid, t_sim, z_sim)
    z_meas_grid = np.interp(grid, t_meas, z_meas)
    rmse = float(np.sqrt(np.mean((z_sim_grid - z_meas_grid) ** 2)))
    return Metric(
        "M3 ascent altitude RMSE/apogee",
        sim_apogee,
        meas_apogee,
        rmse / meas_apogee,
        unit=" m",
        note=(
            f"RMSE={rmse:.4g} m over {grid.size} samples, "
            f"step {step:g} s, ascent 0 to {window_end:.3g} s"
        ),
    )


# M4 -------------------------------------------------------------------------


def max_vertical_speed_relative_error(
    simulated_max_vertical_speed: float, measured_max_vertical_speed: float
) -> Metric:
    """M4: maximum vertical speed, relative error.

    ``error = |simulated - measured| / |measured|``.  The caller restricts
    both series to the window where the maximum is defined (ascent).
    """
    if measured_max_vertical_speed == 0:
        raise ValueError("measured maximum vertical speed must be non-zero")
    error = abs(simulated_max_vertical_speed - measured_max_vertical_speed) / abs(
        measured_max_vertical_speed
    )
    return Metric(
        "M4 maximum vertical speed",
        float(simulated_max_vertical_speed),
        float(measured_max_vertical_speed),
        float(error),
        unit=" m/s",
    )


# M5 -------------------------------------------------------------------------


def max_acceleration_relative_error(
    simulated_max_acceleration: float, measured_max_acceleration: float
) -> Metric:
    """M5: maximum acceleration during the burn, relative error.

    ``error = |simulated - measured| / |measured|``.  The caller restricts
    both series to the burn.
    """
    if measured_max_acceleration == 0:
        raise ValueError("measured maximum acceleration must be non-zero")
    error = abs(simulated_max_acceleration - measured_max_acceleration) / abs(
        measured_max_acceleration
    )
    return Metric(
        "M5 maximum acceleration during the burn",
        float(simulated_max_acceleration),
        float(measured_max_acceleration),
        float(error),
        unit=" m/s^2",
    )


# M6 -------------------------------------------------------------------------


def descent_time_error(
    simulated_apogee_time: float,
    simulated_end_time: float,
    measured_apogee_time: float,
    measured_end_time: float,
) -> Metric:
    """M6: descent, time from apogee to the end of the record, error in seconds.

    ``error = |(t_end - t_apogee)_simulated - (t_end - t_apogee)_measured|``.
    """
    simulated = simulated_end_time - simulated_apogee_time
    measured = measured_end_time - measured_apogee_time
    if simulated <= 0 or measured <= 0:
        raise ValueError("the end of the record must be after apogee")
    return Metric(
        "M6 descent time from apogee",
        float(simulated),
        float(measured),
        float(abs(simulated - measured)),
        unit=" s",
        error_unit=" s",
    )


def mean_descent_speed_relative_error(
    simulated_mean_descent_speed: float, measured_mean_descent_speed: float
) -> Metric:
    """M6: mean descent speed under a parachute, relative error.

    ``error = |simulated - measured| / |measured|``.  The caller defines the
    descent window under the parachute.
    """
    if measured_mean_descent_speed == 0:
        raise ValueError("measured mean descent speed must be non-zero")
    error = abs(simulated_mean_descent_speed - measured_mean_descent_speed) / abs(
        measured_mean_descent_speed
    )
    return Metric(
        "M6 mean descent speed",
        float(simulated_mean_descent_speed),
        float(measured_mean_descent_speed),
        float(error),
        unit=" m/s",
    )


# M7 -------------------------------------------------------------------------


def landing_distance_error(
    simulated_latitude: float,
    simulated_longitude: float,
    measured_latitude: float,
    measured_longitude: float,
) -> Metric:
    """M7: distance between the simulated impact point and the last GNSS fix.

    The error is the great-circle distance, in meters, computed with the
    haversine formula.  The simulated and measured values reported are the
    two coordinates.
    """
    phi_sim = np.radians(simulated_latitude)
    phi_meas = np.radians(measured_latitude)
    delta_phi = phi_meas - phi_sim
    delta_lambda = np.radians(measured_longitude - simulated_longitude)
    haversine = (
        np.sin(delta_phi / 2) ** 2
        + np.cos(phi_sim) * np.cos(phi_meas) * np.sin(delta_lambda / 2) ** 2
    )
    distance = 2 * EARTH_RADIUS * np.arcsin(np.sqrt(min(1.0, haversine)))
    return Metric(
        "M7 landing point distance",
        f"({simulated_latitude:.6f}, {simulated_longitude:.6f})",
        f"({measured_latitude:.6f}, {measured_longitude:.6f})",
        float(distance),
        error_unit=" m",
    )
