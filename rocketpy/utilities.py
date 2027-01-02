import inspect
import json
import logging
import os
import warnings
from datetime import date
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from packaging import version as packaging_version
from scipy.integrate import solve_ivp

from ._encoders import RocketPyDecoder, RocketPyEncoder
from .environment.environment import Environment
from .mathutils.function import Function
from .plots.plot_helpers import show_or_save_plot
from .rocket.aero_surface import TrapezoidalFin, TrapezoidalFins

if TYPE_CHECKING:  # pragma: no cover
    from .simulation.flight import Flight


def enable_logging(level="WARNING"):
    """Enable RocketPy logging output to the console.

    Attaches a StreamHandler to the ``rocketpy`` logger so that internal
    runtime events (simulation progress, warnings, errors) are printed to
    the terminal. Only RocketPy logs are affected — global/root logging
    is not modified. By default, only WARNING and above are shown.

    Parameters
    ----------
    level : str, optional
        The minimum logging level to display. Options are "DEBUG", "INFO",
        "WARNING", "ERROR", and "CRITICAL". Default is "WARNING".

    Examples
    --------
    Show only warnings and errors (default):

    >>> import rocketpy
    >>> rocketpy.utilities.enable_logging()

    Show all internal runtime messages, including simulation progress:

    >>> import rocketpy
    >>> rocketpy.utilities.enable_logging(level="DEBUG")

    Show confirmations like "Simulation completed" and "File saved":

    >>> import rocketpy
    >>> rocketpy.utilities.enable_logging(level="INFO")
    """
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid logging level: '{level}'")

    logger = logging.getLogger("rocketpy")

    # Remove any existing StreamHandlers to avoid duplicate messages
    logger.handlers = [
        h for h in logger.handlers if not isinstance(h, logging.StreamHandler)
    ]

    logger.setLevel(numeric_level)

    handler = logging.StreamHandler()
    handler.setLevel(numeric_level)
    handler.setFormatter(logging.Formatter("%(levelname)s | %(name)s | %(message)s"))

    logger.addHandler(handler)


def compute_cd_s_from_drop_test(
    terminal_velocity, rocket_mass, air_density=1.225, g=9.80665
):
    """Returns the parachute's cd_s calculated through its final speed, air
    density in the landing point, the rocket's mass and the force of gravity
    in the landing point.

    Parameters
    ----------
    terminal_velocity : float
        Rocket's speed in m/s when landing.
    rocket_mass : float
        Rocket's dry mass in kg.
    air_density : float, optional
        Air density, in kg/m^3, right before the rocket lands. Default value is
        1.225.
    g : float, optional
        Gravitational acceleration experienced by the rocket and parachute
        during descent in m/s^2. Default value is the standard gravity, 9.80665.

    Returns
    -------
    cd_s : float
        Number equal to drag coefficient times reference area for parachute.
    """
    return 2 * rocket_mass * g / ((terminal_velocity**2) * air_density)


def check_constant(f, eps):
    """
    Check for three consecutive elements in the list that are approximately
    equal within a tolerance.

    Parameters
    ----------
    f : list or array
        A list or array of numerical values.
    eps : float
        The tolerance level for comparing the elements.

    Returns
    -------
    int or None
        The index of the first element in the first sequence of three
        consecutive elements that are approximately equal within the tolerance.
        Returns None if no such sequence is found.
    """
    for i in range(len(f) - 2):
        if abs(f[i + 2] - f[i + 1]) < eps and abs(f[i + 1] - f[i]) < eps:
            return i


def calculate_equilibrium_altitude(
    rocket_mass,
    cd_s,
    z0,
    v0=0,
    env=None,
    eps=1e-3,
    max_step=0.1,
    see_graphs=True,
    g=9.80665,
    estimated_final_time=10,
):
    """Returns a dictionary containing the time, altitude and velocity of the
    system rocket-parachute in which the terminal velocity is reached.


    Parameters
    ----------
    rocket_mass : float
        Rocket's mass in kg.
    cd_s : float
        Number equal to drag coefficient times reference area for parachute.
    z0 : float
        Initial altitude of the rocket in meters.
    v0 : float, optional
        Rocket's initial speed in m/s. Must be negative
    env : Environment, optional
        Environmental conditions at the time of the launch.
    eps : float, optional
        acceptable error in meters.
    max_step: float, optional
        maximum allowed time step size to solve the integration
    see_graphs : boolean, optional
        True if you want to see time vs altitude and time vs speed graphs,
        False otherwise.
    g : float, optional
        Gravitational acceleration experienced by the rocket and parachute
        during descent in m/s^2. Default value is the standard gravity, 9.80665.
    estimated_final_time: float, optional
        Estimative of how much time (in seconds) will spend until vertical
        terminal velocity is reached. Must be positive. Default is 10. It can
        affect the final result if the value is not high enough. Increase the
        estimative in case the final solution is not founded.

    Returns
    -------
    altitude_function: Function
        Altitude as a function of time. Always a Function object.
    velocity_function:
        Vertical velocity as a function of time. Always a Function object.
    final_sol : dictionary
        Dictionary containing the values for time, altitude and speed of
        the rocket when it reaches terminal velocity.
    """
    final_sol = {}

    if v0 >= 0:  # pragma: no cover
        raise ValueError("Please set a valid negative value for v0")

    if env is None:
        environment = Environment(
            latitude=0,
            longitude=0,
            elevation=1000,
            date=(2020, 3, 4, 12),
        )
    else:
        environment = env

    def du(z, u):
        """Returns the derivative of the velocity at a given altitude.

        Parameters
        ----------
        z : float
            altitude, in meters, at a given time
        u : float
            velocity, in m/s, at a given z altitude

        Returns
        -------
        float
            velocity at a given altitude
        """
        return (
            u[1],
            -g + environment.density(z) * ((u[1]) ** 2) * cd_s / (2 * rocket_mass),
        )

    u0 = [z0, v0]

    us = solve_ivp(
        fun=du,
        t_span=(0, estimated_final_time),
        y0=u0,
        vectorized=True,
        method="LSODA",
        max_step=max_step,
    )

    constant_index = check_constant(us.y[1], eps)

    # TODO: Improve docs by explaining what is happening below with constant_index
    if constant_index is not None:
        final_sol = {
            "time": us.t[constant_index],
            "altitude": us.y[0][constant_index],
            "velocity": us.y[1][constant_index],
        }

    altitude_function = Function(
        source=np.array(list(zip(us.t, us.y[0])), dtype=np.float64),
        inputs="Time (s)",
        outputs="Altitude (m)",
        interpolation="linear",
    )

    velocity_function = Function(
        source=np.array(list(zip(us.t, us.y[1])), dtype=np.float64),
        inputs="Time (s)",
        outputs="Vertical Velocity (m/s)",
        interpolation="linear",
    )

    if see_graphs:
        altitude_function()
        velocity_function()

    return altitude_function, velocity_function, final_sol


def calculate_stall_wind_velocity(flight, stall_angle):
    """Calculate the maximum wind velocity before the angle of attack exceeds a
    desired stall angle, at the instant of departing the launch rail.

    Can be helpful if you know the exact stall angle of all aerodynamic
    surfaces.

    Parameters
    ----------
    flight : rocketpy.Flight
        Flight object containing the rocket's flight data. Its
        ``out_of_rail_velocity`` and ``inclination`` attributes are used.
    stall_angle : float
        Angle, in degrees, for which you would like to know the maximum wind
        speed before the angle of attack exceeds it.

    Returns
    -------
    float
        Maximum wind velocity, in m/s, at rail departure before the angle of
        attack exceeds ``stall_angle``.
    """
    v_f = flight.out_of_rail_velocity
    theta = np.radians(flight.inclination)
    stall_angle_rad = np.radians(stall_angle)

    c = (np.cos(stall_angle_rad) ** 2 - np.cos(theta) ** 2) / np.sin(
        stall_angle_rad
    ) ** 2
    w_v = (
        2 * v_f * np.cos(theta) / c
        + (4 * v_f * v_f * np.cos(theta) * np.cos(theta) / (c**2) + 4 * v_f * v_f / c)
        ** 0.5
    ) / 2
    return w_v


def fin_flutter_analysis(
    fin_thickness,
    shear_modulus,
    flight,
    see_prints=True,
    see_graphs=True,
    *,
    filename=None,
    fins=None,
):
    """Calculate and plot the Fin Flutter velocity using the pressure profile
    provided by the selected atmospheric model. It uses the flutter boundary
    equation of Martin, published in NACA Technical Note 4197 (1958), with the
    fin centroid at mid-root-chord (epsilon = 0.25 in Bennett's notation, Peak of
    Flight issue 615). For fins whose centroid is farther aft, as in most swept
    fins, this function returns a higher flutter Mach number than Bennett's
    method, so it is not conservative.
    These results are only estimates of a real problem and may not be useful for
    fins made from non-isotropic materials.
    Both fin sets (``TrapezoidalFins``) and individual fins
    (``TrapezoidalFin``) are considered. Currently, this function analyzes a
    single fin geometry: if fins with different geometries are added, the
    critical one (the geometry with the lowest flutter Mach number) is used
    and a warning naming it is issued. That choice assumes that all fins share
    the given ``fin_thickness`` and ``shear_modulus``. For fins of different
    thicknesses or materials, such as thin canards and thicker main fins,
    analyze each fin set on its own with ``fins`` and its own thickness and
    shear modulus.

    Parameters
    ----------
    fin_thickness : float
        The fin thickness, in meters
    shear_modulus : float
        Shear Modulus of fins' material, must be given in Pascal
    flight : Flight
        Flight object containing the rocket's flight data
    see_prints : boolean, optional
        True if you want to see the prints, False otherwise.
    see_graphs : boolean, optional
        True if you want to see the graphs, False otherwise.
    filename : str | None, optional
        The path the plot should be saved to. By default None, in which case the
        plot will be shown instead of saved. Supported file endings are: eps,
        jpg, jpeg, pdf, pgf, png, ps, raw, rgba, svg, svgz, tif, tiff and webp
        (these are the formats supported by matplotlib).
    fins : TrapezoidalFins | TrapezoidalFin | list, optional
        The fin set(s) or individual fin(s) to analyze, which must be made of
        the given thickness and material. By default None, in which case all
        trapezoidal fins of the rocket are considered.

    Return
    ------
    flutter_mach : rocketpy.Function
        The Mach Number at which the fin flutter occurs as a function of time,
        considering the variation of the speed of sound with altitude.
    safety_factor : rocketpy.Function
        The Safety Factor for the fin flutter as a function of time, defined as
        the flutter Mach Number divided by the freestream Mach Number. The times
        at which the freestream Mach Number is zero are left out.
    """
    # Collect the distinct geometries of every trapezoidal fin set and
    # individual fin
    fin_surfaces = _flutter_fin_surfaces(flight, fins)
    fin_geometries = []
    for aero_surface in fin_surfaces:
        geometry = (aero_surface.root_chord, aero_surface.tip_chord, aero_surface.span)
        if not any(np.allclose(geometry, other) for other in fin_geometries):
            fin_geometries.append(geometry)

    if not fin_geometries:  # pragma: no cover
        raise AttributeError(
            "There is no TrapezoidalFins or TrapezoidalFin in the rocket, can't "
            "run Flutter Analysis."
        )
    # Pressure and Mach number do not depend on the fin, so the geometry with
    # the lowest flutter Mach number is the critical one for the whole flight
    root_chord, tip_chord, span = min(fin_geometries, key=_flutter_geometry_factor)
    if len(fin_geometries) > 1:
        warnings.warn(
            "More than one fin geometry found. Only the critical one (root chord "
            f"{root_chord} m, tip chord {tip_chord} m, span {span} m), which has "
            "the lowest flutter Mach number for the given fin thickness and shear "
            "modulus, is used in the flutter analysis. If the fins differ in "
            "thickness or material, analyze each of them with the 'fins' "
            "argument.",
            stacklevel=2,
        )

    surface_area = (tip_chord + root_chord) * span / 2
    aspect_ratio = span * span / surface_area
    lambda_ = tip_chord / root_chord

    # Calculate variables
    flutter_mach = _flutter_mach_number(
        fin_thickness, shear_modulus, flight, root_chord, aspect_ratio, lambda_
    )
    safety_factor = _flutter_safety_factor(flight, flutter_mach)

    # Prints and plots
    if see_prints:
        _flutter_prints(
            fin_thickness,
            shear_modulus,
            surface_area,
            aspect_ratio,
            lambda_,
            flutter_mach,
            safety_factor,
            flight,
        )
    if see_graphs:
        _flutter_plots(flight, flutter_mach, safety_factor, filename=filename)

    # Always return the computed results so callers can use the flutter margin
    # programmatically. These are safety-critical numbers and must never be
    # silently discarded (they were previously only returned when
    # ``see_graphs=False`` and otherwise only logged at INFO level).
    return flutter_mach, safety_factor


def _flutter_fin_surfaces(flight, fins):
    """Returns the fin sets and fins to analyze in ``fin_flutter_analysis``:
    the given ``fins``, or all trapezoidal fins of the rocket if None."""
    if fins is None:
        return flight.rocket.aerodynamic_surfaces.get_by_type(
            (TrapezoidalFins, TrapezoidalFin)
        )
    fin_surfaces = list(fins) if isinstance(fins, (list, tuple)) else [fins]
    if not fin_surfaces:
        raise ValueError("fins must contain at least one fin set or fin.")
    for fin in fin_surfaces:
        if not isinstance(fin, (TrapezoidalFins, TrapezoidalFin)):
            raise TypeError(
                "fins must be TrapezoidalFins or TrapezoidalFin objects, "
                f"got {type(fin).__name__}."
            )
    return fin_surfaces


def _flutter_geometry_factor(geometry):
    """Returns the part of the squared flutter Mach number that depends on the
    fin geometry, for a fixed fin thickness. Lower values flutter first."""
    root_chord, tip_chord, span = geometry
    aspect_ratio = span * span / ((tip_chord + root_chord) * span / 2)
    lambda_ = tip_chord / root_chord
    return (aspect_ratio + 2) / (root_chord**3 * aspect_ratio**3 * (lambda_ + 1))


def _flutter_mach_number(
    fin_thickness, shear_modulus, flight, root_chord, aspect_ratio, lambda_
):
    # Martin: (Vf / a)^2 = G / (39.3 A^3 / ((t/c)^3 (A + 2)) * (lambda + 1) / 2
    # * p / p0), with 39.3 in psi and p0 = 14.696 psi. 39.3 is the rounded value
    # of 24 * epsilon * 1.4 * p0 / pi with epsilon = 0.25, so 39.3 / p0 / 2 is
    # 4.2 / pi, which already includes Martin's factor of 1/2.
    flutter_mach = (
        (shear_modulus * (aspect_ratio + 2) * (fin_thickness / root_chord) ** 3)
        / (4.2 / np.pi * (aspect_ratio**3) * (lambda_ + 1) * flight.pressure)
    ) ** 0.5
    flutter_mach.set_title("Fin Flutter Mach Number")
    flutter_mach.set_outputs("Mach")
    return flutter_mach


def _flutter_safety_factor(flight, flutter_mach):
    """Calculates the safety factor for the fin flutter analysis.

    Parameters
    ----------
    flight : rocketpy.Flight
        Flight object containing the rocket's flight data
    flutter_mach : rocketpy.Function
        Mach Number at which the fin flutter occurs. See the
        `fin_flutter_analysis` function for more details.

    Returns
    -------
    rocketpy.Function
        The safety factor for the fin flutter analysis.
    """
    time, mach = flight.mach_number[:, 0], flight.mach_number[:, 1]
    # Without wind, Mach is zero until liftoff and the ratio is undefined there
    defined = mach > 0
    if np.count_nonzero(defined) < 2:
        raise ValueError(
            "The fin flutter safety factor requires at least two time samples "
            "with a positive Mach number."
        )
    safety_factor = flutter_mach(time[defined]) / mach[defined]
    # The ratio is very large just after liftoff, where a spline oscillates and
    # can become negative. pchip stays between the neighboring samples.
    return Function(
        np.column_stack((time[defined], safety_factor)),
        inputs="Time (s)",
        outputs="Safety Factor",
        interpolation="pchip",
        extrapolation="constant",
        title="Fin Flutter Safety Factor",
    )


def _flutter_plots(flight, flutter_mach, safety_factor, *, filename=None):
    """Plot the Fin Flutter Mach Number and the Safety Factor for the flutter.

    Parameters
    ----------
    flight : rocketpy.Flight
        Flight object containing the rocket's flight data
    flutter_mach : rocketpy.Function
        Function containing the Fin Flutter Mach Number,
        see fin_flutter_analysis for more details.
    safety_factor : rocketpy.Function
        Function containing the Safety Factor for the fin flutter.
        See fin_flutter_analysis for more details.
    filename : str | None, optional
        The path the plot should be saved to. By default None, in which case the
        plot will be shown instead of saved. Supported file endings are: eps,
        jpg, jpeg, pdf, pgf, png, ps, raw, rgba, svg, svgz, tif, tiff and webp
        (these are the formats supported by matplotlib).

    Returns
    -------
    None
    """
    # TODO: move to rocketpy.plots submodule
    _ = plt.figure(figsize=(6, 6))
    ax1 = plt.subplot(211)
    ax1.plot(
        flutter_mach[:, 0],
        flutter_mach[:, 1],
        label="Fin flutter Mach Number",
    )
    ax1.plot(
        flight.mach_number[:, 0],
        flight.mach_number[:, 1],
        label="Rocket Freestream Speed",
    )
    ax1.set_xlim(0, flight.apogee_time if flight.apogee_time != 0.0 else flight.tFinal)
    ax1.set_title("Fin Flutter Mach Number x Time(s)")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Mach")
    ax1.legend()
    ax1.grid()

    ax2 = plt.subplot(212)
    ax2.plot(safety_factor[:, 0], safety_factor[:, 1])
    ax2.set_xlim(flight.out_of_rail_time, flight.apogee_time)
    ax2.set_ylim(0, 6)
    ax2.set_title("Fin Flutter Safety Factor")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Safety Factor")
    ax2.grid()

    plt.subplots_adjust(hspace=0.5)
    show_or_save_plot(filename)


def _flutter_prints(
    fin_thickness,
    shear_modulus,
    surface_area,
    aspect_ratio,
    lambda_,
    flutter_mach,
    safety_factor,
    flight,
):
    """Prints out the fin flutter analysis results. See fin_flutter_analysis for
    more details.

    Parameters
    ----------
    fin_thickness : float
        The fin thickness, in meters
    shear_modulus : float
        Shear Modulus of fins' material, must be given in Pascal
    surface_area : float
        Fin surface area, in squared meters
    aspect_ratio : float
        Fin aspect ratio
    lambda_ : float
        Fin lambda, defined as the tip_chord / root_chord ratio
    flutter_mach : rocketpy.Function
        The Mach Number at which the fin flutter occurs, considering the
        variation of the speed of sound with altitude. See fin_flutter_analysis
        for more details.
    safety_factor : rocketpy.Function
        The Safety Factor for the fin flutter. Defined as the Fin Flutter Mach
        Number divided by the Freestream Mach Number.
    flight : rocketpy.Flight
        Flight object containing the rocket's flight data

    Returns
    -------
    None
    """
    # TODO: move to rocketpy.prints submodule
    time_index = np.argmin(flutter_mach[:, 1])
    time_min_mach = flutter_mach[time_index, 0]
    min_mach = flutter_mach[time_index, 1]
    min_vel = min_mach * flight.speed_of_sound(time_min_mach)

    time_index = np.argmin(safety_factor[:, 1])
    time_min_sf = safety_factor[time_index, 0]
    min_sf = safety_factor[time_index, 1]
    altitude_min_sf = flight.z(time_min_sf) - flight.env.elevation

    # This is an explicit, opt-in report (gated on ``see_prints``), so it uses
    # print() to display unconditionally rather than logging.info, which is
    # silenced by default.
    print(
        f"Fin's parameters: Surface area (S)={surface_area:.4f} m2"
        f" | AR={aspect_ratio:.3f} | \u03bb={lambda_:.3f}"
        f" | Thickness={fin_thickness:.5f} m"
        f" | Shear Modulus (G)={shear_modulus:.3e} Pa"
    )
    print(
        f"Fin Flutter Analysis: Min flutter velocity={min_vel:.3f} m/s"
        f" at t={time_min_mach:.2f} s | Min flutter Mach={min_mach:.3f}"
        f" | Min safety factor={min_sf:.3f} at t={time_min_sf:.2f} s"
        f" | Altitude of min safety factor={altitude_min_sf:.3f} m (AGL)"
    )


def _set_mass_without_motor(rocket, mass):
    """Set the mass of a rocket without motor and update all dependent values."""
    rocket.mass = float(mass)
    rocket.evaluate_dry_mass()
    rocket.evaluate_structural_mass_ratio()
    rocket.evaluate_total_mass()
    rocket.evaluate_center_of_dry_mass()
    rocket.evaluate_nozzle_to_cdm()
    rocket.evaluate_center_of_mass()
    rocket.evaluate_dry_inertias()
    rocket.evaluate_inertias()
    rocket.evaluate_reduced_mass()
    rocket.evaluate_thrust_to_weight()
    rocket.evaluate_center_of_pressure()
    old_cp_to_cdm = dict(rocket.surfaces_cp_to_cdm)
    rocket.evaluate_surfaces_cp_to_cdm()
    # Re-evaluating applies cm_eccentricity again, so keep x and y as built
    for surface, old in old_cp_to_cdm.items():
        new = rocket.surfaces_cp_to_cdm[surface]
        rocket.surfaces_cp_to_cdm[surface] = type(new)([old.x, old.y, new.z])
    rocket.evaluate_stability_margin()
    rocket.evaluate_static_margin()
    rocket.evaluate_com_to_cdm_function()
    rocket.evaluate_nozzle_gyration_tensor()


def _simulate_by_mass(flight, masses, output, from_rail=False):
    """Repeat a flight up to apogee with other masses of its rocket.

    Parameters
    ----------
    flight : rocketpy.Flight
        Flight to repeat, with its launch conditions and solver settings. Its
        rocket gets its mass back afterwards.
    masses : iterable
        Masses of the rocket without motor, in kilograms (kg).
    output : callable
        Function that receives each simulated Flight and returns a number.
    from_rail : bool, optional
        Whether each simulation starts on the launch rail, also when the flight
        has an ``initial_solution``. Default is False.

    Returns
    -------
    numpy.ndarray
        The output of each simulation, in the order of the masses.
    """
    # Imported lazily to avoid a circular import (Flight imports utilities).
    from .simulation.flight import Flight  # pylint: disable=import-outside-toplevel

    settings = {
        name: getattr(flight, name)
        for name in (
            "rail_length",
            "inclination",
            "heading",
            "max_time_step",
            "min_time_step",
            "rtol",
            "atol",
            "time_overshoot",
            "equations_of_motion",
            "ode_solver",
            "simulation_mode",
        )
        # A flight loaded from a file lacks the last three: use the defaults.
        if hasattr(flight, name)
    }
    # Another mass may reach apogee after a max_time that suits this flight, so
    # never go below the default of Flight.
    settings["max_time"] = max(flight.max_time, 600)
    if not from_rail and getattr(flight, "_initial_solution_given", False):
        settings["initial_solution"] = flight.initial_solution

    # Simulate the flight's own rocket, not a copy: controllers and triggers may
    # hold references to its parts.
    rocket = flight.rocket
    original_mass = rocket.mass
    results = []
    try:
        for mass in masses:
            _set_mass_without_motor(rocket, mass)
            test_flight = Flight(
                rocket=rocket,
                environment=flight.env,
                terminate_on_apogee=True,
                **settings,
            )
            results.append(output(test_flight))
    finally:
        _set_mass_without_motor(rocket, original_mass)
    return np.array(results)


def apogee_by_mass(flight, min_mass, max_mass, points=10, plot=True):
    """Returns a Function object that estimates the apogee of a rocket given
    its mass (no motor). The function will use the rocket's mass as the
    independent variable and the estimated apogee as the dependent variable.
    Each simulation repeats the given flight, with its environment, launch
    conditions and solver settings, until apogee. This is useful when you want
    to adjust the rocket's mass to reach a specific apogee.

    Parameters
    ----------
    flight : rocketpy.Flight
        Flight object containing the rocket's flight data
    min_mass : float
        The minimum value for the rocket's mass to calculate the apogee, given
        in kilograms (kg). This value should be the minimum rocket's mass,
        therefore, a positive value is expected. See the Rocket.mass attribute
        for more details.
    max_mass : float
        The maximum value for the rocket's mass to calculate the apogee, given
        in kilograms (kg). This value should be the maximum rocket's mass,
        therefore, a positive value is expected and it should be higher than the
        min_mass attribute. See the Rocket.mass attribute for more details.
    points : int, optional
        The number of points to calculate the apogee between the mass
        boundaries, by default 10. Increasing this value will refine the
        results, but will also increase the computational time.
    plot : bool, optional
        If True, the function will plot the results, by default True.

    Returns
    -------
    rocketpy.Function
        Function object containing the estimated apogee as a function of the
        rocket's mass (without motor nor propellant).
    """
    x = np.linspace(min_mass, max_mass, points)
    y = _simulate_by_mass(flight, x, lambda f: f.apogee - f.env.elevation)
    source = np.array(list(zip(x, y)), dtype=np.float64)

    retfunc = Function(
        source, inputs="Rocket Mass without motor (kg)", outputs="Apogee AGL (m)"
    )
    if plot:
        retfunc.plot(min_mass, max_mass, points)
    return retfunc


def liftoff_speed_by_mass(flight, min_mass, max_mass, points=10, plot=True):
    """Returns a Function object that estimates the liftoff speed of a rocket
    given its mass (without motor). The function will use the rocket's mass as
    the independent variable and the estimated liftoff speed as the dependent
    variable. Each simulation repeats the given flight, with its environment,
    launch conditions and solver settings, until apogee. Each simulation starts
    on the launch rail, also when the flight has an ``initial_solution``. This is
    useful when you want to adjust the rocket's mass to reach a specific liftoff
    speed.

    Parameters
    ----------
    flight : rocketpy.Flight
        Flight object containing the rocket's flight data
    min_mass : float
        The minimum value for the rocket's mass to calculate the out of rail
        speed, given in kilograms (kg). This value should be the minimum
        rocket's mass, therefore, a positive value is expected. See the
        Rocket.mass attribute for more details.
    max_mass : float
        The maximum value for the rocket's mass to calculate the out of rail
        speed, given in kilograms (kg). This value should be the maximum
        rocket's mass, therefore, a positive value is expected and it should be
        higher than the min_mass attribute. See the Rocket.mass attribute for
        more details.
    points : int, optional
        The number of points to calculate the liftoff speed between the mass
        boundaries, by default 10. Increasing this value will refine the
        results, but will also increase the computational time.
    plot : bool, optional
        If True, the function will plot the results, by default True.

    Returns
    -------
    rocketpy.Function
        Function object containing the estimated liftoff speed as a function of
        the rocket's mass (without motor nor propellant).
    """
    x = np.linspace(min_mass, max_mass, points)
    y = _simulate_by_mass(flight, x, lambda f: f.out_of_rail_velocity, from_rail=True)
    source = np.array(list(zip(x, y)), dtype=np.float64)

    retfunc = Function(
        source,
        inputs="Rocket Mass without motor (kg)",
        outputs="Out of Rail Speed (m/s)",
    )
    if plot:
        retfunc.plot(min_mass, max_mass, points)
    return retfunc


def get_instance_attributes(instance):
    """Returns a dictionary with all attributes of a given instance.

    Parameters
    ----------
    instance : object
        Instance of a class.

    Returns
    -------
    dictionary
        Dictionary with all attributes of the given instance.
    """
    attributes_dict = {}
    members = inspect.getmembers(instance)
    for member in members:
        # Filter out methods and protected attributes
        if not inspect.ismethod(member[1]) and not member[0].startswith("__"):
            attributes_dict[member[0]] = member[1]
    return attributes_dict


def save_to_rpy(flight: "Flight", filename: str, include_outputs=False):
    """Saves a .rpy file into the given path, containing key simulation
    informations to reproduce the results.

    Parameters
    ----------
    flight : rocketpy.Flight
        Flight object containing the rocket's flight data
    filename : str
        Path where the file will be saved in
    include_outputs : bool, optional
        If True, the function will include extra outputs into the file,
        by default False

    Returns
    -------
    None
    """
    file = Path(filename).with_suffix(".rpy")

    with open(file, "w") as f:
        data = {"date": str(date.today()), "version": version("rocketpy")}
        data["simulation"] = flight
        json.dump(
            data,
            f,
            cls=RocketPyEncoder,
            indent=2,
            include_outputs=include_outputs,
        )


def load_from_rpy(filename: str, resimulate=False):
    """Loads the saved data from a .rpy file into a Flight object.

    If the file has custom subclasses of RocketPy classes, import the modules
    that define them before loading it. Otherwise, they are loaded as
    dictionaries, with a warning.

    Parameters
    ----------
    filename : str
        Path where the file to be loaded is
    resimulate : bool, optional
        If True, the function will resimulate the Flight object,
        by default False

    Returns
    -------
    rocketpy.Flight
        Flight object containing simulation information from the .rpy file
    """
    ext = os.path.splitext(os.path.basename(filename))[1]
    if ext != ".rpy":  # pragma: no cover
        raise ValueError(f"Invalid file extension: {ext}. Allowed: .rpy")

    with open(filename, "r") as f:
        data = json.load(f)
        if packaging_version.parse(data["version"]) > packaging_version.parse(
            version("rocketpy")
        ):
            warnings.warn(
                "The file was saved in an updated version of "
                f"RocketPy (v{data['version']}), the current "
                f"imported module is v{version('rocketpy')}",
                UserWarning,
                stacklevel=2,
            )
        simulation = json.dumps(data["simulation"])
        flight = json.loads(simulation, cls=RocketPyDecoder, resimulate=resimulate)
    return flight


def calculate_simplified_opening_shock_force(
    cd_s, air_density, velocity, opening_shock_coefficient=1.5
):
    """Estimates the peak transient force experienced by the recovery
    hardware during parachute inflation (the "opening shock").

    The estimate follows the simplified model described in Knacke's
    "Parachute Recovery Systems Design Manual" (1992, Section 5.5):

    .. math::

        F_0 = C_x \\cdot C_{d} S \\cdot q

    where :math:`C_x` is the ``opening_shock_coefficient``,
    :math:`C_{d} S` is the parachute's ``cd_s``, and :math:`q` is the
    dynamic pressure (:math:`q = \\tfrac{1}{2} \\rho V^2`) at the instant
    the canopy begins to inflate.

    Parameters
    ----------
    cd_s : float
        Drag coefficient times reference area of the parachute.
    air_density : float
        Freestream air density, in kg/m^3, at the moment of parachute
        deployment.
    velocity : float
        Freestream velocity relative to the rocket, in m/s, at the moment
        of parachute deployment.
    opening_shock_coefficient : float, optional
        Empirical coefficient (commonly noted Cx) used to estimate the
        peak transient force experienced during parachute inflation.
        Typical values range from 1.2 to 2.0 depending on the deployment
        method and canopy type. Default value is 1.5.

    Returns
    -------
    float
        Estimated peak opening shock force, in Newtons.
    """
    dynamic_pressure = 0.5 * air_density * velocity**2
    return opening_shock_coefficient * cd_s * dynamic_pressure
