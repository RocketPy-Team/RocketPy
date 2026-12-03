# pylint: disable=too-many-lines
import logging
import warnings
from copy import deepcopy
from functools import cached_property

import numpy as np
from scipy.integrate import BDF, DOP853, LSODA, RK23, RK45, OdeSolver, Radau

from rocketpy.simulation.flight_data_exporter import (
    FlightDataExporter,
    _sensor_rows,
)

from ..control._helpers import initial_controls, limited_value
from ..mathutils.function import Function, funcify_method
from ..mathutils.vector_matrix import Matrix
from ..motors.solid_motor import SolidMotor
from ..plots.flight_plots import _FlightPlots
from ..prints.flight_prints import _FlightPrints
from ..tools import (
    deprecated,
    euler313_to_quaternions,
    find_closest,
    history_function,
    inverted_haversine_array,
    quaternions_to_nutation,
    quaternions_to_precession,
    quaternions_to_spin,
    snake_case_key,
    unique_names,
)
from .events.event_builders import (
    build_core_events,
    impact_trigger,
    out_of_rail_trigger,
    tip_off_end_trigger,
)
from .events.event_context import build_event_kwargs, refresh_event_kwargs
from .events.event_execution import (
    call_events,
    process_overshootable_event,
)
from .events.views import output_events, sensor_positions
from .helpers.dynamics import (
    PARACHUTE_DYNAMICS,
    RAIL_DYNAMICS,
    SIX_DOF_DYNAMICS,
    SOLID_PROPULSION_DYNAMICS,
    THREE_DOF_DYNAMICS,
    TIP_OFF_DYNAMICS,
)
from .helpers.flight_phase import _FlightPhases, _TimeNodes
from .solution import Solution, _ResultsDict

logger = logging.getLogger(__name__)

ODE_SOLVER_MAP = {
    "RK23": RK23,
    "RK45": RK45,
    "DOP853": DOP853,
    "Radau": Radau,
    "BDF": BDF,
    "LSODA": LSODA,
}


class Flight:  # pylint: disable=too-many-instance-attributes, too-many-public-methods
    """Keeps all flight information and has a method to simulate flight.

    Attributes
    ----------
    Flight.env : Environment
        Environment object describing rail length, elevation, gravity and
        weather condition. See Environment class for more details.
    Flight.rocket : Rocket
        Rocket class describing rocket. See Rocket class for more
        details.
    Flight.parachutes : Parachute
        Direct link to parachutes of the Rocket. See Rocket class
        for more details.
    Flight.frontal_surface_wind : float
        Surface wind speed in m/s aligned with the launch rail.
    Flight.lateral_surface_wind : float
        Surface wind speed in m/s perpendicular to launch rail.
    Flight.rail_length : float, int
        Launch rail length in meters.
    Flight.effective_1rl : float
        Original rail length minus the distance measured from nozzle exit
        to the upper rail button. It assumes the nozzle to be aligned with
        the beginning of the rail.
    Flight.effective_2rl : float
        Original rail length minus the distance measured from nozzle exit
        to the lower rail button. It assumes the nozzle to be aligned with
        the beginning of the rail.
    Flight.name: str
        Name of the flight.
    Flight.controllers : list
        The controllers that flew with the rocket, from
        ``rocket.add_controller`` and ``rocket.add_air_brakes``.
    Flight.max_time : int, float
        Maximum simulation time allowed. Refers to physical time
        being simulated, not time taken to run simulation.
    Flight.max_time_step : int, float
        Maximum time step to use during numerical integration in seconds.
    Flight.min_time_step : int, float
        Minimum time step to use during numerical integration in seconds.
    Flight.rtol : int, float
        Maximum relative error tolerance to be tolerated in the
        numerical integration scheme.
    Flight.atol : int, float
        Maximum absolute error tolerance to be tolerated in the
        integration scheme.
    Flight.time_overshoot : bool, optional
        If True, decouples ODE time step from parachute and controller trigger
        functions sampling rate. The time steps can overshoot the necessary
        trigger function evaluation points and then interpolation is used to
        calculate them and feed the triggers. Can greatly improve run
        time in some cases.
    Flight.terminate_on_apogee : bool
        Whether to terminate simulation when rocket reaches apogee.
    Flight.solver : scipy.integrate.LSODA
        Scipy LSODA integration scheme.
    Flight.x : Function
        Rocket's X coordinate (positive east) as a function of time.
    Flight.y : Function
        Rocket's Y coordinate (positive north) as a function of time.
    Flight.z : Function
        Rocket's z coordinate (positive up) as a function of time.
    Flight.vx : Function
        Velocity of the rocket's center of dry mass in the X (East) direction of
        the inertial frame as a function of time.
    Flight.vy : Function
        Velocity of the rocket's center of dry mass in the Y (North) direction of
        the inertial frame as a function of time.
    Flight.vz : Function
        Velocity of the rocket's center of dry mass in the Z (Up) direction of
        the inertial frame as a function of time.
    Flight.e0 : Function
        Rocket's Euler parameter 0 as a function of time.
    Flight.e1 : Function
        Rocket's Euler parameter 1 as a function of time.
    Flight.e2 : Function
        Rocket's Euler parameter 2 as a function of time.
    Flight.e3 : Function
        Rocket's Euler parameter 3 as a function of time.
    Flight.w1 : Function
        Angular velocity of the rocket in the x direction of the rocket's
        body frame as a function of time, in rad/s. Sometimes referred to as
        pitch rate (q).
    Flight.w2 : Function
        Angular velocity of the rocket in the y direction of the rocket's
        body frame as a function of time, in rad/s. Sometimes referred to as
        yaw rate (r).
    Flight.w3 : Function
        Angular velocity of the rocket in the z direction of the rocket's
        body frame as a function of time, in rad/s. Sometimes referred to as
        roll rate (p).
    Flight.latitude: Function
        Rocket's latitude coordinates (positive North) as a function of time.
        The Equator has a latitude equal to 0, by convention.
    Flight.longitude: Function
        Rocket's longitude coordinates (positive East) as a function of time.
        Greenwich meridian has a longitude equal to 0, by convention.
    Flight.inclination : int, float
        Launch rail inclination angle relative to ground, given in degrees.
    Flight.heading : int, float
        Launch heading angle relative to north given in degrees.
    Flight.initial_solution : list
        List defines initial condition - [t_initial, x_init,
        y_init, z_init, vx_init, vy_init, vz_init, e0_init, e1_init,
        e2_init, e3_init, w1_init, w2_init, w3_init]
    Flight.t_initial : int, float
        Initial simulation time in seconds. Usually 0.
    Flight.solution : rocketpy.simulation.solution.Solution
        The state history of the flight. It answers queries by variable name:
        ``flight.solution["vz"]`` returns the ``[t, value]`` history of the
        vertical velocity across the whole flight, and ``flight.solution.at(t)``
        returns the state at a given time. ``flight.solution.phases`` gives the
        individual flight phases.

        It also behaves like a list of rows
        ``[t, x, y, z, vx, vy, vz, e0, e1, e2, e3, w1, w2, w3]``, supporting
        ``len()``, iteration, indexing and ``numpy.array()``. A phase that
        integrates fewer variables stores only those, but reading a row as a
        list always gives all 14 values: the rest are reconstructed or held at
        their value when the phase began.
    Flight.t : float
        Current integration time.
    Flight.y : list
        Current integration state vector u.
    Flight.out_of_rail_time : int, float
        Time, in seconds, at which the upper rail button leaves the rail. The
        rocket is fully off the rail at ``tip_off_end_time``.
    Flight.out_of_rail_state : list
        State vector u when the upper rail button leaves the rail.
    Flight.out_of_rail_velocity : int, float
        Velocity, in m/s, of the rocket when the upper rail button leaves the
        rail.
    Flight.apogee_state : array
        State vector u corresponding to state when the rocket's
        vertical velocity is zero in the apogee.
    Flight.apogee_time : int, float
        Time, in seconds, in which the rocket's vertical velocity
        reaches zero in the apogee.
    Flight.apogee_x : int, float
        X coordinate (positive east) of the center of mass of the
        rocket when it reaches apogee.
    Flight.apogee_y : int, float
        Y coordinate (positive north) of the center of mass of the
        rocket when it reaches apogee.
    Flight.apogee : int, float
        Z coordinate, or altitude, of the center of mass of the
        rocket when it reaches apogee.
    Flight.x_impact : int, float
        X coordinate (positive east) of the center of mass of the
        rocket when it impacts ground.
    Flight.y_impact : int, float
        Y coordinate (positive east) of the center of mass of the
        rocket when it impacts ground.
    Flight.z_impact : int, float
        Z coordinate (positive up) of the center of mass of the
        rocket when it impacts ground.
    Flight.impact_velocity : int, float
        Velocity magnitude of the center of mass of the rocket when
        it impacts ground.
    Flight.impact_state : array
        State vector u corresponding to state when the rocket
        impacts the ground.
    Flight.parachute_events : array
        List that stores parachute events triggered during flight.
    Flight.function_evaluations : array
        List that stores number of derivative function evaluations
        during numerical integration in cumulative manner.
    Flight.function_evaluations_per_time_step : list
        List that stores number of derivative function evaluations
        per time step during numerical integration.
    Flight.time_steps : array
        List of time steps taking during numerical integration in
        seconds.
    Flight.controls : dict
        The control inputs over the flight, by controllable, each a Function
        of time, such as ``flight.controls.air_brakes.deployment_level``.
    Flight.state_history : dict
        The states of the rocket's controllables over the flight, by
        controllable, each a Function of time.
    Flight.sensor_history : dict
        What the sensors read during the flight, by sensor, each channel a
        Function of time.
    Flight.records : dict
        What the events and controllers recorded with ``context.record``, by
        event, each record a list of ``(time, value)`` pairs.
    Flight.event_outputs : dict
        What the events and controllers wrote to their outputs, by event, each
        output a list of ``(time, value)`` pairs.
    Flight.wind_velocity_x : Function
        Wind velocity X (East) experienced by the rocket as a
        function of time.
    Flight.wind_velocity_y : Function
        Wind velocity Y (North) experienced by the rocket as a
        function of time.
    Flight.density : Function
        Air density experienced by the rocket as a function of
        time.
    Flight.pressure : Function
        Air pressure experienced by the rocket as a function of
        time.
    Flight.dynamic_viscosity : Function
        Air dynamic viscosity experienced by the rocket as a function of
        time.
    Flight.speed_of_sound : Function
        Speed of Sound in air experienced by the rocket as a
        function of time.
    Flight.ax : Function
        Acceleration of the rocket's center of dry mass along the X (East)
        axis in the inertial frame as a function of time.
    Flight.ay : Function
        Acceleration of the rocket's center of dry mass along the Y (North)
        axis in the inertial frame as a function of time.
    Flight.az : Function
        Acceleration of the rocket's center of dry mass along the Z (Up)
        axis in the inertial frame as a function of time.
    Flight.alpha1 : Function
        Angular acceleration of the rocket in the x direction of the rocket's
        body frame as a function of time, in rad/s. Sometimes referred to as
        yaw acceleration.
    Flight.alpha2 : Function
        Angular acceleration of the rocket in the y direction of the rocket's
        body frame as a function of time, in rad/s. Sometimes referred to as
        yaw acceleration.
    Flight.alpha3 : Function
        Angular acceleration of the rocket in the z direction of the rocket's
        body frame as a function of time, in rad/s. Sometimes referred to as
        roll acceleration.
    Flight.speed : Function
        Rocket velocity magnitude in m/s relative to ground as a
        function of time.
    Flight.max_speed : float
        Maximum velocity magnitude in m/s reached by the rocket
        relative to ground during flight.
    Flight.max_speed_time : float
        Time in seconds at which rocket reaches maximum velocity
        magnitude relative to ground.
    Flight.horizontal_speed : Function
        Rocket's velocity magnitude in the horizontal (North-East)
        plane in m/s as a function of time.
    Flight.acceleration : Function
        Rocket acceleration magnitude in m/s² relative to ground as a
        function of time.
    Flight.max_acceleration : float
        Maximum acceleration magnitude in m/s² reached by the rocket
        relative to ground during flight.
    Flight.max_acceleration_time : float
        Time in seconds at which rocket reaches maximum acceleration
        magnitude relative to ground.
    Flight.path_angle : Function
        Rocket's flight path angle, or the angle that the
        rocket's velocity makes with the horizontal (North-East)
        plane. Measured in degrees and expressed as a function
        of time.
    Flight.attitude_vector_x : Function
        Rocket's attitude vector, or the vector that points
        in the rocket's axis of symmetry, component in the X
        direction (East) as a function of time.
    Flight.attitude_vector_y : Function
        Rocket's attitude vector, or the vector that points
        in the rocket's axis of symmetry, component in the Y
        direction (East) as a function of time.
    Flight.attitude_vector_z : Function
        Rocket's attitude vector, or the vector that points
        in the rocket's axis of symmetry, component in the Z
        direction (East) as a function of time.
    Flight.attitude_angle : Function
        Rocket's attitude angle, or the angle that the
        rocket's axis of symmetry makes with the horizontal (North-East)
        plane. Measured in degrees and expressed as a function
        of time.
    Flight.lateral_attitude_angle : Function
        Rocket's lateral attitude angle, or the angle that the
        rocket's axis of symmetry makes with plane defined by
        the launch rail direction and the Z (up) axis.
        Measured in degrees and expressed as a function
        of time.
    Flight.phi : Function
        Rocket's Spin Euler Angle, φ, according to the 3-2-3 rotation
        system nomenclature (NASA Standard Aerospace). Measured in degrees and
        expressed as a function of time.
    Flight.theta : Function
        Rocket's Nutation Euler Angle, θ, according to the 3-2-3 rotation
        system nomenclature (NASA Standard Aerospace). Measured in degrees and
        expressed as a function of time.
    Flight.psi : Function
        Rocket's Precession Euler Angle, ψ, according to the 3-2-3 rotation
        system nomenclature (NASA Standard Aerospace). Measured in degrees and
        expressed as a function of time.
    Flight.R1 : Function
        Aerodynamic force acting along the x-axis of the rocket's body frame
        as a function of time. Expressed in Newtons (N).
    Flight.R2 : Function
        Aerodynamic force acting along the y-axis of the rocket's body frame
        as a function of time. Expressed in Newtons (N).
    Flight.R3 : Function
        Aerodynamic force acting along the z-axis of the rocket's body frame
        as a function of time. Expressed in Newtons (N).
    Flight.M1 : Function
        Aerodynamic moment acting along the x-axis of the rocket's body
        frame as a function of time. Expressed in Newtons (N).
    Flight.M2 : Function
        Aerodynamic moment acting along the y-axis of the rocket's body
        frame as a function of time. Expressed in Newtons (N).
    Flight.M3 : Function
        Aerodynamic moment acting along the z-axis of the rocket's body
        frame as a function of time. Expressed in Newtons (N).
    Flight.net_thrust : Function
        Rocket's engine net thrust as a function of time in Newton.
        This is the actual thrust force experienced by the rocket.
        It may be corrected with the atmospheric pressure if a reference
        pressure is defined.
    Flight.aerodynamic_normal_force : Function
        Resultant aerodynamic force perpendicular to the rocket's longitudinal
        axis in the body frame, as a function of time. Equal to sqrt(R1² + R2²).
        Units in N. Can be called or accessed as array.
    Flight.aerodynamic_axial_force : Function
        Aerodynamic force along the rocket's longitudinal axis in the body
        frame, as a function of time. Equal to -R3. Units in N. Can be called
        or accessed as array.
    Flight.aerodynamic_lift : Function
        Aerodynamic lift force in the aerodynamic frame (perpendicular to
        freestream), as a function of time. Computed as N·cos(α) - A·sin(α).
        Units in N.
    Flight.aerodynamic_drag : Function
        Aerodynamic drag force in the aerodynamic frame (opposing freestream),
        as a function of time. Computed as N·sin(α) + A·cos(α). Units in N.
    Flight.aerodynamic_bending_moment : Function
        Resultant moment perpendicular to rocket's axis due to
        aerodynamic effects as a function of time. Units in N m.
        Expressed as a function of time. Can be called or accessed
        as array.
    Flight.aerodynamic_spin_moment : Function
        Resultant moment aligned with the rockets axis due to
        aerodynamic effects as a function of time. Units in N m.
        Expressed as a function of time. Can be called or accessed
        as array.
    Flight.rail_button1_normal_force : Function
        Upper rail button normal force in N as a function
        of time. Zero once the upper button has left the rail.
    Flight.max_rail_button1_normal_force : float
        Maximum upper rail button normal force experienced
        during rail flight phase in N.
    Flight.rail_button1_shear_force : Function
        Upper rail button shear force in N as a function
        of time. Zero once the upper button has left the rail.
    Flight.max_rail_button1_shear_force : float
        Maximum upper rail button shear force experienced
        during rail flight phase in N.
    Flight.rail_button2_normal_force : Function
        Lower rail button normal force in N as a function
        of time. While both buttons are on the rail it counts the
        aerodynamic loads only. During the tip-off phase, when the lower
        button holds the rocket alone, it is the full force between the
        button and the rail, which also carries the weight of the rocket.
    Flight.max_rail_button2_normal_force : float
        Maximum lower rail button normal force experienced
        on the rail, tip-off phase included, in N.
    Flight.rail_button2_shear_force : Function
        Lower rail button shear force in N as a function
        of time. See ``Flight.rail_button2_normal_force`` for what it
        counts in each phase.
    Flight.max_rail_button2_shear_force : float
        Maximum lower rail button shear force experienced
        on the rail, tip-off phase included, in N.
    Flight.rotational_energy : Function
        Rocket's rotational kinetic energy as a function of time.
        Units in J.
    Flight.translational_energy : Function
        Rocket's translational kinetic energy as a function of time.
        Units in J.
    Flight.kinetic_energy : Function
        Rocket's total kinetic energy as a function of time.
        Units in J.
    Flight.potential_energy : Function
        Rocket's gravitational potential energy as a function of
        time. Units in J.
    Flight.total_energy : Function
        Rocket's total mechanical energy as a function of time.
        Units in J.
    Flight.thrust_power : Function
        Rocket's engine thrust power output as a function
        of time in Watts.
    Flight.drag_power : Function
        Aerodynamic drag power output as a function
        of time in Watts.
    Flight.attitude_frequency_response : Function
        Fourier Frequency Analysis of the rocket's attitude angle.
        Expressed as the absolute value of the magnitude as a function
        of frequency in Hz.
    Flight.omega1_frequency_response : Function
        Fourier Frequency Analysis of the rocket's angular velocity omega 1.
        Expressed as the absolute value of the magnitude as a function
        of frequency in Hz.
    Flight.omega2_frequency_response : Function
        Fourier Frequency Analysis of the rocket's angular velocity omega 2.
        Expressed as the absolute value of the magnitude as a function
        of frequency in Hz.
    Flight.omega3_frequency_response : Function
        Fourier Frequency Analysis of the rocket's angular velocity omega 3.
        Expressed as the absolute value of the magnitude as a function
        of frequency in Hz.
    Flight.static_margin : Function
        Rocket's static margin during flight in calibers.
    Flight.static_margin_yaw : Function
        Rocket's static margin in the yaw plane during flight, in calibers.
        Equals ``static_margin`` for an axisymmetric rocket.
    Flight.stability_margin : Function
        Rocket's stability margin during flight, in calibers.
    Flight.stability_margin_yaw : Function
        Rocket's stability margin in the yaw plane during flight, in calibers.
        Equals ``stability_margin`` for an axisymmetric rocket built from nose
        cones, fins and tails.
    Flight.initial_stability_margin : float
        Rocket's initial stability margin in calibers.
    Flight.out_of_rail_stability_margin : float
        Rocket's stability margin in calibers when the upper rail button
        leaves the rail.
    Flight.initial_stability_margin_yaw : float
        Rocket's initial stability margin in the yaw plane, in calibers.
    Flight.out_of_rail_stability_margin_yaw : float
        Rocket's stability margin in the yaw plane when the upper rail button
        leaves the rail, in calibers.
    Flight.max_stability_margin_yaw, Flight.min_stability_margin_yaw : float
        Largest and smallest stability margin in the yaw plane, in calibers,
        reached at ``max_stability_margin_yaw_time`` and
        ``min_stability_margin_yaw_time``. The yaw values equal the pitch ones
        for an axisymmetric rocket linear in the angle of attack.
    Flight.stream_velocity_x : Function
        Freestream velocity x (East) component, in m/s, as a function of
        time.
    Flight.stream_velocity_y : Function
        Freestream velocity y (North) component, in m/s, as a function of
        time.
    Flight.stream_velocity_z : Function
        Freestream velocity z (up) component, in m/s, as a function of
        time.
    Flight.free_stream_speed : Function
        Freestream velocity magnitude, in m/s, as a function of time.
    Flight.apogee_freestream_speed : float
        Freestream speed of the rocket at apogee in m/s.
    Flight.mach_number : Function
        Rocket's Mach number defined as its freestream speed
        divided by the speed of sound at its altitude. Expressed
        as a function of time.
    Flight.max_mach_number : float
        Rocket's maximum Mach number experienced during flight.
    Flight.max_mach_number_time : float
        Time at which the rocket experiences the maximum Mach number.
    Flight.reynolds_number : Function
        Rocket's Reynolds number, using its diameter as reference
        length and free_stream_speed as reference velocity. Expressed
        as a function of time.
    Flight.max_reynolds_number : float
        Rocket's maximum Reynolds number experienced during flight.
    Flight.max_reynolds_number_time : float
        Time at which the rocket experiences the maximum Reynolds number.
    Flight.dynamic_pressure : Function
        Dynamic pressure experienced by the rocket in Pa as a function
        of time, defined by 0.5*rho*V^2, where rho is air density and V
        is the freestream speed.
    Flight.max_dynamic_pressure : float
        Maximum dynamic pressure, in Pa, experienced by the rocket.
    Flight.max_dynamic_pressure_time : float
        Time at which the rocket experiences maximum dynamic pressure.
    Flight.total_pressure : Function
        Total pressure experienced by the rocket in Pa as a function
        of time.
    Flight.max_total_pressure : float
        Maximum total pressure, in Pa, experienced by the rocket.
    Flight.max_total_pressure_time : float
        Time at which the rocket experiences maximum total pressure.
    Flight.angle_of_attack : Function
        Rocket's angle of attack in degrees as a function of time.
        Defined as the minimum angle between the attitude vector and
        the freestream velocity vector. Can be called or accessed as
        array.
    Flight.simulation_mode : str
        Simulation mode for the flight. Can be "6DOF" or "3DOF".
    Flight.tip_off_end_time : float
        Time at which the lower rail button leaves the rail, ending the tip-off
        phase, in seconds. Equal to ``out_of_rail_time`` when the tip-off phase
        does not run: a rocket with fewer than two rail buttons, a flight with
        ``simulation_mode="3 DOF"`` or with
        ``equations_of_motion="solid_propulsion"``, or a flight started off the
        rail from an ``initial_solution``.
    Flight.tip_off_end_velocity : float
        Rocket velocity magnitude when the lower rail button leaves the rail,
        in m/s.
    Flight.tip_off_end_state : list
        State vector at the moment the lower rail button leaves the rail.
    Flight.tip_off_duration : float
        Time the rocket spends pivoting about the lower rail button, in
        seconds. Zero when the tip-off phase does not run.
    Flight.rail_button1_bending_moment : Function
        Internal bending moment at upper rail button attachment point in N·m
        as a function of time. Calculated using beam theory during rail phase.
    Flight.max_rail_button1_bending_moment : float
        Maximum internal bending moment experienced at upper rail button
        attachment point during rail flight phase in N·m.
    Flight.rail_button2_bending_moment : Function
        Internal bending moment at lower rail button attachment point in N·m
        as a function of time. Calculated using beam theory during rail phase.
    Flight.max_rail_button2_bending_moment : float
        Maximum internal bending moment experienced at lower rail button
        attachment point during rail flight phase in N·m.
    """

    def __init__(  # pylint: disable=too-many-arguments,too-many-statements
        self,
        rocket,
        environment,
        rail_length,
        inclination=80.0,
        heading=90.0,
        initial_solution=None,
        terminate_on_apogee=False,
        max_time=600,
        max_time_step=np.inf,
        min_time_step=0,
        rtol=1e-6,
        atol=None,
        time_overshoot=True,
        verbose=False,
        name="Flight",
        equations_of_motion="standard",
        ode_solver="LSODA",
        simulation_mode="6DOF",
        custom_events=None,
    ):
        """Run a trajectory simulation.

        Parameters
        ----------
        rocket : Rocket
            Rocket to simulate.
        environment : Environment
            Environment to run simulation on.
        rail_length : int, float
            Length in which the rocket will be attached to the rail, only
            moving along a fixed direction, that is, the line parallel to the
            rail. If an initial_solution is passed, the rail length is used to
            decide whether the rocket is still on the rail or has already left
            it.
        inclination : int, float, optional
            Rail inclination angle relative to ground, given in degrees.
            Default is 80.
        heading : int, float, optional
            Heading angle relative to north given in degrees.
            Default is 90, which points in the x (east) direction.
        initial_solution : array, Flight, optional
            Initial solution array to be used. Format is:

            .. code-block:: python

                initial_solution = [
                    self.t_initial,
                    x_init, y_init, z_init,
                    vx_init, vy_init, vz_init,
                    e0_init, e1_init, e2_init, e3_init,
                    w1_init, w2_init, w3_init
                ]

            If a Flight object is used, the flight goes on from where that one
            ended: its last state is the initial solution, and the control
            inputs and the controllables' states (an air brake's deployment
            level, a fin's angle...) keep the values they had at its end.
            Controllers, events and sensors start fresh. If None, the initial
            solution will start with all null values, except for the euler
            parameters which will be calculated based on given values of
            inclination and heading.
            Default is None.
        terminate_on_apogee : boolean, optional
            Whether to terminate simulation when rocket reaches apogee.
            Default is False.
        max_time : int, float, optional
            Maximum time in which to simulate trajectory in seconds.
            Using this without setting a max_time_step may cause unexpected
            errors. Default is 600.
        max_time_step : int, float, optional
            Maximum time step to use during integration in seconds.
            Default is 0.01.
        min_time_step : int, float, optional
            Minimum time step to use during integration in seconds.
            Default is 0.01.
        rtol : float, array, optional
            Maximum relative error tolerance to be tolerated in the
            integration scheme. Can be given as array for each
            state space variable. Default is 1e-6.
        atol : float, optional
            Maximum absolute error tolerance to be tolerated in the
            integration scheme. Can be given as array for each
            state space variable. Default is 6*[1e-3] + 4*[1e-6] + 3*[1e-3].
        time_overshoot : bool, optional
            If True, decouples ODE time step from parachute and controller
            trigger functions sampling rate. The time steps can overshoot the
            necessary trigger function evaluation points and then interpolation
            is used to calculate them and feed the triggers. Can greatly improve
            run time in some cases. Default is True.
        verbose : bool, optional
            If true, verbose mode is activated: the current simulation time is
            shown as the simulation runs, and the final time when it ends. For
            the messages RocketPy logs, see
            :func:`rocketpy.utilities.enable_logging`. Default is False.
        name : str, optional
            Name of the flight. Default is "Flight".
        equations_of_motion : str, optional
            Type of equations of motion to use. Can be "standard" or
            "solid_propulsion". Default is "standard". Solid propulsion is a
            more restricted set of equations of motion that is only valid for
            solid propulsion rockets. Solid motors are automatically mapped to
            "solid_propulsion".
        ode_solver : str, ``scipy.integrate.OdeSolver``, optional
            Integration method to use to solve the equations of motion ODE.
            Available options are: 'RK23', 'RK45', 'DOP853', 'Radau', 'BDF',
            'LSODA' from ``scipy.integrate.solve_ivp``.
            Default is 'LSODA', which is recommended for most flights.
            A custom ``scipy.integrate.OdeSolver`` can be passed as well.
            For more information on the integration methods, see the scipy
            documentation [1]_.
        simulation_mode : str, optional
            Degrees of freedom used to integrate the trajectory. Either "6DOF"
            (full translational and rotational dynamics) or "3DOF" (point-mass
            translation only). Default is "6DOF".
        custom_events : Event or list[Event], optional
            Event or list of Events to be monitored during flight. See Event
            class for more details. Default is None.

        Returns
        -------
        None

        References
        ----------
        .. [1] https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html
        """
        # Save arguments
        self.env = environment
        self.rocket = rocket
        self.rail_length = rail_length
        if self.rail_length <= 0:
            raise ValueError("Rail length must be a positive value.")
        self.parachutes = self.rocket.parachutes[:]
        self.inclination = inclination
        self.heading = heading
        self.max_time = max_time
        self.max_time_step = max_time_step
        self.min_time_step = min_time_step
        self.rtol = rtol
        self.atol = atol or 6 * [1e-3] + 4 * [1e-6] + 3 * [1e-3]
        self.initial_solution = initial_solution
        self._initial_solution_given = initial_solution is not None
        self.time_overshoot = time_overshoot
        self.terminate_on_apogee = terminate_on_apogee
        self.name = name
        self.equations_of_motion = equations_of_motion
        self.simulation_mode = simulation_mode
        self.ode_solver = ode_solver
        self.verbose = verbose
        # A list of the flight's own: events added during the flight are appended
        # to it, and the list the user passed must not change
        if custom_events is None:
            custom_events = []
        elif not isinstance(custom_events, (list, tuple)):
            custom_events = [custom_events]
        self.custom_events = list(custom_events)

        # Flight initialization
        self.rocket._refresh_aerodynamics()
        self.__init_events()
        self.__init_solution_monitors()
        self.__init_equations_of_motion()
        self.__init_solver_monitors()

        # Simulate flight
        self.rocket.warn_if_unstable()
        self.__simulate()

        # Initialize data exporter object
        self.exports = FlightDataExporter(self)

        # Initialize prints and plots objects
        self.prints = _FlightPrints(self)
        self.plots = _FlightPlots(self)

    def __repr__(self):
        return (
            f"<Flight(rocket= {self.rocket}, "
            f"environment= {self.env}, "
            f"rail_length= {self.rail_length}, "
            f"inclination= {self.inclination}, "
            f"heading = {self.heading},"
            f"name= {self.name})>"
        )

    def __init_events(self):
        """Initialize events and event triggers. The order of the list is the
        order that the events will be called. Core events should be first, then
        sensors, then parachutes, then controllers, then user defined events."""
        self.__init_eventful_objects(self.custom_events)

        self.events = [*build_core_events(self)]

        # Sensor events (position-specific, created when sensors added to rocket)
        for _, event in getattr(self.rocket, "_sensor_events", ()):
            self.events.append(event)

        # Parachute events
        for parachute in self.parachutes:
            parachute._reset_signals()  # reset parachute pressure signals
            self.events.append(parachute.event)

        # Controller events
        self.events.extend(self.controllers)

        # User-defined events are appended last
        self.events.extend(self.custom_events)

        self._overshootable_events = []
        self._non_overshootable_events = []
        for event in self.events:
            # Separate time overshootable and non overshootable events
            if (
                self.time_overshoot
                and event.sampling_rate is not None
                and event.time_overshootable
            ):
                self._overshootable_events.append(event)
            else:
                self._non_overshootable_events.append(event)

            event.reset()  # Reset event state (commands/logs/enabled flag)

        # Sort by canonical order (lower priority runs first)
        self._overshootable_events.sort(key=lambda x: x.priority)
        self._non_overshootable_events.sort(key=lambda x: x.priority)

    def __init_eventful_objects(self, user_events):
        """Initialize the control inputs, controllers and sensors.
        ``user_events`` are the events given to the flight."""
        # Everything with control inputs in this flight
        self._control_owners = self.rocket.controllables
        # The events that share values with the others, by their name in
        # snake_case: what context.outputs reads and writes
        self._output_events = output_events((*self.rocket.controllers, *user_events))
        # The control inputs of this flight: name to value, every one
        # at its default. A new dictionary for every flight, so no
        # flight inherits another's controls and the rocket itself is never
        # changed by flying.
        (
            self._controls,
            self._control_names,
            self._control_limits,
        ) = initial_controls(self._control_owners)
        self.controllers = list(self.rocket.controllers)
        self.sensors = self.rocket.sensors.get_components()
        self.sensors_by_name = self.rocket.sensors_by_name
        for sensor in self.sensors:
            sensor._reset(self.rocket)  # resets noise and measurement list
        # Each sensor position by its key (the sensor's name in snake_case,
        # numbered from 2 at the positions after the first of a sensor added
        # in several positions), with its event: what context.sensors reads,
        # and how the results find the positions
        self._sensors_by_key = sensor_positions(
            getattr(self.rocket, "_sensor_events", ())
        )

    def __init_solution_monitors(self):
        # Initialize solution monitors
        self.out_of_rail_time = 0
        self.out_of_rail_time_index = 0
        self.out_of_rail_state = np.array([0])
        self.tip_off_end_time = 0
        self.tip_off_end_time_index = 0
        self.tip_off_end_state = np.array([0])
        self.apogee_state = np.array([0])
        self.apogee_x = 0
        self.apogee_y = 0
        self.apogee = 0
        self.apogee_time = 0
        self.x_impact = 0
        self.y_impact = 0
        self.z_impact = 0
        self.impact_velocity = 0
        self.impact_state = np.array([0])
        self.parachute_events = []

    def __init_equations_of_motion(self):
        """Initialize equations of motion."""
        # Bind each phase's dynamics (states + equations of motion) to this
        # flight. Each bound object is callable as (t, u), with the flight's
        # control inputs as they are, which is what the ODE solver needs.
        self.u_dot = SOLID_PROPULSION_DYNAMICS.bind(self)
        self.u_dot_generalized = SIX_DOF_DYNAMICS.bind(self)
        self.u_dot_generalized_3dof = THREE_DOF_DYNAMICS.bind(self)
        self.u_dot_parachute = PARACHUTE_DYNAMICS.bind(self)
        self.udot_rail1 = RAIL_DYNAMICS.bind(self)
        self.udot_rail2 = TIP_OFF_DYNAMICS.bind(self)

        # The thrust acts through the nozzle exit, worked out again here in
        # case the thrust eccentricity was set on the rocket directly
        self.rocket.evaluate_nozzle_exit()
        self.rocket.evaluate_nozzle_gyration_tensor()

        # The switches events make during the flight: surface -> [(time, active)]
        self._surface_switches = {}

        normalized_simulation_mode = "".join(self.simulation_mode.split()).upper()
        if normalized_simulation_mode == "3DOF":
            self.simulation_mode = "3DOF"
        elif normalized_simulation_mode == "6DOF":
            self.simulation_mode = "6DOF"
        else:
            raise ValueError(
                f"Invalid simulation_mode: {self.simulation_mode}. "
                "Must be '3DOF' or '6DOF'."
            )

        # Determine if a point-mass model is used.
        is_point_mass = self.rocket._is_point_mass or (
            hasattr(self.rocket, "motor") and self.rocket.motor._is_point_mass
        )
        is_solid_motor = hasattr(self.rocket, "motor") and isinstance(
            self.rocket.motor, SolidMotor
        )
        # Set simulation mode based on model type.
        if is_point_mass:
            if self.simulation_mode != "3DOF":
                warnings.warn(
                    "A point-mass model was detected. Simulation will use '3DOF'.",
                    UserWarning,
                )
            self.simulation_mode = "3DOF"

            if is_solid_motor:
                if self.equations_of_motion != "solid_propulsion":
                    warnings.warn(
                        "A SolidMotor was detected. Simulation will use "
                        "'solid_propulsion'.",
                        UserWarning,
                    )
                self.equations_of_motion = "solid_propulsion"

        # Set the equations of motion based on the final simulation mode.
        if self.simulation_mode in ("3 DOF", "3DOF"):
            self.u_dot_generalized = self.u_dot_generalized_3dof
        elif self.simulation_mode in ("6 DOF", "6DOF"):
            self.u_dot_generalized = (
                self.u_dot
                if self.equations_of_motion == "solid_propulsion"
                else self.u_dot_generalized
            )
        else:
            raise ValueError(
                f"Invalid simulation_mode: {self.simulation_mode}. "
                "Must be '3DOF' or '6DOF'."
            )

    def __init_solver_monitors(self):
        # Initialize solver monitors
        self.function_evaluations = []
        # Initialize solution state
        self.solution = Solution()
        self.__init_flight_state()

        self.t_initial = self.initial_solution[0]
        self.initial_dynamics = self.initial_dynamics.started_from(
            tuple(self.initial_solution[1:])
        )
        self.solution._start_phase(
            self.initial_dynamics,
            start_canonical=tuple(self.initial_solution[1:]),
            t_start=self.t_initial,
            name="initial_phase",  # the same name _FlightPhases gives it
        )
        # The first row: the phase's states seeded from the given initial
        # solution, then the controllables' states, from the flight this one
        # continues when it has them, else from their starting values
        self.solution._append(
            [
                self.t_initial,
                *self.initial_dynamics.initial_state(
                    self.t_initial, self.initial_solution[1:], self._previous_states
                ),
            ]
        )
        self.t, *self.y_sol = self.solution.raw_row(-1)

        self.__set_ode_solver(self.ode_solver)

    def __init_flight_state(self):
        """Initialize flight state variables."""
        # The states of the flight this one continues, by name, for the
        # controllables' states; empty when the flight starts on its own
        self._previous_states = {}
        if self.initial_solution is None:
            # Initialize time and state variables
            self.t_initial = 0
            x_init, y_init, z_init = 0, 0, self.env.elevation
            vx_init, vy_init, vz_init = 0, 0, 0
            w1_init, w2_init, w3_init = 0, 0, 0
            # Initialize attitude
            # Precession / Heading Angle
            self.psi_init = np.radians(-self.heading)
            # Nutation / Attitude Angle
            self.theta_init = np.radians(self.inclination - 90)
            # Spin / Bank Angle
            self.phi_init = 0

            # Consider Rail Buttons position, if there is rail buttons
            try:
                self.phi_init += (
                    self.rocket.rail_buttons[0].component.angular_position_rad
                    if self.rocket._csys == 1
                    else 2 * np.pi
                    - self.rocket.rail_buttons[0].component.angular_position_rad
                )
            except IndexError:
                pass

            # 3-1-3 Euler Angles to Euler Parameters
            e0_init, e1_init, e2_init, e3_init = euler313_to_quaternions(
                self.phi_init, self.theta_init, self.psi_init
            )
            # Store initial conditions
            self.initial_solution = [
                self.t_initial,
                x_init,
                y_init,
                z_init,
                vx_init,
                vy_init,
                vz_init,
                e0_init,
                e1_init,
                e2_init,
                e3_init,
                w1_init,
                w2_init,
                w3_init,
            ]
            # Set initial derivative for rail phase
            self.initial_dynamics = self.udot_rail1
        elif isinstance(self.initial_solution, Flight):
            # Initialize time and state variables based on last solution of
            # previous flight. Its final state is canonicalized in case that
            # flight ended in a phase integrating fewer than the 13 states.
            previous_flight = self.initial_solution
            self.t_initial = previous_flight.solution.raw_row(-1)[0]
            self.initial_solution = previous_flight.solution.canonical_row(-1)
            # The controllables go on from where that flight left them: its
            # last control inputs, for the ones this flight also has and
            # inside this flight's limits, and its last states, which the
            # first phase takes by name
            previous_controls = previous_flight.solution._controls[-1] or {}
            for name, value in previous_controls.items():
                if name in self._controls:
                    self._controls[name] = limited_value(
                        value, self._control_limits[name], name
                    )
            self._previous_states = previous_flight.solution.phases[-1].state_dict(
                previous_flight.solution.raw_row(-1)[1:]
            )
            # Set unused monitors: both rail phases are skipped
            self.__start_off_the_rail()
            # Set initial derivative for 6-DOF flight phase
            self.initial_dynamics = self.u_dot_generalized
        else:
            if len(self.initial_solution) != 14:
                raise ValueError(
                    f"initial_solution must have 14 values, [t, x, y, z, vx, "
                    f"vy, vz, e0, e1, e2, e3, w1, w2, w3], but "
                    f"{len(self.initial_solution)} were given."
                )
            self.t_initial = self.initial_solution[0]
            is_initial_state_out_of_rail = (
                self.initial_solution[1] ** 2
                + self.initial_solution[2] ** 2
                + (self.initial_solution[3] - self.env.elevation) ** 2
                >= self.effective_1rl**2
            )
            if is_initial_state_out_of_rail:
                self.__start_off_the_rail()
                self.initial_dynamics = self.u_dot_generalized
            else:
                self.initial_dynamics = self.udot_rail1

    def __start_off_the_rail(self):
        """Record the starting state as the exit of both rail buttons, for a
        flight that starts off the rail and so skips both rail phases."""
        self.out_of_rail_state = self.initial_solution[1:]
        self.out_of_rail_time = self.initial_solution[0]
        self.out_of_rail_time_index = 0
        self.tip_off_end_state = self.initial_solution[1:]
        self.tip_off_end_time = self.initial_solution[0]
        self.tip_off_end_time_index = 0

    def __set_ode_solver(self, solver):
        """Sets the ODE solver to be used in the simulation.

        Parameters
        ----------
        solver : str, ``scipy.integrate.OdeSolver``
            Integration method to use to solve the equations of motion ODE,
            or a custom ``scipy.integrate.OdeSolver``.
        """
        if isinstance(solver, OdeSolver):
            self._solver = solver
        else:
            try:
                self._solver = ODE_SOLVER_MAP[solver]
            except KeyError as e:
                raise ValueError(
                    f"Invalid ``ode_solver`` input: {solver}. "
                    f"Available options are: {', '.join(ODE_SOLVER_MAP.keys())}"
                ) from e

        self.__is_lsoda = issubclass(self._solver, LSODA)

    def __simulate(self):
        """Simulate the flight trajectory."""
        self.__initialize_flight_phases()

        logger.info("Starting flight simulation of '%s'.", self.name)
        for phase_index, phase in self.flight_phases:
            if phase.name:
                logger.info(
                    "Entering flight phase '%s' at t=%.3f s.",
                    phase.name,
                    phase.t,
                )
            self.__simulate_phase(phase, phase_index)

        self.__finalize_simulation()

    def __initialize_flight_phases(self):
        """Initialize phase container for simulation execution."""
        self.flight_phases = _FlightPhases(
            t_initial=self.t_initial,
            initial_dynamics=self.initial_dynamics,
            max_time=self.max_time,
            verbose=self.verbose,
        )

    def __simulate_phase(self, phase, phase_index):
        """Run one Flight phase across all time nodes."""
        if phase_index > 0:
            # A new phase begins. Seed its raw state from the state that ended
            # the previous phase and open a fresh one in the solution.
            previous_canonical = self.solution.canonical_row(-1)[1:]
            previous = self.solution.phases[-1].state_dict(
                self.solution.raw_row(-1)[1:]
            )
            # A phase that does not integrate every canonical state holds the
            # others at the values it began with
            phase.dynamics = phase.dynamics.started_from(previous_canonical)
            y0 = phase.dynamics.initial_state(phase.t, previous_canonical, previous)
            self.solution._start_phase(
                phase.dynamics,
                start_canonical=tuple(previous_canonical),
                t_start=phase.t,
                name=phase.name,
            )
            self.t = phase.t
            self.y_sol = y0
        else:
            # The solution's first phase was already opened during setup.
            y0 = self.solution.raw_row(-1)[1:]

        phase.solver = self._solver(
            phase.dynamics,
            t0=phase.t,
            y0=y0,
            t_bound=phase.time_bound,
            rtol=self.rtol,
            atol=phase.dynamics.dynamics.select_atol(self.atol),
            max_step=self.max_time_step,
            min_step=self.min_time_step,
        )
        # Store baseline function evaluations
        self.function_evaluations.append(0)

        # Initialize phase time nodes
        self.__setup_phase_time_nodes(phase)
        if phase_index == 0:
            # Every sensor reads once on the pad, as a flight computer has
            # readings before launch, so no event or controller ever finds a
            # sensor without one. The schedule never samples the start itself.
            sensor_events = [
                event for _, event in getattr(self.rocket, "_sensor_events", ())
            ]
            call_events(self, sensor_events, phase, phase_index, 0, phase.t, y0)
        self.__simulate_phase_nodes(phase, phase_index)

    def __setup_phase_time_nodes(self, phase):
        """Set up time nodes for the current phase.

        Parameters
        ----------
        phase : _FlightPhase
            The current flight phase.
        """
        phase.time_nodes = _TimeNodes()

        # Add first time node
        phase.time_nodes.add_node(phase.t, [])

        # Add last time node
        phase.time_nodes.add_node(phase.time_bound, [])

        # Add non-overshootable events as time nodes
        phase.time_nodes.add_event_list(
            self._non_overshootable_events, phase.t, phase.time_bound
        )

        # Add motor burn nodes so that integration always happen during burn.
        # A rocket sitting still on the rail lets the solver's steps grow
        # freely, and one step could go over the whole burn, leaving the
        # rocket on the pad. A step that ends at the time of maximum thrust
        # ends with the rocket being pushed, so the solver refines it.
        motor = self.rocket.motor
        burn_times = [motor.max_thrust_time]
        if motor.burn_start_time > 0:
            burn_times += [motor.burn_start_time, motor.burn_out_time]
        for t_burn in burn_times:
            if phase.t < t_burn < phase.time_bound:
                phase.time_nodes.add_node(t_burn, [])

        # Organize time nodes
        phase.time_nodes.sort()
        phase.time_nodes.merge()

        # Clear first node events if phase is configured to do so
        if phase.clear:
            phase.time_nodes[0].events = []

    def __simulate_phase_nodes(self, phase, phase_index):
        """Run all nodes for a phase until completion."""
        for node_index, node in phase.time_nodes:
            self.__prepare_node_solver(phase, node, node_index)
            self.__evaluate_node_events(phase, phase_index, node, node_index)
            # The node's events may have changed the schedule, so the solver
            # bound is set again before stepping.
            self.__sync_node_solver_bound(phase, node, node_index)
            self.__run_node_solver_loop(phase, phase_index, node_index)

    def __prepare_node_solver(self, phase, node, node_index):
        """Update solver bounds/state before processing a node."""
        next_node = phase.time_nodes[node_index + 1]
        # Determine time bound for this time node
        node.time_bound = next_node.t
        # Update solver time bound and status to run until next node
        phase.solver.t_bound = node.time_bound
        if self.__is_lsoda:
            phase.solver._lsoda_solver._integrator.rwork[0] = phase.solver.t_bound
            phase.solver._lsoda_solver._integrator.call_args[4] = (
                phase.solver._lsoda_solver._integrator.rwork
            )
        phase.solver.status = "running"

    def __evaluate_node_events(self, phase, phase_index, node, node_index):
        """Check the events scheduled at a node."""
        call_events(
            flight=self,
            events=node.events,
            phase=phase,
            phase_index=phase_index,
            node_index=node_index,
            time=node.t,
            state=self.y_sol,
        )

    def __sync_node_solver_bound(self, phase, node, node_index):
        """Re-synchronize solver t_bound after node events modified the schedule."""
        next_node = phase.time_nodes[node_index + 1]
        node.time_bound = next_node.t
        phase.solver.t_bound = node.time_bound
        if self.__is_lsoda:
            phase.solver._lsoda_solver._integrator.rwork[0] = phase.solver.t_bound
            phase.solver._lsoda_solver._integrator.call_args[4] = (
                phase.solver._lsoda_solver._integrator.rwork
            )

    def __run_node_solver_loop(self, phase, phase_index, node_index):
        """Advance solver for node interval while it remains running."""
        while phase.solver.status == "running":
            self.__execute_solver_step(phase)
            self.__process_events(phase, phase_index, node_index)
            self.__store_row_controls()

    def __execute_solver_step(self, phase):
        """Execute one solver step and update simulation history."""
        # What each event run in this step found (controls and memory), so a
        # rollback inside it can undo what was done after the time it goes
        # back to, by time and event, in the order they ran. Filled by
        # event_execution.save_for_rollback
        self._step_log = {}
        # What the flight's schedule was before each event that changed it in
        # this step, in the order they ran. Filled by
        # event_execution.save_schedule
        self._schedule_log = []
        # Execute solver step, log solution and function evaluations
        phase.solver.step()
        self.solution._append([phase.solver.t, *phase.solver.y])
        self.function_evaluations.append(phase.solver.nfev)

        # Update time and state
        self.t = phase.solver.t
        self.y_sol = phase.solver.y
        logger.debug("Current simulation time: %.4f s", self.t)
        # Live single-line progress readout (overwritten in place via carriage
        # return). This is a console UX nicety, kept separate from logging.
        if self.verbose:
            print(f"Current Simulation Time: {self.t:3.4f} s", end="\r")

    def __process_events(self, phase, phase_index, node_index):
        # 1. The sampling times the step went past, which may cut it
        time, state, rolled_back = self.__process_overshootable_nodes(
            phase, phase_index, node_index
        )

        # 2. The events checked at every step, in order of priority, at the
        # step's end or where it was cut
        events_to_evaluate = sorted(
            phase.time_nodes.continuous_events, key=lambda event: event.priority
        )
        call_events(
            flight=self,
            events=events_to_evaluate,
            phase=phase,
            phase_index=phase_index,
            node_index=node_index,
            time=time,
            state=state,
        )

        # 3. After a rollback, or an event that happened at an exact time
        # inside the step and changed the trajectory, the solver stands past
        # the flight, so it is rebuilt from the flight's state unless the
        # node is over. An event that moved the phase's end without changing
        # the trajectory (a new phase after a lag) only moves the solver's
        # bound.
        next_node_time = phase.time_nodes[node_index + 1].t
        if (rolled_back or self.t < phase.solver.t) and self.t < next_node_time:
            self.__restart_phase_solver(phase, node_index)
        elif phase.solver.status == "running" and (
            phase.solver.t_bound != next_node_time
        ):
            self.__sync_node_solver_bound(
                phase, phase.time_nodes[node_index], node_index
            )

    def __process_overshootable_nodes(self, phase, phase_index, node_index):
        """Run the events of the sampling times the solver step went past, in
        time order, and cut the step at the first one whose commands change the
        trajectory. Returns the time and raw state the step now ends at, and
        whether it was cut."""
        # Construct nodes considering all events discrete call times
        overshootable_nodes = self.__build_overshootable_nodes()

        if not any(node.events for node in overshootable_nodes.list):
            return self.t, self.y_sol, False  # Nothing scheduled in this step

        # Evaluate common kwargs parameters for event triggers.
        event_kwargs = build_event_kwargs(self, self.t, self.y_sol, phase)

        interpolator = phase.solver.dense_output()
        for overshootable_node in overshootable_nodes.list:
            if not overshootable_node.events:
                continue
            interpolated_state = interpolator(overshootable_node.t)
            interpolated_time = overshootable_node.t

            event_kwargs = refresh_event_kwargs(
                event_kwargs=event_kwargs,
                interpolated_time=interpolated_time,
                interpolated_state=interpolated_state,
            )
            if (
                out_of_rail_trigger(self, event_kwargs)
                or tip_off_end_trigger(self, event_kwargs)
                or impact_trigger(event_kwargs)
            ):
                continue  # past a rail exit or the impact, where the step is cut

            # Check events for current node
            rolled_back = False
            for event in overshootable_node.events:
                rolled_back = process_overshootable_event(
                    flight=self,
                    event=event,
                    event_kwargs=event_kwargs,
                    phase=phase,
                    phase_index=phase_index,
                    node_index=node_index,
                    rolled_back=rolled_back,
                )

            if rolled_back:
                return interpolated_time, interpolated_state, True

        return self.t, self.y_sol, False

    def __restart_phase_solver(self, phase, node_index):
        """Rebuild the phase's solver from the flight's current time and state.

        Used when the state the solver holds is no longer the flight's, after
        a rollback. The phase, its equations and its node schedule are kept,
        so the solver simply runs on to the next node.
        """
        phase.solver = self._solver(
            phase.dynamics,
            t0=self.t,
            y0=self.y_sol,
            t_bound=phase.time_nodes[node_index + 1].t,
            rtol=self.rtol,
            atol=phase.dynamics.dynamics.select_atol(self.atol),
            max_step=self.max_time_step,
            min_step=self.min_time_step,
        )

        # Align function-evaluation tracking with a fresh solver lifecycle.
        self.function_evaluations.append(0)

        # Ensure the solver is marked running so the node loop continues.
        phase.solver.status = "running"

    def __build_overshootable_nodes(self):
        """Build the overshootable node list for the current solver step."""
        step_start = self.solution.raw_row(-2)[0]
        overshootable_nodes = _TimeNodes()
        overshootable_nodes.add_event_list(
            self._overshootable_events,
            step_start,
            self.t,
        )

        overshootable_nodes.sort()
        overshootable_nodes.merge()

        # Drop a node sitting exactly on the step's start: it belongs to the
        # previous step, which already checked it.
        if overshootable_nodes and overshootable_nodes[0].t == step_start:
            del overshootable_nodes.list[0]

        return overshootable_nodes

    def __store_row_controls(self):
        """Store a copy of the control inputs with every row that has none.

        Called once per solver step, after the step's events are handled, so
        a row carries what its events wrote. The rows without controls are the
        ones written since the last call: normally just the step's own row,
        plus the flight's first row on the first call. A row an event inserts
        at its exact time gets its controls when it is inserted.
        """
        controls = self.solution._controls
        index = len(controls) - 1
        if index < 0 or controls[index] is not None:
            return
        stored = dict(self._controls)
        while index >= 0 and controls[index] is None:
            self.solution._set_controls(index, stored)
            index -= 1

    def __finalize_simulation(self):
        """Finalize and cache simulation outputs."""
        self.t_final = self.t
        # Copied, since the events are reset if the rocket flies again
        self._records = self.records
        self._event_outputs = self.event_outputs
        if self.verbose:
            print(f"\n>>> Simulation Completed at Time: {self.t:3.4f} s")
        logger.info("Simulation completed at time: %.4f s", self.t)

    @deprecated(
        reason="Flight.get_solution_at_time is deprecated",
        version="v1.16",
        alternative="flight.solution.at(t)",
    )
    def get_solution_at_time(self, t, atol=1e-3):
        """Returns the solution state vector at a given time. If the time is
        not found in the solution, the closest time is used and a warning is
        raised.

        Parameters
        ----------
        t : float
            Time in seconds.
        atol : float, optional
            Absolute tolerance for time comparison. Default is 1e-3. If the
            difference between the time and the closest time in the solution
            is greater than this value, a warning is raised.

        Returns
        -------
        solution : np.array
            Solution state at time t. The array follows the format of the
            solution array, with the first column being time like this:
            [t, x, y, z, vx, vy, vz, e0, e1, e2, e3, omega1, omega2, omega3].

        """
        time_index = find_closest(self.time, t)
        if abs(self.time[time_index] - t) > atol:
            warnings.warn(
                f"Time {t} not found in solution. Closest time is "
                f"{self.time[time_index]}. Using closest time.",
                UserWarning,
            )
        return self.solution.canonical_array[time_index, :].copy()

    @cached_property
    def effective_1rl(self):
        """Original rail length minus the distance measured from nozzle exit
        to the upper rail button. It assumes the nozzle to be aligned with
        the beginning of the rail."""
        nozzle = self.rocket.nozzle_position
        try:
            rail_buttons = self.rocket.rail_buttons[0]
            upper_r_button = (
                rail_buttons.component.buttons_distance * self.rocket._csys
                + rail_buttons.position.z
            )
        except IndexError:  # No rail buttons defined
            upper_r_button = nozzle
        effective_1rl = self.rail_length - abs(nozzle - upper_r_button)
        return effective_1rl

    @cached_property
    def effective_2rl(self):
        """Original rail length minus the distance measured from nozzle exit
        to the lower rail button. It assumes the nozzle to be aligned with
        the beginning of the rail."""
        nozzle = self.rocket.nozzle_position
        try:
            rail_buttons = self.rocket.rail_buttons[0]
            lower_r_button = rail_buttons.position.z
        except IndexError:  # No rail buttons defined
            lower_r_button = nozzle
        effective_2rl = self.rail_length - abs(nozzle - lower_r_button)
        return effective_2rl

    @cached_property
    def frontal_surface_wind(self):
        """Frontal wind velocity at the surface level. The frontal wind is
        defined as the wind blowing in the direction of the rocket's heading.

        Returns
        -------
        float
            Wind velocity in the frontal direction at the surface level.
        """
        wind_u = self.env.wind_velocity_x.get_value_opt(self.env.elevation)
        wind_v = self.env.wind_velocity_y.get_value_opt(self.env.elevation)
        heading_rad = self.heading * np.pi / 180
        return wind_u * np.sin(heading_rad) + wind_v * np.cos(heading_rad)

    @cached_property
    def lateral_surface_wind(self):
        """Lateral wind velocity at the surface level. The lateral wind is
        defined as the wind blowing perpendicular to the rocket's heading.

        Returns
        -------
        float
            Wind velocity in the lateral direction at the surface level.
        """
        wind_u = self.env.wind_velocity_x.get_value_opt(self.env.elevation)
        wind_v = self.env.wind_velocity_y.get_value_opt(self.env.elevation)
        heading_rad = self.heading * np.pi / 180

        return -wind_u * np.cos(heading_rad) + wind_v * np.sin(heading_rad)

    @cached_property
    @deprecated(
        reason="Flight.solution_array is deprecated",
        version="v1.16",
        alternative="flight.solution['name'] for a single variable, or "
        "flight.solution.canonical_array for the full 14-column table",
    )
    def solution_array(self):
        """Returns solution array of the rocket flight."""
        return np.array(self.solution)

    @property
    def function_evaluations_per_time_step(self):
        """Get the number of function evaluations per time step. This method
        calculates the difference between consecutive function evaluations
        during numerical integration and returns it as a list.

        Returns
        -------
        list
            The list of differences in function evaluations per time step.
        """
        return np.diff(self.function_evaluations).tolist()

    @cached_property
    def time(self):
        """Returns time array from solution."""
        return self.solution.time

    @cached_property
    def time_steps(self):
        """Returns time step array."""
        return np.diff(self.time)

    # Process first type of outputs - state vector
    # Transform solution array into Functions
    @funcify_method("Time (s)", "X (m)", "spline", "constant")
    def x(self):
        """Rocket x position relative to the launch pad as a Function of
        time."""
        return self.solution["x"]

    @funcify_method("Time (s)", "Y (m)", "spline", "constant")
    def y(self):
        """Rocket y position relative to the launch pad as a Function of
        time."""
        return self.solution["y"]

    @funcify_method("Time (s)", "Z (m)", "spline", "constant")
    def z(self):
        """Rocket z position relative to the launch pad as a Function of
        time."""
        return self.solution["z"]

    @funcify_method("Time (s)", "Altitude AGL (m)", "spline", "constant")
    def altitude(self):
        """Rocket altitude above ground level as a Function of time. Ground
        level is defined by the environment elevation."""
        return self.z - self.env.elevation

    @funcify_method("Time (s)", "Vx (m/s)", "spline", "zero")
    def vx(self):
        """Velocity of the rocket's center of dry mass in the X (East) direction
        of the inertial frame as a function of time."""
        return self.solution["vx"]

    @funcify_method("Time (s)", "Vy (m/s)", "spline", "zero")
    def vy(self):
        """Velocity of the rocket's center of dry mass in the Y (North)
        direction of the inertial frame as a function of time."""
        return self.solution["vy"]

    @funcify_method("Time (s)", "Vz (m/s)", "spline", "zero")
    def vz(self):
        """Velocity of the rocket's center of dry mass in the Z (Up) direction of
        the inertial frame as a function of time."""
        return self.solution["vz"]

    @funcify_method("Time (s)", "e0", "spline", "constant")
    def e0(self):
        """Rocket quaternion e0 as a Function of time."""
        return self.solution["e0"]

    @funcify_method("Time (s)", "e1", "spline", "constant")
    def e1(self):
        """Rocket quaternion e1 as a Function of time."""
        return self.solution["e1"]

    @funcify_method("Time (s)", "e2", "spline", "constant")
    def e2(self):
        """Rocket quaternion e2 as a Function of time."""
        return self.solution["e2"]

    @funcify_method("Time (s)", "e3", "spline", "constant")
    def e3(self):
        """Rocket quaternion e3 as a Function of time."""
        return self.solution["e3"]

    @funcify_method("Time (s)", "ω1 (rad/s)", "spline", "zero")
    def w1(self):
        """Angular velocity of the rocket in the x direction of the rocket's
        body frame as a function of time, in rad/s. Sometimes referred to as
        pitch rate (q)."""
        return self.solution["w1"]

    @funcify_method("Time (s)", "ω2 (rad/s)", "spline", "zero")
    def w2(self):
        """Angular velocity of the rocket in the y direction of the rocket's
        body frame as a function of time, in rad/s. Sometimes referred to as
        yaw rate (r)."""
        return self.solution["w2"]

    @funcify_method("Time (s)", "ω3 (rad/s)", "spline", "zero")
    def w3(self):
        """Angular velocity of the rocket in the z direction of the rocket's
        body frame as a function of time, in rad/s. Sometimes referred to as
        roll rate (p)."""
        return self.solution["w3"]

    # Process second type of outputs - accelerations components
    @funcify_method("Time (s)", "Ax (m/s²)", "spline", "zero")
    def ax(self):
        """Acceleration of the rocket's center of dry mass along the X (East)
        axis in the inertial frame as a function of time."""
        return self.solution.ax

    @funcify_method("Time (s)", "Ay (m/s²)", "spline", "zero")
    def ay(self):
        """Acceleration of the rocket's center of dry mass along the Y (North)
        axis in the inertial frame as a function of time."""
        return self.solution.ay

    @funcify_method("Time (s)", "Az (m/s²)", "spline", "zero")
    def az(self):
        """Acceleration of the rocket's center of dry mass along the Z (Up)
        axis in the inertial frame as a function of time."""
        return self.solution.az

    @funcify_method("Time (s)", "α1 (rad/s²)", "spline", "zero")
    def alpha1(self):
        """Angular acceleration of the rocket in the x direction of the rocket's
        body frame as a function of time, in rad/s. Sometimes referred to as
        pitch acceleration."""
        return self.solution.alpha1

    @funcify_method("Time (s)", "α2 (rad/s²)", "spline", "zero")
    def alpha2(self):
        """Angular acceleration of the rocket in the y direction of the rocket's
        body frame as a function of time, in rad/s. Sometimes referred to as
        yaw acceleration."""
        return self.solution.alpha2

    @funcify_method("Time (s)", "α3 (rad/s²)", "spline", "zero")
    def alpha3(self):
        """Angular acceleration of the rocket in the z direction of the rocket's
        body frame as a function of time, in rad/s. Sometimes referred to as
        roll acceleration."""
        return self.solution.alpha3

    # Process third type of outputs - Temporary values
    @funcify_method("Time (s)", "R1 (N)", "spline", "zero")
    def R1(self):
        """Aerodynamic force acting along the x-axis of the rocket's body frame
        as a function of time. Expressed in Newtons (N)."""
        return self.solution.R1

    @funcify_method("Time (s)", "R2 (N)", "spline", "zero")
    def R2(self):
        """Aerodynamic force acting along the y-axis of the rocket's body frame
        as a function of time. Expressed in Newtons (N)."""
        return self.solution.R2

    @funcify_method("Time (s)", "R3 (N)", "spline", "zero")
    def R3(self):
        """Aerodynamic force acting along the z-axis of the rocket's body frame
        as a function of time. Expressed in Newtons (N)."""
        return self.solution.R3

    @funcify_method("Time (s)", "M1 (Nm)", "linear", "zero")
    def M1(self):
        """Aerodynamic moment acting along the x-axis of the rocket's body
        frame as a function of time. Expressed in Newton-metres (N·m)."""
        return self.solution.M1

    @funcify_method("Time (s)", "M2 (Nm)", "linear", "zero")
    def M2(self):
        """Aerodynamic moment acting along the y-axis of the rocket's body
        frame as a function of time. Expressed in Newton-metres (N·m)."""
        return self.solution.M2

    @funcify_method("Time (s)", "M3 (Nm)", "linear", "zero")
    def M3(self):
        """Aerodynamic moment acting along the z-axis of the rocket's body
        frame as a function of time. Expressed in Newton-metres (N·m)."""
        return self.solution.M3

    @funcify_method("Time (s)", "Net Thrust (N)", "linear", "zero")
    def net_thrust(self):
        """Net thrust of the rocket as a Function of time. This is the
        actual thrust force experienced by the rocket. It may be corrected
        with the atmospheric pressure if a reference pressure is defined."""
        return self.solution.net_thrust

    @funcify_method("Time (s)", "Pressure (Pa)", "spline", "constant")
    def pressure(self):
        """Air pressure felt by the rocket as a Function of time."""
        return [(t, self.env.pressure.get_value_opt(z)) for t, z in self.z]

    @funcify_method("Time (s)", "Density (kg/m³)", "spline", "constant")
    def density(self):
        """Air density felt by the rocket as a Function of time."""
        return [(t, self.env.density.get_value_opt(z)) for t, z in self.z]

    @funcify_method("Time (s)", "Dynamic Viscosity (Pa s)", "spline", "constant")
    def dynamic_viscosity(self):
        """Air dynamic viscosity felt by the rocket as a Function of
        time."""
        return [(t, self.env.dynamic_viscosity.get_value_opt(z)) for t, z in self.z]

    @funcify_method("Time (s)", "Speed of Sound (m/s)", "spline", "constant")
    def speed_of_sound(self):
        """Speed of sound in the air felt by the rocket as a Function of time."""
        return [(t, self.env.speed_of_sound.get_value_opt(z)) for t, z in self.z]

    @funcify_method("Time (s)", "Wind Velocity X (East) (m/s)", "spline", "constant")
    def wind_velocity_x(self):
        """Wind velocity in the X direction (east) as a Function of time."""
        return [(t, self.env.wind_velocity_x.get_value_opt(z)) for t, z in self.z]

    @funcify_method("Time (s)", "Wind Velocity Y (North) (m/s)", "spline", "constant")
    def wind_velocity_y(self):
        """Wind velocity in the Y direction (north) as a Function of time."""
        return [(t, self.env.wind_velocity_y.get_value_opt(z)) for t, z in self.z]

    # Process fourth type of outputs - the controls, the controllables' states,
    # the sensor readings and the events' records, as the flight kept them
    @cached_property
    def controls(self):
        """The control inputs over the flight, by controllable, as Functions
        of time.

        A controllable is found by its name as given, or by that name in
        snake_case as an attribute, as a controller writes it in
        ``context.controls``:

        .. code-block:: python

            flight.controls["Air Brakes"].deployment_level(5.0)
            flight.controls.air_brakes.deployment_level(5.0)

        both give the deployment level in force at 5 s. A control written by
        sampled controllers holds its value until it was written again; one a
        continuous controller's law wrote is known at every stored row and
        interpolated between them. The raw numbers are
        ``flight.solution.controls``. Looping over it gives the names of the
        controllables. Empty for a flight without controls.

        Returns
        -------
        dict
            Controllable name to its control inputs.
        """
        owners = {
            snake_case_key(owner.name): owner.name for owner in self._control_owners
        }
        data = {}
        for name in self.solution.control_names:
            key, _, control = name.partition(".")
            owner = owners.get(key, key)
            label = f"{owner} {control}"
            history, by_law = self.solution._control_history(name)
            if by_law:
                function = Function(history, "Time (s)", label, "linear", "constant")
            else:
                function = history_function(history, label)
            data.setdefault(owner, {})[control] = function
        return _ResultsDict(data)

    @cached_property
    def state_history(self):
        """The states of the rocket's controllables over the flight, by
        controllable: the angle a lagging fin reached, the integral of a
        continuous controller.

        A controllable is found by its name as given, or by that name in
        snake_case as an attribute, the two being the same, and each of its
        states is a :class:`rocketpy.Function` of time:

        .. code-block:: python

            flight.state_history["Canards"].a1(2.0)
            flight.state_history.canards.a1.plot()
            flight.state_history.roll_pi.integral

        Looping over it gives the names of the controllables with states.
        Empty for a rocket whose controllables have none.

        Returns
        -------
        dict
            Controllable name to its states, by state name.
        """
        data = {}
        rocket = self.rocket
        for controllable in (
            *rocket._parts_with_states,
            *rocket._continuous_controllers,
        ):
            if controllable.states:
                data[controllable.name] = {
                    state: Function(
                        self.solution[name],
                        "Time (s)",
                        f"{controllable.name} {state}",
                        "linear",
                        "constant",
                    )
                    for state, name in zip(
                        controllable.states, controllable._state_names()
                    )
                }
        return _ResultsDict(data)

    @property
    def records(self):
        """What the events of the flight recorded with ``context.record``,
        by event, exactly as recorded.

        An event, such as a controller, is found by its name as given, or by
        that name in snake_case as an attribute, the two being the same:

        .. code-block:: python

            flight.records["Roll Damper"].error
            flight.records.roll_damper.error

        Each record is the list of ``(time, value)`` pairs the event stored,
        with ``value`` the object it passed to ``context.record``: a number, a
        vector, a text, a dictionary. Events with the same name are numbered
        from 2 in the order they were given to the flight (``"Event"``,
        ``"Event 2"``). Looping over it gives the names of the events that
        recorded something.

        Returns
        -------
        dict
            Event name to its records, each record name to its list of
            ``(time, value)`` pairs.
        """
        # A flight that ended, or was loaded from a file, keeps its records;
        # one still flying reads them off its events, where they are growing
        kept = getattr(self, "_records", None)
        if kept is not None:
            return kept
        events = list(getattr(self, "events", ()))
        names = unique_names([event.name for event in events])
        return _ResultsDict(
            {
                name: {
                    record: list(values) for record, values in event._records.items()
                }
                for name, event in zip(names, events)
                if event._records
            }
        )

    @property
    def event_outputs(self):
        """What the events of the flight wrote to their outputs, by event.

        An output is a value an event shares with the other events through
        ``context.outputs``. An event, such as a controller, is found by its
        name as given, or by that name in snake_case as an attribute, the two
        being the same:

        .. code-block:: python

            flight.event_outputs["Guidance"].pitch_setpoint
            flight.event_outputs.guidance.pitch_setpoint

        Each output is the list of ``(time, value)`` pairs the event wrote,
        with the value as it was when written: a number, a vector, a text, a
        dictionary. Looping over it gives the names of the events that wrote
        an output.

        Returns
        -------
        dict
            Event name to its outputs, each output name to its list of
            ``(time, value)`` pairs.
        """
        # As for the records: kept once the flight ended or was loaded
        kept = getattr(self, "_event_outputs", None)
        if kept is not None:
            return kept
        return _ResultsDict(
            {
                event.name: {
                    name: list(points) for name, points in event._output_history.items()
                }
                for event in getattr(self, "_output_events", {}).values()
                if event._output_history
            }
        )

    @cached_property
    def sensor_history(self):
        """What the sensors of the flight read, by sensor, as Functions of time.

        A sensor is found by its name as given, or by that name in snake_case
        as an attribute, the two being the same, as an event function reads
        it in ``context.sensors``. Each channel holds each reading until the
        next one, which is what a flight computer reading the sensor sees:

        .. code-block:: python

            flight.sensor_history["Barometer"].pressure(5.0)
            flight.sensor_history.barometer.pressure(5.0)

        both give the last pressure read at or before 5 s, with its noise and
        resolution. A sensor added in several positions is numbered from 2 at
        the positions after the first: ``"Accelerometer"``,
        ``"Accelerometer 2"``. The readings themselves are
        ``flight.solution.sensors``. Looping over it gives the names.

        Returns
        -------
        dict
            Sensor name to its channels. Empty for a flight without
            sensors.
        """
        return _ResultsDict(
            {
                name: {
                    channel: history_function(points, f"{name} {channel}")
                    for channel, points in channels.items()
                }
                for name, channels in self.solution._sensors.items()
            }
        )

    # Process fifth type of output - values calculated from previous outputs
    # Frame conversions
    @cached_property
    def _stacked_velocity_body_frame(self):
        """Stacked velocity array at the center of dry mass in the body frame
        at each time step."""
        Kt = self.direction_cosine_matrixes
        v = np.array(
            [
                self.vx.y_array,
                self.vy.y_array,
                self.vz.y_array,
            ]
        ).transpose()
        stacked_velocity_body_frame = np.squeeze(np.matmul(Kt, v[:, :, np.newaxis]))
        return stacked_velocity_body_frame

    @funcify_method("Time (s)", "Vx Body Frame (m/s)", "spline", "zero")
    def vx_body_frame(self):
        """Velocity of the rocket's center of dry mass along the x axis of the
        body frame as a function of time."""
        return np.array(
            [self.time, self._stacked_velocity_body_frame[:, 0]]
        ).transpose()

    @funcify_method("Time (s)", "Vy Body Frame (m/s)", "spline", "zero")
    def vy_body_frame(self):
        """Velocity of the rocket's center of dry mass along the y axis of the
        body frame as a function of time."""
        return np.array(
            [self.time, self._stacked_velocity_body_frame[:, 1]]
        ).transpose()

    @funcify_method("Time (s)", "Vz Body Frame (m/s)", "spline", "zero")
    def vz_body_frame(self):
        """Velocity of the rocket's center of dry mass along the z axis of the
        body frame as a function of time."""
        return np.array(
            [self.time, self._stacked_velocity_body_frame[:, 2]]
        ).transpose()

    @cached_property
    def _stacked_acceleration_body_frame(self):
        """Stacked acceleration array at the center of dry mass in the body
        frame at each time step."""
        Kt = self.direction_cosine_matrixes
        a = np.array(
            [
                self.ax.y_array,
                self.ay.y_array,
                self.az.y_array,
            ]
        ).transpose()
        stacked_acceleration_body_frame = np.squeeze(np.matmul(Kt, a[:, :, np.newaxis]))
        return stacked_acceleration_body_frame

    @funcify_method("Time (s)", "Ax Body Frame (m/s²)", "spline", "zero")
    def ax_body_frame(self):
        """Acceleration of the rocket's center of dry mass along the x axis of the
        body frame as a function of time."""
        return np.array(
            [self.time, self._stacked_acceleration_body_frame[:, 0]]
        ).transpose()

    @funcify_method("Time (s)", "Ay Body Frame (m/s²)", "spline", "zero")
    def ay_body_frame(self):
        """Acceleration of the rocket's center of dry mass along the y axis of the
        body frame as a function of time."""
        return np.array(
            [self.time, self._stacked_acceleration_body_frame[:, 1]]
        ).transpose()

    @funcify_method("Time (s)", "Az Body Frame (m/s²)", "spline", "zero")
    def az_body_frame(self):
        """Acceleration of the rocket's center of dry mass along the z axis of the
        body frame as a function of time."""
        return np.array(
            [self.time, self._stacked_acceleration_body_frame[:, 2]]
        ).transpose()

    # Kinematics functions and values
    # Velocity Magnitude
    @funcify_method("Time (s)", "Speed - Velocity Magnitude (m/s)")
    def speed(self):
        """Rocket speed, or velocity magnitude, as a Function of time."""
        return (self.vx**2 + self.vy**2 + self.vz**2) ** 0.5

    @property
    def out_of_rail_velocity(self):
        """Velocity of the rocket when the upper rail button leaves the rail,
        in m/s. The rocket is fully off the rail at :attr:`tip_off_end_time`.
        """
        return self.speed.get_value_opt(self.out_of_rail_time)

    @property
    def tip_off_end_velocity(self):
        """Velocity at which the lower rail button leaves the launch rail,
        ending the tip-off phase, in m/s. Equal to :attr:`out_of_rail_velocity`
        when the tip-off phase does not run.
        """
        return self.speed.get_value_opt(self.tip_off_end_time)

    @property
    def tip_off_duration(self):
        """Duration of the tip-off window, i.e. the time the rocket spends
        pivoting about the lower rail button between the upper button leaving
        the rail and the lower button leaving it, in seconds. Zero when the
        tip-off phase does not run, or when the lower button never leaves the
        rail because the flight ends first.
        """
        return max(self.tip_off_end_time - self.out_of_rail_time, 0.0)

    @cached_property
    def max_speed_time(self):
        """Time at which the rocket reaches its maximum speed."""
        max_speed_time_index = np.argmax(self.speed.get_source()[:, 1])
        return self.speed[max_speed_time_index, 0]

    @cached_property
    def max_speed(self):
        """Maximum speed reached by the rocket."""
        return self.speed.get_value_opt(self.max_speed_time)

    # Accelerations
    @funcify_method("Time (s)", "acceleration Magnitude (m/s²)")
    def acceleration(self):
        """Rocket acceleration magnitude as a Function of time."""
        return (self.ax**2 + self.ay**2 + self.az**2) ** 0.5

    @funcify_method("Time (s)", "Axial Acceleration (m/s²)", "spline", "zero")
    def axial_acceleration(self):
        """Axial acceleration magnitude as a Function of time."""
        return (
            self.ax * self.attitude_vector_x
            + self.ay * self.attitude_vector_y
            + self.az * self.attitude_vector_z
        )

    @cached_property
    def max_acceleration_power_on_time(self):
        """Time at which the rocket reaches its maximum acceleration during
        motor burn."""
        burn_out_time_index = find_closest(
            self.acceleration.source[:, 0], self.rocket.motor.burn_out_time
        )
        if burn_out_time_index == 0:
            return 0  # the burn out time is before the first time step

        max_acceleration_time_index = np.argmax(
            self.acceleration[:burn_out_time_index, 1]
        )
        return self.acceleration[max_acceleration_time_index, 0]

    @cached_property
    def max_acceleration_power_on(self):
        """Maximum acceleration reached by the rocket during motor burn."""
        return self.acceleration.get_value_opt(self.max_acceleration_power_on_time)

    @cached_property
    def max_acceleration_power_off_time(self):
        """Time at which the rocket reaches its maximum acceleration after
        motor burn."""
        burn_out_time_index = find_closest(
            self.acceleration.source[:, 0], self.rocket.motor.burn_out_time
        )
        max_acceleration_time_index = np.argmax(
            self.acceleration[burn_out_time_index:, 1]
        )
        return self.acceleration[burn_out_time_index + max_acceleration_time_index, 0]

    @cached_property
    def max_acceleration_power_off(self):
        """Maximum acceleration reached by the rocket after motor burn."""
        return self.acceleration.get_value_opt(self.max_acceleration_power_off_time)

    @cached_property
    def max_acceleration_time(self):
        """Time at which the rocket reaches its maximum acceleration."""
        max_acceleration_time_index = np.argmax(self.acceleration[:, 1])
        return self.acceleration[max_acceleration_time_index, 0]

    @cached_property
    def max_acceleration(self):
        """Maximum acceleration reached by the rocket."""
        max_acceleration_time_index = np.argmax(self.acceleration[:, 1])
        return self.acceleration[max_acceleration_time_index, 1]

    @funcify_method("Time (s)", "Horizontal Speed (m/s)")
    def horizontal_speed(self):
        """Rocket horizontal speed as a Function of time."""
        return (self.vx**2 + self.vy**2) ** 0.5

    # Path Angle
    @funcify_method("Time (s)", "Path Angle (°)", "spline", "constant")
    def path_angle(self):
        """Rocket path angle as a Function of time."""
        path_angle = (180 / np.pi) * np.arctan2(
            self.vz[:, 1], self.horizontal_speed[:, 1]
        )
        return np.column_stack([self.time, path_angle])

    # Attitude Angle
    @funcify_method("Time (s)", "Attitude Vector X Component")
    def attitude_vector_x(self):
        """Rocket attitude vector X component as a Function of time.
        Same as row 1, column 3 of the rotation matrix that defines
        the conversion from the body frame to the inertial frame
        at each time step."""
        return 2 * (self.e1 * self.e3 + self.e0 * self.e2)  # a13

    @funcify_method("Time (s)", "Attitude Vector Y Component")
    def attitude_vector_y(self):
        """Rocket attitude vector Y component as a Function of time.
        Same as row 2, column 3 of the rotation matrix that defines
        the conversion from the body frame to the inertial frame
        at each time step."""
        return 2 * (self.e2 * self.e3 - self.e0 * self.e1)  # a23

    @funcify_method("Time (s)", "Attitude Vector Z Component")
    def attitude_vector_z(self):
        """Rocket attitude vector Z component as a Function of time.
        Same as row 3, column 3 of the rotation matrix that defines
        the conversion from the body frame to the inertial frame
        at each time step."""
        return 1 - 2 * (self.e1**2 + self.e2**2)  # a33

    @funcify_method("Time (s)", "Attitude Angle (°)")
    def attitude_angle(self):
        """Rocket attitude angle as a Function of time."""
        horizontal_attitude_proj = (
            self.attitude_vector_x**2 + self.attitude_vector_y**2
        ) ** 0.5
        attitude_angle = (180 / np.pi) * np.arctan2(
            self.attitude_vector_z[:, 1], horizontal_attitude_proj[:, 1]
        )
        return np.column_stack([self.time, attitude_angle])

    # Lateral Attitude Angle
    @funcify_method("Time (s)", "Lateral Attitude Angle (°)")
    def lateral_attitude_angle(self):
        """Rocket lateral attitude angle as a Function of time."""
        lateral_vector_angle = (np.pi / 180) * (self.heading - 90)
        lateral_vector_x = np.sin(lateral_vector_angle)
        lateral_vector_y = np.cos(lateral_vector_angle)
        attitude_lateral_proj = (
            lateral_vector_x * self.attitude_vector_x[:, 1]
            + lateral_vector_y * self.attitude_vector_y[:, 1]
        )
        attitude_lateral_proj_x = attitude_lateral_proj * lateral_vector_x
        attitude_lateral_proj_y = attitude_lateral_proj * lateral_vector_y
        attitude_lateral_plane_proj_x = (
            self.attitude_vector_x[:, 1] - attitude_lateral_proj_x
        )
        attitude_lateral_plane_proj_y = (
            self.attitude_vector_y[:, 1] - attitude_lateral_proj_y
        )
        attitude_lateral_plane_proj_z = self.attitude_vector_z[:, 1]
        attitude_lateral_plane_proj = (
            attitude_lateral_plane_proj_x**2
            + attitude_lateral_plane_proj_y**2
            + attitude_lateral_plane_proj_z**2
        ) ** 0.5
        lateral_attitude_angle = (180 / np.pi) * np.arctan2(
            attitude_lateral_proj, attitude_lateral_plane_proj
        )
        lateral_attitude_angle = np.column_stack([self.time, lateral_attitude_angle])
        return lateral_attitude_angle

    # Euler Angles
    @funcify_method("Time (s)", "Precession Angle - ψ (°)", "spline", "constant")
    def psi(self):
        """Precession angle as a Function of time."""
        psi = quaternions_to_precession(
            self.e0.y_array, self.e1.y_array, self.e2.y_array, self.e3.y_array
        )
        return np.column_stack([self.time, psi])

    @funcify_method("Time (s)", "Spin Angle - φ (°)", "spline", "constant")
    def phi(self):
        """Spin angle as a Function of time."""
        phi = quaternions_to_spin(
            self.e0.y_array, self.e1.y_array, self.e2.y_array, self.e3.y_array
        )
        return np.column_stack([self.time, phi])

    @funcify_method("Time (s)", "Nutation Angle - θ (°)", "spline", "constant")
    def theta(self):
        """Nutation angle as a Function of time."""
        theta = quaternions_to_nutation(self.e1.y_array, self.e2.y_array)
        return np.column_stack([self.time, theta])

    # Fluid Mechanics variables
    # Freestream Velocity
    @funcify_method("Time (s)", "Freestream Velocity X (m/s)", "spline", "constant")
    def stream_velocity_x(self):
        """Freestream velocity X component as a Function of time."""
        return np.column_stack((self.time, self.wind_velocity_x[:, 1] - self.vx[:, 1]))

    @funcify_method("Time (s)", "Freestream Velocity Y (m/s)", "spline", "constant")
    def stream_velocity_y(self):
        """Freestream velocity Y component as a Function of time."""
        return np.column_stack((self.time, self.wind_velocity_y[:, 1] - self.vy[:, 1]))

    @funcify_method("Time (s)", "Freestream Velocity Z (m/s)", "spline", "constant")
    def stream_velocity_z(self):
        """Freestream velocity Z component as a Function of time."""
        return np.column_stack((self.time, -self.vz[:, 1]))

    @funcify_method("Time (s)", "Freestream Speed (m/s)", "spline", "constant")
    def free_stream_speed(self):
        """Freestream speed as a Function of time."""
        free_stream_speed = (
            self.stream_velocity_x**2
            + self.stream_velocity_y**2
            + self.stream_velocity_z**2
        ) ** 0.5
        return free_stream_speed.get_source()

    # Apogee Freestream speed
    @cached_property
    def apogee_freestream_speed(self):
        """Freestream speed at apogee in m/s."""
        return self.free_stream_speed.get_value_opt(self.apogee_time)

    # Mach Number
    @funcify_method("Time (s)", "Mach Number", "spline", "zero")
    def mach_number(self):
        """Mach number as a Function of time."""
        return self.free_stream_speed / self.speed_of_sound

    @cached_property
    def max_mach_number_time(self):
        """Time of maximum Mach number."""
        max_mach_number_time_index = np.argmax(self.mach_number[:, 1])
        return self.mach_number[max_mach_number_time_index, 0]

    @cached_property
    def max_mach_number(self):
        """Maximum Mach number."""
        return self.mach_number.get_value_opt(self.max_mach_number_time)

    # Stability Margin
    @cached_property
    def max_stability_margin_time(self):
        """Time of maximum stability margin."""
        max_stability_margin_time_index = np.argmax(self.stability_margin[:, 1])
        return self.stability_margin[max_stability_margin_time_index, 0]

    @cached_property
    def max_stability_margin(self):
        """Maximum stability margin."""
        return self.stability_margin.get_value_opt(self.max_stability_margin_time)

    @cached_property
    def min_stability_margin_time(self):
        """Time of minimum stability margin."""
        min_stability_margin_time_index = np.argmin(self.stability_margin[:, 1])
        return self.stability_margin[min_stability_margin_time_index, 0]

    @cached_property
    def min_stability_margin(self):
        """Minimum stability margin."""
        return self.stability_margin.get_value_opt(self.min_stability_margin_time)

    @property
    def initial_stability_margin(self):
        """Stability margin at time 0.

        Returns
        -------
        float
        """
        return self.stability_margin.get_value_opt(self.time[0])

    @property
    def out_of_rail_stability_margin(self):
        """Stability margin when the upper rail button leaves the rail.

        Returns
        -------
        float
        """
        return self.stability_margin.get_value_opt(self.out_of_rail_time)

    @cached_property
    def max_stability_margin_yaw_time(self):
        """Time of maximum yaw-plane stability margin."""
        index = np.argmax(self.stability_margin_yaw[:, 1])
        return self.stability_margin_yaw[index, 0]

    @cached_property
    def max_stability_margin_yaw(self):
        """Maximum yaw-plane stability margin."""
        return self.stability_margin_yaw.get_value_opt(
            self.max_stability_margin_yaw_time
        )

    @cached_property
    def min_stability_margin_yaw_time(self):
        """Time of minimum yaw-plane stability margin."""
        index = np.argmin(self.stability_margin_yaw[:, 1])
        return self.stability_margin_yaw[index, 0]

    @cached_property
    def min_stability_margin_yaw(self):
        """Minimum yaw-plane stability margin."""
        return self.stability_margin_yaw.get_value_opt(
            self.min_stability_margin_yaw_time
        )

    @property
    def initial_stability_margin_yaw(self):
        """Yaw-plane stability margin at time 0.

        Returns
        -------
        float
        """
        return self.stability_margin_yaw.get_value_opt(self.time[0])

    @property
    def out_of_rail_stability_margin_yaw(self):
        """Yaw-plane stability margin at the time the rocket leaves the rail.

        Returns
        -------
        float
        """
        return self.stability_margin_yaw.get_value_opt(self.out_of_rail_time)

    # Reynolds Number
    @funcify_method("Time (s)", "Reynolds Number", "spline", "zero")
    def reynolds_number(self):
        """Reynolds number as a Function of time."""
        return (self.density * self.free_stream_speed / self.dynamic_viscosity) * (
            2 * self.rocket.radius
        )

    @cached_property
    def max_reynolds_number_time(self):
        """Time of maximum Reynolds number."""
        max_reynolds_number_time_index = np.argmax(self.reynolds_number[:, 1])
        return self.reynolds_number[max_reynolds_number_time_index, 0]

    @cached_property
    def max_reynolds_number(self):
        """Maximum Reynolds number."""
        return self.reynolds_number.get_value_opt(self.max_reynolds_number_time)

    # Dynamic Pressure
    @funcify_method("Time (s)", "Dynamic Pressure (Pa)", "spline", "zero")
    def dynamic_pressure(self):
        """Dynamic pressure as a Function of time."""
        return 0.5 * self.density * self.free_stream_speed**2

    @cached_property
    def max_dynamic_pressure_time(self):
        """Time of maximum dynamic pressure."""
        max_dynamic_pressure_time_index = np.argmax(self.dynamic_pressure[:, 1])
        return self.dynamic_pressure[max_dynamic_pressure_time_index, 0]

    @cached_property
    def max_dynamic_pressure(self):
        """Maximum dynamic pressure."""
        return self.dynamic_pressure.get_value_opt(self.max_dynamic_pressure_time)

    # Total Pressure
    @funcify_method("Time (s)", "Total Pressure (Pa)", "spline", "zero")
    def total_pressure(self):
        """Total pressure as a Function of time."""
        return self.pressure * (1 + 0.2 * self.mach_number**2) ** (3.5)

    @cached_property
    def max_total_pressure_time(self):
        """Time of maximum total pressure."""
        max_total_pressure_time_index = np.argmax(self.total_pressure[:, 1])
        return self.total_pressure[max_total_pressure_time_index, 0]

    @cached_property
    def max_total_pressure(self):
        """Maximum total pressure."""
        return self.total_pressure.get_value_opt(self.max_total_pressure_time)

    # Dynamics functions and variables

    #  Aerodynamic Normal and Axial Forces (body frame)
    @funcify_method("Time (s)", "Aerodynamic Normal Force (N)", "spline", "zero")
    def aerodynamic_normal_force(self):
        """Aerodynamic normal force in the body frame as a Function of time.

        Equal to the resultant of the transverse forces: sqrt(R1² + R2²).
        """
        return (self.R1**2 + self.R2**2) ** 0.5

    @funcify_method("Time (s)", "Aerodynamic Axial Force (N)", "spline", "zero")
    def aerodynamic_axial_force(self):
        """Aerodynamic axial force in the body frame as a Function of time.

        Equal to -R3, the drag component along the rocket's longitudinal axis.
        """
        return -1 * self.R3

    #  Aerodynamic Lift and Drag (aerodynamic frame)
    @funcify_method("Time (s)", "Aerodynamic Lift Force (N)", "spline", "zero")
    def aerodynamic_lift(self):
        """Aerodynamic lift force in the aerodynamic frame as a Function of time.

        Lift is the aerodynamic force perpendicular to the freestream velocity.
        Computed from the body-frame normal (N) and axial (A) forces and the
        angle of attack (α): L = N·cos(α) − A·sin(α).
        """
        alpha_rad = np.deg2rad(self.angle_of_attack.y_array)
        N = self.aerodynamic_normal_force.y_array
        A = self.aerodynamic_axial_force.y_array
        return np.column_stack(
            (self.time, N * np.cos(alpha_rad) - A * np.sin(alpha_rad))
        )

    @funcify_method("Time (s)", "Aerodynamic Drag Force (N)", "spline", "zero")
    def aerodynamic_drag(self):
        """Aerodynamic drag force in the aerodynamic frame as a Function of time.

        Drag is the aerodynamic force opposing the freestream velocity.
        Computed from the body-frame normal (N) and axial (A) forces and the
        angle of attack (α): D = N·sin(α) + A·cos(α).
        """
        alpha_rad = np.deg2rad(self.angle_of_attack.y_array)
        N = self.aerodynamic_normal_force.y_array
        A = self.aerodynamic_axial_force.y_array
        return np.column_stack(
            (self.time, N * np.sin(alpha_rad) + A * np.cos(alpha_rad))
        )

    @funcify_method("Time (s)", "Aerodynamic Bending Moment (Nm)", "spline", "zero")
    def aerodynamic_bending_moment(self):
        """Aerodynamic bending moment as a Function of time."""
        return (self.M1**2 + self.M2**2) ** 0.5

    @funcify_method("Time (s)", "Aerodynamic Spin Moment (Nm)", "spline", "zero")
    def aerodynamic_spin_moment(self):
        """Aerodynamic spin moment as a Function of time."""
        return self.M3

    # Energy
    # Kinetic Energy
    @funcify_method("Time (s)", "Rotational Kinetic Energy (J)")
    def rotational_energy(self):
        """Rotational kinetic energy as a Function of time."""
        rotational_energy = 0.5 * (
            self.rocket.I_11 * self.w1**2
            + self.rocket.I_22 * self.w2**2
            + self.rocket.I_33 * self.w3**2
        )
        rotational_energy.set_discrete_based_on_model(self.w1)
        return rotational_energy

    @funcify_method("Time (s)", "Translational Kinetic Energy (J)", "spline", "zero")
    def translational_energy(self):
        """Translational kinetic energy as a Function of time."""
        # Redefine total_mass time grid to allow for efficient Function algebra
        total_mass = deepcopy(self.rocket.total_mass)
        total_mass.set_discrete_based_on_model(self.vz)
        translational_energy = 0.5 * total_mass * (self.speed**2)
        return translational_energy

    @funcify_method("Time (s)", "Kinetic Energy (J)", "spline", "zero")
    def kinetic_energy(self):
        """Total kinetic energy as a Function of time."""
        return self.rotational_energy + self.translational_energy

    # Potential Energy
    @funcify_method("Time (s)", "Potential Energy (J)", "spline", "constant")
    def potential_energy(self):
        """Gravitational potential energy as a Function of time.

        Computed as ``m * ∫_0^z g(h) dh``, where ``g`` is
        ``Environment.gravity``, the same model used to integrate the
        trajectory. The potential is zero at sea level and positive above
        it, increasing with altitude.
        """
        total_mass = deepcopy(self.rocket.total_mass)
        total_mass.set_discrete_based_on_model(self.z)
        gravity = self.env.gravity
        potential_per_mass = [gravity.integral(0, z) for z in self.z.y_array]
        gravitational_potential = Function(
            np.column_stack((self.z.x_array, potential_per_mass)),
            "Time (s)",
            "Gravitational Potential (J/kg)",
            interpolation=self.z.__interpolation__,
            extrapolation="constant",
        )
        return total_mass * gravitational_potential

    # Total Mechanical Energy
    @funcify_method("Time (s)", "Mechanical Energy (J)", "spline", "constant")
    def total_energy(self):
        """Total mechanical energy as a Function of time."""
        return self.kinetic_energy + self.potential_energy

    # thrust Power
    @funcify_method("Time (s)", "Thrust Power (W)", "spline", "zero")
    def thrust_power(self):
        """Thrust power as a Function of time."""
        return self.net_thrust * self.speed

    # Drag Power
    @funcify_method("Time (s)", "Drag Power (W)", "spline", "zero")
    def drag_power(self):
        """Drag power as a Function of time."""
        drag_power = self.R3 * self.speed
        drag_power.set_outputs("Drag Power (W)")
        return drag_power

    # Angle of Attack
    @cached_property
    def direction_cosine_matrixes(self):
        """Direction cosine matrix representing the attitude of the body frame,
        relative to the inertial frame, at each time step."""
        # Stack the y_arrays from e0, e1, e2, and e3 along a new axis
        stacked_arrays = np.stack(
            [self.e0.y_array, self.e1.y_array, self.e2.y_array, self.e3.y_array],
            axis=-1,
        )

        # Apply the transformation to the stacked arrays along the last axis
        Kt = np.array([Matrix.transformation(row).transpose for row in stacked_arrays])

        return Kt

    @cached_property
    def stream_velocity_body_frame(self):
        """Stream velocity array at the center of dry mass in the body frame at
        each time step."""
        Kt = self.direction_cosine_matrixes
        stream_velocity = np.array(
            [
                self.stream_velocity_x.y_array,
                self.stream_velocity_y.y_array,
                self.stream_velocity_z.y_array,
            ]
        ).transpose()
        stream_velocity_body = np.squeeze(
            np.matmul(Kt, stream_velocity[:, :, np.newaxis])
        )
        return stream_velocity_body

    @funcify_method("Time (s)", "Angle of Attack (°)", "spline", "constant")
    def angle_of_attack(self):
        """Angle of attack of the rocket with respect to the freestream
        velocity vector. Sometimes called total angle of attack. Defined as the
        angle between the freestream velocity vector and the rocket's z-axis.
        All in the Body Axes Coordinate System."""
        # Define stream velocity z component in body frame
        stream_vz_body = (
            -self.attitude_vector_x.y_array * self.stream_velocity_x.y_array
            - self.attitude_vector_y.y_array * self.stream_velocity_y.y_array
            - self.attitude_vector_z.y_array * self.stream_velocity_z.y_array
        )
        # Define freestream speed list
        free_stream_speed = self.free_stream_speed.y_array

        stream_vz_body_normalized = np.divide(
            stream_vz_body,
            free_stream_speed,
            out=np.zeros_like(stream_vz_body),
            where=free_stream_speed > 1e-6,
        )
        stream_vz_body_normalized = np.clip(stream_vz_body_normalized, -1, 1)

        # Calculate angle of attack and convert to degrees
        angle_of_attack = np.rad2deg(np.arccos(stream_vz_body_normalized))
        angle_of_attack = np.nan_to_num(angle_of_attack)

        return np.column_stack([self.time, angle_of_attack])

    @funcify_method("Time (s)", "Partial Angle of Attack (°)", "spline", "constant")
    def partial_angle_of_attack(self):
        """Partial angle of attack of the rocket with respect to the stream
        velocity vector. By partial angle of attack, it is meant the angle
        between the stream velocity vector in the y-z plane and the rocket's
        z-axis. All in the Body Axes Coordinate System."""
        # Stream velocity in standard aerodynamic frame
        stream_velocity = -self.stream_velocity_body_frame
        alpha = np.arctan2(
            stream_velocity[:, 1],
            stream_velocity[:, 2],
        )  # y-z plane
        return np.column_stack([self.time, np.rad2deg(alpha)])

    @funcify_method("Time (s)", "Beta (°)", "spline", "constant")
    def angle_of_sideslip(self):
        """Angle of sideslip of the rocket with respect to the stream
        velocity vector. Defined as the angle between the stream velocity
        vector in the x-z plane and the rocket's z-axis. All in the Body
        Axes Coordinate System."""
        # Stream velocity in standard aerodynamic frame
        stream_velocity = -self.stream_velocity_body_frame
        beta = np.arctan2(
            stream_velocity[:, 0],
            stream_velocity[:, 2],
        )  # x-z plane
        return np.column_stack([self.time, np.rad2deg(beta)])

    # Frequency response and stability variables
    @funcify_method("Frequency (Hz)", "ω1 Fourier Amplitude", "spline", "zero")
    def omega1_frequency_response(self):
        """Angular velocity 1 frequency response as a Function of
        frequency, as the rocket leaves the launch rail for 5 seconds of flight.
        """
        return self.w1.to_frequency_domain(
            self.out_of_rail_time, self.out_of_rail_time + 5, 100
        )

    @funcify_method("Frequency (Hz)", "ω2 Fourier Amplitude", "spline", "zero")
    def omega2_frequency_response(self):
        """Angular velocity 2 frequency response as a Function of
        frequency, as the rocket leaves the launch rail for 5 seconds of flight.
        """
        return self.w2.to_frequency_domain(
            self.out_of_rail_time, self.out_of_rail_time + 5, 100
        )

    @funcify_method("Frequency (Hz)", "ω3 Fourier Amplitude", "spline", "zero")
    def omega3_frequency_response(self):
        """Angular velocity 3 frequency response as a Function of
        frequency, as the rocket leaves the launch rail for 5 seconds of flight.
        """
        return self.w3.to_frequency_domain(
            self.out_of_rail_time, self.out_of_rail_time + 5, 100
        )

    @funcify_method(
        "Frequency (Hz)", "Attitude Angle Fourier Amplitude", "spline", "zero"
    )
    def attitude_frequency_response(self):
        """Attitude frequency response as a Function of frequency, as
        the rocket leaves the launch rail for 5 seconds of flight."""
        return self.attitude_angle.to_frequency_domain(
            lower=self.out_of_rail_time,
            upper=self.out_of_rail_time + 5,
            sampling_frequency=100,
        )

    @cached_property
    def static_margin(self):
        """Static margin of the rocket, in calibers, as a function of time (s):
        the distance from the center of mass to the center of pressure at zero
        airspeed, divided by the rocket's diameter. Same as
        :attr:`rocketpy.Rocket.static_margin`.
        """
        return self.rocket.static_margin

    @cached_property
    def static_margin_yaw(self):
        """Static margin of the rocket in the yaw plane, in calibers, as a
        function of time (s). Equals :attr:`static_margin` for an axisymmetric
        rocket.
        """
        return self.rocket.static_margin_yaw

    def _stability_state(self):
        """Angle of attack and sideslip angle, in radians over ``self.time``,
        at which the margin, restoring slope and damping of *both* planes are
        read at each instant.

        The linearization of one plane depends on the angle in the other when
        a surface is nonlinear in the angle, so both planes are read at the
        same state. For an axisymmetric rocket that state is taken in the
        plane of the wind, ``(total angle of attack, 0)``: the pitch plane then
        describes a motion in the wind plane (tangent slope) and the yaw plane
        a motion across it (secant slope, the classic ``Cm/CN`` center of
        pressure). Otherwise the state is the rocket's actual partial angles
        ``(alpha, beta)``. For a rocket linear in the angle the state does not
        matter.

        While the rail holds the rocket its incidence is not a free-flight
        state (at ignition the wind alone sets it, near 90 degrees), so on the
        rail both angles are taken as zero and the margin is the conventional
        zero-angle value.
        """
        if self.rocket.is_axisymmetric:
            alpha = np.radians(self.angle_of_attack.y_array)
            beta = np.zeros_like(alpha)
        else:
            alpha = np.radians(self.partial_angle_of_attack.y_array)
            beta = np.radians(self.angle_of_sideslip.y_array)
        on_rail = self.time < self.out_of_rail_time
        alpha = np.where(on_rail, 0.0, alpha)
        beta = np.where(on_rail, 0.0, beta)
        return alpha, beta

    def _stability_stretches(self):
        """Split the flight into stretches, a stretch being the instants at
        which the same surfaces were active.

        Which surfaces are active changes when an event switches one on or
        off, and at motor burnout for a surface active during one motor phase
        only.

        Returns
        -------
        list of tuple
            For each stretch, whether each of the rocket's aerodynamic
            surfaces was active in it, in order, and the indices of
            ``self.time`` it covers. A flight whose surfaces never change is
            one stretch, given with ``None`` in place of the surfaces.
        """
        surfaces = [surface for surface, _ in self.rocket.aerodynamic_surfaces]
        if not self._surface_switches and all(
            surface.active_during == "always" for surface in surfaces
        ):
            return [(None, range(len(self.time)))]
        stretches = {}
        for index, t in enumerate(self.time):
            active = tuple(surface.is_active(t, self) for surface in surfaces)
            stretches.setdefault(active, []).append(index)
        return list(stretches.items())

    def _read_stability(self, read):
        """Call ``read(index, alpha, beta)`` for every instant of the flight,
        with the rocket describing the surfaces that were active at that
        instant, the ones the simulation used.

        ``index`` is the position of the instant in ``self.time``, and
        ``alpha`` and ``beta`` the angles of its stability state (see
        :meth:`_stability_state`), in radians.
        """
        for active, indices in self._stability_stretches():
            # pylint: disable-next=protected-access
            with self.rocket._reading_surfaces(active):
                alpha, beta = self._stability_state()
                for index in indices:
                    read(index, alpha[index], beta[index])

    def _margin_along_flight(self, plane):
        """Stability margin of ``plane`` at every instant, at the flight's
        stability state, Mach number and time, with the surfaces active at
        that instant."""
        # Imported here: the rocket package cannot be imported while this
        # module loads (circular import through the controllers)
        # pylint: disable-next=import-outside-toplevel
        from ..rocket._helpers import stability_margin_and_slope

        margin = np.empty(len(self.time))

        def read(index, alpha, beta):
            t = self.time[index]
            margin[index] = stability_margin_and_slope(
                self.rocket, alpha, beta, self.mach_number.get_value_opt(t), t, plane
            )[0]

        self._read_stability(read)
        return margin

    @funcify_method("Time (s)", "Stability Margin (c)", "linear", "zero")
    def stability_margin(self):
        """Stability margin of the rocket along the flight, in calibers: the
        distance from the center of mass to the neutral point, divided by the
        rocket's diameter, at the angle of attack, Mach number and time of each
        instant.

        The margin of each instant counts the surfaces that were active then,
        as the simulation did: a surface an event switched on or off counts
        from the moment of the switch, and a surface active during one motor
        phase only counts during that phase. The natural frequencies, the
        damping ratios and :meth:`disturbance_response` follow the same rule.

        Returns
        -------
        stability : rocketpy.Function
            Stability margin in calibers as a function of time.
        """
        return np.column_stack((self.time, self._margin_along_flight("pitch")))

    @funcify_method("Time (s)", "Stability Margin - Yaw (c)", "linear", "zero")
    def stability_margin_yaw(self):
        """Stability margin of the rocket in the yaw plane along the flight, in
        calibers. Equals :meth:`stability_margin` for an axisymmetric rocket
        built from nose cones, fins and tails.

        Returns
        -------
        stability : rocketpy.Function
            Yaw-plane stability margin in calibers as a function of time.
        """
        return np.column_stack((self.time, self._margin_along_flight("yaw")))

    # Dynamic stability. The equations behind the two methods below are documented in
    # docs/technical/aerodynamics/center_of_pressure_and_stability.rst
    def _lateral_inertia(self, inertia_about_cdm):
        """Lateral moment of inertia about the center of mass along the flight,
        from the rocket's ``I_11`` or ``I_22``, and its rate of change, as two
        arrays over ``self.time``. The rate is negative while propellant is
        consumed and enters the jet damping."""
        if not isinstance(inertia_about_cdm, Function):
            # A point mass rocket has no inertia, and no attitude to oscillate
            return np.zeros(len(self.time)), np.zeros(len(self.time))
        # Imported here: the rocket package cannot be imported while this
        # module loads (circular import through the controllers)
        # pylint: disable-next=import-outside-toplevel
        from ..rocket._helpers import lateral_inertia_and_rate

        inertia = np.empty(len(self.time))
        rate = np.empty(len(self.time))
        for i, t in enumerate(self.time):
            inertia[i], rate[i] = lateral_inertia_and_rate(
                self.rocket, inertia_about_cdm, t
            )
        return inertia, rate

    def _dynamic_stability(self, plane, lateral_inertia, inertia_rate):
        """Corrective moment coefficient, damping moment coefficient, natural
        frequency and damping ratio of the ``"pitch"`` or ``"yaw"`` plane, as
        arrays over ``self.time``."""
        # Imported here: the rocket package cannot be imported while this
        # module loads (circular import through the controllers)
        # pylint: disable-next=import-outside-toplevel
        from ..rocket._helpers import corrective_and_damping_moments

        corrective = np.empty(len(self.time))
        damping = np.empty(len(self.time))

        def read(index, alpha, beta):
            # From the rocket at this instant's state, Mach and time
            t = self.time[index]
            corrective[index], damping[index] = corrective_and_damping_moments(
                self.rocket,
                alpha,
                beta,
                self.mach_number.get_value_opt(t),
                t,
                self.free_stream_speed.get_value_opt(t),
                self.density.get_value_opt(t),
                self.dynamic_pressure.get_value_opt(t),
                inertia_rate[index],
                plane,
            )

        self._read_stability(read)

        # The rocket cannot oscillate while the rail holds it, without inertia
        # (a point mass) or when C1 is not positive (no restoring moment). The
        # damping ratio also divides by C1, so it is only reported where C1 is
        # not negligible. Elsewhere both are reported as 0.
        positive_corrective = np.clip(corrective, 0.0, None)
        free = (self.time >= self.out_of_rail_time) & (lateral_inertia > 0)
        max_corrective = positive_corrective.max(initial=0.0)
        meaningful = free & (positive_corrective > 1e-4 * max_corrective)
        with np.errstate(divide="ignore", invalid="ignore"):
            natural_frequency = np.where(
                free, np.sqrt(positive_corrective / lateral_inertia), 0.0
            )
            denominator = 2.0 * np.sqrt(positive_corrective * lateral_inertia)
            damping_ratio = np.divide(
                damping,
                denominator,
                out=np.zeros_like(damping),
                where=meaningful,
            )
        return corrective, damping, natural_frequency, damping_ratio

    @cached_property
    def _pitch_dynamics(self):
        """Corrective and damping moment coefficients, natural frequency and
        damping ratio of the pitch plane over ``self.time``, computed once."""
        return self._dynamic_stability(
            "pitch", *self._lateral_inertia(self.rocket.I_11)
        )

    @cached_property
    def _yaw_dynamics(self):
        """As :attr:`_pitch_dynamics`, for the yaw plane."""
        return self._dynamic_stability("yaw", *self._lateral_inertia(self.rocket.I_22))

    @funcify_method("Time (s)", "Corrective Moment Coefficient (N m/rad)", "linear")
    def corrective_moment_coefficient(self):
        """Pitch-plane corrective (restoring) moment coefficient ``C1`` as a
        function of time -- the aerodynamic restoring moment per radian of angle
        of attack. Positive for a statically stable rocket."""
        return np.column_stack((self.time, self._pitch_dynamics[0]))

    @funcify_method("Time (s)", "Damping Moment Coefficient (N m s/rad)", "linear")
    def damping_moment_coefficient(self):
        """Pitch-plane damping moment coefficient ``C2`` as a function of time --
        the moment opposing the pitch rate, summing aerodynamic damping (from
        every surface) and propulsive (jet) damping. The jet damping is the
        angular momentum the exhaust carries away, ``|mdot| (x_nozzle -
        x_cm)**2``, less what the falling lateral inertia gives back,
        ``dI_L/dt``; Thomson's ``mdot (l_n**2 - l_p**2)``."""
        return np.column_stack((self.time, self._pitch_dynamics[1]))

    @funcify_method("Time (s)", "Pitch Natural Frequency (rad/s)", "linear")
    def pitch_natural_frequency(self):
        """Undamped natural frequency of the pitch oscillation,
        ``omega_n = sqrt(C1 / I_L)``, as a function of time (rad/s)."""
        return np.column_stack((self.time, self._pitch_dynamics[2]))

    @funcify_method("Time (s)", "Pitch Damping Ratio", "linear")
    def pitch_damping_ratio(self):
        """Damping ratio of the pitch oscillation,
        ``zeta = C2 / (2 sqrt(C1 I_L))``, as a function of time. ``zeta < 1`` is
        underdamped (oscillatory), ``zeta > 1`` overdamped."""
        return np.column_stack((self.time, self._pitch_dynamics[3]))

    @funcify_method("Time (s)", "Yaw Natural Frequency (rad/s)", "linear")
    def yaw_natural_frequency(self):
        """Undamped natural frequency of the yaw oscillation as a function of
        time (rad/s). Equals :meth:`pitch_natural_frequency` for an axisymmetric
        rocket linear in the angle of attack; for an axisymmetric rocket
        nonlinear in the angle it is the frequency of a motion across the
        wind."""
        return np.column_stack((self.time, self._yaw_dynamics[2]))

    @funcify_method("Time (s)", "Yaw Damping Ratio", "linear")
    def yaw_damping_ratio(self):
        """Damping ratio of the yaw oscillation as a function of time. Equals
        :meth:`pitch_damping_ratio` for an axisymmetric rocket linear in the
        angle of attack."""
        return np.column_stack((self.time, self._yaw_dynamics[3]))

    def disturbance_response(self, time, disturbance=5.0, plane="pitch", duration=None):
        """Compute how the rocket would swing back after a sudden disturbance
        at one instant of this flight.

        The rocket is tilted by ``disturbance`` away from its flight direction
        and released. The result shows how its angle swings back: how fast it
        oscillates and how quickly the oscillation dies out. The airspeed, air
        density and rocket mass are the ones of this flight at ``time`` and are
        held fixed, so this is a snapshot of that instant: during the motor
        burn the real conditions change while the rocket swings. It is valid
        for small angles.

        Parameters
        ----------
        time : float
            Instant of the flight, in seconds, at which the disturbance
            happens. Must be after the rocket leaves the rail, for example
            ``flight.out_of_rail_time``, and no later than the end of the
            flight.
        disturbance : float, optional
            Angle the rocket is tilted by, in degrees. Default is 5.
        plane : str, optional
            ``"pitch"`` or ``"yaw"``. The two only differ for a rocket that is
            not axisymmetric. Default is ``"pitch"``.
        duration : float, optional
            How long to follow the response, in seconds. By default, long
            enough for the oscillation to settle.

        Returns
        -------
        rocketpy.Function
            Angle of the rocket, in degrees, as a function of the time since
            the disturbance, in seconds. Call ``.plot()`` on it to see the
            curve; its title shows the natural frequency and damping ratio.

        Raises
        ------
        ValueError
            If ``time`` is before the rocket leaves the rail, where it cannot
            swing, or after the end of the flight; if ``plane`` is neither
            ``"pitch"`` nor ``"yaw"``; or for a point mass rocket.

        See Also
        --------
        rocketpy.Rocket.disturbance_response : The same response at a flight
            condition you choose, without running a flight.

        Examples
        --------
        >>> response = flight.disturbance_response(flight.out_of_rail_time)  # doctest: +SKIP
        >>> response.plot()  # doctest: +SKIP
        """
        # pylint: disable-next=import-outside-toplevel
        from ..rocket._helpers import disturbance_response, lateral_inertia_and_rate

        if time < self.out_of_rail_time:
            raise ValueError(
                f"At {time} s the rocket is still on the rail (it leaves at "
                f"{self.out_of_rail_time:.3f} s) and cannot swing."
            )
        if time > self.t_final:
            raise ValueError(
                f"time {time} s is after the end of the flight ({self.t_final:.3f} s)."
            )
        if plane not in ("pitch", "yaw"):
            raise ValueError(f"plane must be 'pitch' or 'yaw', got {plane!r}.")
        if plane == "yaw":
            dynamics, inertia_about_cdm = self._yaw_dynamics, self.rocket.I_22
        else:
            dynamics, inertia_about_cdm = self._pitch_dynamics, self.rocket.I_11
        if not isinstance(inertia_about_cdm, Function):
            inertia = 0.0  # a point mass rocket
        else:
            inertia, _ = lateral_inertia_and_rate(self.rocket, inertia_about_cdm, time)
        return disturbance_response(
            np.interp(time, self.time, dynamics[0]),
            np.interp(time, self.time, dynamics[1]),
            inertia,
            disturbance,
            duration,
        )

    # Rail Button Forces

    @cached_property
    def __calculate_rail_button_forces(self):
        """Calculate the forces applied to the rail buttons while rocket is
        still on the launch rail. It will return 0 if no rail buttons are
        defined. While both buttons are on the rail only the aerodynamic loads
        are shared between them. During the tip-off phase the lower button
        takes the force found in ``udot_rail2`` and the upper button none.

        Returns
        -------
        F11: Function
            Rail Button 1 force in the 1 direction
        F12: Function
            Rail Button 1 force in the 2 direction
        F21: Function
            Rail Button 2 force in the 1 direction
        F22: Function
            Rail Button 2 force in the 2 direction
        """
        # First check for no rail phase or rail buttons
        null_force = Function(0)
        if self.out_of_rail_time_index == 0:  # No rail phase, no rail button forces
            warnings.warn(
                "Trying to calculate rail button forces without a rail phase defined. "
                + "The rail button forces will be set to zero.",
                UserWarning,
            )
            return null_force, null_force, null_force, null_force
        if len(self.rocket.rail_buttons) == 0:
            warnings.warn(
                "Trying to calculate rail button forces without rail buttons defined. "
                + "The rail button forces will be set to zero.",
                UserWarning,
            )
            return null_force, null_force, null_force, null_force

        # Distance from Rail Button 1 (upper) to CM
        rail_buttons_tuple = self.rocket.rail_buttons[0]
        upper_button_position = (
            rail_buttons_tuple.component.buttons_distance
            + rail_buttons_tuple.position.z
        )
        lower_button_position = rail_buttons_tuple.position.z
        angular_position_rad = rail_buttons_tuple.component.angular_position_rad
        D1 = (
            upper_button_position - self.rocket.center_of_dry_mass_position
        ) * self.rocket._csys
        # Distance from Rail Button 2 (lower) to CM
        D2 = (
            lower_button_position - self.rocket.center_of_dry_mass_position
        ) * self.rocket._csys
        F11 = (self.R1 * D2 - self.M2) / (D1 + D2)
        F11.set_outputs("Upper button force direction 1 (m)")
        F12 = (self.R2 * D2 + self.M1) / (D1 + D2)
        F12.set_outputs("Upper button force direction 2 (m)")
        F21 = (self.R1 * D1 + self.M2) / (D1 + D2)
        F21.set_outputs("Lower button force direction 1 (m)")
        F22 = (self.R2 * D1 - self.M1) / (D1 + D2)
        F22.set_outputs("Lower button force direction 2 (m)")

        # Points up to the upper button exit. Selected by time, since flights
        # with controllers do not store one point per solution step.
        on_rail = F11.get_source()
        model = Function(
            on_rail[on_rail[:, 0] <= self.out_of_rail_time],
            interpolation=F11.__interpolation__,
        )

        # Limit force calculation to when rocket is in rail
        F11.set_discrete_based_on_model(model)
        F12.set_discrete_based_on_model(model)
        F21.set_discrete_based_on_model(model)
        F22.set_discrete_based_on_model(model)

        # During tip-off only the lower button is on the rail: it carries the
        # force found in udot_rail2 and the upper button carries none
        tip_off = np.array(self._tip_off_button_forces).reshape(-1, 3)
        tip_off = tip_off[tip_off[:, 0] > self.out_of_rail_time]
        if len(tip_off) > 0:
            no_force = np.zeros(len(tip_off))
            F11, F12, F21, F22 = (
                Function(
                    np.vstack(
                        (force.get_source(), np.column_stack((tip_off[:, 0], values)))
                    ),
                    force.__inputs__,
                    force.__outputs__,
                    interpolation="linear",
                    extrapolation="zero",
                )
                for force, values in (
                    (F11, no_force),
                    (F12, no_force),
                    (F21, tip_off[:, 1]),
                    (F22, tip_off[:, 2]),
                )
            )

        rail_button1_normal_force = F11 * np.cos(angular_position_rad) + F12 * np.sin(
            angular_position_rad
        )
        rail_button1_shear_force = F11 * -np.sin(angular_position_rad) + F12 * np.cos(
            angular_position_rad
        )
        rail_button2_normal_force = F21 * np.cos(angular_position_rad) + F22 * np.sin(
            angular_position_rad
        )
        rail_button2_shear_force = F21 * -np.sin(angular_position_rad) + F22 * np.cos(
            angular_position_rad
        )

        return (
            rail_button1_normal_force,
            rail_button1_shear_force,
            rail_button2_normal_force,
            rail_button2_shear_force,
        )

    @cached_property
    def _tip_off_button_forces(self):
        """Rows ``[t, force_1, force_2]`` of the force of the lower rail button
        on the rail during the tip-off phase, along body axes 1 and 2, in N.
        Empty when the tip-off phase did not run. A flight read back from a
        file gets the rows it was saved with.
        """
        rows = []
        solution = self.solution
        for index, phase in enumerate(solution.phases):
            if phase.dynamics.name != "tip_off":
                continue
            values = solution.phase_values(index)
            if values is None:
                continue
            start, stop = solution.phase_span(index)
            columns = phase.dynamics.post_process_index
            force_1 = values[:, columns["lower_button_force_1"]]
            force_2 = values[:, columns["lower_button_force_2"]]
            rows.extend(
                [float(t), float(f1), float(f2)]
                for t, f1, f2 in zip(solution.time[start:stop], force_1, force_2)
            )
        return rows

    @funcify_method("Time (s)", "Upper Rail Button Normal Force (N)", "spline", "zero")
    def rail_button1_normal_force(self):
        """Upper rail button normal force as a Function of time. If
        there's no rail button defined, the function returns a null Function."""
        return self.__calculate_rail_button_forces[0]

    @funcify_method("Time (s)", "Upper Rail Button Shear Force (N)", "spline", "zero")
    def rail_button1_shear_force(self):
        """Upper rail button shear force as a Function of time. If
        there's no rail button defined, the function returns a null Function."""
        return self.__calculate_rail_button_forces[1]

    @funcify_method("Time (s)", "Lower Rail Button Normal Force (N)", "spline", "zero")
    def rail_button2_normal_force(self):
        """Lower rail button normal force as a Function of time. If
        there's no rail button defined, the function returns a null Function."""
        return self.__calculate_rail_button_forces[2]

    @funcify_method("Time (s)", "Lower Rail Button Shear Force (N)", "spline", "zero")
    def rail_button2_shear_force(self):
        """Lower rail button shear force as a Function of time. If
        there's no rail button defined, the function returns a null Function."""
        return self.__calculate_rail_button_forces[3]

    @property
    def max_rail_button1_normal_force(self):
        """Maximum upper rail button normal force, in Newtons."""
        return np.abs(self.rail_button1_normal_force.y_array).max()

    @property
    def max_rail_button1_shear_force(self):
        """Maximum upper rail button shear force, in Newtons."""
        return np.abs(self.rail_button1_shear_force.y_array).max()

    @property
    def max_rail_button2_normal_force(self):
        """Maximum lower rail button normal force, in Newtons."""
        return np.abs(self.rail_button2_normal_force.y_array).max()

    @property
    def max_rail_button2_shear_force(self):
        """Maximum lower rail button shear force, in Newtons."""
        return np.abs(self.rail_button2_shear_force.y_array).max()

    @cached_property
    def calculate_rail_button_bending_moments(self):
        """Calculate internal bending moments at rail button attachment points.

        Uses beam theory to determine the internal structural moments for
        stress analysis of the rail button attachments (fasteners and airframe).

        The bending moment at each button attachment consists of:

        1. Normal force moment: $M = N \\times d$, where $N$ is the normal
           reaction force and $d$ is the distance from button to center of
           dry mass.
        2. Shear force cantilever moment: $M = S \\times h$, where $S$ is the
           shear (tangential) force and $h$ is the button standoff height.

        Returns
        -------
        tuple
            rail_button1_bending_moment : Function
                Bending moment at upper rail button as a function of time (N·m).
            max_rail_button1_bending_moment : float
                Maximum upper rail button bending moment (N·m).
            rail_button2_bending_moment : Function
                Bending moment at lower rail button as a function of time (N·m).
            max_rail_button2_bending_moment : float
                Maximum lower rail button bending moment (N·m).

        Notes
        -----
        - Calculated only during the rail phase of flight
        - Maximum values use absolute values for worst-case stress analysis
        - The bending moments represent internal stresses in the rocket
          airframe at the rail button attachment points

        **Assumptions:**

        - Rail buttons act as simple supports: provide reaction forces (normal
          and shear) but no moment reaction at the rail contact point
        - The rocket acts as a beam supported at two points (rail buttons)
        - Bending moments arise from the lever arm effect of reaction forces
          and the cantilever moment from button standoff height
        """
        # Check if rail buttons exist
        null_moment = Function(0)
        if len(self.rocket.rail_buttons) == 0:
            warnings.warn(
                "Trying to calculate rail button bending moments without "
                "rail buttons defined. Setting moments to zero.",
                UserWarning,
            )
            return (null_moment, 0.0, null_moment, 0.0)

        # Get rail button geometry
        rail_buttons_tuple = self.rocket.rail_buttons[0]
        # Rail button standoff height
        h_button = rail_buttons_tuple.component.button_height
        if h_button is None:
            warnings.warn(
                "Rail button height not defined. Bending moments cannot be "
                "calculated. Setting moments to zero.",
                UserWarning,
            )
            return (null_moment, 0.0, null_moment, 0.0)
        upper_button_position = (
            rail_buttons_tuple.component.buttons_distance
            + rail_buttons_tuple.position.z
        )
        lower_button_position = rail_buttons_tuple.position.z

        # Get center of dry mass (handle both callable and property)
        if callable(self.rocket.center_of_dry_mass_position):
            cdm = self.rocket.center_of_dry_mass_position(self.rocket._csys)
        else:
            cdm = self.rocket.center_of_dry_mass_position

        # Distances from buttons to center of dry mass
        d1 = abs(upper_button_position - cdm)
        d2 = abs(lower_button_position - cdm)

        # forces
        N1 = self.rail_button1_normal_force
        N2 = self.rail_button2_normal_force
        S1 = self.rail_button1_shear_force
        S2 = self.rail_button2_shear_force
        t = N1.source[:, 0]

        # Calculate bending moments at attachment points
        # Primary contribution from shear force acting at button height
        # Secondary contribution from normal force creating moment about attachment
        m1_values = N2.source[:, 1] * d2 + S1.source[:, 1] * h_button
        m2_values = N1.source[:, 1] * d1 + S2.source[:, 1] * h_button

        rail_button1_bending_moment = Function(
            np.column_stack([t, m1_values]),
            inputs="Time (s)",
            outputs="Bending Moment (N·m)",
            interpolation="linear",
        )
        rail_button2_bending_moment = Function(
            np.column_stack([t, m2_values]),
            inputs="Time (s)",
            outputs="Bending Moment (N·m)",
            interpolation="linear",
        )

        # Maximum bending moments (absolute value for stress calculations)
        max_rail_button1_bending_moment = float(np.max(np.abs(m1_values)))
        max_rail_button2_bending_moment = float(np.max(np.abs(m2_values)))

        return (
            rail_button1_bending_moment,
            max_rail_button1_bending_moment,
            rail_button2_bending_moment,
            max_rail_button2_bending_moment,
        )

    @property
    def rail_button1_bending_moment(self):
        """Upper rail button bending moment as a Function of time."""
        return self.calculate_rail_button_bending_moments[0]

    @property
    def max_rail_button1_bending_moment(self):
        """Maximum upper rail button bending moment, in N·m."""
        return self.calculate_rail_button_bending_moments[1]

    @property
    def rail_button2_bending_moment(self):
        """Lower rail button bending moment as a Function of time."""
        return self.calculate_rail_button_bending_moments[2]

    @property
    def max_rail_button2_bending_moment(self):
        """Maximum lower rail button bending moment, in N·m."""
        return self.calculate_rail_button_bending_moments[3]

    @funcify_method(
        "Time (s)", "Horizontal Distance to Launch Point (m)", "spline", "constant"
    )
    def drift(self):
        """Rocket horizontal distance to the launch point, in meters, as a
        Function of time."""
        return np.column_stack(
            (self.time, (self.x[:, 1] ** 2 + self.y[:, 1] ** 2) ** 0.5)
        )

    @funcify_method("Time (s)", "Bearing (°)", "spline", "constant")
    def bearing(self):
        """Rocket bearing compass, in degrees, as a Function of time."""
        x, y = self.x[:, 1], self.y[:, 1]
        bearing = (2 * np.pi - np.arctan2(-x, y)) * (180 / np.pi)
        return np.column_stack((self.time, bearing))

    @funcify_method("Time (s)", "Latitude (°)", "linear", "constant")
    def latitude(self):
        """Rocket latitude coordinate, in degrees, as a Function of time."""
        lat, _ = inverted_haversine_array(
            self.env.latitude,
            self.env.longitude,
            self.drift[:, 1],
            self.bearing[:, 1],
            earth_radius=self.env.earth_radius,
        )
        return np.column_stack((self.time, lat))

    @funcify_method("Time (s)", "Longitude (°)", "linear", "constant")
    def longitude(self):
        """Rocket longitude coordinate, in degrees, as a Function of time."""
        _, lon = inverted_haversine_array(
            self.env.latitude,
            self.env.longitude,
            self.drift[:, 1],
            self.bearing[:, 1],
            earth_radius=self.env.earth_radius,
        )
        return np.column_stack((self.time, lon))

    def info(self):
        """Prints out a summary of the data available about the Flight."""
        self.prints.all()

    def all_info(self):
        """Prints out all data and graphs available about the Flight."""
        self.info()
        self.plots.all()

    def to_dict(self, **kwargs):
        # A surface is saved with the rocket, not by identity, so each switch
        # names its surface by its place in the rocket's list of surfaces
        surface_switches = [
            [index, float(time), bool(active)]
            for index, (surface, _) in enumerate(self.rocket.aerodynamic_surfaces)
            for time, active in self._surface_switches.get(surface, ())
        ]
        data = {
            "rocket": self.rocket,
            "env": self.env,
            "rail_length": self.rail_length,
            "inclination": self.inclination,
            "heading": self.heading,
            "initial_solution": self.initial_solution,
            "terminate_on_apogee": self.terminate_on_apogee,
            "max_time": self.max_time,
            "max_time_step": self.max_time_step,
            "min_time_step": self.min_time_step,
            "rtol": self.rtol,
            "atol": self.atol,
            "time_overshoot": self.time_overshoot,
            "name": self.name,
            "equations_of_motion": self.equations_of_motion,
            "ode_solver": self.ode_solver,
            "simulation_mode": self.simulation_mode,
            # The following outputs are essential to run all_info method
            "solution": self.solution,
            "out_of_rail_time": self.out_of_rail_time,
            "out_of_rail_time_index": self.out_of_rail_time_index,
            "tip_off_end_time": self.tip_off_end_time,
            "apogee_time": self.apogee_time,
            "apogee": self.apogee,
            "parachute_events": self.parachute_events,
            "impact_state": self.impact_state,
            "impact_velocity": self.impact_velocity,
            "x_impact": self.x_impact,
            "y_impact": self.y_impact,
            "t_final": self.t_final,
            "function_evaluations": self.function_evaluations,
            "ax": self.ax,
            "ay": self.ay,
            "az": self.az,
            "alpha1": self.alpha1,
            "alpha2": self.alpha2,
            "alpha3": self.alpha3,
            "R1": self.R1,
            "R2": self.R2,
            "R3": self.R3,
            "M1": self.M1,
            "M2": self.M2,
            "M3": self.M3,
            "net_thrust": self.net_thrust,
            "records": self.records,
            "event_outputs": self.event_outputs,
            "surface_switches": surface_switches,
            "tip_off_button_forces": self._tip_off_button_forces,
        }

        if kwargs.get("include_outputs", False):
            data.update(
                {
                    "time": self.time,
                    "out_of_rail_velocity": self.out_of_rail_velocity,
                    "out_of_rail_state": self.out_of_rail_state,
                    "tip_off_end_state": self.tip_off_end_state,
                    "apogee_x": self.apogee_x,
                    "apogee_y": self.apogee_y,
                    "apogee_state": self.apogee_state,
                    "x": self.x,
                    "y": self.y,
                    "z": self.z,
                    "vx": self.vx,
                    "vy": self.vy,
                    "vz": self.vz,
                    "e0": self.e0,
                    "e1": self.e1,
                    "e2": self.e2,
                    "e3": self.e3,
                    "w1": self.w1,
                    "w2": self.w2,
                    "w3": self.w3,
                    "altitude": self.altitude,
                    "mach_number": self.mach_number,
                    "stream_velocity_x": self.stream_velocity_x,
                    "stream_velocity_y": self.stream_velocity_y,
                    "stream_velocity_z": self.stream_velocity_z,
                    "free_stream_speed": self.free_stream_speed,
                    "angle_of_attack": self.angle_of_attack,
                    "static_margin": self.static_margin,
                    "stability_margin": self.stability_margin,
                    "latitude": self.latitude,
                    "longitude": self.longitude,
                }
            )

        return data

    @classmethod
    def from_dict(cls, data):
        return cls(
            rocket=data["rocket"],
            environment=data["env"],
            rail_length=data["rail_length"],
            inclination=data["inclination"],
            heading=data["heading"],
            initial_solution=None,
            terminate_on_apogee=data["terminate_on_apogee"],
            max_time=data["max_time"],
            max_time_step=data["max_time_step"],
            min_time_step=data["min_time_step"],
            rtol=data["rtol"],
            atol=data["atol"],
            time_overshoot=data["time_overshoot"],
            name=data["name"],
            equations_of_motion=data["equations_of_motion"],
            ode_solver=data.get("ode_solver", "LSODA"),
            simulation_mode=data.get("simulation_mode", "6DOF"),
        )

    @property
    @deprecated(
        reason="Flight.sensor_data is deprecated",
        version="v1.16.0",
        alternative="`flight.sensor_history` for each sensor's readings as "
        "Functions of time, or `flight.solution.sensors` for the readings",
    )
    def sensor_data(self):
        """What each sensor read over the flight, as in v1.13: a dictionary
        from the sensor object to its list of ``(time, *reading)`` tuples, or
        to one such list per position when the sensor was added to the rocket
        in more than one position.

        .. deprecated:: 1.15
           Use :attr:`sensor_history`, which gives each sensor's readings by
           name as Functions of time, or ``flight.solution.sensors`` for the
           readings themselves.
        """
        return _sensor_rows(self)

    @deprecated(
        reason="Controller observed variables are no longer supported.",
        version="v1.16.0",
        alternative="Record values with `context.record(...)` in the controller "
        "function and read them as `flight.records`",
    )
    def get_controller_observed_variables(self):
        """Retrieve the observed variables of each controller.

        For a controller function written the deprecated positional way, this
        is its ``observed_variables`` list, as in v1.13: the
        ``initial_observed_variables`` (if any), then every value it returned
        other than ``None``. For any other controller, it is an empty list:
        such a controller records values with ``context.record``, read after
        the flight in ``flight.records``.

        If there is only one controller, its list is returned directly. If
        there are multiple controllers, a list of lists is returned.

        Returns
        -------
        list
            The observed variables of each controller.
        """
        # pylint: disable-next=import-outside-toplevel
        from ..control._legacy import _PositionalController

        observed_variables = [
            c.controller_function.observed_variables
            if isinstance(c.controller_function, _PositionalController)
            else []
            for c in self.controllers
        ]
        return (
            observed_variables[0]
            if len(observed_variables) == 1
            else observed_variables
        )

    @deprecated(
        reason="This method is deprecated in version 1.13.0 and will be fully "
        "removed by version 1.15.0",
        alternative="rocketpy.utilities.calculate_stall_wind_velocity",
    )
    def calculate_stall_wind_velocity(self, stall_angle):
        """Calculate the maximum wind velocity before the angle of attack exceeds
        a desired angle, at the instant of departing rail launch. Can be helpful
        if you know the exact stall angle of all aerodynamics surfaces.

        .. deprecated:: 1.13.0
           This method is deprecated and will be fully removed by version
           1.15.0. Use :func:`rocketpy.utilities.calculate_stall_wind_velocity`
           instead.

        Parameters
        ----------
        stall_angle : float
            Angle, in degrees, for which you would like to know the maximum wind
            speed before the angle of attack exceeds it.

        Return
        ------
        float
            Maximum wind velocity, in m/s, at rail departure before the angle of
            attack exceeds ``stall_angle``.
        """
        # Imported lazily to avoid a circular import (utilities imports Flight).
        from rocketpy.utilities import (  # pylint: disable=import-outside-toplevel
            calculate_stall_wind_velocity,
        )

        w_v = calculate_stall_wind_velocity(self, stall_angle)
        # Display for interactive use, but also return the value so it is never
        # silently lost (it was previously only logged at INFO level).
        print(
            "Maximum wind velocity at Rail Departure time before angle "
            f"of attack exceeds {stall_angle:.3f}°: {w_v:.3f} m/s"
        )
        return w_v

    @deprecated(
        reason="Prefer direct pair iteration (for example zip(seq, seq[1:]))",
        version="v1.16.0",
        alternative="Use enumerate(zip(node_list, node_list[1:])) directly",
    )
    def time_iterator(self, node_list):
        """Deprecated helper to iterate over all but the last node."""
        i = 0
        while i < len(node_list) - 1:
            yield i, node_list[i]
            i += 1

    @staticmethod
    def FlightPhases(*_args, **_kwargs):  # pylint: disable=invalid-name
        warnings.warn(
            "FlightPhases is deprecated and will be removed in v1.16. "
            "Use _FlightPhases class directly.",
            DeprecationWarning,
        )

    @staticmethod
    def FlightPhase(*_args, **_kwargs):  # pylint: disable=invalid-name
        warnings.warn(
            "FlightPhase is deprecated and will be removed in v1.16. "
            "Use the _FlightPhase class directly.",
            DeprecationWarning,
        )

    @staticmethod
    def TimeNodes(*_args, **_kwargs):  # pylint: disable=invalid-name
        warnings.warn(
            "TimeNodes is deprecated and will be removed in v1.16. "
            "Use _TimeNodes class directly.",
            DeprecationWarning,
        )

    @staticmethod
    def TimeNode(*_args, **_kwargs):  # pylint: disable=invalid-name
        warnings.warn(
            "TimeNode is deprecated and will be removed in v1.16. "
            "Use the _TimeNode class directly.",
            DeprecationWarning,
        )
