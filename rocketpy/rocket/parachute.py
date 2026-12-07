import warnings
from inspect import signature
from numbers import Real

import numpy as np

from rocketpy.tools import from_hex_decode, to_hex_encode

from ..mathutils.function import Function, funcify_method
from ..prints.parachute_prints import _ParachutePrints
from ..simulation.events.event import PRESETS, Event
from ..simulation.helpers.dynamics import PARACHUTE_DYNAMICS


def _deploy_now(_context):
    """The trigger of a parachute that was already deployed before a split."""
    return True


class Parachute:
    """Keeps information of the parachute, which is modeled as a hemispheroid.

    Attributes
    ----------
    Parachute.name : string
        Parachute name, such as drogue and main. Has no impact in
        simulation, as it is only used to display data in a more
        organized matter.
    Parachute.cd_s : float
        Drag coefficient times reference area for parachute. It has units of
        area and must be given in squared meters.
    Parachute.trigger : callable, float, str, tuple
        This parameter defines the trigger condition for the parachute ejection
        system. It can be one of the following:

        - A callable function ``trigger(context)`` that returns ``True`` if the
          parachute ejection system should be triggered and ``False``
          otherwise. The parachute is wrapped in an :class:`rocketpy.Event`,
          so ``context`` holds the same values as any event trigger receives,
          including ``context.state``, ``context.pressure``,
          ``context.height_agl``, ``context.sensors``, ``context.time``,
          ``context.rocket`` and ``context.environment``.
          See :ref:`triggerdetails` for how to write a trigger and the values
          it can read. The function is called according to the specified
          sampling rate.

          .. deprecated:: 1.13
              Defining the trigger with positional arguments
              ``(p, h, y[, sensors][, u_dot])`` is deprecated and emits a
              ``DeprecationWarning``; use ``trigger(context)`` instead.

        - A float value, representing an absolute height in meters. In this
          case, the parachute will be ejected when the rocket reaches this height
          above ground level while descending.

        - The string "apogee" which triggers the parachute at apogee, i.e.,
          when the rocket reaches its highest point and starts descending.

        - A tuple ``("time", t_deploy)`` where ``t_deploy`` is the flight time
          in seconds at or after which the parachute triggers (from ``t = 0``
          at flight start). It must be positive and fall after both rail
          buttons leave the rail, or ``Flight`` raises. Useful for fixed delay charges that
          start at ignition/launch. For a motor delay charge that starts at
          burnout, pass ``("time", motor.burn_out_time + delay)``.


    Parachute.triggerfunc : function
        Trigger function created from the trigger used to evaluate the trigger
        condition for the parachute ejection system. It is a callable that
        receives the event ``context`` (pressure, height above ground level,
        state vector, sensors, etc.) and returns ``True`` if the parachute
        ejection system should be triggered and ``False`` otherwise.

        .. note:

            The function will be called according to the sampling rate specified.

    Parachute.sampling_rate : float
        Sampling rate, in Hz, for the trigger function.
    Parachute.lag : float
        Time, in seconds, between the parachute ejection system is triggered
        and the parachute is fully opened.
    Parachute.noise : tuple, list
        Deprecated, will be removed in v1.16. The
        ``(mean, standard deviation, time-correlation)`` values, in Pa, of
        the noise added to the pressure the trigger is given. Use a Sensor
        with built-in noise instead.
    Parachute.noise_bias : float
        Deprecated. First value of ``noise``, in Pa.
    Parachute.noise_deviation : float
        Deprecated. Second value of ``noise``, in Pa.
    Parachute.noise_corr : tuple, list
        Deprecated. Correlation pair computed from the third value of
        ``noise``.
    Parachute.noise_signal : list
        Deprecated. Always empty, since the noise is no longer recorded.
    Parachute.noisy_pressure_signal : list
        Deprecated. Always empty, since no pressure signal is recorded.
    Parachute.clean_pressure_signal : list
        Deprecated. Always empty, since no pressure signal is recorded.
    Parachute.noise_signal_function : Function
        Deprecated. Function of ``noise_signal``.
    Parachute.noisy_pressure_signal_function : Function
        Deprecated. Function of ``noisy_pressure_signal``.
    Parachute.clean_pressure_signal_function : Function
        Deprecated. Function of ``clean_pressure_signal``.
    Parachute.drag_coefficient : float
        Drag coefficient of the inflated canopy shape, used only when
        ``radius`` is not provided to estimate the parachute radius from
        ``cd_s``: ``R = sqrt(cd_s / (drag_coefficient * pi))``. Typical
        values: 1.4 for hemispherical canopies (default), 0.75 for flat
        circular canopies, 1.5 for extended-skirt canopies.
    Parachute.radius : float
        Length of the non-unique semi-axis (radius) of the inflated hemispheroid
        parachute in meters. If not provided at construction time, it is
        estimated from ``cd_s`` and ``drag_coefficient``.
    Parachute.height : float
        Length of the unique semi-axis (height) of the inflated hemispheroid
        parachute in meters.
    Parachute.porosity : float
        Geometric porosity of the canopy (ratio of open area to total canopy
        area), in [0, 1]. Affects only the added-mass scaling during descent;
        it does not change ``cd_s`` (drag). The default value of 0.0432 is
        chosen so that the resulting ``added_mass_coefficient`` equals
        approximately 1.0 ("neutral" added-mass behavior).
    Parachute.added_mass_coefficient : float
        Coefficient used to calculate the added-mass due to dragged air. It is
        calculated from the porosity of the parachute.
    """

    def __init__(
        self,
        name,
        cd_s,
        trigger,
        sampling_rate,
        lag=0,
        noise=(0, 0, 0),
        radius=None,
        height=None,
        porosity=0.0432,
        drag_coefficient=1.4,
    ):
        """Initializes Parachute class.

        Parameters
        ----------
        name : string
            Parachute name, such as drogue and main. Has no impact in
            simulation, as it is only used to display data in a more
            organized matter.
        cd_s : float
            Drag coefficient times reference area of the parachute.
        trigger : callable, float, str, tuple
            Defines the trigger condition for the parachute ejection system. It
            can be one of the following:

            - A float value, representing an absolute height in meters. In this
              case, the parachute will be ejected when the rocket reaches this
              height above ground level while descending.
            - The string "apogee" which triggers the parachute at apogee, i.e.,
              when the rocket reaches its highest point and starts descending.
            - A tuple ``("time", t_deploy)`` that triggers when flight time
              ``t >= t_deploy`` (seconds from flight start). It must be
              positive and after both rail buttons leave the rail, or
              ``Flight`` raises. For a
              delay charge referenced to motor burnout, use
              ``("time", motor.burn_out_time + delay)``.
            - A callable function ``trigger(context)`` that returns ``True``
              when the parachute ejection system should be triggered and
              ``False`` otherwise. ``context`` holds the simulation values
              at the moment of the check, read as
              ``context.pressure`` (Pa), ``context.height_agl`` (m),
              ``context.state.vz`` (m/s), ``context.previous_state`` and so on.
              See :ref:`triggerdetails` for how to write a trigger and the
              values it can read.
              The legacy form ``trigger(p, h, y[, sensors][, u_dot])``,
              taking the freestream pressure in Pa, the height above ground
              level in m, the state vector and optionally the sensors and the
              state derivative, still works but is deprecated. With four
              arguments, a fourth one named ``u_dot``, ``udot``, ``acc`` or
              ``acceleration`` receives the state derivative instead of the
              sensors.
        sampling_rate : float
            Sampling rate in which the parachute trigger will be checked at.
            It is used to simulate the refresh rate of onboard sensors such
            as barometers. Default value is 100. Value must be given in hertz.
        lag : float, optional
            Time between the parachute ejection system is triggered and the
            parachute is fully opened. During this time, the simulation will
            consider the rocket as flying without a parachute. Default value
            is 0. Must be given in seconds.
        noise : tuple, list, optional
            Deprecated, will be removed in v1.16. A list in the format
            (mean, standard deviation, time-correlation), in Pa. The values
            are used to add noise to the pressure passed to a trigger written
            as ``trigger(p, h, y)``, and to the height, worked out from that
            pressure, that such a trigger and a trigger given as a height
            use. A trigger written as ``trigger(context)`` reads the pressure
            and height without noise. A warning is raised if any of the three
            values is not zero. To trigger a parachute from a measurement with
            noise, add a Sensor such as a :class:`rocketpy.Barometer` to the
            rocket and read it inside the trigger function. The noise is
            reproducible only through the seed a ``MonteCarlo`` run records,
            or with ``from_dict`` on a dict that carries one;
            ``numpy.random.seed`` does not affect it. Default value is
            ``(0, 0, 0)``.
        radius : float, optional
            Length of the non-unique semi-axis (radius) of the inflated
            hemispheroid parachute. If not provided, it is estimated from
            ``cd_s`` and ``drag_coefficient`` using:
            ``radius = sqrt(cd_s / (drag_coefficient * pi))``.
            Units are in meters.
        height : float, optional
            Length of the unique semi-axis (height) of the inflated hemispheroid
            parachute. Default value is the radius of the parachute.
            Units are in meters.
        porosity : float, optional
            Geometric porosity of the canopy (ratio of open area to total
            canopy area), in [0, 1]. Affects only the added-mass scaling
            during descent; it does not change ``cd_s`` (drag). The default
            value of 0.0432 is chosen so that the resulting
            ``added_mass_coefficient`` equals approximately 1.0 ("neutral"
            added-mass behavior).
        drag_coefficient : float, optional
            Drag coefficient of the inflated canopy shape, used only when
            ``radius`` is not provided. It relates the aerodynamic ``cd_s``
            to the physical canopy area via
            ``cd_s = drag_coefficient * pi * radius**2``. Typical values:

            - **1.4** — hemispherical canopy (default, NASA SP-8066)
            - **0.75** — flat circular canopy
            - **1.5** — extended-skirt canopy

            Has no effect when ``radius`` is explicitly provided.
        """

        # Save arguments as attributes
        self.name = name
        self.cd_s = cd_s
        self.trigger = trigger
        self.sampling_rate = sampling_rate
        self.lag = lag
        self.noise = noise
        self.drag_coefficient = drag_coefficient
        self.porosity = porosity

        # Initialize derived attributes
        self.radius = self.__resolve_radius(radius, cd_s, drag_coefficient)
        self.height = height or self.radius
        self.added_mass_coefficient = 1.068 * (
            1 - 1.465 * porosity - 0.25975 * porosity**2 + 1.2626 * porosity**3
        )
        self.__init_noise(noise)
        self.__evaluate_trigger_function(trigger)
        self.event = self.to_event()

        # Prints and plots
        self.prints = _ParachutePrints(self)

    def _copy_for_flight(self, trigger=None, lag=None):
        """Copy the configuration with fresh pressure histories and event callbacks.

        ``trigger`` and ``lag`` replace this parachute's own when given, e.g.
        for a parachute that was already deployed when a Mission splits.
        """
        parachute = type(self)(
            name=self.name,
            cd_s=self.cd_s,
            trigger=self.trigger if trigger is None else trigger,
            sampling_rate=self.sampling_rate,
            lag=self.lag if lag is None else lag,
            noise=self.noise,
            radius=self.radius,
            height=self.height,
            porosity=self.porosity,
            drag_coefficient=self.drag_coefficient,
        )
        if self._seed is not None:
            parachute._set_noise_seed(self._seed)
        return parachute

    def _deployed_copy(self, time, lag):
        """A copy that deploys at ``time`` and finishes opening ``lag``
        seconds later, for a flight that continues one in which this
        parachute had already deployed.

        A sampled event is checked at the multiples of its sampling interval,
        so an interval of ``time`` puts the copy's first check there. Copies
        deployed at the same time apply in decreasing ``lag``: Flight inserts
        each new phase right after the current one, so that order leaves the
        phases sorted.
        """
        parachute = self._copy_for_flight(trigger=_deploy_now, lag=lag)
        event = parachute.event
        event.sampling_rate = 1 / time
        event.sampling_interval = time
        # After the sensors (1), and no later than the other parachutes (2)
        event.priority = 2 - lag / (1 + lag)
        return parachute

    def __resolve_radius(self, radius, cd_s, drag_coefficient):
        """Resolves parachute radius from input or aerodynamic relation."""
        if radius is not None:
            return radius

        # cd_s = Cd * S = Cd * pi * R^2  =>  R = sqrt(cd_s / (Cd * pi))
        return np.sqrt(cd_s / (drag_coefficient * np.pi))

    def __init_noise(self, noise):
        """Initializes all noise-related attributes.

        Parameters
        ----------
        noise : tuple, list
            List in the format (mean, standard deviation, time-correlation).
        """
        if noise[0] != 0 or noise[1] != 0 or noise[2] != 0:
            warnings.warn(
                "The `noise` parameter on Parachute is deprecated and will be "
                "removed in v1.16. Use a Sensor (e.g. a Barometer) with "
                "built-in noise instead, and read the noisy measurement via "
                "`context.sensors` in your trigger function.",
                # FutureWarning, not DeprecationWarning: Python hides the
                # latter unless it points at the user's own script, which it
                # does not when the parachute comes from Rocket.add_parachute.
                FutureWarning,
                stacklevel=3,
            )
        # The three signals are no longer recorded. They are kept, empty, so
        # that code reading them keeps working until v1.16.
        self.noise_signal = []
        self.noisy_pressure_signal = []
        self.clean_pressure_signal = []
        self.noise_bias = noise[0]
        self.noise_deviation = noise[1]
        self.noise_corr = (noise[2], (1 - noise[2] ** 2) ** 0.5)
        self._has_noise = any(noise)
        # A generator of the parachute's own, so numpy's global one is not moved
        # and a Monte Carlo run can reproduce the deployment (see #1091)
        self._seed = None
        self._rng = np.random.default_rng()
        self._last_noise = self._rng.normal(noise[0], noise[1])

    def _set_noise_seed(self, seed):
        """Reseeds the noise and redraws its first sample, before any Flight.
        Used by ``StochasticParachute`` and ``from_dict``."""
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self._last_noise = self._rng.normal(self.noise_bias, self.noise_deviation)

    def _noisy_pressure_and_height(self, context):
        """Return the pressure, in Pa, with the deprecated ``noise`` added, and
        the height above ground level, in m, worked out from that pressure."""
        alpha, beta = self.noise_corr
        self._last_noise = alpha * self._last_noise + beta * self._rng.normal(
            self.noise_bias, self.noise_deviation
        )
        pressure = context.pressure + self._last_noise
        environment = context["environment"]
        height = environment.barometric_height.get_value_opt(pressure)
        return pressure, height - environment.elevation

    def __evaluate_trigger_function(self, trigger):
        """Sets triggerfunc and _trigger_is_positional based on trigger type."""
        # Case 1: The parachute is deployed by a custom function
        if callable(trigger):
            sig = signature(trigger)
            parameters = list(sig.parameters.values())
            positional_param_count = sum(
                parameter.kind
                in (
                    parameter.POSITIONAL_ONLY,
                    parameter.POSITIONAL_OR_KEYWORD,
                )
                for parameter in parameters
            )
            accepts_var_positional = any(
                parameter.kind == parameter.VAR_POSITIONAL for parameter in parameters
            )

            if positional_param_count >= 3 or accepts_var_positional:
                # Legacy positional-style trigger: (p, h, y[, sensors][, u_dot])
                warnings.warn(
                    "Positional-argument parachute triggers (e.g. `trigger(p, h, y)`) "
                    "are deprecated and will be removed in v1.16. Define the trigger "
                    "as `trigger(context)` and read values such as "
                    "`context.pressure`, `context.height_agl`, `context.state` "
                    "and `context.state_dot`. See the Event documentation for "
                    "the full list of available values.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                self.triggerfunc = self.__legacy_triggerfunc(
                    trigger, parameters, positional_param_count, accepts_var_positional
                )
                self._trigger_is_positional = True
                return
            elif positional_param_count == 1:
                # trigger(context): already has the shape an Event calls.
                triggerfunc = trigger
                self._trigger_is_positional = False
            else:
                raise ValueError(
                    f"Unable to set the trigger function for parachute '{self.name}'. "
                    "A trigger function must take the event context as its single "
                    "argument, like `def trigger(context): ...`."
                )

            self.triggerfunc = triggerfunc

        # Case 2: The parachute is deployed at a given height. Real accepts NumPy
        # numbers; bool is an int but not a height
        elif isinstance(trigger, Real) and not isinstance(trigger, bool):

            def triggerfunc(context):
                if context["canonical_state"][5] >= 0:
                    return False
                if self._has_noise:
                    return self._noisy_pressure_and_height(context)[1] < trigger
                return context["height_agl"] < trigger

            self.triggerfunc = triggerfunc
            self._trigger_is_positional = False

        # Case 3: The parachute is deployed at apogee
        elif isinstance(trigger, str) and trigger.lower() == "apogee":
            # The same condition an Event with trigger="apogee" uses. It holds
            # from the apogee on; the parachute's event fires only once
            self.triggerfunc = PRESETS["apogee"]
            self._trigger_is_positional = False

        # Case 4: The parachute is deployed at a fixed flight time
        elif (
            isinstance(trigger, (tuple, list))
            and len(trigger) == 2
            and isinstance(trigger[0], str)
            and trigger[0].lower() == "time"
        ):
            # A number, as for a height. A string delay is refused, not converted.
            if not isinstance(trigger[1], Real) or isinstance(trigger[1], bool):
                raise ValueError(
                    f"Unable to set the trigger function for parachute '{self.name}'. "
                    + "Time trigger delay must be a positive number of seconds, "
                    + f"got {trigger[1]!r}."
                )
            t_deploy = float(trigger[1])
            if t_deploy <= 0:
                raise ValueError(
                    f"Unable to set the trigger function for parachute '{self.name}'. "
                    + "Time trigger delay must be positive, "
                    + f"got {t_deploy}."
                )

            def triggerfunc(context):
                return context["time"] >= t_deploy

            self.triggerfunc = triggerfunc
            self._trigger_is_positional = False

        # Case 5: Invalid trigger input
        else:
            raise ValueError(
                f"Unable to set the trigger function for parachute '{self.name}'. "
                + "Trigger must be a callable, a float value, the string 'apogee', "
                + "or a tuple ('time', t_deploy). "
                + "See the Parachute class documentation for more information."
            )

    @staticmethod
    def __legacy_triggerfunc(
        trigger, parameters, positional_param_count, accepts_var_positional
    ):
        """Wrap a deprecated positional trigger as ``(p, h, y, sensors, u_dot)``.

        A trigger with four arguments gets the state derivative instead of the
        sensors when its fourth argument is named like an acceleration.
        """
        names = [parameter.name.lower() for parameter in parameters]
        acceleration_names = ("u_dot", "udot", "acc", "acceleration")
        if accepts_var_positional:

            def triggerfunc(p, h, y, sensors, u_dot):  # pylint: disable=unused-argument
                return trigger(p, h, y, sensors)

            expects_udot = False
        elif positional_param_count == 3:

            def triggerfunc(p, h, y, sensors, u_dot):  # pylint: disable=unused-argument
                return trigger(p, h, y)

            expects_udot = False
        elif positional_param_count == 4 and names[3] in acceleration_names:

            def triggerfunc(p, h, y, sensors, u_dot):  # pylint: disable=unused-argument
                return trigger(p, h, y, u_dot)

            expects_udot = True
        elif positional_param_count == 4:

            def triggerfunc(p, h, y, sensors, u_dot):  # pylint: disable=unused-argument
                return trigger(p, h, y, sensors)

            expects_udot = False
        else:

            def triggerfunc(p, h, y, sensors, u_dot):
                return trigger(p, h, y, sensors, u_dot)

            expects_udot = True
        # Read by the event, so the derivative is worked out only when needed
        triggerfunc._expects_udot = expects_udot
        return triggerfunc

    def to_event(self):
        """Create an Event wrapper for this parachute trigger/callback pair.

        Returns
        -------
        Event
            Event object that encapsulates parachute trigger evaluation and
            deployment phase transitions.
        """

        if self._trigger_is_positional:

            def trigger_event_wrapper(context):
                if self._has_noise:
                    pressure, height = self._noisy_pressure_and_height(context)
                else:
                    pressure, height = context.pressure, context["height_agl"]
                u_dot = (
                    context["canonical_state_dot"]
                    if self.triggerfunc._expects_udot
                    else None
                )
                return self.triggerfunc(
                    pressure,
                    height,
                    context["canonical_state"],
                    [sensor for sensor, _ in context["sensors"].values()],
                    u_dot,
                )
        else:
            trigger_event_wrapper = self.triggerfunc

        def trigger_callback(context):
            # The flight notes the deployment in its parachute_events when it
            # applies this command
            context["event"].commands.set_dynamics(PARACHUTE_DYNAMICS, parachute=self)
            context["event"].commands.start_flight_phase(
                f"{self.name}_parachute_descent",
                lag=self.lag,
            )

        return Event(
            trigger=trigger_event_wrapper,
            callback=trigger_callback,
            name=f"{self.name} Parachute Deployment",
            sampling_rate=self.sampling_rate,
            trigger_only_once=True,
            time_overshootable=True,
            priority=2,
        )

    def _reset_signals(self):
        """Resets the noise, clean pressure signal and noisy pressure signal
        attributes to their initial state. This is used when running multiple
        simulations with the same parachute object.
        """
        self._last_noise = self._rng.normal(self.noise_bias, self.noise_deviation)
        self.noise_signal = []
        self.noisy_pressure_signal = []
        self.clean_pressure_signal = []
        try:
            del self.noise_signal_function
            del self.clean_pressure_signal_function
            del self.noisy_pressure_signal_function
        except AttributeError:
            pass

    def __str__(self):
        """Returns a string representation of the Parachute class.

        Returns
        -------
        string
            String representation of Parachute class. It is human readable.
        """
        return f"Parachute {self.name.title()} with a cd_s of {self.cd_s:.4f} m2"

    def __repr__(self):
        """Representation method for the class, useful when debugging."""
        return (
            f"<Parachute {self.name} "
            + f"(cd_s = {self.cd_s:.4f} m2, trigger = {self.trigger})>"
        )

    @funcify_method("Time (s)", "Pressure Noise (Pa)", "linear", "constant")
    def noise_signal_function(self):
        warnings.warn(
            "noise_signal_function is deprecated and will be removed in v1.16. "
            "Use a Sensor with built-in noise instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.noise_signal

    @funcify_method("Time (s)", "Pressure - Without Noise (Pa)", "linear", "constant")
    def clean_pressure_signal_function(self):
        warnings.warn(
            "clean_pressure_signal_function is deprecated and will be removed "
            "in v1.16. Use a Sensor with built-in noise instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return Function(self.clean_pressure_signal)

    @funcify_method("Time (s)", "Pressure - With Noise (Pa)", "linear", "constant")
    def noisy_pressure_signal_function(self):
        warnings.warn(
            "noisy_pressure_signal_function is deprecated and will be removed "
            "in v1.16. Use a Sensor with built-in noise instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.clean_pressure_signal_function + self.noise_signal_function

    def info(self):
        """Prints information about the Parachute class."""
        self.prints.all()

    def all_info(self):
        """Prints all information about the Parachute class."""
        self.info()
        # self.plots.all() # TODO: Parachutes still doesn't have plots

    def to_dict(self, **kwargs):
        allow_pickle = kwargs.get("allow_pickle", True)
        trigger = self.trigger

        if callable(self.trigger) and not isinstance(self.trigger, Function):
            if allow_pickle:
                trigger = to_hex_encode(trigger)
            else:
                trigger = trigger.__name__

        data = {
            "name": self.name,
            "cd_s": self.cd_s,
            "trigger": trigger,
            "sampling_rate": self.sampling_rate,
            "lag": self.lag,
            "noise": self.noise,
            "radius": self.radius,
            "drag_coefficient": self.drag_coefficient,
            "height": self.height,
            "porosity": self.porosity,
            "seed": self._seed,
        }

        return data

    @classmethod
    def from_dict(cls, data):
        trigger = data["trigger"]

        try:
            trigger = from_hex_decode(trigger)
        except (TypeError, ValueError):
            pass

        parachute = cls(
            name=data["name"],
            cd_s=data["cd_s"],
            trigger=trigger,
            sampling_rate=data["sampling_rate"],
            lag=data["lag"],
            noise=data.get("noise", (0, 0, 0)),
            radius=data.get("radius", None),
            drag_coefficient=data.get("drag_coefficient", 1.4),
            height=data.get("height", None),
            porosity=data.get("porosity", 0.0432),
        )
        # Dicts written before the seed was recorded have none.
        if data.get("seed") is not None:
            parachute._set_noise_seed(data["seed"])

        return parachute
