"""Defines the StochasticParachute class."""

import warnings

from rocketpy.exceptions import StochasticTypeError, StochasticValueError
from rocketpy.rocket import Parachute

from .stochastic_model import StochasticModel, _sampler_seed


class StochasticParachute(StochasticModel):
    """A Stochastic Parachute class that inherits from StochasticModel.

    See Also
    --------
    :ref:`stochastic_model` and :class:`Parachute <rocketpy.rocket.Parachute>`

    Attributes
    ----------
    object : Parachute
        Parachute object to be used for validation.
    cd_s : tuple, list, int, float
        Drag coefficient of the parachute.
    trigger : list
        List of callables, string "apogee", ints/floats, or
        ``("time", t_deploy)`` tuples.
    sampling_rate : tuple, list, int, float
        Sampling rate of the parachute in seconds.
    lag : tuple, list, int, float
        Lag of the parachute in seconds.
    name : list[str]
        List with the name of the parachute object. This cannot be randomized.
    radius : tuple, list, int, float
        Radius of the parachute in meters.
    drag_coefficient : tuple, list, int, float
        Drag coefficient of the inflated canopy shape, used only when
        ``radius`` is not provided.
    height : tuple, list, int, float
        Height of the parachute in meters.
    porosity : tuple, list, int, float
        Porosity of the parachute.
    """

    def __init__(
        self,
        parachute,
        cd_s=None,
        trigger=None,
        sampling_rate=None,
        lag=None,
        noise=None,
        radius=None,
        drag_coefficient=None,
        height=None,
        porosity=None,
    ):
        """Initializes the Stochastic Parachute class.

        See Also
        --------
        :ref:`stochastic_model`

        Parameters
        ----------
        parachute : Parachute
            Parachute object to be used for validation.
        cd_s : tuple, list, int, float
            Drag coefficient of the parachute.
        trigger : list
            List of callables, string "apogee", ints/floats, or
            ``("time", t_deploy)`` tuples.
        sampling_rate : tuple, list, int, float
            Sampling rate of the parachute in seconds.
        lag : tuple, list, int, float
            Lag of the parachute in seconds. Pay special attention to ensure
            the lag will not assume negative values based on its mean and
            standard deviation.
        noise : list
            Deprecated, will be removed in v1.16. A list of tuples in the form
            of (mean, standard deviation, time-correlation), one of which is
            picked for each parachute that is created. A warning is raised
            when it is given. To trigger a parachute from a measurement with
            noise, add a Sensor such as a :class:`rocketpy.Barometer` to the
            rocket.
        radius : tuple, list, int, float
            Radius of the parachute in meters.
        drag_coefficient : tuple, list, int, float
            Drag coefficient of the inflated canopy shape, used only when
            ``radius`` is not provided.
        height : tuple, list, int, float
            Height of the parachute in meters.
        porosity : tuple, list, int, float
            Porosity of the parachute.
        """
        self.parachute = parachute
        self.cd_s = cd_s
        self.trigger = trigger
        self.sampling_rate = sampling_rate
        self.lag = lag
        self.noise = noise
        self.radius = radius
        self.drag_coefficient = drag_coefficient
        self.height = height
        self.porosity = porosity
        self._seed = None

        self._validate_trigger(trigger)
        self._validate_noise(noise)
        if noise is not None:
            warnings.warn(
                "The `noise` parameter on StochasticParachute is deprecated and "
                "will be removed in v1.16. Use a Sensor (e.g. a Barometer) with "
                "built-in noise instead.",
                FutureWarning,
                stacklevel=2,
            )
        super().__init__(
            parachute,
            cd_s=cd_s,
            trigger=trigger,
            sampling_rate=sampling_rate,
            lag=lag,
            noise=noise,
            name=None,
            radius=radius,
            drag_coefficient=drag_coefficient,
            height=height,
            porosity=porosity,
        )

    def _set_stochastic(self, seed=None):
        """Reseed parameter samplers and remember the seed for pressure noise.

        Parameters
        ----------
        seed : int, optional
            Seed for the random number generator and the derived parachute
            pressure-noise seed.
        """
        self._seed = seed
        super()._set_stochastic(seed)

    def _validate_trigger(self, trigger):
        """Validates the trigger input. If not None, it must be a non-empty
        list whose members are each a callable, the string "apogee", a height,
        or a ``("time", t_deploy)`` tuple. One of those is chosen per
        simulation.
        """
        if trigger is None:
            return

        error_msg = (
            "`trigger` must be a non-empty list whose members are "
            "callables, the string 'apogee', heights, or ('time', t_deploy)"
        )
        if not isinstance(trigger, list):
            raise StochasticTypeError(error_msg)
        if not trigger:
            raise StochasticValueError(error_msg)
        # Parachute decides what a valid trigger is. Each simulation draws one
        # member, so a bad one would otherwise fail only when it is drawn.
        for member in trigger:
            try:
                Parachute(self.parachute.name, 1.0, member, 100)
            except ValueError as error:
                raise StochasticTypeError(f"{error_msg}. {error}") from error

    def _validate_noise(self, noise):
        """Validates the noise input. If the noise input argument is not
        None, it must be a list of tuples in the form of
        (mean, standard deviation, time-correlation)
        """
        if noise is not None:
            if not (
                isinstance(noise, list)
                and all(isinstance(member, tuple) for member in noise)
            ):
                raise StochasticTypeError(
                    "`noise` must be a list of tuples in the form of "
                    "(mean, standard deviation, time-correlation)"
                )

    def create_object(self):
        """Creates and returns a Parachute object from the randomly generated
        input arguments.

        Returns
        -------
        parachute : Parachute
            Parachute object with the randomly generated input arguments.
        """
        generated_dict = next(self.dict_generator())
        # Tie pressure noise into the Monte Carlo seed tree when one is set.
        # Key by parachute name so drogue and main on the same rocket do not
        # share one noise stream.
        noise_seed = None
        if self._seed is not None:
            # Cut to 63 bits: the seed is recorded in the inputs, and pandas
            # reads JSON integers as int64.
            noise_seed = _sampler_seed(
                self._seed, ("pressure_noise", generated_dict["name"])
            ) & (2**63 - 1)
            # Recorded with the seed, or the inputs describe a parachute with
            # noise nobody can reproduce. Rebuild it with Parachute.from_dict.
            self._record_draw({**generated_dict, "seed": noise_seed})
        with warnings.catch_warnings():
            # The noise was already warned about, when it was first given
            warnings.simplefilter("ignore", FutureWarning)
            parachute = Parachute(**generated_dict)
        if noise_seed is not None:
            parachute._set_noise_seed(noise_seed)
        return parachute
