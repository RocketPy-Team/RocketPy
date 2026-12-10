"""Vehicle composition layer for multistage rockets and deployable payloads."""

from rocketpy.rocket.multistage.deployable import Deployable
from rocketpy.rocket.multistage.geometry import axial_extent
from rocketpy.rocket.multistage.multistage_rocket import MultiStageRocket
from rocketpy.rocket.multistage.separable_body import SeparableBody
from rocketpy.rocket.multistage.stage import Stage
from rocketpy.rocket.multistage.staging_events import (
    after_burnout,
    at_altitude,
    at_apogee,
    at_time,
)
