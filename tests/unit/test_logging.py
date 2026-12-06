"""Unit tests for the messages RocketPy logs."""

import logging

from rocketpy.simulation.helpers.flight_phase import _FlightPhases


def test_phase_collision_emits_warning(caplog):
    """A flight-phase time collision is reported through the logger."""
    phases = _FlightPhases(
        t_initial=0.0,
        initial_dynamics=lambda *args, **kwargs: None,
        max_time=10.0,
    )
    with caplog.at_level(logging.WARNING, logger="rocketpy"):
        phases.display_warning("together", "preceding")

    messages = [record.getMessage() for record in caplog.records]
    assert any("multiple events being triggered simultaneously" in m for m in messages)
