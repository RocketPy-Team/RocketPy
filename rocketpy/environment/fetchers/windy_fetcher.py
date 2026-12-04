"""Fetch weather data from the Windy.com Point Forecast API."""

import os
import warnings

import requests

from rocketpy.tools import exponential_backoff

WINDY_POINT_FORECAST_URL = "https://api.windy.com/api/point-forecast/v2"
WINDY_TIMEOUT_SECONDS = 30
WINDY_PRESSURE_LEVELS = (
    1000,
    950,
    925,
    900,
    850,
    800,
    700,
    600,
    500,
    400,
    300,
    200,
    150,
)
# Model names RocketPy accepts, case-insensitively, mapped to the API's names.
WINDY_MODELS = {"gfs": "gfs", "iconeu": "iconEu"}


@exponential_backoff(max_attempts=3, base_delay=2, max_delay=30)
def _post_point_forecast(body):
    """Posts the request, retrying only network failures and server errors."""
    response = requests.post(
        WINDY_POINT_FORECAST_URL, json=body, timeout=WINDY_TIMEOUT_SECONDS
    )
    if response.status_code >= 500:
        response.raise_for_status()
    return response


def _error_message(response):
    """The ``message`` of a Windy error body, or the raw text."""
    try:
        body = response.json()
    except ValueError:
        return response.text
    if isinstance(body, dict):
        return body.get("message", response.text)
    return response.text


def fetch_atmospheric_data_from_windy(lat, lon, model, api_key=None):
    """Fetches a pressure-level forecast from the Windy.com Point Forecast API.

    Parameters
    ----------
    lat : float
        The latitude of the location.
    lon : float
        The longitude of the location.
    model : str
        The Windy model, ``"GFS"`` or ``"ICONEU"`` (case-insensitive). The
        API's own spelling, such as ``"iconEu"``, is also accepted.
    api_key : str, optional
        A Windy Point Forecast API key, from https://api.windy.com/keys.
        Defaults to the ``WINDY_API_KEY`` environment variable.

    Returns
    -------
    dict
        The API response: ``ts`` (epoch milliseconds), ``units`` and one array
        per ``{parameter}-{level}`` key, such as ``"temp-850h"``.

    Raises
    ------
    ValueError
        If no API key is given, Windy rejects the request (e.g. an invalid
        key), the model has no data for the location, or the response is not
        a forecast.
    RuntimeError
        If Windy cannot be reached or keeps failing on its side.
    """
    model = WINDY_MODELS.get(model.lower(), model)
    api_key = api_key or os.environ.get("WINDY_API_KEY")
    if not api_key:
        raise ValueError(
            "Windy requires a Point Forecast API key. Pass it via "
            "set_atmospheric_model(type='Windy', api_key=...) or set the "
            "WINDY_API_KEY environment variable. Get one at "
            "https://api.windy.com/keys."
        )
    body = {
        "lat": lat,
        "lon": lon,
        "model": model,
        "parameters": ["temp", "wind", "gh", "pressure"],
        "levels": ["surface"] + [f"{level}h" for level in WINDY_PRESSURE_LEVELS],
        "key": api_key,
    }
    try:
        response = _post_point_forecast(body)
    except requests.exceptions.RequestException as e:
        raise RuntimeError(
            f"Could not get the '{model}' forecast from Windy: {e}"
        ) from e

    if response.status_code == 204:
        raise ValueError(
            f"Windy has no '{model}' forecast for latitude {lat} and longitude "
            f"{lon}. Check that the launch site is inside the model's domain "
            "(ICON-EU covers only Europe)."
        )
    if response.status_code != 200:
        raise ValueError(
            f"Windy rejected the '{model}' forecast request "
            f"(HTTP {response.status_code}): {_error_message(response)}"
        )
    try:
        data = response.json()
    except ValueError as e:
        raise ValueError(
            f"Windy answered the '{model}' forecast request with a body that "
            f"is not JSON: {response.text[:200]}"
        ) from e
    if not isinstance(data, dict) or "ts" not in data or "units" not in data:
        raise ValueError(
            f"Windy answered the '{model}' forecast request without a "
            f"forecast: {str(data)[:200]}"
        )
    # Testing keys get shuffled, altered data, flagged only by this field.
    if data.get("warning"):
        warnings.warn(f"Windy: {data['warning']}", UserWarning)
    return data
