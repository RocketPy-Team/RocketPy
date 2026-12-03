"""Fetch weather data from the Windy.com Point Forecast API."""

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


@exponential_backoff(max_attempts=3, base_delay=2, max_delay=30)
def _post_point_forecast(body):
    """Posts the request, retrying only network failures and server errors."""
    response = requests.post(
        WINDY_POINT_FORECAST_URL, json=body, timeout=WINDY_TIMEOUT_SECONDS
    )
    if response.status_code >= 500:
        response.raise_for_status()
    return response


def fetch_atmospheric_data_from_windy(lat, lon, model, api_key):
    """Fetches a pressure-level forecast from the Windy.com Point Forecast API.

    Parameters
    ----------
    lat : float
        The latitude of the location.
    lon : float
        The longitude of the location.
    model : str
        The Windy model name, as the API spells it, e.g. ``"gfs"`` or
        ``"iconEu"``.
    api_key : str
        A Windy Point Forecast API key, from https://api.windy.com/keys.

    Returns
    -------
    dict
        The API response: ``ts`` (epoch milliseconds), ``units`` and one array
        per ``{parameter}-{level}`` key, such as ``"temp-850h"``.

    Raises
    ------
    ValueError
        If Windy rejects the request (e.g. an invalid key) or the model has no
        data for the requested parameters.
    RuntimeError
        If Windy cannot be reached or keeps failing on its side.
    """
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
        raise ValueError(f"Windy has no forecast data for the '{model}' model.")
    if response.status_code != 200:
        try:
            message = response.json().get("message", response.text)
        except ValueError:
            message = response.text
        raise ValueError(
            f"Windy rejected the '{model}' forecast request "
            f"(HTTP {response.status_code}): {message}"
        )
    return response.json()
