.. _forecast:

Forecasts
=========

Weather forecasts can be used to set the atmospheric model in RocketPy.

Here, we will showcase how to import global forecasts such as GFS, as well as
local forecasts like RAP, HRRR and RRFS for North America, all available through
OPeNDAP on the `UCAR THREDDS <https://thredds.ucar.edu/>`_ server.
Other generic forecasts can also be imported.

.. important::

    As a rule of thumb, forecasts can only be done for future dates. \
    If you want to simulate your rocket launch using past data, you should use \
    :ref:`reanalysis` or :ref:`soundings`.

.. tip::

    The models on this page are fetched over OPeNDAP, which requires the
    ``netCDF4`` library and can be slow. For a lighter alternative that serves
    the same kind of pressure-level forecast as plain JSON, see
    :ref:`open_meteo`.

.. note::

    Within one Python session, RocketPy keeps in memory the forecasts it
    downloaded with the shortcuts on this page (``file="GFS"``, ``"RAP"`` and
    so on), so that asking again for the same forecast, as when a notebook
    cell is run again, takes a couple of seconds instead of a full download.
    When the same model, place and launch time are asked for again, it asks
    the server which model run is current and downloads the data again only
    if the server published something new. Each forecast takes about 50 kB of
    memory and the 100 most recent ones are kept.

    To keep forecasts between sessions, pass ``cache=True``:

    .. code-block:: python

        env.set_atmospheric_model(type="Forecast", file="GFS", cache=True)

    The forecast is then also saved on disk, in the cache folder of your
    system (``~/.cache/rocketpy`` on Linux), and a later session uses it while
    the server says its model run is still the latest one. If the server
    cannot be reached, the saved forecast is used anyway, with a warning that
    it may not be the latest. A warning tells you every time a saved forecast
    is used, and forecasts saved more than 7 days ago are deleted. Without
    ``cache=True`` nothing is saved on disk.


.. note::

    The examples on this page are shown as static code (they are not executed
    during the documentation build) because they download live data. Run them
    locally to see the resulting atmospheric plots.

.. _global-forecast-system:

Global Forecast System (GFS)
----------------------------

GFS is NOAA's global numerical weather prediction model. It provides worldwide
atmospheric forecasts and is usually a good default choice when you need broad
coverage, consistent availability, and launch planning several days ahead.

Using the latest forecast from GFS is simple.
Set the atmospheric model to ``forecast`` and specify that GFS is the file you want.
Note that since data is downloaded from a remote OPeNDAP server, this line of code can
take longer than usual.

.. code-block:: python

    from datetime import datetime, timedelta
    from rocketpy import Environment

    tomorrow = datetime.now() + timedelta(days=1)
    
    env_gfs = Environment(date=tomorrow)

    env_gfs.set_atmospheric_model(type="forecast", file="GFS")

    env_gfs.plots.atmospheric_model()

.. note::

    The GFS model is updated every 6 hours. It is a global model with a resolution \
    of 0.25° x 0.25°, capable of forecasting up to 10 days into the future. \
    For more information, visit the \
    `GFS overview page <https://www.emc.ncep.noaa.gov/emc/pages/numerical_forecast_systems/gfs.php>`_.


Artificial Intelligence Global Forecast System (AIGFS)
------------------------------------------------------

AIGFS is a global AI-based forecast product distributed through the same THREDDS
ecosystem used by other RocketPy forecast inputs. It is useful when you want a
global forecast alternative to traditional physics-only models.

RocketPy supports the latest AIGFS global forecast through THREDDS.

.. code-block:: python

    env_aigfs = Environment(date=tomorrow)
    env_aigfs.set_atmospheric_model(type="forecast", file="AIGFS")
    env_aigfs.plots.atmospheric_model()

.. note::

    AIGFS is currently available as a global 0.25 degree forecast product on
    UCAR THREDDS.


North American Mesoscale Forecast System (NAM)
----------------------------------------------

NAM is a regional forecast model focused on North America.

.. danger::

    **NAM shortcut unavailable**: UCAR THREDDS stopped publishing NAM on
    2026-11-03, so ``file="NAM"`` now raises a ``ValueError``. NOAA replaced
    NAM with RRFS. Use RRFS, RAP or HRRR for North America, or GFS anywhere.

If you have a NAM dataset from another provider (or a local copy), you can
still load it explicitly by passing the path/URL in ``file`` and ``"NAM"`` or
``"NAM_LEGACY"`` in ``dictionary``.


Rapid Refresh (RAP)
-------------------

RAP is a short-range, high-frequency regional model for North America. It is
especially useful for near-term operations, where fast update cycles are more
important than long forecast horizon.

Since this is a regional model for North America, you need to specify latitude
and longitude points within North America.
We will use **SpacePort America** for this, represented by coordinates
32.988528, -106.975056 (32°59'18.7"N 106°58'30.2"W).

.. code-block:: python

    now = datetime.now()
    now_plus_twelve = now + timedelta(hours=12)

    env_rap = Environment(
        date=now_plus_twelve,
        latitude=32.988528,
        longitude=-106.975056,
    )
    env_rap.set_atmospheric_model(type="forecast", file="RAP")
    env_rap.plots.atmospheric_model()


.. note::

    The RAP model, which succeeded the RUC model on May 1, 2012,  offers a 13 km \
    horizontal resolution and 50 vertical layers. RAP generates forecasts every \
    hour for North America and Alaska. 

    For the CONUS region, RAP graphics are available for the latest 24 hours at \
    hourly intervals, extending up to 51 hours for the 03, 09, 15, and 21 cycles, \
    and up to 21 hours for other cycles.

    For more details, visit: `RAP Model Info <http://rapidrefresh.noaa.gov>`_.

High Resolution Window (HIRESW)
-------------------------------

HIRESW is a convection-allowing, high-resolution regional system designed to
resolve local weather structure better than coarser grids. It is most useful
for short-range, local analysis where small-scale wind and weather features
matter.

The High Resolution Window (HIRESW) model is a sophisticated weather forecasting
system that operates at a high spatial resolution of approximately 3 km.
It utilizes two main dynamical cores: the Advanced Research WRF (WRF-ARW) and
the Finite Volume Cubed Sphere (FV3), each designed to enhance the accuracy of
weather predictions.

.. danger::

    **HIRESW shortcut unavailable**: ``file="HIRESW"`` is currently disabled in
    RocketPy because NOMADS OPeNDAP is deactivated for this endpoint. NOAA
    replaced HIRESW with RRFS, described below.

If you have a HIRESW-compatible dataset from another provider (or a local copy),
you can still load it explicitly by passing the path/URL in ``file`` and an
appropriate mapping in ``dictionary``.


High-Resolution Rapid Refresh (HRRR)
------------------------------------

HRRR is a high-resolution, short-range forecast model for North America with
hourly updates. It is generally best for day-of-launch weather assessment and
rapidly changing local conditions.

RocketPy supports HRRR through a dedicated THREDDS shortcut.
Like RAP, HRRR is a regional model over North America, so you need to
specify latitude and longitude points within its coverage area. The same
SpacePort America coordinates used above will be reused here.

.. code-block:: python

    env_hrrr = Environment(
        date=tomorrow,
        latitude=32.988528,
        longitude=-106.975056,
    )
    env_hrrr.set_atmospheric_model(type="forecast", file="HRRR")
    env_hrrr.plots.atmospheric_model()

.. note::

    HRRR is a high-resolution regional model with approximately 2.5 km grid
    spacing over CONUS. Availability depends on upstream THREDDS data services.


Rapid Refresh Forecast System (RRFS)
------------------------------------

RRFS is the regional model for North America that replaced NAM and HIRESW. It
runs every hour, and its 00, 06, 12 and 18 UTC runs forecast up to 84 hours
ahead, which is longer than RAP and HRRR.

RocketPy supports RRFS through a dedicated THREDDS shortcut, which uses the
dataset with a 13 km grid. You need to specify latitude and longitude points
within North America.

.. code-block:: python

    env_rrfs = Environment(
        date=tomorrow,
        latitude=32.988528,
        longitude=-106.975056,
    )
    env_rrfs.set_atmospheric_model(type="forecast", file="RRFS")
    env_rrfs.plots.atmospheric_model()

.. warning::

    This dataset has only 9 pressure levels, from 1000 to 200 hPa, so its
    profiles are coarse and stop near 12 km above sea level. Above that height,
    pressure, temperature and wind keep their last value. Use GFS for flights
    that go higher.


Using Windy Atmosphere
----------------------

**Windy.com** is a website that provides weather and atmospheric forecasts for
any location worldwide. RocketPy reads its forecasts through the official
`Windy Point Forecast API <https://api.windy.com/point-forecast/docs>`_, which
requires an API key. Get one at https://api.windy.com/keys and set it in the
``WINDY_API_KEY`` environment variable, so it stays out of scripts and
notebooks. It can also be passed as ``api_key``.

.. warning::

    Windy's free **Testing** key returns randomly shuffled and slightly
    modified data, meant only for development. Only a paid **Professional**
    key returns the real forecast. RocketPy repeats Windy's warning when the
    response carries one: do not fly simulations built on Testing data.

The following models are accepted:

- **GFS** (the default)
- **ICON-EU** (Europe only)

The Point Forecast API has no ECMWF model and no ICON-Global pressure-level
heights. For those, use :ref:`open_meteo` with ``file="ecmwf_ifs025"`` or
``file="icon_seamless"``.

Let's see how to use Windy's data in RocketPy. First, we will set the location
to EuRoC's launch area in Portugal.

.. code-block:: python

    from datetime import datetime, timedelta
    from rocketpy import Environment

    tomorrow = datetime.now() + timedelta(days=1)
    env_windy = Environment(
        date=tomorrow,
        latitude=39.3897,
        longitude=-8.28896388889,
    )


GFS
^^^

Windy's GFS option provides NOAA's global model through Windy's interface. It
is a practical baseline for global coverage and for comparing against other
models when assessing forecast uncertainty.

The ``GFS`` model is also available on Windy.com. This is the same model as
described in the :ref:`global-forecast-system` section.

.. code-block:: python

    # Reads the key from the WINDY_API_KEY environment variable.
    env_windy.set_atmospheric_model(type="Windy", file="GFS")
    env_windy.plots.atmospheric_model()

ICON-EU
^^^^^^^

ICON-EU is the regional European configuration of ICON, with higher spatial
detail over Europe than ICON-Global. It is best for European launch sites when
regional structure is important.

The ICON-EU model is a regional weather forecasting model available on Windy.com.

.. code-block:: python

    env_windy.set_atmospheric_model(type="Windy", file="ICONEU")
    env_windy.plots.atmospheric_model()

.. important::

    The `ICON-EU` model is only available for Europe.


Further considerations
-----------------------

When using forecasts, it is important to remember that the data is not always \
available for the exact time you want. 


Also, the servers may be down or may face high traffic.

.. seealso::

    To browse available NCEP model collections on UCAR THREDDS, visit
    `THREDDS NCEP Catalog <https://thredds.ucar.edu/thredds/catalog/grib/NCEP/GFS/Global_0p25deg/catalog.html>`_.
