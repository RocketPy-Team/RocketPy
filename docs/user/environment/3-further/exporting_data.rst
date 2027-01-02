Exporting and saving data
=========================

An interesting feature is the ability to export the data from the environment to
a .json file, allowing you to import it later or share it with others.


Exporting the data 
------------------

You can use the :meth:`rocketpy.Environment.export_environment` method to export
the environment data to a .json file.

.. code-block:: python

    from rocketpy import Environment

    env = Environment(date=(2026, 6, 1, 12))
    env.export_environment(filename="environment")

The method appends the ``.json`` extension automatically, so the example above
writes ``environment.json`` in the current directory.

.. note::

    The exported launch date is the UTC time, while the file also stores the
    original timezone name. When loading a file exported with a non-UTC
    timezone, that UTC time is interpreted in the stored timezone, which shifts
    the launch time by the timezone offset. Until this is fixed, use the
    default UTC timezone (or account for the shift) when exporting data that
    will be loaded back.

Loading the data back
---------------------

You can load the exported ``.json`` file back into an
:class:`rocketpy.Environment` using :meth:`rocketpy.Environment.from_dict`:

.. code-block:: python

    import json

    with open("environment.json", "r") as json_file:
        environment_data = json.load(json_file)

    env = Environment.from_dict(environment_data)

.. note::

    Loading an exported file back currently works only when the environment
    uses the standard atmosphere (for example, the default atmosphere created
    by ``Environment(date=...)``). Environments exported with other
    atmospheric models are not yet supported by this round trip.
