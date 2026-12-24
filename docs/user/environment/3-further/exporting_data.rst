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

    env = Environment()
    env.export_environment(filename="environment")

The method appends the ``.json`` extension automatically, so the example above
writes ``environment.json`` in the current directory.

Loading the data back
---------------------

You can load the exported ``.json`` file back into an
:class:`rocketpy.Environment` using :meth:`rocketpy.Environment.from_dict`:

.. code-block:: python

    import json

    with open("environment.json", "r") as json_file:
        environment_data = json.load(json_file)

    env = Environment.from_dict(environment_data)
