import warnings

import matplotlib.pyplot as plt
import numpy as np


class Compare:
    """A class to compare the results of multiple objects of the same type.

    Parameters
    ----------
    object_list : list
        A list of objects of the same type to be compared.
    labels : list of str, optional
        The name of each object in the legend, in the order of
        ``object_list``. Default None, which uses the ``name`` of each object.
    colors : list, optional
        The color of the curves of each object, in the order of
        ``object_list``, as matplotlib takes a color. Default None, which
        gives each object the next color of matplotlib.

    Attributes
    ----------
    object_list : list
        A list of objects to be compared.
    labels : list of str
        The name of each object in the legend.
    colors : list
        The color of the curves of each object. None is the next color of
        matplotlib.
    """

    def __init__(self, object_list, labels=None, colors=None):
        """Initializes the Compare class.

        Parameters
        ----------
        object_list : list
            A list of objects objects to be compared.
        labels : list of str, optional
            The name of each object in the legend, in the order of
            ``object_list``. A name that starts with an underscore is left
            out of the legend, as in matplotlib. Default None, which uses the
            ``name`` of each object.
        colors : list, optional
            The color of the curves of each object, in the order of
            ``object_list``, as matplotlib takes a color. Objects may share
            a color. Default None, which gives each object the next color of
            matplotlib.

        Returns
        -------
        None
        """

        # check if all items in object_list are the same type
        if not all(isinstance(obj, type(object_list[0])) for obj in object_list[1:]):
            warnings.warn(
                "Trying to compare objects of different classes. Make sure are "
                + "items in the list are of the same type."
            )

        self.object_list = object_list
        self.labels = self._validate_one_per_object(
            labels, "labels", [obj.name for obj in object_list]
        )
        self.colors = self._validate_one_per_object(
            colors, "colors", [None] * len(object_list)
        )

    def _validate_one_per_object(self, values, name, default):
        """Return ``values`` as a list with one item for each object, or
        ``default`` when ``values`` is None."""
        if values is None:
            return default
        values = list(values)
        if len(values) != len(self.object_list):
            raise ValueError(
                f"{name} must have one item for each of the "
                f"{len(self.object_list)} objects compared, got {len(values)}."
            )
        return values

    # pylint: disable=too-many-statements
    def create_comparison_figure(
        self,
        y_attributes,
        n_rows,
        n_cols,
        figsize,
        legend,
        title,
        x_labels,
        y_labels,
        x_lim,
        y_lim,
        x_attributes=None,
    ):
        """Creates a figure to compare the results of multiple objects of the
        same type.

        Parameters
        ----------
        y_attributes : list
            The attributes of the class to be plotted as the vertical
            coordinates of the data points. The attributes must be a list of
            strings. Each string must be a valid attribute of the object's
            class, i.e., should point to a attribute of the object's class that
            is a Function object or a numpy array. For example ["x", "y", "z"].
        n_rows : int
            The number of rows of the figure.
        n_cols : int
            The number of columns of the figure.
        figsize : tuple
            The standard matplotlib size of the figure, where the tuple means
            (width, height). For example (7, 10).
        legend : bool
            Whether to show the legend or not.
        title : str
            The title of the figure.
        x_labels : list
            A list of strings of the x labels of each subplot.
            For example ["Time (s)", "Time (s)", "Time (s)"].
        y_labels : list
            A list of strings of the y labels of each subplot.
            For example ["x (m)", "y (m)", "z (m)"].
        x_lim : tuple
            A tuple where the first item represents the x axis lower limit and
            second item, the x axis upper limit. If set to None, will be
            calculated automatically by matplotlib.
        y_lim : tuple
            A tuple where the first item represents the y axis lower limit and
            second item, the y axis upper limit. If set to None, will be
            calculated automatically by matplotlib.
        x_attributes : list
            The attributes of the class to be plotted as the horizontal
            coordinates of the data points. The attributes must be a list of
            strings. Each string must be a valid attribute of the object's
            class, i.e., should point to a attribute of the object's class that
            is a Function object or a numpy array.
            For example ["time", "time", "time"].

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure object.
        ax : matplotlib.axes._subplots.AxesSubplot
            The axes object.
        """

        n_plots = len(y_attributes)

        # Create the matplotlib figure. The constrained layout keeps room for
        # the title, above the plots, and the legend, below them, inside the
        # figure, so a saved plot has both.
        fig = plt.figure(figsize=figsize, layout="constrained")
        fig.suptitle(title)

        # Create the subplots
        ax = []
        for i in range(n_plots):
            ax.append(plt.subplot(n_rows, n_cols, i + 1))

        # Adding the plots to each subplot
        if x_attributes:
            for obj, label, color in zip(self.object_list, self.labels, self.colors):
                for i in range(n_plots):
                    try:
                        ax[i].plot(
                            getattr(obj, x_attributes[i])[:, 1],
                            getattr(obj, y_attributes[i])[:, 1],
                            label=label,
                            color=color,
                        )
                    except IndexError:
                        ax[i].plot(
                            getattr(obj, x_attributes[i]),
                            getattr(obj, y_attributes[i])[:, 1],
                            label=label,
                            color=color,
                        )
                    except AttributeError as e:
                        raise AttributeError(
                            f"Invalid attribute {y_attributes[i]} or {x_attributes[i]}."
                        ) from e
        else:
            # Adding the plots to each subplot
            for obj, label, color in zip(self.object_list, self.labels, self.colors):
                for i in range(n_plots):
                    try:
                        ax[i].plot(
                            getattr(obj, y_attributes[i])[:, 0],
                            getattr(obj, y_attributes[i])[:, 1],
                            label=label,
                            color=color,
                        )
                    except AttributeError as e:
                        raise AttributeError(
                            f"Invalid attribute {y_attributes[i]}."
                        ) from e

        for i, subplot in enumerate(ax):
            # Set the labels for the x and y axis
            subplot.set_xlabel(x_labels[i])
            subplot.set_ylabel(y_labels[i])

            # The horizontal axis spans the curves, with no room left beside
            # them, unless limits are given
            subplot.margins(x=0)
            if x_lim:
                subplot.set_xlim(*x_lim)
            if y_lim:
                subplot.set_ylim(*y_lim)
            elif x_lim:
                # Fit the vertical axis to the part of the curves that shows,
                # which matplotlib leaves fitted to the whole curves
                lower, upper = sorted(subplot.get_xlim())
                shown = [
                    np.asarray(line.get_ydata(), dtype=float)[
                        (np.asarray(line.get_xdata()) >= lower)
                        & (np.asarray(line.get_xdata()) <= upper)
                    ]
                    for line in subplot.lines
                ]
                shown = np.concatenate(shown) if shown else np.array([])
                shown = shown[np.isfinite(shown)]
                if shown.size:
                    margin = 0.05 * (shown.max() - shown.min()) or 1.0
                    subplot.set_ylim(shown.min() - margin, shown.max() + margin)
            subplot.grid(True)  # Add a grid to the plot

        # Find the two closest integers to the square root of the number of object_list
        # to be used as the number of columns and rows of the legend
        n_cols_legend = int(round(len(self.object_list) ** 0.5))

        # Set the legend
        if legend:  # Add a global legend to the figure
            fig.legend(
                *ax[0].get_legend_handles_labels(),
                loc="outside lower center",
                ncol=n_cols_legend,
                numpoints=1,
                frameon=True,
            )

        return fig, ax
