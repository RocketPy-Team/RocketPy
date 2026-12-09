"""The common base of a stage and a payload: a body the vehicle releases."""


class SeparableBody:
    """What a stage and a payload have in common: a body that starts
    attached to the vehicle and flies on its own once it is released.
    Stage and Deployable are built on it.

    Attributes
    ----------
    SeparableBody.name : str
        Name of the body. Mission's results are grouped by it.
    SeparableBody.separation_delta_v : float
        Speed, in m/s, at which the body and the vehicle push apart when
        it is released.
    """

    def __init__(self, name, separation_delta_v=0.0):
        """Initialize the parts every separable body has.

        Parameters
        ----------
        name : str
            Name of the body. Each stage and payload of a vehicle needs its
            own name, since Mission's results are grouped by it.
        separation_delta_v : float, optional
            Speed, in m/s, at which the body and the vehicle push apart when
            it is released, along the vehicle's axis. It is shared between
            the two so that momentum is conserved. Default 0.

        Returns
        -------
        None
        """
        self.name = name
        self.separation_delta_v = separation_delta_v
