.. _body_lift_model:

Body Lift
=========

When a rocket flies at an angle of attack, part of the air flows across its
body instead of along it. The body resists this sideways flow, as a cylinder
held across the wind does. The result is a force perpendicular to the rocket's
axis, called body lift.

RocketPy computes the body lift of any rocket that has a
:class:`rocketpy.BodyTube`. The method is the one of Allen and Perkins [2]_,
with the coefficients given by Jorgensen [1]_. Galejs [3]_ describes what it
does to model rockets.

The Equation
------------

For one part of the body (a nose cone, a body tube or a tail) at an angle of
attack :math:`\alpha`, the normal force coefficient of the body lift is

.. math::

   C_N = \eta \, C_{dn} \, \frac{A_p}{A_{ref}} \, \sin^2 \alpha

where:

- :math:`A_p` is the side-view area of the part: its area when seen from the
  side.
- :math:`A_{ref}` is the rocket's reference area.
- :math:`C_{dn}` is the drag coefficient of a very long cylinder held across
  the wind.
- :math:`\eta` lowers that drag for a body of finite length.

The force acts at the centroid of the side-view area.

Body Lift and the Barrowman Method
----------------------------------

The Barrowman method gives the normal force of the nose cone, the fins and
the tail. That force is proportional to the angle of attack. The body lift
grows with the square of the angle, so it is very small at small angles, and
the Barrowman method leaves it out.

The two are different forces. Jorgensen [1]_ writes the normal force of a body
as their sum:

.. math::

   C_N = \frac{A_b}{A_{ref}} \sin 2\alpha \cos \frac{\alpha}{2}
       + \eta \, C_{dn} \, \frac{A_p}{A_{ref}} \sin^2 \alpha

The first term is the force of a flow without viscosity, and :math:`A_b` is
the base area of the body. At small angles it is the Barrowman force of the
nose cone and the tail. The second term is the body lift. RocketPy takes the
first from the Barrowman method and adds the second, so no force is counted
twice.

Crossflow Drag Coefficient
--------------------------

The air that crosses the body has its own speed, the crossflow speed
:math:`c`. For a rocket that is not rotating, :math:`c = V \sin \alpha`, where
:math:`V` is the airspeed.

:math:`C_{dn}` depends on the Mach and Reynolds numbers of the crossflow:

.. math::

   M_n = \frac{c}{a}, \qquad Re_n = \frac{\rho \, c \, d}{\mu}

where :math:`a` is the speed of sound, :math:`\rho` the air density,
:math:`\mu` the dynamic viscosity of the air and :math:`d` the diameter of the
body part. A nose cone or a tail uses its mean diameter, which is its
side-view area divided by its length.

For most rockets the crossflow is much slower than the rocket, and
:math:`C_{dn}` stays at 1.2.

Effect of the Mach Number
~~~~~~~~~~~~~~~~~~~~~~~~~

RocketPy takes :math:`C_{dn}` from figure 1 of [1]_ and interpolates linearly
between its values. Some of them:

.. list-table::
   :header-rows: 1

   * - :math:`M_n`
     - 0 to 0.2
     - 0.5
     - 0.7
     - 0.95
     - 1.2
     - 1.5
     - 2.0
     - 4.8
   * - :math:`C_{dn}`
     - 1.20
     - 1.37
     - 1.62
     - 2.10
     - 1.67
     - 1.53
     - 1.43
     - 1.30

Effect of the Reynolds Number
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Above :math:`Re_n = 1.7 \times 10^5` the flow around a cylinder becomes
turbulent. :math:`C_{dn}` falls sharply and then recovers slowly. RocketPy
takes this from figure 2 of [1]_ and interpolates linearly in the logarithm of
the Reynolds number. Some of its values:

.. list-table::
   :header-rows: 1

   * - :math:`Re_n`
     - up to :math:`1.7 \times 10^5`
     - :math:`2.85 \times 10^5`
     - :math:`3.9 \times 10^5`
     - :math:`5 \times 10^5`
     - :math:`10^6`
     - :math:`3.2 \times 10^6`
     - :math:`10^7`
   * - :math:`C_{dn}`
     - 1.20
     - 1.00
     - 0.60
     - 0.29
     - 0.33
     - 0.57
     - 0.65

This fall only happens in a slow crossflow: [1]_ reports it below a crossflow
Mach number of about 0.5. RocketPy applies all of it when :math:`M_n` is below
0.4 and none of it when :math:`M_n` is above 0.5, with a linear change in
between.

At sea level the fall starts when the crossflow speed times the diameter of
the body passes about 2.5 m²/s. That is a crossflow of 20 m/s for a body
0.127 m in diameter, and of 5 m/s for a body 0.5 m in diameter.

Finite-Length Factor
--------------------

:math:`C_{dn}` is for a cylinder so long that its ends do not matter. On a
real body the air also escapes around the two ends, which lowers the drag. The
factor :math:`\eta` accounts for this. It depends on how slender the body is:
its length divided by its diameter.

RocketPy takes :math:`\eta` from figure 4 of [1]_, measured at low speed:

.. list-table::
   :header-rows: 1

   * - Length / diameter
     - 1
     - 2
     - 5
     - 10
     - 20
     - 40
   * - :math:`\eta`
     - 0.53
     - 0.57
     - 0.62
     - 0.68
     - 0.755
     - 0.82

Between these values the interpolation is linear in the logarithm of the
ratio. A body shorter than 1 diameter uses 0.53, and one longer than 40
diameters uses 0.82.

At supersonic speed [1]_ suggests :math:`\eta = 1`. RocketPy raises
:math:`\eta` linearly from its low-speed value at Mach 0.8 to 1 at Mach 1.1.
This is the Mach number of the rocket, not of the crossflow.

The length is that of the whole body, from the front of the first nose cone,
body tube or tail to the back of the last one. The diameter is the rocket's.
All the parts of the body use the same :math:`\eta`.

RocketPy needs a body tube to know how long the body is. This is why a rocket
without a body tube has no body lift.

Parts of the Body
-----------------

Once a rocket has a body tube, the body lift acts on all of its body tubes,
nose cones and tails. Fins have no body lift.

.. list-table::
   :header-rows: 1

   * - Part
     - Side-view area
     - Where the force acts
   * - Body tube
     - :math:`2 r L`
     - Along the length of the tube (see below)
   * - Nose cone
     - Area between its outline and its mirror image across the axis
     - At the centroid of the side-view area
   * - Tail
     - :math:`(r_{top} + r_{bottom}) L`
     - At the centroid of the side-view area

Here :math:`r` is a radius and :math:`L` is the length of the part.

A Rotating Rocket
-----------------

When the rocket rotates in pitch or yaw, its nose and its tail move sideways
in opposite directions. The crossflow is then different at each point of the
body, and the equation at the top of this page is not enough. For a body tube,
RocketPy adds up the forces on thin slices of the tube instead.

At a distance :math:`s` from the middle of the tube, the crossflow velocity is

.. math::

   \mathbf{c}(s) = \mathbf{c}_0 + \mathbf{g} \, s

where :math:`\mathbf{c}_0` is the crossflow velocity at the middle of the tube
and :math:`\mathbf{g}` is its change per meter along the tube, which comes
from the pitch and yaw rates. The force on a slice of length :math:`ds` is

.. math::

   d\mathbf{F} = \tfrac{1}{2} \, \rho \, \eta \, C_{dn} \, d \,
   |\mathbf{c}(s)| \, \mathbf{c}(s) \, ds

Added up along the tube, these forces give a moment that opposes the rotation:
the body damps the pitch and yaw motion of the rocket.

RocketPy adds them up in one of two ways:

- If :math:`C_{dn}` is the same all along the tube, which is the usual case,
  the sum has an exact formula.
- If :math:`C_{dn}` changes along the tube, the sum is numerical. The tube is
  split at the point where the crossflow is weakest, each side is split into
  4 equal pieces, and Gauss's rule with 4 points is used on each piece. The
  result is within about 1% of the exact sum.

Nose cones and tails are not sliced. Their body lift is a single force at the
centroid of the side-view area.

Stability Functions
-------------------

:meth:`rocketpy.Rocket.center_of_pressure`,
:meth:`rocketpy.Rocket.neutral_point` and the stability margins of the rocket
and of the flight include the body lift. Two things to know:

- At zero angle of attack the body lift is zero, and so is its derivative with
  respect to the angle. The static margin is therefore the same with and
  without a body tube.
- These functions take no Reynolds number, so they do not include the fall of
  :math:`C_{dn}` at high Reynolds numbers. The forces of the flight simulation
  do: they use the Reynolds number of each instant.

Comparison with OpenRocket
--------------------------

OpenRocket computes the same force, but with the product
:math:`\eta \, C_{dn}` fixed at 1.1 for every speed and every body length.
This is the value used by Galejs [3]_. In RocketPy, at low speed, the product
is 0.82 for a body 10 diameters long and 0.98 for one 40 diameters long.

Model Limits
------------

- :math:`\eta` was only measured at low speed. How it rises to 1 between Mach
  0.8 and Mach 1.1 is an assumption.
- After the fall, the measured values of :math:`C_{dn}` are spread over a wide
  band, and RocketPy uses the middle of it. They were also measured on smooth
  cylinders: rail buttons, launch lugs and a rough surface change the Reynolds
  number at which the fall happens.
- The body is assumed to be circular.
- The fins and the body lift do not affect each other in the model.
- A nose cone or a tail has a single body lift force, so its damping of a
  rotation is approximate.
- RocketPy warns when parts of the body overlap or leave a gap of more than
  5 mm. It does not check that their radii match where they meet.

References
----------

.. [1] Jorgensen, L. H. "Prediction of Static Aerodynamic Characteristics for
   Space-Shuttle-Like and Other Bodies at Angles of Attack from 0° to 180°."
   NASA TN D-6996, 1973.
.. [2] Allen, H. J., and Perkins, E. W. "A Study of Effects of Viscosity on
   Flow over Slender Inclined Bodies of Revolution." NACA Report 1048, 1951.
.. [3] Galejs, R. "Wind Instability: What Barrowman Left Out."
