.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

Experimental monolithic cables
==============================

.. experimental::

   ``SolverMonolithic.CableInput`` and its state/control namespaces are
   experimental. Open, independent chains support finite axial stiffness,
   anisotropic bending and natural curvature/twist. Closed loops, branches,
   connectors, and cable–cloth and cable–tet contacts are outside this
   interface. Cable surfaces contact supported articulation, free rigid and
   static shapes; experimental cable self and inter-cable contact
   is available through ``cable_contact``.
   Cloth can share the solve; see :doc:`monolithic_cloth`.

Supply ordered Model particle IDs, reference directors and material angles
through ``cable_inputs``. A director is perpendicular to its edge and specifies
the orientation of the material bending tensor. Dynamic Model masses must equal
the reference line-density lumping. A cable needs no mechanical tree or tet;
several separate cables may share a global solve. Create state and controls with
``solver.create_state(dt=...)`` and ``solver.create_control()``.

``control._monolithic_cable.target_position`` prescribes fixed cable vertices;
``target_theta`` prescribes fixed edge angles. Positions and theta are independent
boundary conditions. For a cantilever clamp, fix the first two vertices and the
first material angle. Control torques act only on physically free angles.
Vertex forces use ``state.particle_f``. Targets and loads are frozen per step;
resetting state never changes the natural shape.

Each step transports reference directors from the committed state to the
candidate tangents. Reference twist follows its committed unwrapped branch;
material angles are never reduced modulo a full turn. Rejected steps preserve
coordinates, directors, angles, velocities and force-publication history.
Checkpoint continuation preserves this chart and validates material identity.

Surface contact and spin
------------------------

Each edge samples its circular surface using two axial Gauss points and 64
angular points. The two open ends additionally sample disks with two Gauss rings
in the area coordinate. Areas use reference edge lengths and the supplied
radius. Interior edge junctions add no caps or spherical joints. This discrete
surface is not a continuous capsule union; narrow contact patches and sharply
bent junctions need a resolution assessment.

Surface positions and analytic Jacobians include xyz, transported directors and
theta. Friction therefore applies spin torque as well as nodal forces. Common
spin is retained whenever material contact can constrain it; temporary null
modes are checked against both material and contact tangents. Radius and bending
stiffness remain independent inputs.

``solver.get_contact_forces(state).cable_torque`` is an independent, read-only
array of generalized contact torque [N m], in input cable/edge order, including
fixed-angle reactions. It shares the force validity flag, publication generation,
checkpoint and rollback transaction with the existing force fields. This is a
chart-coordinate torque: for a general transported chart, world torque balance
uses the full xyz/theta virtual-rotation map rather than only nodal lever arms.
Material checkpoint schema 6, or schema 7 with multiple articulations, is
required for this history.

Target types, normal selection, energy-acceptance opt-in and capacity behavior
are described in :doc:`monolithic_cloth`. CPU/CUDA short-contact qualification
and graph coverage do not establish long contact-trajectory or performance
qualification, or remove the existing localized-helix acceptance limitations.

Cable contact
-------------

``cable_contact=None`` (the default) adds nothing to the solve. An experimental
configuration dictionary enables contact between cables and within
one cable, on centerline positions only, for example ``{"self": True, "inter": True,
"normal_stiffness": 1e5}``. Each cable's ``radius`` is its contact radius.

Keys: ``self`` and ``inter`` (bool, default True, not both False);
``normal_stiffness``, a line stiffness [N/m²] (default 1e5; a method coefficient,
not a calibrated value; the default is not qualified for fast crossings: for
2 mm radius cables (1200 kg/m³, E = 2 MPa) with 7 mm edges and a 2 ms step, a
1 m/s right-angle crossing onto a fixed strand reached about 0.21 radius of
penetration at 1e5, and the acceptance scenes use 3e5); ``samples_per_edge`` (2 or 3, default 3);
``index_exclusion`` (integer ≥ 3, default 3) and ``arc_exclusion_factor``
(default π/2); bounded ``candidate_capacity`` and ``support_capacity``; and
``candidate_padding`` [m] (default the largest cable radius). The penalty
smoothing width is the shared ``normal_smoothing``. The configuration is fixed
for the solver lifetime and enters the checkpoint identity.

Gauss sample points on each edge, plus one point at each free end, are tested
against the segments of other cable parts. The energy of a sample counts its
clamped distance to every nearby segment and subtracts the double count at
shared interior vertices, so on a straight line and on the convex side of a bend
it is the C-IE penalty of the distance to the polyline. Counting is one way:
within a cable the lower edge index samples, between cables the lower cable
index. A cable ignores itself within ``index_exclusion`` edges and within
``arc_exclusion_factor`` times twice its radius of rest arc length. Every rest
edge must lie between its own radius and four times the smallest radius of the
cables it can touch. This bound keeps the onset of contact under a
crossing below about 0.16 radius with three samples per edge; two samples per
edge do not have that guarantee.

Detection is discrete: candidates are found at each Newton refresh from the
current and step-start positions and stay frozen through the trials. Fast
crossings are not prevented, and a segment stretched beyond 1.5 times its rest
length fails the step as invalid geometry. A full candidate or support pool
fails and rolls back the step rather than truncating force. The contact force
acts on positions only and adds no twist reaction. In the cable band
preconditioner only the principal blocks of each contact side are kept; the
coupling between contact sides stays in the global operator.

``get_cable_contact_diagnostics(state)`` returns publication-bound values for
inter-cable and self contact: sample–segment candidates, active pairs (positive
normal load; at a convex vertex both clamped segments count, while the load nets
to one contact), the compressive load [N] summed over all pairs with sign (a
sample–vertex pair subtracts its double count), the deepest sample–segment
overlap [m], and the cable contact particle forces [N]. The overlap is measured
at the sample points only; at crossings it is a lower bound of the
segment–segment penetration, so use an exact segment distance, not this value,
to judge penetration. These forces also enter ``get_contact_forces()``.
Enabled cable-contact checkpoints use schema 9 (schema 10 together with
``cloth_contact``); disabled and differently configured solvers reject them.

Numerical contract
------------------

The nonlinear energy and residual use the selected native precision. The
position and massless material-angle coordinates share one Newton direction,
line search and publication transaction. There is no separate theta equilibration
loop and no theta inertia. The tangent is the strain-Jacobian Gauss-Newton
matrix with position/angle cross terms, plus the tensile geometric stiffness
``k (l - l0) / l (I - t t^T)`` of every stretched edge, where ``k = EA / l0``
[N/m], ``l`` and ``l0`` are the current and rest edge lengths and ``t`` is the
unit edge tangent; it is zero in compression, so the tangent stays positive
semidefinite. Isotropic, uncoupled bending (decided once from the float64 input)
is differentiated in the mean material-angle frame of its two edges: an isotropic
bending energy does not depend on the angle of the strain frame, and at zero
natural curvature the tangent gives a common change of the edge angles no
stiffness either. Anisotropic or coupled bending keeps the per-edge frame, whose
Gauss-Newton tangent gives that change a stiffness the energy does not have, so
such cables converge linearly when bent. A rest curvature within twice the
direction error that one rounding of the Model's rest positions can give its two
edges is rounding of a straight shape: the energy keeps it, so the stored shape is
at rest, but it does not constrain the common angle, so a straight cable laid along
any direction gets the same gauge and common-spin tangent as one laid along an
axis. Positions rounded more than once (for example local points offset into
another world) can exceed that bound; such a cable is then treated as curved, and
its common spin gets neither gauge, only the stiffness of that rounding.
Only Dirichlet constraints and the specified permanent isotropic gauge are
eliminated when contact is absent. A temporary common angle mode is rechecked at
each assembly and released when natural curvature, anisotropic bending or contact
constrains it. While a mode is pinned, its net residual is removed from the
cable's free-angle rows, so convergence, the line search and the published
residual measure that cable's equilibrium apart from the common spin; the net is
left to a reaction spread evenly over the free angles.
``Stats.variational["cable_pinned_net_torque"]`` reports, per cable, the net [N m]
removed at the last evaluation that reached this removal (NaN when the cable was
not pinned there), so a removed load stays visible. Read it for a published step:
a step rejected before that point, for example with ``CABLE_SPIN_INCOMPATIBLE``,
keeps an earlier evaluation's value. PCG lifts the pinned row as
the preconditioner does, so the linear system is consistent and nonsingular;
without regularization the pinned angle's increment is zero before the direction
is projected to zero mean.

The matrix, preconditioner and PCG vectors use the solver precision. Per-cable
band Cholesky uses interleaved vertex and angle rows only in the
preconditioner; cross-object entries remain in the global operator. The fixed
angle unit scale is the inverse median rest-edge length. A matrix that loses
positive definiteness can retry with diagonal regularization; the original
energy and residual (with a pinned common spin's net removed) remain the
convergence criteria. Apart from the tensile
term, the tangent omits the stress-weighted second derivatives of the strains,
so strongly loaded or twisted cables can converge linearly. Each published reference director is
projected onto the normal plane of its edge and normalized, so transport
rounding does not accumulate across steps.

The residual-norm predicate normalizes every row by its own tolerance, so
position roundoff cannot hide unresolved torque.

Every cable position and free-angle row must satisfy the solver's per-row force
[N] and torque [N m] tolerance described in :doc:`monolithic`. A common-angle
null mode additionally requires the net load on it to stay within the absolute
torque target: the applied control torques and the shape-contact torques on its
free angles, summed in FP64. Internal bend-twist torques do no work on it, up to
their rounding and, on a straight cable stored along a general direction, the
bending of its rounding-level rest curvature; they are not summed, so they cannot
reject a step. A net load rolls the
step back with ``Status.CABLE_SPIN_INCOMPATIBLE``. Prescribed boundary reactions
are excluded from free equilibrium.
FP32 cables are not yet qualified: the cantilever's terminal velocity and
axial strain gates lie at FP32 coordinate resolution, and a generally oriented
cable can stop before it resolves a small load. These accuracy requirements
can also reject poorly conditioned inputs. Stopped publication is never analytical convergence. The material
nonlinear driver uses host acceptance; CUDA graph mode captures the linear
solve and supported segments, not the entire material step.
Band factorization and triangular solves use block cyclic reduction of 10-row
blocks, level by level across all cables; it factors the same matrix as a serial
band Cholesky with a different rounding order. A cable whose band fails a pivot
retries larger preconditioner-only shifts, multiples of its own diagonal.
``Stats.variational["cable_used_shift_max"]`` reports, for any solver with
cables, the largest shift a cable factor chose in the step, including factors
of rejected regularization retries and of rolled-back steps; 0 means that no
cable factor succeeded with a positive shift (every factor used shift 0, the
step factored nothing, or every shift failed). This experimental path has
no accelerator performance qualification yet.
Use CPU for the full localized-helix analytical matrix. CUDA coverage includes
the full cantilever and component checks; CPU/CUDA trajectory equivalence during
helical buckling has not been qualified.

Analytical examples
-------------------

The cantilever applies a small transverse tip force to each principal bending
axis. The independent Euler--Bernoulli reference is
``w(s)=F*s^2*(3L-s)/(6B)``. The first edge is fixed, so the clamp discretization
has a first-order mesh error that must converge; it is not removed by fitting
an effective length.

.. code-block:: console

   python -m newton.examples monolithic_cable_cantilever --viewer null --test
   python -m newton.examples monolithic_cable_cantilever --axis 2 --viewer null --test

The localized helical example rotates one end by 27 turns, then shortens the
naturally straight isotropic rod symmetrically from both ends. Its reference is the long-rod Kirchhoff
localized solution from `van der Heijden and Thompson (2000)
<https://doi.org/10.1023/A:1008310425967>`_, as used in
`Discrete Elastic Rods (2008), section 9.1
<https://www.cs.columbia.edu/cg/pdfs/143-rods.pdf>`_. The reference depends only
on prescribed end rotation, shortening and material constants. Centerline,
tangent envelope, torque and twist/writhe balance are checked. Only arbitrary
transverse phase is removed; localization width, tilt and torque are not fitted.
Finite-end tails and finite-EA errors are reported separately. Every EA case
retains all single-case analytical and physical gates. The low-to-baseline EA
shape change is an error-decay sample. The baseline-to-high EA shape change
must stay below 1% and be smaller than half the low-to-baseline change.

.. code-block:: console

   python -m newton.examples monolithic_cable_helix --segments 720
   python -m scripts.monolithic_reference.run_cable_matrix cantilever --output /tmp/cantilever-matrix
   python -m scripts.monolithic_reference.run_cable_matrix localized_helix --output /tmp/helix-matrix

The full recipes and gates are in
``scripts/monolithic_reference/cable_recipes.json``. The helix uses the classical
9.29 m length and 0.3 m shortening, with all rigidities and mass scaled by 1e-6;
this preserves geometry and characteristic times. Coordinates are centered to
reduce roundoff without changing the physical experiment. Each matrix includes
three meshes, finite-EA comparisons and fresh-solver checkpoint continuation.
Receipts retain source hashes, execution mode, failures and physical metrics.
A partial run is not PASS. The viewers overlay the reference in orange and the
simulation in blue; cantilever display magnification changes only the drawing.

Long benchmark runs save a progress checkpoint every 100 converged steps.
Repeat the same single-case or matrix command with ``--resume`` after an
interruption. Resume requires identical sources, recipe and execution settings;
a failed experiment cannot be resumed into a passing acceptance result.

Current qualification
---------------------

The cantilever matrix and its full CUDA production/graph runs pass. For the
localized helix, the complete CPU 360/720-segment runs pass the physical gates;
centerline errors decrease from 9.9902% to 2.7523% (observed order 1.86).
This is evidence consistent with approximately second-order convergence over
one refinement, not a completed three-mesh qualification.

The 720-segment tangent-envelope error is 3.2850%, above the original 3% fine-mesh
limit. Its torque error is 0.3092% and writhe error is 0.005306 turns. This
experimental delivery is accepted with a documented concession. The screenshot
uses this completed 720-segment simulation. The interactive command above does
not certify the strict analytical test: adding ``--test`` still enforces the
original limits and rejects that envelope error.

The 1440-segment baseline/low-EA runs are incomplete; the high-EA run fails at
step 2001 with regularization exhausted and position residual 1.217e-9 N above
its 1e-9 N limit. Fine-mesh robustness, the remaining refinement comparison,
and the cross-EA shape/decay gates remain open. Their original recipes and
failures are retained. The full matrix command still requests those experiments
and must not be interpreted as a completed PASS. No STOP acceptance or change
to the physical thresholds is used to grant the concession.

Cable-to-cable friction
~~~~~~~~~~~~~~~~~~~~~~~

Set the experimental cable-contact dictionary's ``friction_coefficient`` to
a nonnegative value (default zero). This coefficient is separate from shape
friction. Both self and inter-cable contacts use it. The optional
``friction_velocity_scale`` sets the transition to sliding in m/s (default
0.01). For each Gauss or end sample, connected loaded target segments form
one patch. Its normal load is the sum of segment loads less the shared
vertex contributions. The closest target feature represents the patch. Its
material interpolation, normal and load are lagged at step start. The two
tangential displacement components contribute to the objective, residual,
contact reaction and implicit tangent. The tangent is the exact Hessian,
which reaches a sliding answer quickly, except at a patch whose slip points
against its slip at the previous Newton iterate: the last step crossed the
narrow stick zone. That patch uses, along the slip, the curvature of the
quadratic upper bound of the friction energy (the curvature across it), which
pulls the next iterate back towards the stick zone instead of across it again.
The maximum shear is the coefficient times the lagged load. A newly formed
patch gains friction next step. Near zero slip the response is regularized,
so there is no static friction: under a tangential load :math:`F_t` below
:math:`\mu N` a contact creeps at the steady speed

.. math::

   v = v_s \left(1 - \sqrt{1 - F_t / (\mu N)}\right),

where :math:`v_s` is ``friction_velocity_scale``. At the default 0.01 m/s a
load at half the friction limit creeps at about 2.9 mm/s; holding a load
(a knot, a wrap) needs a smaller scale, for example 0.0005 m/s. Within a step
the friction is a potential of the positions (its load, normal and material
points are frozen at the step start), so the energy acceptance stays
variational. Cable-to-cable friction acts on the centerlines: it applies no
spin torque about the centerline (shape contact on the sampled surface does,
above), no rolling torque, and keeps no static-friction anchor.
