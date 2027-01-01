.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

.. _monolithic-normal-loading:

Monolithic Coupled Solver
=========================

.. experimental::

   :mod:`newton.solvers.experimental.monolithic` supports one world with
   independent articulations with fixed or floating (FREE) roots, any number of disjoint tetrahedral bodies, single-body
   world-root FREE rigid actors and independent cloth/open cables. Any of these
   may be absent, but the scene needs at least one dynamic degree of freedom.
   Every scene uses the same step pipeline and contact path; see
   :doc:`monolithic_cloth` and :doc:`monolithic_cable` for material inputs. Its
   interfaces may change without the normal deprecation period. The old BE, q-only and tet-only solver entry points and
   their examples have been retired.

Each articulation retains its own joint block and force/torque convergence groups
inside a shared Newton solve. Trees may differ in topology and DoF count.
Same-tree self-contact is off unless ``self_collision`` enables it (see
`Floating bases, capsules and self-collision`_).
Shape contact between distinct articulations projects onto both trees and
retains their cross blocks in the shared sparse operator. Fixed links can be
zero-Jacobian endpoints. Articulation contacts with FREE actors and materials
retain their existing paths.

All supported actor combinations share one nonlinear problem on CPU and CUDA,
with the same physical contributions when CUDA graphs are enabled. Actors own
state and degrees of freedom; physical contributions, preconditioner blocks,
linear norm groups and physical convergence groups remain separate. An actor
can have several preconditioner blocks or both force and torque convergence
groups. These groups do not split a coupled world into independent solves.
The iteration collects energy, validity and group summaries from device buffers;
full residual and material-reaction diagnostics are collected at publication.

Model-selected articulation contacts with static world shapes also participate
in the shared solve, including scenes with only one articulation. The dynamic
surface is sampled at full area and its force is projected through its joint
support; the static endpoint has no solver degrees of freedom. Model collision
filters and the same-tree exclusion still apply.

Every scene, including cloth/cable scenes, uses spatial contact. Candidates
refresh at each Newton boundary and remain frozen during its trials. This
approximation can omit contacts reached by a trial outside the frozen bounds;
it does not provide continuous collision detection or automatic correction.
The convergence reference, the residual at the step's first iterate, is
evaluated with the same spatial candidates. A static plane target admits only
the patches whose swept bounds reach its half-space, the plane offset by the
reach of its samples, as a finite target admits the patches whose bounds overlap
its own; a plane on a body admits every allowed patch.

``contact_candidate_capacity=None`` reserves the model's complete static sample
upper bound, and ``contact_factor_capacity=None`` reserves three times that
bound. These are fixed capacities, not active contact counts. The factor budget
``F`` also bounds the contact pool: when three times the smaller of the candidate
capacity and the summed sample supports exceeds ``F``, the pool keeps ``F / 3``
support entries, and the linear workspace's contact triplets follow the pool.
Scenes with many static samples (self-collision) should set ``F`` explicitly;
the default pool holds every sample. Explicitly reducing either budget can
discard whole contacts; candidate or factor overflow fails the step and rolls
it back without publishing partial forces.

A published step's ``Stats.variational["actor_contact_pairs"]`` holds one
dictionary per named shape pair: ``source``, ``target``, ``kind``,
``world_wrench`` (per end, in sorted shape order, the force and the torque
about the world origin summed over the pair's contacts), ``bounds`` (always an
empty dictionary), ``"tet"`` when tet pairs are split per body, and the step's
``force_generation``. The wrenches are summed on the device in a fixed order,
and the entry is a read-only sequence whose dictionaries are built when first
read; ``json.dumps`` refuses it, so convert it with ``list()`` before encoding
it.

Use the public API
------------------

Build the supported model and supply its rest density, then create the complete
solver state. A plain ``model.state()`` can initialize this state but cannot be
used directly for continuation.

.. code-block:: python

   from newton.solvers.experimental.monolithic import SolverMonolithic

   solver = SolverMonolithic(
       model,
       friction_velocity_scale=0.01,
       tet_rest_density=rest_density,
   )
   state = solver.create_state(dt=0.001, source=model.state())
   control = model.control()
   solver.step(state, state, control, dt=0.001)
   forces = solver.get_contact_forces(state)
   solver.save_checkpoint(state, "checkpoint.npz")
   solver.load_checkpoint(state, "checkpoint.npz")

The default solver uses FP64 nonlinear arithmetic, strict publication, diagnostic
PCG and no CUDA graph. Both PCG modes run the same solver; the diagnostic mode
also records every checkpoint's true residual norms and cannot be captured in a
CUDA graph. PCG has no stagnation exit: it iterates until its tolerance or
``linear_max_iterations``. Constructor options are validated before the Model is
inspected. Regularized direction retries use the same schedule for every scene,
starting without regularization.

FREE rigid actors predict translation and rotation from their current velocities;
this changes the Newton starting point, not the discrete inertial equation.
ArmijoOrResNorm permits either energy or residual progress. Within a physical
step, each accepting branch must also preserve its best value reached so far,
up to the existing rounding allowance, to prevent alternating regressions.
The other measure may still increase; C-IE energy acceptance remains heuristic.

``alignment_policy="guard"`` rejects a penetrating sample as a crossing when
the nearest target surface faces the sample's own way: the unit dot product of
the sample's surface normal and the target's distance gradient exceeds 0.55
(57 degrees). A trial with such a sample is refused and a step start with one
rolls back. Robot surface contact can instead explicitly use ``"mask"`` to
exclude each complete contact term whose product is positive, including both
endpoint forces. The mask decides from the product at the step start, so a
term is kept or excluded for the whole step; where the step-start field value
is uncertified or its gradient is zero, the current product decides. This
existing one-sided sampling model retains invalid-geometry checks and does not
provide continuous collision or continuous normals at sharp edges.

A penetrating sample with a smaller positive product is a lateral contact, not
a crossing, and keeps the contact law unchanged. On a box target the nearest
face changes at an interior medial plane, so a sample pressed deeper than its
distance to a side face sees that side face; on a wall next to an indenting
edge the target's gradient leans toward the wall's normal. The force of such a
sample follows the target's gradient like any other and changes direction at
the medial plane. The frozen orientation option below is an alternative
physical model.

The guard checks sampled states, not the path between them. It sees a crossing
only at a sample that lies between the target's medial plane and its far side
and faces that side. A body that travels more than half the target's thickness
in one step can move from the near half to beyond the far side without being
evaluated in between; the step then converges without a report. A face grid
coarser than the target can miss the crossing in the same way. For example,
with a 2 ms step, the default stiffness of 1e7 N/m^3 and a 3 mm face grid, a
60 mm box of density 1000 kg/m^3 that arrives face down at 1 m/s, 2 mm per
step, passes through a static plate 2 mm thick and is held by one 4 mm thick;
the same box at 8000 kg/m^3 also passes through a plate 3 mm thick. Keep the
travel per step below half the thickness of the thinnest target.

The threshold is below 1/sqrt(3) = 0.577, the product of each face at a box
corner with a surface the corner points at, so a box corner past the medial
plane is rejected. The faces of a wedge or cone with a half angle below 33
degrees are not. Scenes of these kinds that used to stop inside the target,
because any positive product was rejected, can now pass through it.

A rollback returns the step's input, so a step taken again from the same
state, control and time step repeats the failure, bit for bit on the CPU. The
solver still solves such a step in full and then reports the repeat: ``Stats.variational["repeated_rollback"]``
holds ``count``, 1 for the second rollback from that input and one more for
each further one, and ``first_generation``, the step generation of the first;
the failure reason ends with the same information after the original reason.
The status is unchanged. The entry is absent on every other step. A published
step starts the count over, and an input rejected before the iteration is not
a step. The inputs compared, bit for bit and only on the step after a
rollback, are every array of the state and of the control including their
namespaces, the time step, ``root_drive_limits`` and the Model's gravity; the
rest of the Model, the solver's options and own history and the output state
are not compared. This is a report, not a recovery: change the state, the
controls or the time step, rebuild the solver with other options, or stop.

For ordinary box sources, ``box_sample_spacing`` [m] specifies the maximum
face-grid cell edge length. The default uses three interior points on each of
12 triangles. Smaller cells resolve narrower loaded patches at a higher sample
and memory cost. For example, a 5 mm grid resolves a tilted 60 × 40 × 30 mm
box with one edge 1 mm below a plane. Same-tree pairs use their own
``self_collision["box_sample_spacing"]``. Both rules integrate surface area.
Finite samples can still miss an edge or corner between points.

The inspection capture (schema 9) includes ``contact_gap`` [m] and
``contact_normal_force`` [N] for each published shape-contact pool record,
in ``contact_identity`` order. The gap includes the contact offsets. The force
is the magnitude of the applied normal component after orientation weighting.
The cloth point-cloud, cable and tet-tet contact pools are not included;
they report through their own diagnostics.
``load_capture`` accepts only the current schema version.

Sliding friction of a shape-contact sample is regularized Coulomb friction
whose load is the sample's normal load at the step start, a constant of the
step read from the step-start geometry. The friction direction follows the
slip of the step. A sample that first comes under load during a step therefore
has no friction until the next step, and one that leaves contact during a step
keeps the friction of its step-start load for that step. Angular friction, cable
friction, the frozen orientation weight and the mask decision take their
step-start quantities the same way. The cloth point-cloud pool does not yet:
it still estimates the step-start gap of a pair from the current gap and the
slip along the current direction.

Every contact pair uses ``friction_coefficient`` unless the experimental
``contact_friction`` option resolves coefficients per shape and pair. With
``"source": "model"`` each shape uses its ``Model.shape_material_mu``; cloth and
cable inputs use their own ``friction_coefficient`` and every tet body the
option's ``tet`` entry, each defaulting to the solver's coefficient. Two sides
combine by ``combine`` (``"max"`` by default, as MuJoCo treats MJCF assets;
``"min"``, ``"mean"`` or ``"geometric"``), and ``overrides`` replace the result
for single unordered pairs:

.. code-block:: python

   solver = SolverMonolithic(
       model,
       friction_velocity_scale=0.01,
       contact_friction={
           "source": "model",
           "combine": "max",
           "overrides": [
               {"pair": ("box", "plate"), "mu": 0.5},
               {"pair": ("tet", "ground"), "mu": 0.3},
               {"pair": (("tet", 1), "ground"), "mu": 0.8},
           ],
       },
   )

A side is a shape index, a unique shape label (full or its last segment),
``("cloth", i)``, ``("cable", i)``, ``"tet"`` or ``("tet", i)``. All tet bodies
share the one ``"tet"`` coefficient; an override with ``"tet"`` applies to every
tet body and one with ``("tet", i)`` to tet body ``i`` only, winning over a
``"tet"`` override of the same shape (tet bodies are numbered from 0 by their
smallest particle id, as in ``tet_element_tet`` of the inspection capture). In
the example, tet body 1 slides on the ground at 0.8 and every other tet body at
0.3. Tet sides cover contact between a tet body and a shape, while contact
between tet bodies (``tet_contact``) is frictionless.
Cable-cable friction keeps its own
``cable_contact["friction_coefficient"]``. An input's coefficient enters the
combination like any side: under ``"max"`` an input at 0.2 against a shape at
0.5 slides at 0.5. Overrides that match no contact sample of the scene are
rejected; an override between two cloth inputs needs ``cloth_contact`` with
``inter`` on and the two inputs in compatible worlds (either -1 or equal).
The coefficients are read once at construction; a changed
``Model.shape_material_mu`` needs a new solver. With ``"source": "model"`` the
solver warns about other Model contact material fields it does not read
(``shape_material_ke``, ``kd``, ``kf``, ``ka``, ``restitution``, ``kh`` and
``shape_gap``, compared with the ``ModelBuilder`` defaults, ``rigid_gap`` 0.1
for the gap); Python's default warning filter shows it once per message text
and calling line in a process.

Contact stiffness of single shapes and pairs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``contact_stiffness`` [Pa/m] is one number for every shape contact, or a table
that gives single sides and pairs their own:

.. code-block:: python

   solver = SolverMonolithic(
       model,
       friction_velocity_scale=0.01,
       contact_stiffness={
           "default": 1.0e7,
           "sides": {("tet", 0): 1.0e10, "table": 1.0e8},
           "overrides": [{"pair": (("tet", 0), "table"), "stiffness": 1.0e10}],
       },
   )

The sides are named as in ``contact_friction``. A pair takes its override, else
the stiffness of the side that has one, else the default. A tet body's own entry
goes before that of ``"tet"``, in ``sides`` and in ``overrides``. Two sides with
different stiffnesses that have contact samples between them, touching or not,
need an override: the solver does not choose between the larger, the smaller and
the series value. An entry whose side or pair has no contact sample in the scene
is rejected. Normal force, sliding friction and torsional friction of a sample
use the same value. The table is read once at construction and is part of the
checkpoint identity. Contact between cloths, cables or tet bodies keeps the
stiffness of its own option (``cloth_contact``, ``cable_contact``,
``tet_contact``).

A thin gel pad needs a contact much stiffer than itself, or the penetration adds
to its deformation: a pressure of 100 kPa sinks 10 mm at 1e7 Pa/m and 0.01 mm at
1e10 Pa/m. The latter needs a ``normal_smoothing`` below that depth as well: the
force sets in at that distance before contact, 0.1 mm by default. Raising the
stiffness of the pad alone leaves the conditioning of the other contacts as it
was.

Judge by the peak pressure, not the mean: a pad 8 mm long and 4.6 mm thick on
average, of Young's modulus 0.5 MPa, that presses a bar of 4 mm diameter with 3 N
reaches 0.33 MPa and sinks 0.04 mm at 1e10 Pa/m, and 0.43 MPa and 0.025 mm at
2e10 Pa/m. The depth exceeds pressure over stiffness because the force counts the
rest area of a face that has stretched.

Torsional and rolling friction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A shape pair whose two sides are rigid bodies, links or static shapes also
carries torsional and rolling friction when its combined ``mu_torsional`` or
``mu_rolling`` [m] is positive (tet, cloth and cable contact have none). With
``"source": "model"`` they come from ``Model.shape_material_mu_torsional`` and
``shape_material_mu_rolling``, whose ``ModelBuilder`` defaults are positive, so
material mode turns them on; set them to zero to keep only sliding friction. The
global mode has no angular coefficients of its own, but an override can give a
pair ``mu_torsional`` or ``mu_rolling``:

.. code-block:: python

   solver = SolverMonolithic(
       model,
       friction_velocity_scale=0.01,
       angular_friction_velocity_scale=0.1,  # rad/s, the default
       contact_friction={
           "overrides": [{"pair": ("wheel", "ground"), "mu": 0.8, "mu_rolling": 0.002}],
       },
   )

Each pair has one term per step. Its contact samples in both directions add into
one load N and one normal n, pointing from b to a (the pair's sides in the contact
samples' canonical shape order), both taken from the step-start geometry and
frozen for the step; separate contact patches of the pair merge, so the torsion
limit is ``mu_t N`` without the lever arm between patches. The normal is the
load-weighted mean of the sample normals, and the term carries N times the
coherence ``|sum of the loads times their normals| / N``: a shape pressed from
two opposite sides within one pair (a peg in a hole) gets little or no angular
friction about the rounding-defined axis of the cancelling normals. A pair
unloaded at the step start contributes from the next step on.

With phi the relative rotation of the pair over the step (``Log`` of the second
body's rotation step transposed times the first's), the energy is
``mu_t N psi(|n . phi|) + mu_r N psi(|phi - (n . phi) n|)``, where psi is the
C-IE regularization with the falloff angle ``angular_friction_velocity_scale``
times dt. The torque reaches ``mu N`` once the relative rotation per step
exceeds that angle; below it a torque tau creeps at
``omega_s (1 - sqrt(1 - tau / (mu N)))``, as sliding friction creeps at its
velocity scale. Mixing torsion and rolling, the torque exceeds ``mu N`` by at
most the factor ``1 + theta^2 / 24`` for a relative rotation theta per step. The
term adds to the distributed tangential friction of a contact patch: a flat disk
spinning on a plane with sliding friction mu also feels about
``(2 / 3) mu R N`` from the patch.

The term is a potential within the step, so it keeps the energy acceptance
variational. Its Newton tangent takes the Gauss-Newton curvature of each
component, except that a torsion or rolling component whose sign reversed against
the previous Newton iterate takes the curvature of the energy's quadratic upper
bound, as cable friction does. The torques are added to the published
``contact_body_force`` and ``contact_joint_force``; ``actor_contact_pairs`` and
the capture's ``pair_wrench`` hold only the shape contact's forces, and the
capture's ``angular_pair_*`` fields hold the pair loads, normals, rotations and
torques. The pair table, its coefficients and the velocity scale are part of the
checkpoint identity.

Each step's first Newton iterate is the inertial prediction ``x_n + h v_n``.
When the prediction leaves the local domain of a joint, a rotation or a cable
path, or when its first evaluation fails only the shape-contact geometry checks
(an invalid or uncertified sample geometry, such as a penetrating sample that
``"guard"`` rejects during a fast impact, with every other value of that
evaluation finite), the step restarts once from its start ``x_n``. The restart
point is each actor's zero step: free coordinates return to their step-start
values with zero increments and zero rates, prescribed coordinates (fixed cable
vertices and angles, fixed tet vertices) stay on their control targets, as in every trial, and
particles that no actor owns keep their step-start velocity. The relative
tolerances of that step then refer to the residual at the restart point, which
still carries the momentum that the prediction cancels, so they are looser than
at the prediction. A restart point that already satisfies every row is a
converged step and is published. A restarted step that stops without accepting
a trial rolls back with its own stop status under every publication policy:
publishing its unmoved restart point would discard the step-start momentum
without the force that removes it. Only where the policy would otherwise have
published that stop (``"current_iterate"``) does the failure reason name the
restart and its first failure; under ``"strict"`` and ``"last_accepted"`` the
step fails with that stop's own status and reason, which do not mention the
restart (a stop returned at the iteration budget has no reason, as on the
trunk).
``Stats.predictor_fallbacks`` counts the restart (0 or 1) and
``Stats.variational["predictor_fallback"]`` records its trigger, ``"domain"``
or ``"contact_geometry"``, and the first failure. Other failures of the first
evaluation (nonfinite values, capacity or assembly failures, tet inversion,
cloth, cable or tet-tet contact geometry and diagnostics, or a geometry failure
reported together with any of these) and any failure at the restart point end
the step and roll it back.

Experimental ``alignment_policy="frozen"`` evaluates each sample's orientation
weight once, at the physical step start, and keeps it through every Newton
iterate, trial and candidate refresh of the step; the weight has no derivative
with respect to the step's coordinates. ``alignment_smoothing`` (dimensionless,
below one) replaces the binary weight by a C2 transition of that width.
``box_smoothing`` [m] replaces BOX targets by a six-plane LogSumExp field, which
must leave the box an interior (``box_smoothing * ln 6`` below its smallest half
extent). Positive widths require the frozen policy, and frozen mesh targets
require a bound C2 smooth SDF. A loaded sample whose step-start normal was
undefined fails the step. These options belong to the configuration and
checkpoint identity. The weight lags the geometry by up to one step and the
smoothing biases the field; these model errors are not convergence allowances
and need separate task qualification. The production robot recipes use
``"mask"``.

Under ``"guard"`` a sample's force is its share of the source surface times the
stiffness and its depth, whatever way the surface faces; ``"mask"`` and
``"frozen"`` leave out samples that face away from the target. The vertical wall
of a punch pressed into a flat target then carries load too, in proportion to
depth over radius, and an inclined face more than the area it covers.
Experimental ``alignment_policy="projected"`` multiplies the normal and
friction force and the energy of each sample by the share of its area that faces
the target, ``max(0, -a)``, with ``a`` the unit dot product of the sample's
surface normal and the target's distance gradient. On a flat target the normal
force is then the stiffness times the overlap volume, for a closed source surface
of one stiffness, up to its sampling and to ``normal_smoothing``. The weight is
taken at the physical step start and kept through the step like that of
``"frozen"``, so it lags a turning surface by up to one step, and a loaded sample
that started the step where the target's field was undefined or uncertified fails
the step. Rigid, link and tet surfaces reject a crossing as under ``"guard"``.
Cloth is sampled from both sides, and the side turned away from a target
penetrates it facing its way without a crossing: cloth and cable samples have the
weight without that check. Mesh targets require a bound C2 smooth SDF, and
``box_smoothing`` and ``alignment_smoothing`` are refused. The policy belongs to
the configuration and checkpoint identity.

A step converges when every residual row lies within its own tolerance: the
largest of an absolute target (1e-11 N for force rows, 1e-13 N m for torque
rows), a relative tolerance times the largest residual of the same block and
unit at the step's first iterate, the inertial prediction (1e-6 in FP64, 1e-4
in FP32), and 32 times the precision's machine epsilon times the row's rounding
magnitude. Taking the reference at the prediction keeps the tolerance
independent of uniform velocity: the step-start residual would contain each
body's momentum over the time step, which the prediction cancels; free rigid
actors are predicted from both their linear and angular velocities. The rounding
magnitude sums the row's absolute contributions, the tangent-weighted
magnitudes of the step increments, and, for strains that are small differences
of larger terms, the operands of their step-dependent parts: cable curvature
and extension, shell bending and membrane area change, and tet volume change
are each formed from their step-start value, which is constant within a step,
plus the step's exact increment, so these rows are judged at the rounding of
the step rather than of the strain. The tet stress is formed from ``F - I``;
in an element that is turned or strongly deformed its terms are of the size of
``F - I`` and cancel to a small stress, so the magnitude also counts the size
of each term. Contact rows use the absolute value of their summed contact
residual under ``"guard"`` and ``"mask"``; under ``"frozen"`` and
``"projected"`` they use first-order operation magnitudes of the contact
evaluation (geometry, weight, normal penalty and friction) with the stored
step-start weight, which exclude the error of generating that weight, smoothing
bias and lag. Every producer supplies these magnitudes in physical units without
machine epsilon; the criterion alone applies the factor. A row whose rounding
magnitude is not finite never passes. Rows are never pooled into a norm, so a
small local load is resolved regardless of model size. ``Stats.convergence_ratio*`` report each block's largest
residual-to-tolerance ratio, and ``Stats.variational["convergence_groups"]``
counts the rows that passed only within their rounding allowance.

Cable stretch and bend-twist tangents are applied element by element to each
element's displacements relative to its first vertex, not through the
assembled matrix; the cable band preconditioner alone is shifted by a growing
multiple of its diagonal when its factorization fails.

Known FP32 limitations: the stored FP32 coordinates of a slender cable in a
general orientation cannot represent its axial strain finely enough to resolve
a transverse load whose force residual falls below eps EA/L times the step
(a 128-segment cantilever with EA L^2/EI = 1e6 rotated 30 or 45 degrees is not
supported in FP32); FP32 does not resolve load increments below about 32
machine epsilons of an element's prestress (a 1e-6 strain increment on a 20%
prestretch); and in a tet element that is turned or strongly deformed, FP32
does not resolve strain increments below about 2e-5 times the norm of
``F - I`` (about 5e-5 for an element turned by 90 degrees). None of these
limitations affects FP64.

Each Newton direction reduces the scaled residual by ``linear_tolerance`` or
reaches half of every row tolerance; a direction whose residual reaches the
rounding of ``|A| |y|`` is also accepted, capped at 1e-2 of the right-hand
side. Both are norms over the block of rows that is judged. In a scene with
``tet_attachment`` the cap is 1e-2 of the whole system's right-hand side for
every block, because a load on the joints alone moves the bonded tets, whose own
rows then have no right-hand side.
Force results are independent read-only NumPy snapshots; check ``force_valid``
and ``force_generation`` before using them. Stopped publication under an opt-in
production policy is not convergence. Reset with ``reset_state(state, dt=...)``.
Checkpoint restoration validates complete state and configuration identity before
replacing the destination state.

Model topology, static physics and geometry (including SDF buffers and texels),
and solver policies must remain unchanged for the solver's lifetime. Changes
require a new solver and compatible state initialization. Runtime modification
of these values is unsupported and is not detected by stepping or checkpoint
operations. Construction validates the model and records its configuration
identity; loading a checkpoint still validates that recorded identity and the
complete state. There is no hot-update or model-validation mode.

Control targets and joint forces, state external forces, gravity and ``dt`` are
step inputs. Update them between calls; they must remain stable within a step.
Monolithic reads gravity each step without a model-change notification;
``notify_model_changed`` continues to reject model updates. Supported force,
control, finite-value and state-history checks remain active. To reposition
coordinates externally, use ``reset_state`` before continuation.

The experimental constructor parameter ``precision`` accepts
``SolverMonolithic.Precision.FP64`` / ``FP32`` or ``"fp64"`` / ``"fp32"``.
It cannot change after construction and selects one precision for every
solver array: state, history, contact forces, energy and residual, the global
matrix and its scaling, preconditioner factors, and PCG vectors and scalars.
There is no mixed-precision correction. The PCG stopping test stores per-block
thresholds in FP32 and compares them with residual norms in FP64; cable
common-angle direction projection retains its FP64 mean before storing the
projected direction in the selected precision, and the net load on a free cable
common angle and the net residual removed from a pinned one are summed in FP64.
Reductions use fixed orders: global matrix assembly orders duplicate
contributions by row, column and value bits and sums them with a fixed pairwise
tree, residual, energy and PCG reductions use fixed traversal orders, and the solve path
uses no floating-point atomic additions (only order-independent atomic maxima).
On one device, repeated runs and CUDA graph replay give bitwise identical
trajectories. Changing the Model numbering of bodies, joints and shapes while
keeping the actor layout (articulation, rigid bodies in creation order, tets,
materials) also gives bitwise identical trajectories; reordering actors of the
same kind or static shapes changes the summation order and differs by rounding.
CPU and CUDA, and the two precisions, differ by rounding.

FP32 qualification is per scene and rests on physical gates; an FP32 residual
gate only confirms the solver's own stopping rule. FP32 meets the physical
gates for the Franka and Sharpa robot scenes (the Sharpa grasp is a
diagnostic in both precisions), the 64-box stack, the material scenes, cloth and the tet patch and
vibration benchmarks. FP32 cable cantilevers and the finest tet cantilever are
not yet qualified, and the localized helix is outside the acceptance set in
both precisions (see :doc:`monolithic_cable`).

The precision-tagged state uses schema 4, or schema 6 with materials, including
actor ownership, layout identity and native rigid continuation fields. Multiple
articulations use schema 7, including their topology and source mappings in the
configuration identity. Enabled contact schemas supersede these: schema 8 with
cloth contact, 9 with cable contact and 10 with both (see
:doc:`monolithic_cloth` and :doc:`monolithic_cable`). A floating tree adds 100
to the schema it would otherwise have (104, 106, 107, 108, 109 or 110), with the
native root COM and rotation fields. Tet-tet contact adds 200 (see
`Contact between tet bodies`_). Cross-layout and cross-precision
checkpoint loads are rejected. The configuration identity covers every option
that changes the solution, the resolved contact resources and the physical,
material and SDF digests; PCG mode, CUDA graph use and the PCG preconditioner are excluded. CPU and
CUDA resolve the same contact batch size, so checkpoints move between devices.
Only the current schema loads: older schemas are not migrated, and checkpoints
written before the current configuration version are rejected; start a new
run. Failed loads preserve the
destination. A plain initialization source is a new start, not a conversion of
integration history.

FREE actors use native world COM position, rotation, velocity and integration
history. ``body_q`` and ``body_qd`` are derived FP32 displays. The FREE coordinate
and velocity segments remain synchronized through their Model mappings; FREE
velocity is COM linear/angular velocity in the parent joint frame.
Each rigid translation and rotation block must pass its own convergence gate.

Rigid contact uses Model-selected shape pairs and fixed directed surface queries.
Articulation-rigid and rigid-rigid pairs sample both surfaces at half area;
rigid-static pairs sample the rigid surface at full area. Rigid-tet contact
samples tet faces when the rigid shape enables particle collision. Both dynamic
endpoints contribute to the coupled residual, tangent and published COM wrench.
Box, sphere, capsule, mesh and convex-mesh sources are supported; mesh and
convex-mesh targets require CUDA and a bound C2 SDF, capsule targets are
analytic on CPU and CUDA. Capsules and convex meshes are not particle (tet,
cloth or cable) targets. New plane targets must be infinite and static. Changing collision
flags, pair storage or participating geometry requires rebuilding the solver.
Mixed-contact numerical qualification remains partial. Existing numerical and
publication gates apply. Articulation-tet and tet-static contact keep their original sampling and
behavior.
FREE PD, limit gains, friction, damping and armature must be zero.
Rigid ``body_f`` and FREE ``control.joint_f`` each contribute a world COM wrench
[N, N·m] once. Convert off-center loads to COM wrenches before calling ``step``.
Nonzero rigid torque is accepted through the residual-norm predicate; its
energy acceptance is reported as heuristic.

Articulated links also accept a world-frame wrench about the link's COM in
``state.body_f``. A force applied at an offset contributes the moment
``(point - COM) × force``. A nonzero link moment uses the same heuristic
energy acceptance and physical residual checks as a rigid-body moment.

A D6 joint may have up to three linear and three angular axes. Zero axes
give a fixed connection. Linear coordinates translate the joint along axes in
the parent anchor frame. Rotations act about that translated point, in the
declared intrinsic order. Each later angular axis moves with the preceding
rotations. Two angular axes use Newton's offset-quaternion basis, computed in
FP32 on the Model device as Newton's own FK does, also for an FP64 solve. For
oblique axes near a branch of the matrix-to-quaternion conversion, CPU and CUDA
can select different bases for the same authored axes; the configuration digest
binds the authored axes only, so do not move a checkpoint of such a joint between
devices. Three angular axes preserve the authored order, including left-handed
triples. A torque that drives a three-angle joint into the singular chart is not
integrated across it: the step that would cross is rejected and rolled back.

Each D6 axis has its own scalar coordinate, speed, drive, limits and generalized
load in Model order, with translations first. Linear rows carry force in N
and angular rows carry torque in N·m. Directions within each group must be
independent. Three-angle trials stay on the same side of the Euler singularity.
The chart check uses the signed volume of the three unit angular columns,
with a singularity tolerance of eight times FP32 machine epsilon.

An open-chain BALL joint stores its relative orientation as a unit xyzw
quaternion. Its three velocity components and the torque in
``control.joint_f`` are expressed in the parent joint anchor frame.
Newton trials left-multiply the relative orientation by the rotation increment.
At publication, the relative rotation vector divided by the timestep gives
``joint_qd``. Link loads and contact wrenches project through the moving
parent anchor onto all three axes. With a nonzero BALL torque the incremental
work estimate is heuristic, as for world link torques. BALL supports passive
motion with zero drive gains, armature,
damping and friction, and unbounded angular motion.

An internal FREE joint stores the child anchor's translation and xyzw unit quaternion
relative to the parent anchor. Its six velocities are the relative linear velocity
at the child center of mass and the relative angular velocity, both expressed in
the moving parent anchor frame. A relative rotation about the center of mass can
therefore change the stored anchor translation. At the end of a step, the solver
recovers the public relative velocity from the child body's world twist and the
velocity its parent imparts at that same point. Internal FREE joints are passive
and support unbounded motion with zero target gains, armature, damping and friction.

The six ``control.joint_f`` entries of an internal FREE joint apply a world-space
force and torque at the child center of mass. The solver projects this load through
the child Jacobian, including the movable ancestors. Contact feedback reports the
generalized force conjugate to each joint velocity, in parent-anchor axes for an
internal FREE joint.

Monolithic enforces enabled same-tree scalar mimic relations on single-axis D6,
prismatic and revolute joints. For ``follower = offset + ratio * leader``, the
initial positions and velocities must satisfy the relation. Drives, limits, friction,
armature and contact on either joint act through the transmission. Chained,
negative and zero ratios are supported. The public coordinates retain Model
order. ``get_mimic_forces(state)`` returns each enabled follower's signed reaction
in N or N·m, the corresponding source descriptions, generation and validity.
The reaction is the transmission's generalized force on the follower: it balances the
follower's other loads, so a +1 N load on a free unit-mass follower of a unit-mass
leader (ratio 1) gives -0.5 N.
Reset clears these reactions and checkpoints restore them.

An affine two-joint MJCF equality uses the same elimination within a tree. A
cross-tree mimic or a higher-order MJCF JOINT equality enters the hard constraint
solve alongside the geometric connections. For a polynomial relation
``y = P(x)``, the follower and leader coordinates are relative to their MJCF
reference values. A single-ended JOINT row fixes the follower to the constant
term. A converted row uses all five authored coefficients and contributes once.
The velocity projection enforces ``v_y = P'(x) v_x`` in the mechanical mass
metric. The hard equations use no MuJoCo compliance parameters.

``get_mimic_forces(state)`` includes the velocity impulse divided by the time
step in the reported follower reaction. The ``leader_force`` entry is
``-P'(x) * force``, or zero for a single-ended row. The entries
``position_error`` and ``velocity_error`` are signed follower errors in its
joint units. Rows follow raw equality order, then unprojected native mimic order.

Hard point and frame connections
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An MJCF CONNECT or a native tree-external BALL joint constrains two anchor
points to coincide and leaves their relative rotation free. The endpoints can
belong to the same tree, separate trees, independent rigid actors or the world.
A converted MJCF row and its projected joint contribute one constraint.
Initialize both anchors at the same world point with matching point velocities.

An MJCF WELD or a tree-external FIXED joint also aligns the two constraint
frames and their angular velocities. Native FIXED uses both authored joint
transforms. A body-based WELD places its anchor on body2. If the reference
quaternion is all zero, the reference body poses supply the matching point on
body1 and the relative rotation. An explicit target gives the point on body1
and body2's orientation relative to body1. A site-based WELD aligns the two
local site frames. A zero ``torquescale`` leaves the relative rotation free.
Positive values enforce the same hard orientation after row normalization.

A passive tree-external REVOLUTE joint closes both anchor points and aligns
the hinge axes. A PRISMATIC joint locks rotation and transverse motion while
allowing travel along its parent-frame axis. Its reaction force on both bodies
acts at the sliding child anchor. The equal and opposite forces there, together
with the reported reaction couple, give zero work for allowed sliding and
transport with the rotating parent. The public scalar coordinate and speed are
reconstructed from both endpoints. Hinge angles follow their continuous branch.

A tree-external D6 joint uses its declared linear axes in the parent frame
and the same ordered intrinsic rotations as the tree joint. Linear velocity
is measured at the child anchor, including transport by the rotating parent.
Only locked directions generate force or torque. A fully free six-axis loop
publishes coordinates and zero reaction. Rank-deficient axes and singular
rotational readback fail with the joint identity.

A native DISTANCE joint measures the distance between the two
authored anchors. A negative minimum or maximum disables that side. Equal
positive limits fix the separation, and a zero maximum joins the points.
Within an interval, the radial force is zero. At the upper limit it pulls the
endpoints together, and at the lower limit it pushes them apart. A step that
reaches a bound also projects the approaching radial velocity in the mass
metric. A positive minimum with coincident anchors requires a previously
defined normal. Each accepted state carries this direction through checkpoint
and restart. The public seven coordinates hold the relative anchor pose.
The six velocities give the relative child COM twist in the parent anchor frame.

Within a mechanical tree, DISTANCE gives its child the same seven coordinates,
six velocity components and inertia as FREE. The radial constraint acts at the
two joint anchors, including their moments about the COM. A moving parent's
motion contributes to both endpoint velocities. A tree-owned joint accepts a
world-space child COM wrench in ``control.joint_f``. An additional tree-external
distance edge carries the constraint reaction and reads back relative motion.

When a fast step crosses the lower sphere and passes the closest point of its
relative anchor chord, the first intersection supplies a supporting plane for
that step. An exactly tangent chord passes freely. The reported force includes
the impact impulse divided by the step duration, even if the anchors finish
separating beyond the bound.

``get_distance_limits(state)`` reports both authored bounds, length in metres,
separation rate in m/s and signed tension in N. Positive tension pulls B toward
A along the world normal. A zero-length pin can also carry a tangential force,
which is available as the full vector from ``get_constraint_forces(state)``.

The solver reuses the current positive-definite mechanical operator for the
constraint directions and solves a small dense Schur system. Dependent rows
share the minimum-norm reaction. Each step also projects the endpoint velocities
in the mechanical mass metric. For models with point connections, the small
constraint solves run on the host. MJCF compliance parameters do not enter the
hard connection law.

Hard constraints have these known limits:

- Feasibility uses absolute tolerances: 5e-7 m (FP32) and 5e-8 m (FP64) for
  positions, 2e-6 m/s and 2e-7 m/s for velocities. They do not scale with the
  coordinates. In FP32, a constraint whose anchors lie more than about 4 m
  from the origin can stop at the iteration limit, because one rounding step
  of the world anchor exceeds the tolerance. Scalar rows behave the same at
  large joint coordinates. Keep constrained mechanisms near the origin in FP32
  or use FP64.
- The tangent omits the constraint curvature (for example the
  ``lambda (I - n n^T) / L`` term of a DISTANCE row), so Newton converges
  linearly while a constraint carries load. The converged state is correct.
  Steps with large constraint loads on light bodies may need more iterations.
- Each Newton direction solves one extra PCG system for every nonzero
  constraint row. These solves rebuild the PCG plan and, on CUDA, recapture its
  graph. Hard constraints are therefore much more expensive per iteration than
  tree joints.
- The velocity projection does not include contact. When a constrained body is
  in contact, the published velocity at that contact can point into the
  surface by about ``v^2 h / L`` per step, where ``v`` is the endpoint speed, ``h`` the
  step and ``L`` the constraint length. The published contact force does not
  include this impulse. Penetration does not accumulate, because the next
  step's contact solve absorbs the velocity.

``get_constraint_forces(state)`` returns a world force in N on each second
endpoint, ordered by source. The first endpoint receives its opposite. For coincident-point connections, both
forces act at their own anchor, with the corresponding moment about the body COM.
The ``torque`` entry is the world-space pure couple in N·m acting on the
second anchor. Add the moment of the anchor force to obtain its torque about
the body COM. Generation and validity follow contact force publication. A native or converted
BALL loop also publishes its relative quaternion and relative angular velocity.

With scalar implicit drives enabled, POSITION damps the actual velocity toward
zero, VELOCITY tracks the velocity target, and POSITION_VELOCITY combines both
terms before effort saturation. EFFORT uses the explicit generalized load.

Smooth SDF construction still produces common offline FP64 coefficients.
The FP32 solver derives a separately identified coefficient copy and retains
construction-time validation of the reference source. Both fields must remain
unchanged during simulation. Force snapshots use the selected precision.

For mesh contact, attach the official mesh SDF before model finalization and use
``build_smooth_sdf(model)`` for the derived C2 field. A qualified frozen node
source can instead be supplied through ``qualified_directory``; failed
qualification is rejected without falling back to resampling.

The coupled solver evaluates contact internally and does not accept external
Contacts or collision scheduling configuration.

Several tetrahedral bodies
--------------------------

Each connected component of ``Model.tet_indices`` (tets that share particles)
is one tet body. The bodies are numbered ``k = 0, 1, ...`` by their smallest
particle id; each owns its particles and one block of rows, the blocks are
contiguous in tet order, and every body must be a closed manifold whose
boundary triangles appear exactly once in ``Model.tri_indices`` (cloth faces
excluded). A boundary error names the body (``tet k``) when there is more than
one. All tet particles must share one world and one radius. Materials are per
tet (``Model.tet_materials``); ``material_model``, ``mass_mode`` and the det F
guard are solver-wide. The bodies share one tet objective, assembly pattern and
preconditioner, so a single body keeps its layout, convergence names and
numerics.

With more than one body each has its own convergence group ``tet_<k>_x``: its
tolerances use only its own reference residual, and its ratios are reported in
``Stats.variational["tet_blocks"]`` instead of ``convergence_ratio_x``.
``Stats.variational["per_tet_min_det_f"]`` lists the minimum det F of each body,
and a ``TET_INVERSION`` failure names the bodies below the guard. Tet-shape
pairs in ``actor_contact_pairs`` are split per body and carry a ``"tet"`` key;
a single body keeps the records without it. Tet pair records exist only for
actor-sampled contact: FREE rigid targets (kind ``R-T``) and, when the scene
has cloth or cables, every particle-colliding shape (kind ``tet-shape``).
Without cloth or cables, tet contact with static shapes and articulation links
uses the legacy sample path and produces no pair record, so a scene of tets and
static shapes only (such as a stack or a bin) has none.
Without ``tet_contact`` different tet bodies do not touch each other and
overlapping bodies pass through each other (see `Contact between tet bodies`_).

Nearly incompressible tetrahedral bodies
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A linear tet has one volume change per element, more constraints than a mesh has
free vertices, so a body with a Poisson's ratio near 0.5 is too stiff: a 5 mm
silicone pad with four elements through its thickness sinks 18 % too little under
a sphere at a ratio of 0.49. With ``tet_volume_average=True`` the bulk modulus acts
once per vertex, on the volume-weighted mean of the volume changes of the elements
around it, instead of once per element. The rest of the energy and the det F guard
stay with the element.

The option needs ``material_model="smith_log_stabilized"`` and is off by default.
Only elements with the same material constants share a mean, so neither do two
bodies nor two materials of one body. The mean does not remove the error of a
coarse mesh: use at least four elements through a layer that is pressed. A
vertex now couples to the vertices two elements away. This part of the tangent
is not assembled; PCG applies it directly and the preconditioners see only its
3x3 diagonal blocks. Keep ``block_jacobi`` with this option: ``sgs`` and
``chebyshev`` no longer save iterations, and each of theirs costs more. A
checkpoint resumes only with the option it was written with.

Newton searches with the positive part of every element's tangent. A strongly
squeezed element loses much of its tangent this way, more so with averaged volumes,
and the rounds then gain little each. ``tet_search_tangent="exact"`` searches with the
derivative of the element forces; a round that meets negative curvature tries a small
regularization and then the positive parts. Forces and convergence checks are the
same, so a step that converges gives the same solution within the tolerances with
either form. In FP32, a soft pad whose edge folds under itself as it is dragged
(0.3 mm cells) reached the limit of 30 rounds in 131 of 960 steps with the default
and in 9 with the exact form. A part that buckles can instead cost more rounds and PCG
iterations than with the default. The option needs
``material_model="smith_log_stabilized"`` and ``contact_search_tangent="signed"``, and
is part of the checkpoint identity.

PCG preconditioner
~~~~~~~~~~~~~~~~~~

The experimental constructor parameter ``preconditioner`` selects how PCG
preconditions the rows of the dynamic tet particles. It takes a method name or a
dict with a ``"method"`` key and the method's parameters. ``"block_jacobi"``,
the default, solves each particle's 3x3 diagonal block with its Cholesky
factor. ``{"method": "sgs", "sweeps": 1}`` (``"sgs"`` alone takes one sweep)
applies a symmetric block Gauss-Seidel over the tet mesh: the strictly lower
blocks are the assembled couplings of tet-mesh neighbours, so contact and the
couplings to other actors stay out of it, and the vertices are colored once at
construction so that each color is one parallel solve. ``"sweeps": 2`` runs two
symmetric sweeps. Both stay symmetric positive definite whenever the diagonal
blocks are, so a nonpositive pivot raises the regularization as with block
Jacobi. ``{"method": "chebyshev", "degree": 5}`` (``"chebyshev"`` alone takes
degree 5; ``3`` is also accepted) runs a fixed number of Chebyshev steps on the
same tet-mesh block, preconditioned by its block Jacobi diagonal, from zero. The
interval of the polynomial ends at 1.05 times a 30-step power estimate of the
largest eigenvalue, recomputed after every assembly. The degree is odd because
with an odd degree the polynomial stays positive on every real eigenvalue, so
the preconditioner remains symmetric positive definite even when the estimate
falls short or the mesh block is indefinite.
Articulation, FREE rigid, cloth and cable rows keep their own block
factors under every method. An unknown method or parameter raises
``ValueError`` naming it at construction. Methods other than block Jacobi act on
the dynamic tet particles of one world, so a scene without free tet vertices
rejects them.

``solver.preconditioner_config`` returns the option as a dict (a copy) and
``Stats.preconditioner_kind`` names the method. ``Stats.factor_setup_count`` and
``Stats.factor_failure_count`` count the step's factorizations and the failed
ones (a nonpositive pivot raises the regularization, as before), and
``Stats.preconditioner_applications`` counts the preconditioner applications
that ran in the step's PCG solves, including the extra solves of constraint
rows. Each entry of ``Stats.variational["linear_direction_attempts"]`` carries
its own count. Like the PCG mode, the preconditioner changes how a direction is
solved, not the problem: it is not part of the checkpoint identity, and a
checkpoint loads into a solver with another method.

Moving boundaries of tet bodies
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Fixed tet vertices (``particle_inv_mass`` 0) can follow per-step targets. With
at least one fixed tet vertex, ``solver.create_control()`` adds
``control._monolithic_tet.target_position``: one position [m] per particle, in
the solver precision, initially the Model positions. Each step puts every fixed
tet vertex exactly on its entry, in the inertial prediction, in every trial and
after a restart from the step start, with the implicit Euler velocity
``(target - x_n) / dt``. Their motion enters the elastic terms and, with
``mass_mode="consistent"``, the inertia of the neighbouring free vertices. A
step without the namespace holds the fixed tet vertices at their Model
positions, so a scene without a tet control behaves as before; while any of
them is elsewhere, such a step raises ``ValueError`` instead of pulling the
boundary back in one step. Every other entry must keep its Model position: a
target off it, or a nonfinite target, makes the step raise ``ValueError``
naming the lowest such particle, before the state changes.

``create_state`` and ``reset_state`` still require every fixed tet vertex at
its Model position with zero velocity: a moved boundary exists only as the
history of the steps that moved it. Within that history, fixed tet vertices are
authenticated by the state's committed ``bound_x`` and ``bound_v`` (like fixed
cable vertices), so a checkpoint taken after the boundary moved loads and
resumes bit for bit. ``inspection.capture`` exports the fixed vertices
(``tet_fixed_particles``) and the targets of the last published step
(``tet_target_position``). Contact (shape contact, ``tet_contact``) sees the
fixed vertices where their targets put them; it has not been qualified with
moving boundaries.

.. code-block:: python

    control = solver.create_control()
    target = model.particle_q.numpy().copy()
    target[tip] = turned_tip_positions  # tip: ids of fixed tet vertices
    control._monolithic_tet.target_position.assign(target)
    solver.step(state, state, control, dt=dt)

Tet bodies bonded to links
~~~~~~~~~~~~~~~~~~~~~~~~~~

``tet_attachment`` bonds vertices of a tet body to an articulation link, such as
a soft pad to a finger. The option is a list with one entry per link and set of
vertices:

.. code-block:: python

    solver = SolverMonolithic(
        model,
        material_model="smith_log_stabilized",
        tet_attachment=[{"body": fingertip, "particles": back_face}],
        ...,
    )
    state = model.state()
    state.joint_q.assign(joint_q)
    solver.place_attached_tets(state, dt=dt)
    state = solver.create_state(source=state, dt=dt)

A bonded vertex has no unknowns of its own. Its position follows from the joint
coordinates in every trial, so the bond is exact and has no stiffness to choose.
The elastic, inertial, gravity, contact and applied forces on the bonded vertices
act on the joints; the reaction moves the finger. Build the bonded vertices as ordinary
vertices with mass, and leave the mass and inertia of the link in the Model
without the pad, or the pad counts twice.

The offsets of the vertices in the link come from the Model's particle positions
at the Model's joint coordinates. ``place_attached_tets`` puts the undeformed
bodies on their links for any other joint coordinates and rates; without it
``create_state`` and ``reset_state`` raise ``ValueError`` and name the vertex that
is farthest off. Pass it the ``dt`` of the following steps.

``solver.get_attachment_wrenches(state)`` returns the force [N] and moment [N m]
of each bonded body on its link in the world frame, about the link's center of
mass. At rest it is the weight of the body plus the loads on it, contact
included. ``solver.get_contact_forces(state)`` lists contact on the bonded
vertices in ``particle_force``, and its effect on the joints in ``joint_force``;
the ``body_wrench`` of the link holds only contact on the link's own shapes.

In FP32 the rounding allowance of every vertex grows with the distance it moves
in a step, and with it the force that may stay unbalanced. A pad of 3125 vertices
pressed or dragged with 1.6 N left at most 0.03 mN over; the same pad swung by
2 mm per step left up to 6 mN over. Use FP64 to read forces of millinewtons during
fast motion.

Shapes touch the surface of a bonded body as they touch any tet body, with the
same stiffness and friction options and the key ``("tet", k)``. Two kinds of
contact samples do not exist:

- samples against the shapes of the body's own link and of links welded to it (by
  joints without motion). The pad may overlap the finger it sits on. Shapes on the
  world and on other links keep their contact, also when none of them can move;
- samples on surface faces whose three vertices are all bonded. Such a face moves
  with the link, so the link's own shapes should stop objects there. Construction
  warns (``RuntimeWarning``) when no shape of the link lies behind a face like
  this, because objects then pass through it. The check looks at the collision
  flags of those shapes, not at their collision filters: a shape that is filtered
  against an object does not stop it.

Limits: one tet body can be bonded to one link (a link can carry several bodies);
the link must belong to an articulation, fixed or floating; the body needs free
vertices; ``tet_contact``, ``cloth_inputs``, ``cable_inputs`` and the Kim material
are refused. As with rigid bodies, implicit Euler conserves linear momentum but
damps rotation with an error proportional to the time step.

What the surface of a tet body feels
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``solver.read_surface_field(state, tet)`` returns the contact of shapes with the
surface of one tet body after a step, for a simulated tactile sensor for example:

.. code-block:: python

    solver.step(state, state, control, dt=dt)
    field = solver.read_surface_field(state, tet=0)  # tet may be left out with one tet body
    pressure = np.linalg.norm(field.normal_traction.numpy(), axis=1)
    sliding = field.contact_state.numpy() == 2

The :class:`~newton.solvers.experimental.monolithic.MonolithicSurfaceField` holds
Warp arrays on the solver's device, with three points on every surface triangle:
position, normal, area, displacement, normal and friction traction, and whether
the point sticks or slides; besides the contact force and moment on the body and,
for a bonded body, its wrench on the link. All of it is in the frame of the link the body
is bonded to, or in the world without a bond. These are the points at which
the solver evaluates contact, so ``area * (normal_traction + shear_traction)``
adds up to ``force`` without interpolation. Pass ``out=field`` to overwrite an
earlier field instead of allocating a new one.

- Only the state that the last step published can be read; an older or edited
  state raises ``ValueError``. After a step stopped without convergence the field
  is that of its last iterate, and ``field.converged`` is false.
- The state of a point follows from the friction law: 1 means that friction holds
  it below its limit, at a creep below ``friction_velocity_scale``, 2 that it slides.
  The limit of a step is that of the normal force at its start, so a point that is
  first touched in this step has no friction yet and counts as sliding.
- On a curved object the pressure at single points depends on the mesh: a flat
  triangle with edges of 0.6 mm cuts 0.02 mm deep into a bar of 2 mm radius, as deep
  as the contact itself sinks in. Peaks then grow with the contact stiffness and
  shrink with a finer mesh. Compare averages over about one edge length, which
  hardly depend on the stiffness, or refine the mesh.
- Contact with cloth, cables and other tet bodies is not included, nor are surface
  triangles whose vertices are all bonded or prescribed.
- The first call builds the reader of a body; without it a run needs no more
  memory than before, and reading does not change later steps.

``python -m newton.examples monolithic_tactile_pad`` presses a bonded pad on a ball,
drags it over the ball and draws the traction it feels.

Contact between tet bodies
~~~~~~~~~~~~~~~~~~~~~~~~~~

Experimental frictionless contact between different tet bodies is enabled by
the constructor argument ``tet_contact``, a dict (``None``, the default, is
off; it is not a ``MonolithicConfig`` option or a USD attribute). Its keys are:

- ``normal_stiffness`` (required): penalty stiffness per unit area per unit
  overlap [N/m^3, i.e. Pa/m];
- ``thickness`` (required, > 0): the contact envelope eps [m]; the penalty acts
  on ``g = d - eps``, so bodies rest about ``thickness`` apart;
- ``candidate_capacity``: sample-tet contact slots, default
  ``min(2^20, max(64, 2 * samples))``; ``support_capacity``: pool support
  entries, default ``30 * candidate_capacity``;
- ``candidate_padding`` [m]: extra growth of the candidate query, default
  ``thickness``; ``normal_smoothing`` [m]: the penalty's smoothing width,
  default the solver's ``normal_smoothing``.

Unknown keys, missing required keys, negative or non-finite values and a zero
stiffness or thickness are rejected, and at least two tet bodies are required. All pairs of different bodies interact;
there are no per-pair switches. A fully fixed body is an obstacle (its samples
and triangles take part, forces act on the other body only); pairs of two fully
fixed bodies are skipped.

Each body is sampled at the P1Q3 points of its boundary triangles and at its
boundary vertices; each triangle gives 1/7 of its area to its corners and keeps
the rest for its three points, and each direction of a body pair has weight
0.5. A sample's distance to another body is a soft minimum over that body's
candidate triangles (smoothing length 1 um, triangles within 40 um of the
nearest, at most 6 of them): it is never larger than the nearest distance and
at most about 1.8 um smaller, and it keeps the gradient continuous where the
nearest triangle changes above a concave crease, except within 30 um of the
target surface, where the offset tapers off. The sign is the generalized
winding number of the target's whole boundary.

Detection is discrete (DCD): candidates are found at every Newton refresh from
the step-start and current positions and stay frozen during the trials. Fast
crossings are not prevented, a sample without candidates carries no force, deep
penetration can be pushed out on the wrong side, and two edges crossing at a
right angle can pass between the samples. Bodies must start without
intersection: construction, ``create_state`` and ``reset_state`` raise
``TetIntersectionError`` (host FP64, zero tolerance) when boundary triangles of
different bodies intersect or a sample lies inside another body, so leave a gap;
samples already inside the envelope (``0 <= d < thickness``) warn and are listed
in ``tet_contact_report``. Contacts beyond ``candidate_capacity``, triangle pairs
beyond ``16 * candidate_capacity`` or a loaded contact touching more than 7
target vertices fail the step as ``CONTACT_OVERFLOW`` and roll it back; the
message names the counts. Raise ``candidate_capacity`` to enlarge the buffers.
The 7 target vertices are a full ring of six triangles around one vertex: a
loaded contact near a boundary vertex with more than six triangles exceeds them
and always overflows, so such meshes cannot rest in contact there. Construction
warns and names those vertices. The soft minimum keeps the triangles within
40 kappa (kappa = 1e-6 m) of the nearest one, which reaches about
``sqrt(2 * d * 40 kappa)`` sideways at distance ``d``; a contact is loaded up
to ``d = thickness + normal_smoothing``. A boundary triangle narrower than
about ``2 * sqrt(2 * (thickness + normal_smoothing) * 40 kappa)`` (0.44 mm for
a 0.5 mm thickness and 0.1 mm smoothing) - a short edge, or a vertex that
close to its opposite edge - lets one window span two vertex rings and
overflow the same way, without a construction warning. Meshes with at most six
triangles per boundary vertex and no narrower boundary triangle (for example
the millimetre Kuhn-cell grids of the examples) are not affected.

With tet contact the published state carries ``tet_contact_particle_force``
(native precision, also included in the contact particle force) and a summary
read by ``get_tet_contact_diagnostics(state)``: ``candidates`` (frozen sample-tet
contacts), ``active`` (those with a positive normal load),
``compressive_load_n`` [N] (the summed normal loads), ``max_intrusion_m`` [m]
(the largest ``thickness - d``, at least zero) and ``inside_samples`` (samples
inside another body by the winding number, counted over every sample at
publication). Without tet contact the method returns
``{"method": "off", "enabled": False}``. The checkpoint schema adds 200 to the
version the scene has without tet contact (204 alone; a floating base adds 100
more), and the configuration, including the soft-minimum constants, enters the
checkpoint identity.

Cost grows with the boundary size: the winding-number sign of every contact
reads every triangle of the target body at each evaluation, and the publication
count reads them for every sample, so meshes beyond a few thousand boundary
triangles per body become slow. Each contact reserves a 30-entry support, which
raises the contact pool's memory over the shape-contact pools.

Floating bases, capsules and self-collision
-------------------------------------------

**Floating bases.** A FREE joint as the first joint of a tree with descendant
links makes a floating tree. The root contributes six rows to the tree block: the
world COM increment and the left rotation increment of the root body. The
solver keeps the root's native world COM and rotation; ``joint_q`` (in the
solver precision) and the FP32 ``body_q`` are synchronized from them, and the root velocity is the COM
linear and angular velocity in the parent joint frame, as for FREE rigid actors.
With ``JointTerms(implicit_pd=True)`` the root is driven to a 6D pose target: the
translational and rotational errors each pass through a PD law whose energy is
truncated at the joint effort limit (a Huber form, convex and C1). The root's
three linear and three angular DoFs must use ``POSITION_VELOCITY`` with equal
``target_ke``, ``target_kd`` and effort limit within each triple; zero gains
leave the root undriven. Targets use the coordinate layout: ``joint_target_q``
holds the root joint frame's position and xyzw quaternion in its parent anchor
frame (a driven root's target quaternion must be unit within 1e-5, otherwise
``step`` raises), and ``joint_target_qd`` the target COM linear and angular
velocity in the parent anchor frame, the convention of ``joint_qd``. ``control.joint_f`` on the root is a
world COM wrench [N, N·m] applied once; a root torque makes energy acceptance
heuristic. Kinematic floating roots raise a construction error. Root armature, damping,
friction and scalar limit gains must be zero. A DISTANCE root uses its first-axis
bounds for the hard radial constraint described above. Each published step
reports ``Stats.variational["floating_root_saturation"]``: per root, whether its
force and torque limits clip the drive.

**Capsules and convex meshes.** CAPSULE shapes (axis along local z,
``scale = (radius, half_height)``) are exact segment-distance fields with
their curvature, sampled as a cylinder band and two hemispherical caps.
CONVEX_MESH shapes follow the mesh path (CUDA and a C2 SDF); their mesh must be
convex, which construction checks.

**Self-collision.** ``SolverMonolithic(self_collision={"exclude": [[a, b], ...]})``
enables contact between bodies of one articulation tree; the default ``None``
leaves every scene unchanged. The pairs are the Model's ``shape_contact_pairs``
whose shapes lie on two bodies of one tree with ``COLLIDE_SHAPES`` on both,
minus excluded body pairs (a label matches a body's full label or its last path
segment and must be unique) and pairs of bodies welded together. Build the
articulation with ``enable_self_collisions=True``; Newton filters parent-child
pairs. Same-tree shapes must be spheres, boxes or capsules. A pair of two
moving bodies samples both surfaces at half area; a body without degrees of
freedom (the base link of a fixed-base tree) is only a target, and the other
surface is sampled at full area. Box sources are sampled on a face grid of
``"box_sample_spacing"`` [m] (default 4e-3) because the 12-triangle sampling
misses edge-to-edge crossings. The columns shared by both bodies' common
ancestors are dropped, so self-contact force on the root and shared ancestor
rows is exactly zero; ``contact_joint_force`` includes self-contact on the
other rows. Rest overlap (a gap below -1e-6 m, checked in FP64 on the host)
fails at construction, ``create_state`` and ``reset_state`` and names the
bodies, shapes and depth; smaller gaps below ``normal_smoothing`` are listed in
``self_collision_report``. Because a loaded penalty contact sits slightly inside
the surface, ``create_state(source=...)`` and ``reset_state`` reject a state with
self contact deeper than 1e-6 m; ``load_checkpoint`` does not run this check, so
continue such a run from a checkpoint. The resolved pairs, exclusions and spacing enter the
checkpoint identity. ``Stats.variational["self_collision"]`` counts the pairs
and the pairs carrying force. Self-collision adds every pair's samples to the
static contact set: set ``contact_factor_capacity`` (see above), and expect a
per-step cost even when no pair is close. Edge-to-edge box contact has little
penalty area, so it settles deeper than face contact at the same load.

Examples and validation
-----------------------

The experimental repository runner ``scripts.monolithic_reference.run_actor_coupling``
uses one prismatic pusher, two FREE boxes and a connected tet with a fixed face.
Its versioned input is ``scripts/monolithic_reference/fixtures/actor_coupling_v1.json``:
zero gravity, 1 ms timesteps, an 8 mm quintic loading/hold/unloading target,
FP64 C-IE/ArmijoOrResNorm and strict production/graph execution on CUDA.
Run it explicitly from the checkout::

   uv run --no-sync python -B -m scripts.monolithic_reference.run_actor_coupling --output /path/to/new-output

This command advances 2000 primary steps, restores the complete schema-4
checkpoint at step 1000 for another 1000 steps, then advances 2000 steps with
rigids created before the articulation. It authenticates each Model and Actor
layout before comparing native state, integration history and forces by physical
role. There is no cross-layout checkpoint migration. The old recording bridge
continues to accept only canonical articulation-plus-tet inputs.
Recordings contain both analytic targets and the actual FP32 Control targets;
control frames must match exactly across continuations and creation orders.

Every step must converge; Stopped and hard failures stop the dependent runs.
The final 100 hold steps require all three interfaces to carry at least 0.1 N,
tet displacement of at least 2 mm and relative force variation of at most 5%.
Native state, determinant, penetration, per-actor residual and reaction balance
guards also apply.
The recording audit recomputes box gaps, tet determinants, native/display
bindings and force balance. It uses the promoted Model rest matrices and
normalized joint anchors; device-specific BVH caches are excluded from physical
Model identity. Dense cross-block diagnostics are intended for this small
acceptance scene, not performance measurement.

Review the batch ``summary.json``, ``RESULTS.md`` and per-case ``receipt.json``.
``--retain-recordings failures`` is the default: successful recordings are removed
only after all audits and comparisons pass; failed batches retain recordings.
``--retain-recordings all`` preserves all new recordings. Short component tests
do not establish complete hold qualification. This runner does not launch the
nightly matrix; both complete scene qualification and nightly regression are
manual gates, and stage qualification remains partial until they pass.

See :doc:`monolithic_franka_grasp` for the complete Franka demonstration and
:doc:`monolithic_sharpa_assets` for asset preparation. Sharpa's recorded scenario
checks complete advancement and state safety; successful grasping is not certified.

The repository's scene matrix uses the retained local files under
``asset/monolithic/data`` (not included in Git). The current default is the
recertified Sharpa generation in ``inputs/frozen-inputs-rebuilt.json``.
Historical manifest hashes remain unchanged; recorded paths are resolved through
``asset/monolithic/relocations.json`` rather than requiring old artifact links.

.. code-block:: bash

   uv run --no-sync python -m scripts.monolithic_reference.run_regression --profile nightly --list
   uv run --no-sync python -m scripts.monolithic_reference.run_regression --profile nightly --output /path/to/new-output

The nightly profile runs the production Franka and recorded Sharpa FP64
trajectories (C-IE, ArmijoOrResNorm, CUDA production graphs) and the 64-box
rigid collision scene; it is triggered manually for overnight regression. The
dev and full profiles run the two robot trajectories. Routine development and
ordinary CI use functional component and small integration tests instead. The Monolithic project policy is
in the workspace file ``dev/monolithic/project.md``; repository ``AGENTS.md``
links to that project-specific policy. The runner binds each case
to ``asset/monolithic/references.json``, verifies retained file hashes and frozen
controls, and rejects a changed physical configuration before stepping. Robot
cases qualify on the frozen physical plausibility gates in
``scripts/monolithic_reference/fixtures/physical_gates_v2.json``: no hard
failures, at most 1% Stopped steps, sampled penetration of at most 2 mm, a
minimum tet determinant of 0.2 and, for Franka, a successful grasp. A grasp
succeeds when, over the final 500 steps at the top of the lift, every published
step keeps the ground support within 5% of the cube weight and the cube center
of mass at least a quarter of its smallest edge above rest. Sharpa reports the
same grasp result as a diagnostic: its recorded hand closure does not lift the
cube. Comparison with the
retained reference trajectories is reported as a diagnostic only; new results
need not match them. Missing frozen inputs produce FAIL; filtered profiles
remain PARTIAL. Pass ``--precision fp32`` to run every case in FP32: the cases
qualify on the same physical gates and complete-candidate contact audit, skip
the comparison with the FP64 reference trajectories, and their receipts record
the precision. The material, cable, cloth and tet runners accept the same
option. Their residual gates admit each row up to a precision floor: in FP64
the solver's rounding term, far below the frozen values; in FP32 the solver's
complete row tolerance, so an FP32 residual gate confirms the stopping rule
rather than certifying it independently. Contact force and moment balance gates
admit 32 times the precision's machine epsilon times the summed contact force
magnitude (times the largest contact lever for moments). Physical gates such as
displacement, energy, analytic error, velocity and penetration never use a
floor.

After completion, review ``summary.json``, ``RESULTS.md`` and per-case receipts.
By default, successful new recordings are removed after their summaries and
comparison results are saved; failed recordings remain for diagnosis. Pass
``--retain-recordings all`` to keep all new recordings. Existing reference
trajectories are never modified by this retention policy.

The scene runner's result must be combined with component, lifecycle and replay
checks for stage qualification. Retired driver snapshots, hashes and migration
notes are documented in the workspace file
``dev/monolithic/P4/script_records/legacy_retirement.md``.

The precision experiment runner uses the same two robot configurations,
defaults to FP32, and accepts ``--precision both``. The retained controls already match the
rebuilt manifest; they do not need to be generated again::

   uv run --no-sync python -m scripts.monolithic_reference.run_precision --list
   uv run --no-sync python -m scripts.monolithic_reference.run_precision --controls asset/monolithic/data/inputs/controls --output /path/to/results

Use ``--max-steps 2`` for a smoke run. A complete run reports
``COMPLETE_NOT_AUDITED`` until the independent T5 numerical audit is performed;
short runs report ``PARTIAL`` and hard failures retain their first-failure state.
This runner does not yet perform the separate T5 performance experiment.
