.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

Experimental monolithic cloth
=============================

.. experimental::

   ``SolverMonolithic.ClothInput`` supports independent triangular
   shells, including naturally folded reference geometry. Multiple disjoint
   cloth and cable objects can share the global solve with supported articulation,
   free rigid and tet actors. Cloth contacts supported articulation, free rigid
   and static shapes. Experimental weighted point-cloud inter/self contact is
   available through ``cloth_contact``. Clamped vertices can move; attachments
   to bodies remain outside this interface.

Use native Model triangles and specify their row IDs in ``cloth_inputs``. The
triangle ``tri_ke`` and ``tri_ka`` fields supply two-dimensional membrane mu and
lambda [N/m]; native damping, drag, lift, activation, hinges and springs must be
zero. Each ClothInput specifies bending ``(alpha, beta)`` [N m], thickness [m]
and surface density [kg/m²]. Thickness is an authored envelope quantity; it does
not automatically rescale the supplied membrane or bending coefficients.
For an isotropic plane-stress material, a convenient small-strain mapping is
``mu=E*h/(2*(1+nu))``, ``lambda=E*h*nu/(1-nu**2)``,
``alpha=lambda*h**2/12`` and ``beta=2*mu*h**2/12``.

Rest shape and clamps
---------------------

``Model.particle_q`` is the shape without stress unless the input has its own::

    SolverMonolithic.ClothInput(
        ...,
        rest_positions=flat,  # [m], one per vertex, in the order of the Model indices
    )

The sheet then starts at ``Model.particle_q`` and pulls toward ``flat``: stretched between
clamps, folded or draped. Set the particle masses from the areas of the rest shape. Its
place and orientation do not matter, but ``warp`` refers to its coordinates. The start may
have no collapsed triangle and no edge folded flat, and one with much strain needs small
first steps.

A vertex without mass is held at its place in ``Model.particle_q``, or moves with the
targets of :ref:`the next section <monolithic-cloth-moving-clamps>`.
``solver.get_cloth_clamp_forces(state)`` returns the force [N] that holds each of them in
the last step, including the weight and the contact forces that act on the vertex itself.
The sum over one end of a strip is what the load cell of a tensile test reads. In single
precision its noise is at worst about the membrane stiffness times the rounding of the
positions: 3e-5 N per vertex for 1 kN/m within 0.5 m of the origin. Read the forces before
you change ``Model.gravity``, and not after a step with ``last_stats.rolled_back``.

.. _monolithic-cloth-moving-clamps:

Moving clamps
-------------

``control._monolithic_cloth.target_position`` has one position [m] for each particle of the
Model, in solver precision, and starts at ``Model.particle_q``. A step puts every vertex
without mass on its target, with the velocity (target - position) / dt::

    control = solver.create_control()
    target = model.particle_q.numpy().copy()
    for i in range(steps):
        target[gripped] = grip_position((i + 1) * dt)  # [m]
        control._monolithic_cloth.target_position.assign(target)
        solver.step(state, state, control, dt=dt)

- The entries of all other particles must stay as they are; a step that finds one moved is
  refused.
- Once a clamp has moved, the steps need the control: without it a step would pull the vertex
  back to its place in ``Model.particle_q`` at once, and is refused.
- The solver gives a clamped vertex no inertia, so ``get_cloth_clamp_forces`` leaves out
  what accelerates the vertex itself. A clamp that starts or stops within one step gives
  the sheet a jolt: ramp its speed.
- Move a clamp by less than a cell in a step. A longer move can collapse the triangles beside
  it, or fold them over, which no check refuses. The report of a step that rolls back names
  the clamped vertex that moved most.
- ``create_state`` and ``reset_state`` start from clamps at their Model positions; a checkpoint
  keeps where they are. ``inspection.capture`` exports the clamped vertices
  (``cloth_fixed_particles``) and the targets of the last published step
  (``cloth_target_position``).

The materials and masses of a cloth are read when the solver is built. A step finds a later
change of ``Model.tri_materials``, ``edge_bending_properties``, ``particle_mass``,
``particle_inv_mass`` or ``particle_flags`` for one of its triangles or vertices and is
refused: build a new solver.

Woven and knitted sheets
------------------------

A sheet that is stiffer along its warp takes four stiffnesses for its membrane, its
bending or both, and the warp direction::

    SolverMonolithic.ClothInput(
        triangle_ids=triangles,
        membrane_stiffness=(C11, C22, C12, C66),  # [N/m]
        bending=(B11, B22, B12, B66),  # [N m]
        warp=(1.0, 0.0, 0.0),  # in the coordinates of the rest shape
        thickness=5e-4,
        surface_density=0.15,
    )

Axis 1 is the warp and axis 2 the weft. The four numbers are the small-strain
stiffnesses that standard tests measure one or two at a time: a strip along the
warp has the modulus ``C11 - C12**2/C22``, one along the weft
``C22 - C12**2/C11``, and ``C66`` acts against the change of the angle between
them. Bending is the same with curvatures; the twist is ``2*kappa_12``. An
isotropic sheet has ``C11=C22=lambda+2*mu``, ``C12=lambda``, ``C66=mu``,
``B11=B22=alpha+beta``, ``B12=alpha`` and ``B66=beta/2``.

``membrane_stiffness`` replaces ``tri_ke`` and ``tri_ka``, which must be zero.
``warp`` is one direction for the sheet or one per triangle, projected onto the
triangles; one normal to its triangle is rejected. On a sheet that is curved at rest
the projection of one direction is not the warp of the cloth: give one per triangle.
The direction does not turn with a sheet that is placed in another orientation.

The membrane energy per rest area is that of an isotropic sheet with
``mu = min(C66, (min(C11, C22) - C12)/2)`` and ``lambda = C12``, plus
``((C11-C12-2*mu)*E11**2 + (C22-C12-2*mu)*E22**2 + (C66-mu)*(2*E12)**2)/2`` of the
Green strains ``E`` along the warp, the weft and in shear. The strip moduli above
hold for small strains only; at 5 % the secant modulus of a woven strip can already be
6 % higher. Fit measured strips with the energy, not with the formulas.
It needs ``C66 > 0``, ``C12 < min(C11, C22)`` and ``C12 > -mu``. This is stricter
than a positive definite matrix: a sheet with ``C12`` above ``C22``, as some knits
have, is refused although it is a valid small-strain material. Bending needs a
positive definite matrix. USD export does not describe such sheets and refuses them.

The bending of a triangle is read from the normals of its three neighbors, which
depends on the mesh and does not converge with refinement. A regular grid with parallel
diagonals (``ModelBuilder.add_cloth_grid``) bends and twists by the given
stiffnesses. With alternating diagonals the twist acts with ``B66 + (B11+B22+2*B12)/4``
instead of ``B66``: ``2/(1-nu)`` times too stiff for an isotropic sheet and more than
ten times for a strongly orthotropic one. Irregular meshes lie between, and add a few tens
of percent to the bending along the soft direction. Calibrate bending on a grid with
parallel diagonals, and do not carry the numbers to another kind of mesh.

Reference positions define both the natural metric and natural curvature.
Dynamic Model masses must equal one third of each adjacent reference triangle's
area times surface density. Fixed particles use zero inverse mass; a step
leaves them where they are unless their target moves (see Moving clamps). The
physical mass ledger still includes fixed vertices. External nodal forces use ``state.particle_f``; gravity and
forces are frozen at step entry. No mechanical tree or placeholder tet is needed.
Create state/control through the solver. Reset and checkpoint restore preserve
reference shape; failure leaves published coordinates, velocities and force
history unchanged.

Damping and air drag
--------------------

``ClothInput`` takes three optional damping inputs, all zero by default::

    SolverMonolithic.ClothInput(
        ...,
        membrane_damping=1e-4,  # [s]
        bending_damping=1e-2,  # [s]
        air_drag=(0.8, 0.05),  # normal and tangential [kg/m^3]
    )

The two times make the sheet viscous: it resists the rate of its Green strain and of
its curvature with the time times its small-strain stiffness, warp and weft included. A
mode of angular frequency ``w`` that the elasticity of the sheet drives then has the
damping ratio ``w*time/2``. Gravity and tension are not damped: in a pendulum swing of a
hanging sheet, or a transverse mode of a stretched one, only the elastic share of the
mode's stiffness is damped, and the ratio is that share of ``w*time/2``. Turning or moving
the sheet as a whole is not damped. Air drag pushes a triangle of rest area ``A``
back with ``A*k*v**2``, separately for the velocity ``v`` of its center along the normal
and in its plane; ``k`` is half the air density times the drag coefficient of both sides
together, about 0.6 to 1.2 along the normal in air at rest. Wind and lift are not modeled.

An implicit time step ``dt`` damps every motion by itself, with a ratio of about
``w*dt/2``. Material damping comes on top, so a time fitted by matching a decay at one
time step contains the numerical part. Two ways keep them apart: fit the recurrence of the
implicit step, as ``scripts/monolithic_reference/run_cloth_swing.py`` does for a released
strip, or compare energies. ``solver.get_cloth_dissipation(state)`` returns the energy
[J] that membrane damping, bending damping and drag took from each cloth in the last
step: the viscous stress times the change of the strain, and the work of the drag. What
the mechanical energy lost beyond it is numerical, vanishes with the time step and can
have either sign in one step.

Bending damping reads the same curvature as the bending stiffness and depends on the mesh
in the same way. USD export has no attributes for these inputs and refuses them.

Finding the inputs from tests
-----------------------------

``scripts/monolithic_reference/cloth_calibration.py`` finds bending stiffnesses, bending
damping and air drag from strips of the cloth clamped level at one end: the reach and the
drop of the free end at rest, and its track after the strip was held straight and let go.
It finds membrane stiffnesses from the forces of strips pulled between two clamps.
Its docstring describes the problem file. What to expect:

- Three pulled strips, cut along the warp, along the weft and at 45 degrees, fix ``C11``,
  ``C22`` and ``C66`` if the coupling ``C12`` is given. A wrong ``C12`` shows nowhere: twice
  the right value makes ``C11`` and ``C22`` 3 % too large where ``C12**2`` is 0.01 of their
  product, as in a stiff weave, and 20 % at 0.09. A fourth strip, twice as wide as long,
  can find ``C12`` as well, because the clamps keep it from narrowing. That takes precise
  forces: read to 0.5 % they give ``C12`` to 21 % where that ratio is 0.04, and leave it open
  at 0.01. The tool then refuses; give ``C12``, or pull a strip four times as wide as long.
  What the cells do to the forces counts fifty times in ``C12`` at 0.04 and more below, and
  the check of two meshes does not see that: run again with twice the cells and compare.
- Cut strips along the warp, the weft and at 45 degrees. Between these the triangles need far
  smaller cells, the more so the softer the cloth is in shear: 20 cells make a strip at 30
  degrees 2 % too soft where ``C66`` is ``C11 / 60`` and 25 % at ``C11 / 450``. The tool
  compares two meshes and refuses a strip where they differ by more than 5 %.
- Do not divide force by strain for the strip on the bias: at 100 mm by 40 mm it takes a
  fifth more force than a strip that is free to narrow.
- Strain counts from the length without force. Slack of 0.05 % of the length makes the cloth
  seem 3 % too soft at strains up to 2 %. Only forces read to better than half a percent
  show it, as a misfit.
- Three strips at rest, cut along the warp, along the weft and at 45 degrees, fix the warp,
  weft and twist stiffnesses. They do not fix the coupling ``B12``: give it, usually as 0.
  The strip on the bias measures ``B12 + 2*B66``, so half of what ``B12`` is wrong by ends
  in the twist stiffness.
- One released strip fixes the damping time and the normal drag. The tangential drag stays
  open. The tool refuses with an error to return a parameter that the readings leave open.
- The solver does not know the mass of the air that moves with a sheet: at most about 0.02
  kg/m^2 for a strip 25 mm wide, a sixth of a light cloth. Without it the release alone
  gives 40 % too little stiffness and half the damping time. A measured release has to
  state it as ``air_mass_kg_m2``. A material that misses the readings by three times their
  error is refused.
- The standard errors contain the reading errors and the misfit, not the error of the cells
  and not the errors of what is given. A free length given 0.5 mm wrong in 80 mm changes the
  stiffness by 4 % and the damping time by 8 %, and nothing shows it.
- A drape coefficient checks the result and takes no part in the search.
- Look at the fit before using the numbers: ``render_cloth_calibration.py`` next to the tool
  draws the search from every start, and the readings against those of the material found.

Clamp such a strip midway between two fixed vertex columns. With the clamp line on the last
fixed column itself, the free part is half a cell too long and bends too easily, and a
stiffness fitted on that mesh comes out too large to make up for it: with 20 cells along the
strip by 10 % for a small drop and by 24 % where the strip hangs down steeply. Midway the
error is 2 % at most. The stiffnesses found are those of the cloth, not of a mesh: a coarse or
irregular mesh adds its own error (see above) when it uses them.

Material contact
----------------

Enable particle collision on the target shapes. Each cloth triangle contributes
P1Q3 samples on both sides of its middle surface, with reference area divided
by three per sample and a half-thickness gap offset. Back-facing terms use the
existing contact law's normal selection. The middle-surface xyz coordinates
carry the forces; this model adds no through-thickness rotational coordinates.
Both endpoints contribute to the global residual and full cross blocks.

Targets support analytic planes, spheres and boxes, and CUDA mesh targets with
an existing bound C2 SDF. Planes must be infinite; material targets may be static
or attached to supported moving actors. Material samples
respect Model world membership; solver actors still share one world.
Reference areas stay fixed during deformation.
Material contact uses the solver's smoothed C-IE penalty/friction law. Energy
acceptance with material face selection is reported as heuristic.

Contact uses the solver's spatial candidates, refreshed at each Newton
boundary and stored in the bounded deterministic pool. Insufficient candidate or
factor capacity rolls back the step; it does not publish a truncated force sum.
``get_contact_forces()`` returns particle forces and body/joint reactions from
the same finally assembled candidate. Material checkpoint schema 6 (schema 7
with multiple articulations) also carries cable contact torque. Earlier material
schemas are rejected because they lack this history. Checkpoints written before
the current configuration version
are rejected.

Weighted cloth contact
----------------------

``cloth_contact=None`` preserves the existing shape-contact path. An experimental
configuration dictionary enables cloth interactions, for example
``{"inter": True, "self": True, "radius": 0.012, "normal_stiffness": 1e5,
"candidate_capacity": 8192}``. Radius L [m] is a numerical support length;
normal stiffness is a method coefficient [N/m³], not a calibrated physical value.
Each ordered triangle P1Q3 point/node term has weight ``wA*wB/L**2`` and gap
``distance - L - (hA+hB)/2``. Both directions are summed. Self contact excludes
material-reference distances strictly below
``self_exclusion_ratio * L + (hA+hB)/2 + normal_smoothing``. The dimensionless
ratio defaults to 1.5 and must exceed 1 when self contact is enabled. This rule
also applies to nodes incident to the sampled triangle; there is no additional
one-ring exclusion. Reference-near nonlocal sheets remain excluded after
deformation. Finite sampling can introduce
tangential bias and effective layer spacing larger than the material thickness.

``candidate_padding`` [m] extends the start/current query radius; its default is L.
``support_capacity`` defaults to twelve times candidate capacity. The native
spatial hash is queried at Newton boundaries and frozen through trials. This is
discrete detection with no triangle-path guarantee; out-of-envelope trials can
miss interactions. A full pool fails and rolls back rather than truncating force.
The existing C-IE law, PSD approximation, global PCG and acceptance policy remain.
The complete Jacobian includes terms omitted by the PSD matrix; friction is
nonconservative and may leave a force-couple torque between separated points.

``get_cloth_contact_diagnostics(state)`` returns publication-bound inter/self
counts, compressive load sums [N] and particle forces [N]. These forces also enter
``get_contact_forces()``. Enabled cloth-contact checkpoints use schema 8 and bind
the method configuration; disabled and differently configured solvers reject them.

Numerical contract
------------------

The membrane uses stable Neo-Hookean energy with native-precision energy and
residual. Its complete 6-by-6 material Hessian is spectrally projected before
mapping to nodal coordinates. Six-node curvature bending uses an analytic
strain Jacobian and its full 18-by-18 material tangent. Missing boundary
neighbors are eliminated by affine extrapolation before differentiation.
All cross-node terms remain in the global matrix. Three-coordinate vertex
Cholesky blocks are only a preconditioner. Cloth and cable coordinates use one
Newton direction, line search and transaction.

Every cloth coordinate row must satisfy the solver's per-row force tolerance
described in :doc:`monolithic`. The matrix and PCG use the solver precision;
FP64 is the reference acceptance precision.
The full element matrix is checked against independent NumPy/complex-step
references, including negative lambda, compression, missing neighbors and
natural folds. Scalar inertia never substitutes for material PSD checks.

Current and adjacent triangles must retain relative area and corner sine
above 1e-8, with squared adjacent-normal sum above 1e-8. The whole trial segment
must retain positive area projection onto each accepted triangle normal. This
conservative chart guard can shorten a valid large rotation, and rejects
collapse hidden between valid endpoints. An invalid inertial predictor falls
back to the input positions. These checks are not contact: self-contact needs
``cloth_contact`` (above), and continuous collision detection is not provided.

The material nonlinear loop uses host decisions. CUDA graph mode captures the
linear solve and supported segments, not an entire cloth step. This small-scene
qualification does not establish large-mesh or accelerator performance.

Loading and recovery example
----------------------------

.. code-block:: console

   python -m newton.examples monolithic_cloth --kind patch --viewer null --test
   python -m newton.examples monolithic_cloth --kind prefold --viewer null --test
   python -m scripts.monolithic_reference.run_cloth_benchmark prefold --output /tmp/cloth-prefold

The frozen recipes in ``scripts/monolithic_reference/cloth_recipes.json`` use
32 triangles, fixed borders and a central force ramp, hold, unload and recovery.
The pre-fold is a 60-degree natural crease. The viewer overlays the reference
mesh in orange; rendered positions have no displacement magnification.
Recovery uses backward Euler's numerical dissipation without added physical
damping. The example validates deformation, independent elastic energy, area,
residuals, final fold angle and fresh-solver checkpoint continuation. It is a
no-contact functional benchmark; absolute constitutive accuracy is qualified
separately by element and assembly tests. A partial run or stopped solve cannot
pass. The runner retains source hashes, per-step measurements and failures.

Static USD material authoring
----------------------------

.. experimental::

   ``import_materials_usd`` and ``export_materials_usd`` in
   ``newton.solvers.experimental.monolithic`` implement project-specific version 1
   and 2 attributes. These are not registered USD schemas. They describe rest materials;
   dynamic continuation still requires a solver checkpoint.

Each object is a triangular ``Mesh`` or a single nonperiodic linear
``BasisCurves``. Custom attributes use the ``newton:monolithic:`` prefix:
``kind`` (token, ``cloth`` or ``cable``), ``version`` (int, 1 or 2) and
``fixedVertices`` (int array of local vertex IDs). Every point must participate
in the object's topology. Cloth faces must be consistently right-handed,
connected and manifold, without holes. Cable vertex order defines edge direction.

Cloth uses ``membrane`` (double2, mu and lambda [N/m]), ``bending`` (double2,
alpha and beta [N m]), ``thickness`` (double [m]) and ``surfaceDensity``
(double [kg/m²]). Each object's membrane and bending are uniform. Cable uses
``EA`` (double [N]), ``bending`` (double4, row-major SPD tensor [N m²]),
``GJ`` (double [N m²]), ``radius`` (double [m]), ``linearDensity``
(double [kg/m]), ``restTheta`` (double array [rad]), ``restDirector``
(vector3d array of unit perpendicular directions) and ``fixedTheta``
(bool array). The last three cable attributes have one entry per edge. In
version 2 both kinds may carry ``frictionCoefficient`` (double, dimensionless,
nonnegative), the input's own side of its shape contact pairs; without it the
solver's ``friction_coefficient`` applies (cable-cable friction keeps
``cable_contact["friction_coefficient"]``). Export writes version 2 only for an
object with its own coefficient. Attributes in the ``newton:monolithic:``
namespace that the object's kind does not use are rejected.

Import bakes world transforms and converts points using ``metersPerUnit``;
other physical values remain SI. Directors rotate, and angles remain unwrapped.
Only positive uniform scale and rigid transforms are supported; reflection,
shear, nonuniform scale and animation are rejected. World axes are retained;
no implicit up-axis conversion occurs. Export writes meters and world points.
Multiple prims become independently owned objects in the builder's current world.
Invalid input is validated before the destination builder is changed.

.. code-block:: python

   from newton.solvers.experimental.monolithic import (
       SolverMonolithic, import_materials_usd, export_materials_usd,
   )

   materials = import_materials_usd(builder, "materials.usda")
   model = builder.finalize()
   solver = SolverMonolithic(
       model, **materials, friction_velocity_scale=0.01,
   )
   export_materials_usd("rest.usda", model, **materials)

