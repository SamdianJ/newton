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
   available through ``cloth_contact``. Attachments and moving cloth boundary
   controls remain outside this interface.

Use native Model triangles and specify their row IDs in ``cloth_inputs``. The
triangle ``tri_ke`` and ``tri_ka`` fields supply two-dimensional membrane mu and
lambda [N/m]; native damping, drag, lift, activation, hinges and springs must be
zero. Each ClothInput specifies bending ``(alpha, beta)`` [N m], thickness [m]
and surface density [kg/m²]. Thickness is an authored envelope quantity; it does
not automatically rescale the supplied membrane or bending coefficients.
For an isotropic plane-stress material, a convenient small-strain mapping is
``mu=E*h/(2*(1+nu))``, ``lambda=E*h*nu/(1-nu**2)``,
``alpha=lambda*h**2/12`` and ``beta=2*mu*h**2/12``.

Reference positions define both the natural metric and natural curvature.
Dynamic Model masses must equal one third of each adjacent reference triangle's
area times surface density. Fixed particles use zero inverse mass; they keep
their input position during a step. The physical mass ledger still includes
fixed vertices. External nodal forces use ``state.particle_f``; gravity and
forces are frozen at step entry. No mechanical tree or placeholder tet is needed.
Create state/control through the solver. Reset and checkpoint restore preserve
reference shape; failure leaves published coordinates, velocities and force
history unchanged.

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

