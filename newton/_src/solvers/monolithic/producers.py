# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Step contract shared by every monolithic physical producer."""

from functools import cache, partial
from typing import Any, Protocol

import numpy as np
import warp as wp

from ...sim import JointType
from . import ball
from . import coupled_kernels as kernels
from .articulation import D6_AXIS_TOL
from .articulation_state import _predict, _recover_step
from .contact import ContactStatus
from .contact_batch import ORDER_SEEN
from .material_batch import _DeviceRecords
from .rigid import _matrices, _scatter_residual, _scatter_tangent
from .rigid_pose import _pose_coordinates, _pose_difference
from .solver_types import _StepFailure
from .state_checks import scalar_view
from .tet_assembly import TetScatterBuffers, assemble_tet_residual_tangent
from .tet_precision import _limit_tet_seed, _reject_tet_seeds

wp.set_module_options({"enable_backward": False})


class Producer(Protocol):
    """One physical term set owning a disjoint set of scalar rows.

    Owner ``evaluate`` methods submit device work; interactions also manage
    once-per-evaluation host generations and capacity summaries.
    ``scale_policy`` is ``"diagonal"`` (dynamic diagonal) or ``"coordinate"``
    (fixed per-row unit scale). Producers without rows, such as contact, add
    coupling terms to rows owned by others.
    """

    name: str
    rows: np.ndarray
    energy_fields: tuple[str, ...]
    scale_policy: str

    def begin_step(self, solver: Any, state_in: Any) -> None: ...

    def candidate(self, solver: Any, accepted: Any, trial: Any, direction: Any, alpha: float, dt: float) -> None: ...

    def accept(self, solver: Any) -> None: ...

    def evaluate(self, solver: Any, state: Any, dt: float, residual: Any, *, build_tangent: bool) -> None: ...

    def magnitude(self, solver: Any, out: Any) -> None: ...

    def coordinates(self, solver: Any, state: Any, out: Any) -> None: ...

    def graph_buffers(self, solver: Any) -> tuple: ...

    def assemble(self, solver: Any, assembly: Any, dt: float) -> None: ...

    def scale(self, solver: Any, diagonal: Any, coordinate: np.ndarray) -> None: ...

    def difference(self, solver: Any, accepted: Any, trial: Any, out: Any) -> None: ...

    def domain(self, solver: Any, accepted: Any, candidate: Any, flags: Any) -> None: ...

    def publish(self, solver: Any, state: Any) -> None: ...


def validate_row_partition(producers, scalar_dof_count):
    """Require producer rows to cover every scalar DoF exactly once."""
    owner = np.full(scalar_dof_count, -1, dtype=np.int64)
    for index, producer in enumerate(producers):
        rows = np.asarray(producer.rows, dtype=np.int64)
        if np.any(rows < 0) or np.any(rows >= scalar_dof_count):
            raise ValueError(f"Producer rows lie outside the layout: {producer.name}")
        if len(np.unique(rows)) != len(rows) or np.any(owner[rows] >= 0):
            raise ValueError(f"Producer rows overlap: {producer.name}")
        owner[rows] = index
    if np.any(owner < 0):
        raise ValueError("Producer rows leave scalar DoFs uncovered")


@wp.kernel
def _scatter_values(values: wp.array[Any], start: int, output: wp.array[Any]):
    i = wp.tid()
    output[start + i] = values[i]


@wp.kernel
def _scatter_rows(values: wp.array[Any], rows: wp.array[int], output: wp.array[Any]):
    i = wp.tid()
    output[rows[i]] = values[i]


@wp.kernel
def _add_values(source: wp.array[Any], target: wp.array[Any]):
    i = wp.tid()
    target[i] = target[i] + source[i]


@wp.kernel
def _add_offset(values: wp.array[Any], start: int, output: wp.array[Any]):
    i = wp.tid()
    output[start + i] = output[start + i] + values[i]


@wp.kernel
def _add_absolute(values: wp.array[Any], output: wp.array[Any]):
    i = wp.tid()
    output[i] = output[i] + wp.abs(values[i])


@wp.kernel
def _add_rows(values: wp.array[Any], rows: wp.array[int], output: wp.array[Any]):
    i = wp.tid()
    if rows[i] >= 0:
        output[rows[i]] = output[rows[i]] + values[i]


@wp.kernel
def _write_absolute(values: wp.array[Any], rows: wp.array[int], output: wp.array[Any]):
    i = wp.tid()
    output[rows[i]] = wp.abs(values[i])


@wp.kernel
def _joint_difference(a: wp.array[Any], b: wp.array[Any], rows: wp.array[int], out: wp.array[Any]):
    i = wp.tid()
    out[rows[i]] = b[i] - a[i]


@wp.kernel
def _particle_difference(a: wp.array[Any], b: wp.array[Any], ids: wp.array[int], start: int, out: wp.array[Any]):
    i = wp.tid()
    out[start + i] = b[ids[i // 3]][i % 3] - a[ids[i // 3]][i % 3]


@wp.kernel
def _material_difference(
    a: wp.array[Any],
    b: wp.array[Any],
    ids: wp.array[int],
    theta_a: wp.array[Any],
    theta_b: wp.array[Any],
    rows: wp.array[int],
    out: wp.array[Any],
):
    i = wp.tid()
    if rows[i] >= 0:
        value = out.dtype(0)
        if i < 3 * ids.shape[0]:
            value = b[ids[i // 3]][i % 3] - a[ids[i // 3]][i % 3]
        else:
            j = i - 3 * ids.shape[0]
            value = theta_b[j] - theta_a[j]
        out[rows[i]] = value


@wp.kernel
def _articulation_domain(
    q: wp.array[Any],
    qn: wp.array[Any],
    dof_joint: wp.array[int],
    types: wp.array[int],
    rotations: wp.array[Any],
    rn: wp.array[Any],
    starts: wp.array[int],
    step: wp.array[Any],
    half_pi: Any,
    flags: wp.array[int],
):
    i = wp.tid()
    if i < dof_joint.shape[0]:
        j = dof_joint[i]
        if types[j] == JointType.REVOLUTE and wp.abs(q[i] - qn[i]) >= half_pi:
            wp.atomic_max(flags, 0, 1)
        if (types[j] == JointType.BALL and i == starts[j]) or (types[j] == JointType.FREE and i == starts[j] + 3):
            if wp.length(ball.triplet(step, i)) >= half_pi:
                wp.atomic_max(flags, 0, 1)
    if i < rotations.shape[0]:
        value = type(q[0])(0.0)
        for a in range(3):
            for b in range(3):
                value += rotations[i][a, b] * rn[i][a, b]
        if not (value > type(q[0])(1.0)):
            wp.atomic_max(flags, 0, 1)


@wp.kernel
def _d6_domain(
    joints: wp.array[int],
    starts: wp.array[int],
    angular_start: wp.array[int],
    step: wp.array[Any],
    axes_n: wp.array[Any],
    axes: wp.array[Any],
    half_pi: Any,
    tol: Any,
    flags: wp.array[int],
):
    j = joints[wp.tid()]
    a, end = angular_start[j], starts[j + 1]
    for i in range(a, end):
        if wp.abs(step[i]) >= half_pi:
            wp.atomic_max(flags, 0, 1)
    if end - a == 3:
        # On this bounded chart step the signed volume changes sign across a gimbal lock.
        before = wp.dot(axes_n[a], wp.cross(axes_n[a + 1], axes_n[a + 2]))
        after = wp.dot(axes[a], wp.cross(axes[a + 1], axes[a + 2]))
        if wp.abs(after) <= tol or before * after <= step.dtype(0):
            wp.atomic_max(flags, 0, 1)


@wp.kernel
def _rotation_domain(rotations: wp.array[Any], original: wp.array[Any], flags: wp.array[int]):
    i = wp.tid()
    value = type(rotations[0][0, 0])(0)
    for a in range(3):
        for b in range(3):
            value += rotations[i][a, b] * original[i][a, b]
    if not (value > type(value)(1)):
        wp.atomic_max(flags, 0, 1)


@cache
def _reaction_type(dtype):
    @wp.struct
    class Material:
        ids: wp.array[int]
        rows: wp.array[int]
        raw: wp.array[dtype]
        theta_offset: int

    return Material


@wp.kernel
def _contact_reaction(
    materials: wp.array[Any],
    jobs: wp.array[wp.vec2i],
    residual: wp.array[Any],
    forces: wp.array[Any],
    reference: bool,
):
    job = jobs[wp.tid()]
    material, i = materials[job[0]], job[1]
    if reference:
        if material.rows[i] >= 0:
            material.raw[i] += residual[material.rows[i]]
    elif i < 3 * material.ids.shape[0]:
        material.raw[i] -= forces[3 * material.ids[i // 3] + i % 3]
    else:
        material.raw[i] -= forces[material.theta_offset + i - 3 * material.ids.shape[0]]


@wp.kernel
def _particle_coordinates(x: wp.array[Any], ids: wp.array[int], start: int, output: wp.array[Any]):
    i = wp.tid()
    output[start + i] = type(output[0])(wp.abs(x[ids[i / 3]][i % 3]))


@wp.kernel
def _material_coordinates(
    x: wp.array[Any], ids: wp.array[int], theta: wp.array[Any], rows: wp.array[int], output: wp.array[Any]
):
    r = wp.tid()
    if rows[r] >= 0:
        nv = ids.shape[0]
        if r < 3 * nv:
            output[rows[r]] = type(output[0])(wp.abs(x[ids[r / 3]][r % 3]))
        else:
            output[rows[r]] = wp.abs(theta[r - 3 * nv])


def _contact_geometry_message(solver, flags):
    """The failed contact check's [largest code, smallest key, reported code bits], naming identities out of
    order."""
    values = [int(value) for value in flags.numpy()]
    message = f"Invalid contact geometry: {values}"
    if len(values) > 2 and values[2] & int(ORDER_SEEN):
        message += " (contact identities out of order)"
    return message


def _judge_pool(solver, pool, incomplete, invalid, tally=None):
    """Judge a contact pool's status (candidate overflow, dropped contacts, record flags) with the solver's pending
    checks (``state_checks.Checks``): an incomplete evaluation (``incomplete``, a message or a function of the
    dropped count) or invalid records fail the step. ``tally(overflow, dropped)``, when given, sees every status
    first. The status is copied when added, before the next evaluation rewrites it."""

    def judge(status):
        overflow, dropped, flags = (int(value) for value in status)
        if tally is not None:
            tally(overflow, dropped)
        if overflow or dropped:
            message = incomplete(dropped) if callable(incomplete) else incomplete
            raise _StepFailure(solver.Status.CONTACT_OVERFLOW, message)
        if flags:
            raise _StepFailure(solver.Status.NONFINITE, invalid)

    solver._checks.add(pool.status, judge)


def _judge_deferred(solver, flags, message):
    """Judge the flags of sums an evaluation left to the publication (``_ContactPool.lazy_force``)."""

    def judge(values):
        if values[0]:
            raise _StepFailure(solver.Status.NONFINITE, message)

    solver._checks.add(flags, judge)


class _Producer:
    """Name, owned rows and declared policies; concrete types supply their phases."""

    interaction = False
    # False when another producer's phases also cover this one's rows; its names and bindings still count.
    launches = True
    scale_policy = "diagonal"
    # Step-start predictions read state_in; articulation and rigid prediction run last.
    begin_rank = 0

    def __init__(self, name, rows):
        self.name, self.rows = name, np.asarray(rows, dtype=np.int32)
        self.energies, self.checks, self.finite_values, self.owners = (), (), (), ()
        self.assembly_checks = ()

    def scale(self, solver, diagonal, coordinate):
        """Write coordinate-policy unit scales for this producer's rows."""

    def _add_reactions(self, solver, forces):
        """Add a contact's particle forces to the ``raw`` rows of the materials, fixed vertices included."""
        if self._materials:
            reactions = self._reactions.bind(self._reaction_views())
            wp.launch(
                _contact_reaction,
                self._reactions.jobs.size,
                [reactions, self._reactions.jobs, forces, forces, False],
                device=solver.model.device,
            )

    def accept(self, solver):
        """The trial became the accepted iterate (line search or restart); host side, outside every graph."""

    def coordinates(self, solver, state, out):
        """Write ``|u|`` of the owned rows' coordinates as represented; a producer without rows writes none."""

    def graph_buffers(self, solver):
        """Every array ``magnitude`` and ``coordinates`` read beyond the problem's own; it joins the problem graph keys."""
        return ()


class ArticulationProducer(_Producer):
    """Articulation coordinates with joint, PD, limit and friction terms."""

    begin_rank = 1
    energy_fields = ("link_energy", "joint_energy")

    def __init__(self, solver):
        super().__init__("articulation", solver._layout.articulation_indices())
        obj = solver._objective
        self.energies = ((obj, "link_energy", None), (obj, "joint_energy", None))
        if solver._floating.count:
            # Root drive and wrench energy, only with floating roots (fixed-base sums keep their terms).
            self.energies += ((solver._floating, "energy", None),)
            self.energy_fields = (*self.energy_fields, "energy")
        self.owners = (obj, solver._kinematics, solver._joint_terms, solver._floating)

    def begin_step(self, solver, state_in):
        k, obj, device = solver._kinematics, solver._objective, solver.model.device
        obj.begin(k.gather_q(state_in), roots=k.state_roots(state_in))
        wp.copy(obj.vn, k.gather_qd(state_in))
        history = getattr(state_in, solver._states.namespace)
        dt = solver._problem.dt
        wp.launch(
            _predict,
            k.bodies,
            [
                obj.tn,
                obj.rn,
                history.link_v_com,
                history.link_omega,
                history.link_vsym,
                dt,
                obj.predicted_t,
                obj.predicted_r,
                obj.step_t,
                obj.step_r,
            ],
            device=device,
        )
        wp.utils.array_cast(solver._joint_terms.target_q, obj.qt)
        wp.utils.array_cast(solver._joint_terms.target_qd, obj.vt)
        accepted = solver._accepted
        wp.launch(
            kernels._coordinate_predictor,
            k.count,
            [
                obj.qn,
                obj.vn,
                dt,
                k.coord_map,
                k.dof_map,
                accepted.joint_q,
                accepted.joint_qd,
                solver._joint_step(accepted),
            ],
            device=device,
        )
        # Drive prediction writes scalar coordinates only (coords >= 0); BALL rotations and mimic followers are
        # advanced from the predicted leaders below.
        if solver._options.joint_initial_guess in ("implicit_drive", "contact_balanced_drive"):
            wp.launch(
                kernels._drive_predictor,
                k.count,
                [
                    obj.qn,
                    obj.vn,
                    dt,
                    k.coord_map,
                    k.dof_map,
                    accepted.joint_q,
                    accepted.joint_qd,
                    solver._joint_step(accepted),
                    obj.params,
                    obj.qt,
                    obj.vt,
                    obj.damping,
                    obj.armature,
                    obj.joint_force,
                    obj.force,
                    k.mass,
                    k.second,
                    k.rotations,
                    k.jt,
                    k.jw,
                    k.jac_offsets,
                    k.body_dof_starts,
                    k.dof_body_starts,
                    k.dof_body_ends,
                    history.contact_joint_force,
                    history.force_valid,
                    int(solver._options.joint_initial_guess == "contact_balanced_drive"),
                ],
                device=device,
            )
        if k.relative_rotation_count:
            self._advance_relative_pose(solver, accepted, accepted, solver._delta, predict=True)
        if solver._mimic is not None:
            solver._mimic.expand(accepted, solver._joint_step(accepted))
        solver._floating.begin_step(state_in, accepted, solver._root_steps(accepted), obj, dt)
        solver._floating.begin_drive()

    def candidate(self, solver, accepted, trial, direction, alpha, dt):
        k = solver._kinematics
        wp.launch(
            kernels._coordinate_trial,
            k.count,
            [
                solver._joint_step(accepted),
                direction,
                solver._linear.q_rows,
                solver._problem.alpha,
                solver._objective.qn,
                solver._problem.dt,
                k.coord_map,
                k.dof_map,
                trial.joint_q,
                trial.joint_qd,
                solver._joint_step(trial),
            ],
            device=solver.model.device,
        )
        if k.relative_rotation_count:
            self._advance_relative_pose(solver, accepted, trial, direction, predict=False)
        if solver._mimic is not None:
            solver._mimic.expand(trial, solver._joint_step(trial))
        solver._floating.trial(
            solver._root_steps(accepted), trial, solver._root_steps(trial), direction, solver._problem.alpha
        )

    def _advance_relative_pose(self, solver, accepted, trial, direction, *, predict):
        k, obj = solver._kinematics, solver._objective
        wp.launch(
            ball.advance,
            k.relative_rotation_count,
            [
                k.relative_rotations,
                obj.qn,
                obj.vn,
                solver._joint_step(accepted),
                solver._linear.q_rows,
                direction,
                solver._problem.alpha,
                solver._problem.dt,
                predict,
                trial.joint_q,
                trial.joint_qd,
                solver._joint_step(trial),
            ],
            device=k.device,
        )

        k.internal_free_translation(obj.qn, solver._joint_step(trial), trial.joint_q, recover=False)

    def evaluate(self, solver, state, dt, residual, *, build_tangent):
        k, obj = solver._kinematics, solver._objective
        step = solver._joint_step(state)
        obj.evaluate(
            k.gather_q(state),
            dt,
            build_tangent=build_tangent,
            step=step,
            dt_buffer=solver._problem.dt,
            roots=k.state_roots(state),
            root_steps=solver._root_steps(state) if k.floating_count else None,
        )
        if k.floating_count:
            solver._floating.drive_terms(solver._root_steps(state), obj, solver._problem.dt, build_tangent)
        wp.launch(
            _scatter_rows,
            k.count,
            [obj.residual, solver._linear.q_rows, residual],
            device=solver.model.device,
        )

    def magnitude(self, solver, out):
        obj = solver._objective
        wp.launch(
            _add_rows,
            obj.absolute.size,
            [obj.absolute, solver._linear.q_rows, out],
            device=solver.model.device,
        )

    def coordinates(self, solver, state, out):
        k = solver._kinematics
        q = solver._joint_step(state)
        wp.launch(_write_absolute, k.count, [q, solver._linear.q_rows, out], device=solver.model.device)
        solver._floating.coordinates(solver._root_steps(state), out)

    def assemble(self, solver, assembly, dt):
        wp.launch(
            kernels._scatter,
            solver._objective.tangent.size,
            [
                solver._objective.tangent.flatten(),
                assembly.aq_actor_dense.flatten(),
                assembly.global_scalar_triplets.values,
                solver._linear.q_pair_rows,
                solver._linear.q_pair_columns,
                solver._diagonal,
            ],
            device=solver.model.device,
        )

    def difference(self, solver, accepted, trial, out):
        wp.launch(
            _joint_difference,
            len(self.rows),
            [solver._joint_step(accepted), solver._joint_step(trial), solver._linear.q_rows, out],
            device=solver.model.device,
        )
        k = solver._kinematics
        if k.relative_rotation_count:
            wp.launch(
                ball.trial_difference,
                k.relative_rotation_count,
                [
                    k.relative_rotations,
                    solver._linear.q_rows,
                    solver._joint_step(accepted),
                    solver._joint_step(trial),
                    out,
                ],
                device=k.device,
            )
        solver._floating.difference(solver._root_steps(accepted), solver._root_steps(trial), out)

    def domain(self, solver, accepted, candidate, flags):
        k, obj = solver._kinematics, solver._objective
        if k.d6_joints.size:
            wp.launch(
                _d6_domain,
                k.d6_joints.size,
                [
                    k.d6_joints,
                    k.starts,
                    k.angular_start,
                    solver._joint_step(candidate),
                    obj.axes_n,
                    k.world_axes,
                    k.dtype(np.pi / 2),
                    k.dtype(D6_AXIS_TOL),
                    flags,
                ],
                device=k.device,
            )
        wp.launch(
            _articulation_domain,
            max(k.count, k.bodies),
            [
                k.gather_q(candidate),
                obj.qn,
                k.dof_joint,
                k.types,
                k.rotations,
                obj.rn,
                k.starts,
                solver._joint_step(candidate),
                solver._dtype(np.pi / 2),
                flags,
            ],
            device=solver.model.device,
        )

    def publish(self, solver, state):
        k, obj, device = solver._kinematics, solver._objective, solver.model.device
        final = getattr(state, solver._states.namespace)
        dt = solver._problem.dt
        q = k.gather_q(state)
        root_steps = solver._root_steps(state) if k.floating_count else None
        k.evaluate_step(q, solver._joint_step(state), obj.rn, obj.axes_n, root_steps)
        wp.launch(
            _recover_step,
            k.bodies,
            [k.com_steps, k.rotation_steps, dt, final.link_v_com, final.link_omega, final.link_vsym],
            device=device,
        )
        wp.launch(
            _recover_step,
            k.joints,
            [
                k.joint_translation_steps,
                k.joint_rotation_steps,
                dt,
                final.joint_v,
                final.joint_omega,
                final.joint_vsym,
            ],
            device=device,
        )
        # Publish FREE joint rates from the recovered world link motion before deriving body twists.
        solver._floating.publish(state)
        k.evaluate(q, state=state, roots=k.state_roots(state), recovered_rates=(final.link_v_com, final.link_omega))


class RigidProducer(_Producer):
    """Every FREE rigid actor: three COM and three rotation rows each."""

    begin_rank = 2
    energy_fields = ("energy",)

    def __init__(self, solver):
        super().__init__("rigid", solver._rigid.rows_numpy.ravel())
        self.energies = ((solver._rigid, "energy", None),)
        self.owners = (solver._rigid,)

    def begin_step(self, solver, state_in):
        solver._rigid.predict_pose(
            state_in, solver._accepted, solver._rigid_steps(solver._accepted), solver._dt, dt_buffer=solver._problem.dt
        )

    def candidate(self, solver, accepted, trial, direction, alpha, dt):
        solver._rigid.trial(
            solver._rigid_steps(accepted),
            trial,
            solver._rigid_steps(trial),
            direction,
            alpha,
            alpha_buffer=solver._problem.alpha,
        )

    def evaluate(self, solver, state, dt, residual, *, build_tangent):
        rigid = solver._rigid
        rigid.evaluate(state, solver._rigid_steps(state), dt, build_tangent, dt_buffer=solver._problem.dt)
        wp.launch(
            _scatter_residual, (rigid.count, 6), [rigid.rows, rigid.residual, residual], device=solver.model.device
        )

    def magnitude(self, solver, out):
        rigid = solver._rigid
        if rigid.count:
            wp.launch(
                _scatter_residual, (rigid.count, 6), [rigid.rows, rigid.absolute, out], device=solver.model.device
            )

    def coordinates(self, solver, state, out):
        rigid = solver._rigid
        if rigid.count:
            steps = solver._rigid_steps(state)
            wp.launch(_pose_coordinates, (rigid.count, 6), [*steps, rigid.rows, out], device=solver.model.device)

    def assemble(self, solver, assembly, dt):
        rigid = solver._rigid
        wp.launch(
            _scatter_tangent,
            (rigid.count, 6, 6),
            [
                rigid.tangent,
                rigid.rows,
                rigid.diagonal,
                solver._rigid_triplet_offset,
                assembly.global_scalar_triplets.values,
                solver._diagonal,
            ],
            device=solver.model.device,
        )

    def difference(self, solver, accepted, trial, out):
        wp.launch(
            _pose_difference,
            solver._rigid.count,
            [*solver._rigid_steps(accepted), *solver._rigid_steps(trial), solver._rigid.rows, out],
            device=solver.model.device,
        )

    def domain(self, solver, accepted, candidate, flags):
        rigid = solver._rigid
        wp.launch(
            _matrices,
            rigid.count,
            [candidate._monolithic_coupled.rigid_rotation, rigid.rotations],
            device=solver.model.device,
        )
        wp.launch(_rotation_domain, rigid.count, [rigid.rotations, rigid.rn, flags], device=solver.model.device)

    def publish(self, solver, state):
        solver._rigid.recover(state, solver._rigid_steps(state), solver._dt, dt_buffer=solver._problem.dt)


class TetProducer(_Producer):
    """Dynamic tet particles with inertia, elasticity and frozen external forces."""

    energy_fields = ("parts",)

    def __init__(self, solver):
        super().__init__("tet", solver._layout.indices("tet"))
        self.seed_policy = solver._options.tet_initial_guess
        self.rejected_seeds = (
            wp.zeros(1, dtype=int, device=solver.model.device) if self.seed_policy == "feasible_velocity" else None
        )
        self.energies = ((solver._tet, "parts", None),)
        message = "Invalid tet candidate"
        if getattr(solver._tet, "tet_min_det_f", None) is not None:

            def message(solver, flags):
                # Several tets: on TET_INVERSION (flag 1) only, name each tet below the guard with its min det F
                # (one read, failure path only). Nonfinite inputs (2) and moved fixed nodes (3) take precedence in
                # the flag and get no det F attribution. The solver is an argument: a closure over it would hold
                # the solver in a reference cycle through its problem's check bindings.
                code = flags.numpy().tolist()
                if code != [1]:
                    return f"Invalid tet candidate: {code}"
                values = tuple(float(value) for value in solver._tet.tet_min_det_f.numpy())
                solver._variational["per_tet_min_det_f"] = values
                below = [f"tet {k} (min det F {value:.6g})" for k, value in enumerate(values) if value < solver._guard]
                return (
                    f"Invalid tet candidate: {code}; det F below the guard {solver._guard:g} in "
                    f"{', '.join(below) if below else 'no tet'}; min det F per tet {list(values)}"
                )

        self.checks = ((solver._tet, "flags", {1: solver.Status.TET_INVERSION}, message),)
        self.assembly_checks = (
            (
                solver._tet_assembly,
                "failure_flags",
                {None: solver.Status.TET_PROJECTION_FAILURE},
                "Invalid tet tangent",
            ),
        )
        self.owners = (solver._tet, solver._tet.physics, solver._tet_assembly)
        self.attachment = attachment = solver._attachment
        if attachment is not None:
            # Bonded vertices start from their links' predicted poses.
            self.begin_rank = 3
            self.energies += ((solver._tet, "bonded_energy", None),)
            self.energy_fields = (*self.energy_fields, "bonded_energy")
            self.owners += (attachment, attachment.wrenches, attachment.stiffness)
            if attachment.volume is not None:
                self.owners += (attachment.volume, attachment.volume.sums)
        if solver._tet.volume is not None:
            self.owners += (solver._tet.volume, solver._tet_assembly.volume_operator)

    def begin_step(self, solver, state_in):
        accepted = solver._accepted
        if self.seed_policy == "previous_position":
            wp.copy(accepted.particle_q, state_in.particle_q)
            accepted.particle_qd.zero_()
            solver._displacement(accepted).zero_()
            wp.launch(
                kernels.place_prescribed,
                solver.model.particle_count,
                [
                    state_in.particle_q,
                    solver._particle_target_x,
                    solver._tet_prescribed,
                    solver._problem.dt,
                    accepted.particle_q,
                    accepted.particle_qd,
                    solver._displacement(accepted),
                ],
                device=solver.model.device,
            )
            if self.attachment is not None:
                self.attachment.predict(solver, accepted, relative=False)
            return
        wp.launch(
            kernels.particle_predict,
            solver.model.particle_count,
            [
                state_in.particle_q,
                state_in.particle_qd,
                solver._tet.mapping,
                solver._problem.dt,
                solver._particle_target_x,
                solver._tet_prescribed,
                accepted.particle_q,
                accepted.particle_qd,
                solver._displacement(accepted),
            ],
            device=solver.model.device,
        )

        if self.attachment is not None:
            self.attachment.predict(solver, accepted, relative=True, rejected=self.rejected_seeds)
        elif self.rejected_seeds is not None:
            self.rejected_seeds.zero_()
            dx = solver._displacement(accepted)
            model = solver.model
            wp.launch(
                _reject_tet_seeds,
                model.tet_count,
                [
                    state_in.particle_q,
                    dx,
                    model.tet_indices,
                    model.tet_poses,
                    solver._dtype(solver._guard),
                    solver._tet_prescribed,
                    self.rejected_seeds,
                ],
                device=model.device,
            )
            wp.launch(
                _limit_tet_seed,
                model.particle_count,
                [
                    state_in.particle_q,
                    dx,
                    accepted.particle_q,
                    accepted.particle_qd,
                    solver._tet_prescribed,
                    self.rejected_seeds,
                ],
                device=model.device,
            )

    def candidate(self, solver, accepted, trial, direction, alpha, dt):
        wp.launch(
            kernels.particle_trial,
            solver.model.particle_count,
            [
                solver._displacement(accepted),
                solver._original.particle_q,
                solver._tet.mapping,
                direction,
                solver._layout.x_scalar_offset,
                solver._problem.alpha,
                solver._problem.dt,
                solver._particle_target_x,
                solver._tet_prescribed,
                trial.particle_q,
                trial.particle_qd,
                solver._displacement(trial),
            ],
            device=solver.model.device,
        )

    def evaluate(self, solver, state, dt, residual, *, build_tangent):
        tet = solver._tet
        tet.evaluate(
            state.particle_q,
            solver._original.particle_q,
            solver._original.particle_qd,
            solver._frozen_force,
            solver._frozen_gravity,
            dt=dt,
            min_det_f_guard=solver._guard,
            displacement=solver._displacement(state),
            dt_buffer=solver._problem.dt,
            fixed_target=solver._particle_target_x,
        )
        wp.launch(
            _scatter_values,
            3 * tet.ids.size,
            [scalar_view(tet.residual), solver._layout.x_scalar_offset, residual],
            device=solver.model.device,
        )
        if self.attachment is not None:
            # The articulation has written its rows and link poses for this state.
            self.attachment.evaluate(solver, residual)

    def magnitude(self, solver, out):
        absolute = scalar_view(solver._tet.absolute)
        wp.launch(
            _add_offset, absolute.size, [absolute, solver._layout.x_scalar_offset, out], device=solver.model.device
        )
        if self.attachment is not None:
            self.attachment.magnitude(solver, out)

    def coordinates(self, solver, state, out):
        # Tet terms read the exact step displacement, so its rounding, not that
        # of the absolute position, bounds how closely a row can be resolved.
        ids = solver._tet.ids
        x = solver._displacement(state)
        wp.launch(
            _particle_coordinates,
            3 * ids.size,
            [x, ids, solver._layout.x_scalar_offset, out],
            device=solver.model.device,
        )

    def assemble(self, solver, assembly, dt):
        offset = solver._objective.tangent.size
        scatter = TetScatterBuffers(
            assembly.ax_internal_triplets.values,
            assembly.global_scalar_triplets.values[offset : offset + 9 * assembly.ax_internal_triplets.capacity],
        )
        assemble_tet_residual_tangent(
            solver.model,
            candidate_particle_q=solver._current_state.particle_q,
            particle_q_n=solver._original.particle_q,
            particle_qd_n=solver._original.particle_qd,
            frozen_particle_f=solver._frozen_force,
            fixed_target=solver._particle_target_x,
            dynamic_particle_ids=solver._tet.ids,
            particle_to_dynamic=solver._tet.mapping,
            residual_x=solver._tet_assembly_residual,
            dt=float(dt),
            dt_buffer=solver._problem.dt,
            inv_dt_sq_buffer=solver._problem.inv_dt_sq,
            min_det_f_guard=solver._guard,
            workspace=solver._tet_assembly,
            scatter=scatter,
            frozen_gravity=solver._frozen_gravity,
            moving_particles=solver._tet.collect,
            project=solver._problem.projects_tets,
        )
        if self.attachment is not None:
            self.attachment.assemble(solver, assembly.global_scalar_triplets.values)

    def domain(self, solver, accepted, candidate, flags):
        """Tet evaluation already reports the candidate determinant guard."""

    def publish(self, solver, state):
        """Particle velocity is formed with its candidate displacement."""
        if self.attachment is not None:
            self.attachment.publish(solver, state)

    def difference(self, solver, accepted, trial, out):
        wp.launch(
            _particle_difference,
            len(self.rows),
            [
                solver._displacement(accepted),
                solver._displacement(trial),
                solver._tet.ids,
                solver._layout.x_scalar_offset,
                out,
            ],
            device=solver.model.device,
        )


class _MaterialProducer(_Producer):
    """One cloth or cable object expanded into a typed device execution plan."""

    scale_policy = "coordinate"

    def __init__(self, solver, kind, block):
        source = block.actor.source_index
        super().__init__(f"{kind}_{source}", solver._layout.indices(kind, source))
        # The object of this producer, and the storage its phases launch over.
        self.block = self.batch = block
        self.checks = ((block.objective, "flags", {}, f"Invalid {kind} geometry or projection"),)
        self.finite_values = ((block, "raw"),)
        self.owners = (block, block.objective)

    def assemble(self, solver, assembly, dt):
        self.batch.assemble(assembly, dt, dt_buffer=solver._problem.dt)

    def magnitude(self, solver, out):
        block = self.batch
        wp.launch(_add_rows, block.absolute.size, [block.absolute, block.rows, out], device=solver.model.device)

    def theta(self, solver, state):
        """Bind existing angle storage; cloth kernels have no angle rows to read."""
        return solver._theta_step(state)

    def coordinates(self, solver, state, out):
        # Shell and rod terms read the exact step increments, so their rounding,
        # not that of the absolute coordinates, bounds how closely a row can be
        # resolved.
        block = self.batch
        x = solver._displacement(state)
        wp.launch(
            _material_coordinates,
            block.rows.size,
            [x, block.ids, self.theta(solver, state), block.rows, out],
            device=solver.model.device,
        )

    def difference(self, solver, accepted, trial, out):
        block = self.batch
        wp.launch(
            _material_difference,
            block.rows.size,
            [
                solver._displacement(accepted),
                solver._displacement(trial),
                block.ids,
                self.theta(solver, accepted),
                self.theta(solver, trial),
                block.rows,
                out,
            ],
            device=solver.model.device,
        )

    def domain(self, solver, accepted, candidate, flags):
        self.batch.check_path(solver._original, solver._displacement(accepted), solver._displacement(candidate), flags)

    def publish(self, solver, state):
        """Candidate geometry already carries velocity and evaluated frame history."""


class ClothProducer(_MaterialProducer):
    """One cloth object: its rows, energies and geometry check. The batch evaluates all cloths together, so the first
    cloth's producer runs every phase for all of them."""

    energy_fields = ("energy", "external_energy")

    def __init__(self, solver, block):
        super().__init__(solver, "cloth", block)
        self.energies = ((block.objective, "energy", None), (block, "external_energy", None))
        if block.batch.objective.dissipation is not None:
            self.energy_fields = (*self.energy_fields, "dissipation")
            self.energies += ((block.objective, "dissipation", None),)
        self.launches = block.index == 0
        self.batch = batch = block.batch
        self.owners = (batch, batch.objective) if self.launches else ()
        self.finite_values = ((batch, "raw"),) if self.launches else ()

    def begin_step(self, solver, state_in):
        cloth, original, accepted = self.batch, solver._original, solver._accepted
        start, step = solver._displacement(original), solver._displacement(accepted)
        cloth.begin_step(original, solver._frozen_force)
        arguments = (start, original, accepted, step, solver._delta, solver._particle_target_x, 0.0, solver._dt)
        cloth.candidate(*arguments, predict=True, dt_buffer=solver._problem.dt)
        cloth.path_status.zero_()
        cloth.check_path(original, start, step, cloth.path_status)
        # An inertial guess is optional; the free vertices of a sheet it collapses start from x_n on device.
        cloth.candidate(*arguments, fallback=True, dt_buffer=solver._problem.dt)

    def candidate(self, solver, accepted, trial, direction, alpha, dt):
        self.batch.candidate(
            solver._displacement(accepted),
            solver._original,
            trial,
            solver._displacement(trial),
            direction,
            solver._particle_target_x,
            alpha,
            dt,
            dt_buffer=solver._problem.dt,
            alpha_buffer=solver._problem.alpha,
        )

    def evaluate(self, solver, state, dt, residual, *, build_tangent):
        self.batch.evaluate(
            solver._displacement(state),
            solver._frozen_gravity,
            dt,
            residual,
            build_tangent=build_tangent,
            # A trial needs its tangent only once it is accepted: a failed projection must not reject it.
            defer_tangent=solver._problem.evaluating_trial,
            dt_buffer=solver._problem.dt,
        )


class CableProducer(_MaterialProducer):
    """One cable object; theta rows use a fixed inverse-length scale."""

    energy_fields = ("stretch_energy", "bend_twist_energy", "external_energy")

    def __init__(self, solver, block):
        super().__init__(solver, "cable", block)
        obj = block.objective
        self.energies = (
            (obj, "stretch_energy", None),
            (obj, "bend_twist_energy", None),
            (block, "external_energy", None),
        )

    def begin_step(self, solver, state_in):
        self.block.begin_step(solver._original, solver._frozen_force)
        self.block.candidate(
            self.steps(solver, solver._original),
            solver._original,
            solver._accepted,
            self.steps(solver, solver._accepted),
            solver._delta,
            solver._particle_target_x,
            solver._cable_target_theta,
            0.0,
            solver._dt,
            predict=True,
            dt_buffer=solver._problem.dt,
        )

    def candidate(self, solver, accepted, trial, direction, alpha, dt):
        self.block.candidate(
            self.steps(solver, accepted),
            solver._original,
            trial,
            self.steps(solver, trial),
            direction,
            solver._particle_target_x,
            solver._cable_target_theta,
            alpha,
            dt,
            dt_buffer=solver._problem.dt,
            alpha_buffer=solver._problem.alpha,
        )

    def evaluate(self, solver, state, dt, residual, *, build_tangent):
        self.block.evaluate(
            state,
            solver._displacement(state),
            solver._theta_step(state),
            solver._original,
            solver._cable_torque,
            solver._frozen_gravity,
            dt,
            residual,
            build_tangent=build_tangent,
            dt_buffer=solver._problem.dt,
        )

    def scale(self, solver, diagonal, coordinate):
        rows = self.block.rows_host[3 * self.block.ids.size :]
        coordinate[rows[rows >= 0]] = 1 / float(self.block.reference["length_scale"])

    @staticmethod
    def steps(solver, state):
        return solver._displacement(state), solver._theta_step(state)

    def theta(self, solver, state):
        start = self.block.theta_offset
        theta = solver._theta_step(state)
        return theta[start : start + self.block.objective.lengths.size]


class ContactProducer(_Producer):
    """Spatial contact; it adds coupling terms to rows owned by other producers."""

    scale_policy = "none"
    interaction = True
    energy_fields = ("energy",)

    def __init__(self, solver):
        super().__init__("contact", np.empty(0, dtype=np.int32))
        self.contact = contact = solver._contact
        self.energies = ((contact, "energy", "absolute_energy"),)
        self.checks = ((contact, "flags", {}, _contact_geometry_message),)
        self.assembly_checks = (
            (
                contact,
                "flags",
                {ContactStatus.CAPACITY: solver.Status.CONTACT_OVERFLOW},
                "Invalid contact tangent or capacity",
            ),
        )
        surface = contact._batch.material_surface
        if surface is not None:
            self.checks += ((surface, "flags", {}, "Invalid cable contact frame"),)
        self._materials = tuple(solver._cloths + solver._cables)
        self._theta_start = 3 * solver.model.particle_count + 6 * solver.model.body_count
        self._reactions = _DeviceRecords(
            _reaction_type(solver._dtype),
            self._reaction_views(),
            [block.raw.size for block in self._materials],
            device=solver.model.device,
        )

    def _reaction_views(self):
        return [
            (block.ids, block.rows, block.raw, self._theta_start + int(block.reference.get("theta_offset", 0)))
            for block in self._materials
        ]

    def begin_step(self, solver, state_in):
        contact, k = solver._contact, solver._kinematics
        q = k.gather_q(state_in)
        roots = k.state_roots(state_in)
        k.evaluate(q, roots=roots)
        history = state_in._monolithic_coupled
        surface = contact._batch.material_surface
        if surface is not None:
            surface.update(state_in, solver._displacement(solver._original), begin=True)
        contact.begin_step(
            state_in.particle_q,
            k.poses,
            k.com,
            k.jt,
            k.jw,
            rigid_com=history.rigid_com,
            rigid_rotation=history.rigid_rotation,
            **({"kinematics": k, "q0": q, "roots0": roots} if solver._contact_spatial else {}),
        )

    def evaluate(self, solver, state, dt, residual, *, build_tangent):
        contact, _k = solver._contact, solver._kinematics
        reference_mode = solver._contact_spatial and contact._reference_mode
        surface = contact._batch.material_surface
        if surface is not None:
            try:
                surface.evaluate(state, solver._displacement(state))
            except ValueError as error:
                raise _StepFailure(solver.Status.NONFINITE, str(error)) from error
        evaluate = contact.evaluate
        if solver._contact_spatial and contact._trial_buffers is not None and not reference_mode:
            evaluate = partial(contact.evaluate_newton, state, not build_tangent)
        # A trial's friction tangent compares its slips with the current iterate's, an iterate's with the previous.
        contact.evaluating_trial(not build_tangent)
        arguments, options = self._contact_state(solver, state)
        evaluate(*arguments, dt=dt, **options)
        if not reference_mode:
            contact.evaluation_diagnostics(solver._checks, partial(self._record, solver))

        # The reference mode reads the residual rows, whatever the pool sums.
        react = bool(self._materials) and (reference_mode or not contact.pool.lazy_force)
        buffers = [contact.residual, residual]
        if react:
            forces = contact.residual if reference_mode else contact.pool.force.result
            reactions = self._reactions.bind(self._reaction_views())
            buffers.extend((forces, *self._reactions.buffers()))

        def accumulate():
            wp.launch(_add_values, residual.size, [contact.residual, residual], device=solver.model.device)
            # Include fixed-point reactions as well as free-row contact residuals.
            if react:
                wp.launch(
                    _contact_reaction,
                    self._reactions.jobs.size,
                    [reactions, self._reactions.jobs, contact.residual, forces, reference_mode],
                    device=solver.model.device,
                )

        # This adds to the freshly overwritten owner residuals exactly once.
        solver._graphs.run("problem_interaction_rows", (reference_mode, react), buffers, accumulate, warmup=False)

    @staticmethod
    def _contact_state(solver, state):
        k, history = solver._kinematics, state._monolithic_coupled
        options = {
            "rigid_com": history.rigid_com,
            "rigid_rotation": history.rigid_rotation,
            "steps": solver._contact_steps(state),
        }
        return (state.particle_q, k.poses, k.com, k.jt, k.jw), options

    @staticmethod
    def _record(solver, diagnostics):
        solver._variational["contact_pool"] = diagnostics
        if solver._cloth_contact is not None:
            # A later evaluation replaces contact_pool. Retain rejected trial counts too.
            counts = solver._variational.setdefault(
                "shape_contact_counts", {"evaluations": 0, "dropped": 0, "peak_requested": 0}
            )
            counts["evaluations"] += 1
            counts["dropped"] += diagnostics["dropped"]
            counts["peak_requested"] = max(counts["peak_requested"], diagnostics["requested"])
        if diagnostics["tainted"]:
            raise _StepFailure(solver.Status.CONTACT_OVERFLOW, "Incomplete contact evaluation")

    def match(self, solver, state, dt):
        """Compare the refreshed candidates' contacts at ``state`` with the last evaluation's (``_TrialReuse``)."""
        self.contact.evaluating_trial(False)
        arguments, options = self._contact_state(solver, state)
        self.contact.match(*arguments, dt=dt, **options)

    def reuse(self, solver):
        """Count and record the last evaluation as that of the refreshed candidates."""
        self._record(solver, self.contact.reuse())

    def candidate(self, solver, accepted, trial, direction, alpha, dt):
        """Contact uses the candidate geometry supplied by its state owners."""

    def accept(self, solver):
        solver._contact.accept_iterate()

    def difference(self, solver, accepted, trial, out):
        """Contact owns no tangent rows."""

    def domain(self, solver, accepted, candidate, flags):
        """Contact evaluation already reports its geometry and capacity guards."""

    def magnitude(self, solver, out):
        # Every policy: per row the records' max(|r|, first-order magnitude), summed before the samples cancel. A row
        # the samples balance (the twist about a contact normal) otherwise held only its near-zero total.
        pool = solver._contact.pool
        wp.launch(_add_absolute, pool.magnitude.size, [pool.magnitude, out], device=solver.model.device)
        # A contact's gap reads its local point, the step-start point plus the
        # slip, whose rounding grows with its length. That length rounds the
        # gap factor's entries only: friction reads the step-start load and the
        # slip, a step increment, as every other term of the row does.
        wp.launch(
            _add_absolute, pool.rounding_magnitude.size, [pool.rounding_magnitude, out], device=solver.model.device
        )

    def graph_buffers(self, solver):
        return solver._contact.buffers()

    def assemble(self, solver, assembly, dt):
        solver._contact.assemble_tangent(assembly)

    def publish(self, solver, state):
        def pairs(published):
            solver._variational["actor_contact_pairs"] = published

        pool = solver._contact.pool
        if pool.lazy_force:
            force = pool.force
            _judge_deferred(solver, force.flags, "Invalid contact force sums")
            self._add_reactions(solver, force.result)
        # The pair wrenches are read with the publication's checks and recorded when they are judged.
        solver._contact.publish(state, solver._checks, pairs)
        # The friction slip history belongs to this step's iterates: an evaluation after the step (an oracle, a
        # diagnostic) takes the tangent of its state alone.
        solver._contact.reset_step_history()


class _ClothContactProducer(_Producer):
    """Add weighted shell interactions to the existing shared nonlinear rows."""

    interaction = True
    scale_policy = "none"
    energy_fields = ("energy",)

    def __init__(self, solver):
        super().__init__("cloth_contact", np.empty(0, dtype=np.int32))
        self.contact = contact = solver._cloth_contact
        self.energies = ((contact, "energy", "absolute_energy"),)
        self.checks = ((contact, "flags", {}, "Invalid cloth contact geometry"),)
        if not contact.pool.lazy_force:
            self.checks += ((contact, "summary_flags", {}, "Invalid cloth contact diagnostics"),)
        self.assembly_checks = ((contact.pool.records, "flags", {}, "Invalid cloth contact assembly"),)
        self._materials = tuple(solver._cloths)
        self._reactions = _DeviceRecords(
            _reaction_type(solver._dtype),
            self._reaction_views(),
            [block.raw.size for block in self._materials],
            device=solver.model.device,
        )

    def _reaction_views(self):
        return [(block.ids, block.rows, block.raw, 0) for block in self._materials]

    def begin_step(self, solver, state_in):
        self.contact.begin_step(state_in)

    def evaluate(self, solver, state, dt, residual, *, build_tangent):
        contact = self.contact
        # Present once cloth contact was evaluated, also when another pool's judge fails the step first.
        solver._variational.setdefault("cloth_contact_counts", {"evaluations": 0, "dropped": 0, "overflow": 0})
        contact.evaluate(solver._displacement(state), dt, build_tangent)
        _judge_pool(
            solver,
            contact.pool,
            "Incomplete cloth contact evaluation",
            "Invalid cloth contact records",
            # Every evaluation counts, rejected trials included, before the judge may fail the step.
            tally=partial(self._tally, solver),
        )
        wp.launch(_add_values, residual.size, [contact.pool.residual.result, residual], device=solver.model.device)
        if not contact.pool.lazy_force:
            self._add_reactions(solver, contact.pool.force.result)

    @staticmethod
    def _tally(solver, overflow, dropped):
        counts = solver._variational["cloth_contact_counts"]
        counts["evaluations"] += 1
        counts["dropped"] += dropped
        counts["overflow"] += overflow

    def match(self, solver, state, dt):
        """Compare the refreshed pairs' contacts at ``state`` with the last evaluation's (``_TrialReuse``)."""
        self.contact.match(solver._displacement(state), dt)

    def reuse(self, solver):
        """Count and record the last evaluation as that of the refreshed pairs."""
        self.contact.reuse()
        self._tally(solver, 0, 0)

    def candidate(self, solver, accepted, trial, direction, alpha, dt):
        """Read the trial positions supplied by cloth owners."""

    def accept(self, solver):
        self.contact.accept_iterate()

    def difference(self, solver, accepted, trial, out):
        """Own no independent rows."""

    def domain(self, solver, accepted, candidate, flags):
        """Use discrete contact; continuous triangle paths are not guarded."""

    def magnitude(self, solver, out):
        # The pool's contributions, then its gap entries at the contacts' rounding lengths.
        pool = self.contact.pool
        for values in (pool.magnitude, pool.rounding_magnitude):
            wp.launch(_add_absolute, values.size, [values, out], device=solver.model.device)

    def graph_buffers(self, solver):
        pool = self.contact.pool
        return (pool.magnitude, pool.rounding_magnitude)

    def assemble(self, solver, assembly, dt):
        self.contact.assemble(assembly)

    def publish(self, solver, state):
        contact, history = self.contact, state._monolithic_coupled
        if contact.assembled_generation != contact.evaluation_generation:
            raise ValueError("Cloth forces require the final assembled evaluation")
        if contact.pool.lazy_force:
            force = contact.pool.force
            _judge_deferred(solver, force.flags, "Invalid cloth contact records")
            _judge_deferred(solver, contact.summary_flags, "Invalid cloth contact diagnostics")
            self._add_reactions(solver, force.result)
        wp.copy(scalar_view(history.cloth_contact_particle_force), contact.pool.force.result)
        wp.copy(history.cloth_contact_summary, contact.summary)
        wp.launch(
            _add_values,
            contact.pool.force.result.size,
            [contact.pool.force.result, scalar_view(history.contact_particle_force)],
            device=solver.model.device,
        )
        # The friction iterate history belongs to this step (as for shape contact).
        contact.reset_step_history()


class _CableContactProducer(_Producer):
    """Add cable self and inter-cable contact to the rows of the cable positions it touches."""

    interaction = True
    scale_policy = "none"
    energy_fields = ("energy",)

    def __init__(self, solver):
        super().__init__("cable_contact", np.empty(0, dtype=np.int32))
        self.contact = contact = solver._cable_contact
        self.energies = ((contact, "energy", "absolute_energy"),)
        self.checks = (
            (contact, "flags", {}, "Invalid cable contact geometry"),
            (contact, "summary_flags", {}, "Invalid cable contact diagnostics"),
        )
        self.assembly_checks = ((contact.pool.records, "flags", {}, "Invalid cable contact assembly"),)
        self._materials = tuple(solver._cables)
        # Contact acts on centerline positions only: reactions fill the position rows of ``raw``.
        self._reactions = _DeviceRecords(
            _reaction_type(solver._dtype),
            self._reaction_views(),
            [3 * len(block.ids) for block in self._materials],
            device=solver.model.device,
        )

    def _reaction_views(self):
        return [(block.ids, block.rows, block.raw, 0) for block in self._materials]

    def begin_step(self, solver, state_in):
        self.contact.begin_step(state_in)

    def evaluate(self, solver, state, dt, residual, *, build_tangent):
        contact = self.contact
        contact.evaluate(solver._displacement(state), dt, build_tangent)
        _judge_pool(solver, contact.pool, "Incomplete cable contact evaluation", "Invalid cable contact records")
        wp.launch(_add_values, residual.size, [contact.pool.residual.result, residual], device=solver.model.device)
        self._add_reactions(solver, contact.pool.force.result)

    def candidate(self, solver, accepted, trial, direction, alpha, dt):
        """Read the trial positions supplied by the cable owners."""

    def accept(self, solver):
        self.contact.accept_iterate()

    def difference(self, solver, accepted, trial, out):
        """Own no independent rows."""

    def domain(self, solver, accepted, candidate, flags):
        """Use discrete contact; continuous crossing paths are not guarded."""

    def magnitude(self, solver, out):
        # The pool's contributions, then its gap entries at the contacts' rounding lengths.
        pool = self.contact.pool
        for values in (pool.magnitude, pool.rounding_magnitude):
            wp.launch(_add_absolute, values.size, [values, out], device=solver.model.device)

    def graph_buffers(self, solver):
        pool = self.contact.pool
        return (pool.magnitude, pool.rounding_magnitude)

    def assemble(self, solver, assembly, dt):
        self.contact.assemble(assembly)

    def publish(self, solver, state):
        contact, history = self.contact, state._monolithic_coupled
        if contact.assembled_generation != contact.evaluation_generation:
            raise ValueError("Cable contact forces require the final assembled evaluation")
        wp.copy(scalar_view(history.cable_contact_particle_force), contact.pool.force.result)
        wp.copy(history.cable_contact_summary, contact.summary)
        wp.launch(
            _add_values,
            contact.pool.force.result.size,
            [contact.pool.force.result, scalar_view(history.contact_particle_force)],
            device=solver.model.device,
        )


class _AngularFrictionProducer(_Producer):
    """Add torsional and rolling friction of rigid and link pairs to the rows of the bodies it touches.

    The step-start pair load and normal are frozen after the shape contact's own ``begin_step``; each evaluation
    reads the relative rotation from the rotation steps the contact receives. ``publish`` adds the pair torques to
    the published contact body and joint forces, which the shape contact wrote first.
    """

    interaction = True
    scale_policy = "none"
    energy_fields = ("energy",)

    def __init__(self, solver):
        super().__init__("angular_friction", np.empty(0, dtype=np.int32))
        self.friction = friction = solver._angular
        self.energies = ((friction, "energy", "absolute_energy"),)
        self.checks = (
            (friction, "start_flags", {}, "Invalid angular friction step start"),
            (friction, "flags", {}, "Invalid angular friction rotation or law"),
        )
        self.assembly_checks = ((friction.pool.records, "flags", {}, "Invalid angular friction assembly"),)

    def begin_step(self, solver, state_in):
        self.friction.begin_step()

    def evaluate(self, solver, state, dt, residual, *, build_tangent):
        friction, k = self.friction, solver._kinematics
        steps = solver._contact_steps(state)
        friction.evaluate(k.jw, steps[2], steps[4], dt, build_tangent=build_tangent)
        # The pool holds every pair (capacity = pair count), so overflow and dropped records cannot occur today;
        # they still fail the step rather than drop a pair's torque silently.
        _judge_pool(solver, friction.pool, "Incomplete angular friction evaluation", "Invalid angular friction records")
        wp.launch(_add_values, residual.size, [friction.pool.residual.result, residual], device=solver.model.device)

    def candidate(self, solver, accepted, trial, direction, alpha, dt):
        """Read the trial rotations supplied by the body owners."""

    def accept(self, solver):
        self.friction.accept_iterate()

    def difference(self, solver, accepted, trial, out):
        """Own no independent rows."""

    def domain(self, solver, accepted, candidate, flags):
        """The body owners guard the rotation domain."""

    def magnitude(self, solver, out):
        # The pool's contributions, then every factor's entries at the pairs' rounding lengths.
        pool = self.friction.pool
        for values in (pool.magnitude, pool.rounding_magnitude):
            wp.launch(_add_absolute, values.size, [values, out], device=solver.model.device)

    def graph_buffers(self, solver):
        pool = self.friction.pool
        return (pool.magnitude, pool.rounding_magnitude)

    def assemble(self, solver, assembly, dt):
        self.friction.assemble(assembly)

    def publish(self, solver, state):
        self.friction.publish(state._monolithic_coupled, solver._contact._model_rows)


class _TetContactProducer(_Producer):
    """Add contact between different tet bodies to the rows of the tet particles it touches.

    Tet particles have no material reaction blocks, so the contact adds its residual only. ``publish`` copies the
    final assembled evaluation's particle forces and diagnostics summary into the state (``tet_contact_*``) and adds
    the forces to ``contact_particle_force``.
    """

    interaction = True
    scale_policy = "none"
    energy_fields = ("energy",)

    def __init__(self, solver):
        super().__init__("tet_contact", np.empty(0, dtype=np.int32))
        self.contact = contact = solver._tet_contact
        self.energies = ((contact, "energy", "absolute_energy"),)
        self.checks = (
            (contact, "flags", {}, "Invalid tet contact geometry"),
            (contact, "summary_flags", {}, "Invalid tet contact diagnostics"),
        )
        self.assembly_checks = ((contact.pool.records, "flags", {}, "Invalid tet contact assembly"),)

    def begin_step(self, solver, state_in):
        self.contact.begin_step(state_in)

    def evaluate(self, solver, state, dt, residual, *, build_tangent):
        contact = self.contact
        contact.evaluate(solver._displacement(state), dt)
        _judge_pool(solver, contact.pool, contact.overflow_message, "Invalid tet contact records")
        wp.launch(_add_values, residual.size, [contact.pool.residual.result, residual], device=solver.model.device)

    def candidate(self, solver, accepted, trial, direction, alpha, dt):
        """Read the trial positions supplied by the tet owner."""

    def difference(self, solver, accepted, trial, out):
        """Own no independent rows."""

    def domain(self, solver, accepted, candidate, flags):
        """Use discrete contact; continuous crossing paths are not guarded."""

    def magnitude(self, solver, out):
        # The pool's contributions, then its gap entries at the contacts' rounding lengths.
        pool = self.contact.pool
        for values in (pool.magnitude, pool.rounding_magnitude):
            wp.launch(_add_absolute, values.size, [values, out], device=solver.model.device)

    def graph_buffers(self, solver):
        pool = self.contact.pool
        return (pool.magnitude, pool.rounding_magnitude)

    def assemble(self, solver, assembly, dt):
        self.contact.assemble(assembly)

    def publish(self, solver, state):
        contact, history = self.contact, state._monolithic_coupled
        if contact.assembled_generation != contact.evaluation_generation:
            raise ValueError("Tet contact forces require the final assembled evaluation")
        contact.count_inside(state.particle_q)
        wp.copy(scalar_view(history.tet_contact_particle_force), contact.pool.force.result)
        wp.copy(history.tet_contact_summary, contact.summary)
        wp.launch(
            _add_values,
            contact.pool.force.result.size,
            [contact.pool.force.result, scalar_view(history.contact_particle_force)],
            device=solver.model.device,
        )


def build_producers(solver):
    """Order producers as articulation, rigid, tet, cloth, cable, contact, cloth contact, cable contact, tet
    contact and angular friction."""
    layout = solver._layout
    producers = []
    if layout.q_dof_count:
        producers.append(ArticulationProducer(solver))
    if solver._rigid.count:
        producers.append(RigidProducer(solver))
    if solver._has_tet:
        producers.append(TetProducer(solver))
    producers.extend(ClothProducer(solver, block) for block in solver._cloths)
    producers.extend(CableProducer(solver, block) for block in solver._cables)
    # A contact-free scene keeps its empty contact producer, as it keeps an empty pool.
    producers.append(ContactProducer(solver))
    if solver._cloth_contact is not None:
        producers.append(_ClothContactProducer(solver))
    if solver._cable_contact is not None:
        producers.append(_CableContactProducer(solver))
    if solver._tet_contact is not None:
        producers.append(_TetContactProducer(solver))
    if solver._angular is not None:
        producers.append(_AngularFrictionProducer(solver))
    validate_row_partition([p for p in producers if len(p.rows)], layout.scalar_dof_count)
    return producers


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype, vector, matrix in ((wp.float32, wp.vec3f, wp.mat33f), (wp.float64, wp.vec3d, wp.mat33d)):
        scalars = wp.array[dtype]
        vectors = wp.array[vector]
        matrices = wp.array[matrix]
        material = _reaction_type(dtype)
        wp.overload(_scatter_values, {"values": scalars, "output": scalars})
        wp.overload(_scatter_rows, {"values": scalars, "output": scalars})
        wp.overload(_add_values, {"source": scalars, "target": scalars})
        wp.overload(_add_offset, {"values": scalars, "output": scalars})
        wp.overload(_add_absolute, {"values": scalars, "output": scalars})
        wp.overload(_add_rows, {"values": scalars, "output": scalars})
        wp.overload(_write_absolute, {"values": scalars, "output": scalars})
        wp.overload(_joint_difference, {"a": scalars, "b": scalars, "out": scalars})
        wp.overload(_particle_difference, {"a": vectors, "b": vectors, "out": scalars})
        wp.overload(
            _material_difference, {"a": vectors, "b": vectors, "theta_a": scalars, "theta_b": scalars, "out": scalars}
        )
        wp.overload(
            _articulation_domain,
            {"q": scalars, "qn": scalars, "rotations": matrices, "rn": matrices, "step": scalars, "half_pi": dtype},
        )
        wp.overload(_rotation_domain, {"rotations": matrices, "original": matrices})
        wp.overload(_d6_domain, {"step": scalars, "axes_n": vectors, "axes": vectors, "half_pi": dtype, "tol": dtype})
        wp.overload(_contact_reaction, {"materials": wp.array[material], "residual": scalars, "forces": scalars})
        wp.overload(_particle_coordinates, {"x": vectors, "output": scalars})
        wp.overload(_material_coordinates, {"x": vectors, "theta": scalars, "output": scalars})


_declare_overloads()
