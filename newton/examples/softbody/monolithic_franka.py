# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental fully dynamic Franka / P3 cube grasp support for the checkout example."""

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import warp as wp
from newton.solvers.experimental.monolithic import SolverMonolithic, build_smooth_sdf

import newton
import newton.ik as ik
from newton.examples.softbody.monolithic_paper_box import THICKNESS, add_paper_box
from newton.examples.softbody.monolithic_soft_cube import load_cube

REPO = Path(__file__).resolve().parents[3]
DT = 0.001
TIMES = np.array([0, 0.25, 1.0, 2.0, 3.0, 3.5, 4.25, 4.75, 5.25])
PHASES = ("settle", "approach", "close", "lift", "hold", "lower", "release", "retract")
CUBE_POSITION = (0.45, 0.0, 0.02)
TCP_OFFSET = (0.0, 0.0, 0.2104)
CUBE_MATERIALS = {
    "reference": {"young_modulus_pa": 10000.0, "poisson_ratio": 0.3, "density_kg_m3": 1000.0},
    # Representative compressible elastic proxy, not a calibrated foam constitutive law.
    "sponge-proxy": {"young_modulus_pa": 3000.0, "poisson_ratio": 0.2, "density_kg_m3": 100.0},
}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def targets(high, low, time_s):
    """Sample smooth joint-space segments with endpoint velocity targets, in SI units."""
    if not np.isfinite(time_s) or time_s < 0:
        raise ValueError("Time must be finite and nonnegative")
    i = min(int(np.searchsorted(TIMES[1:], time_s, side="right")), len(PHASES) - 1)
    poses = np.array([high, high, low, low, high, high, low, low, high], dtype=float)
    poses[:, 7:] = np.array([0.04, 0.04, 0.04, 0.014, 0.014, 0.014, 0.014, 0.04, 0.04])[:, None]
    duration = TIMES[i + 1] - TIMES[i]
    u = np.clip((time_s - TIMES[i]) / duration, 0, 1)
    blend = u * u * (3 - 2 * u)
    rate = 6 * u * (1 - u) / duration
    delta = poses[i + 1] - poses[i]
    return poses[i] + blend * delta, rate * delta, PHASES[i]


def build_model(
    cache, device="cuda:0", *, material="reference", paper_stiffness_scale=1.0, frozen_independent_fingers=False
):
    """Keep URDF masses/colliders; build a 40 mm elastic cube or free open paper shell."""
    if material not in (*CUBE_MATERIALS, "paper-box"):
        raise ValueError(f"Unknown cube material: {material}")
    if not np.isfinite(paper_stiffness_scale) or paper_stiffness_scale <= 0:
        raise ValueError("Paper stiffness scale must be finite and positive")
    if material != "paper-box" and paper_stiffness_scale != 1.0:
        raise ValueError("Paper stiffness scale requires the paper-box material")
    asset = REPO / "asset/monolithic/data/inputs/franka/franka_emika_panda"
    urdf = asset / "urdf/fr3_franka_hand.urdf"
    builder = newton.ModelBuilder(gravity=(0, 0, -9.81))
    builder.add_urdf(str(urdf), floating=False, collapse_fixed_joints=True, enable_self_collisions=False)
    if builder.joint_dof_count != 9 or builder.body_count != 9:
        raise ValueError("Expected seven dynamic arm joints and two dynamic finger joints")
    mimic_names = ("joint0", "joint1", "coef0", "coef1", "enabled", "label", "world")
    mimic = {name: list(getattr(builder, "constraint_mimic_" + name)) for name in mimic_names}
    if len(mimic["joint0"]) != 1 or mimic["coef0"] != [0.0] or mimic["coef1"] != [1.0]:
        raise ValueError("Unexpected Franka mimic layout")
    if not builder.joint_label[mimic["joint0"][0]].endswith("finger_joint2") or not builder.joint_label[
        mimic["joint1"][0]
    ].endswith("finger_joint1"):
        raise ValueError("Expected the single symmetric finger mimic")
    follower_dof = builder.joint_qd_start[mimic["joint0"][0]]
    if frozen_independent_fingers:
        # Historical snapshots retain independent finger coordinates and drives.
        for name in mimic_names:
            getattr(builder, "constraint_mimic_" + name).clear()
    collision = int(newton.ShapeFlags.COLLIDE_PARTICLES)
    for i, flags in enumerate(builder.shape_flags):
        if flags & collision and builder.shape_type[i] == newton.GeoType.MESH:
            builder.shape_source[i].build_sdf(
                device=device,
                max_resolution=128,
                margin=0.003,
                narrow_band_range=(-0.003, 0.003),
                texture_format="float32",
                sign_method="winding",
                cache_dir=cache / "textures",
            )
    for j in range(9):
        builder.joint_target_ke[j] = 20000.0 if j < 7 else 2000.0
        builder.joint_target_kd[j] = 200.0 if j < 7 else 10.0
        builder.joint_target_mode[j] = int(newton.JointTargetMode.POSITION_VELOCITY)
        builder.joint_limit_ke[j] = 10000.0
        builder.joint_limit_kd[j] = 10.0
    if not frozen_independent_fingers:
        builder.joint_target_ke[follower_dof] = builder.joint_target_kd[follower_dof] = 0.0
        builder.joint_target_mode[follower_dof] = int(newton.JointTargetMode.NONE)
    cube = REPO / "scripts/monolithic_reference/fixtures/soft_cube_40mm/cube_r2.npz"
    object_position = CUBE_POSITION
    if material == "paper-box":
        object_position = (CUBE_POSITION[0], CUBE_POSITION[1], CUBE_POSITION[2] + THICKNESS / 2)
        properties = add_paper_box(builder, object_position, stiffness_scale=paper_stiffness_scale)
    else:
        properties = CUBE_MATERIALS[material]
        young, nu = properties["young_modulus_pa"], properties["poisson_ratio"]
        mu, lam = young / (2 * (1 + nu)), young * nu / ((1 + nu) * (1 - 2 * nu))
        builder.add_soft_mesh(
            pos=CUBE_POSITION,
            rot=wp.quat_identity(),
            scale=1.0,
            vel=(0, 0, 0),
            mesh=load_cube(cube),
            density=properties["density_kg_m3"],
            k_mu=mu,
            k_lambda=lam,
            particle_radius=0.0002,
            add_surface_mesh_edges=False,
        )
        properties = {"name": material, **properties, "mu_pa": mu, "lambda_pa": lam}
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    flags = model.shape_flags.numpy()
    flags &= ~int(newton.ShapeFlags.COLLIDE_SHAPES)
    model.shape_flags.assign(flags)
    metadata = {
        "urdf": str(urdf),
        "urdf_sha256": sha(urdf),
        "cube_sha256": sha(cube) if material != "paper-box" else None,
        "object_type": "paper-box" if material == "paper-box" else "tet-cube",
        "object_position_m": object_position,
        "material": properties,
        "asset_hashes": {str(p.relative_to(asset)): sha(p) for p in asset.rglob("*") if p.is_file()},
        "cube_position_m": CUBE_POSITION if material != "paper-box" else None,
        "finger_coupling": "independent dynamic PD with symmetric targets"
        if frozen_independent_fingers
        else "URDF mimic with leader-only PD",
        "finger_open_target_m": 0.04,
        "finger_closed_target_m": 0.014,
        ("removed_mimic" if frozen_independent_fingers else "finger_mimic"): mimic,
        "collision_scope": "rigid-soft and soft-ground; no rigid-rigid",
        "joint_ke": model.joint_target_ke.numpy().tolist(),
        "joint_kd": model.joint_target_kd.numpy().tolist(),
        "collision_shapes": int(np.count_nonzero(flags & collision)),
        "arm_dofs": 7,
        "finger_dofs": 2,
    }
    return model, metadata


def smooth_fields(model):
    """Return the shared builder result with the existing recorder check layout."""
    result = build_smooth_sdf(model)
    return result, result.build_metadata["checks"]


def plan_poses(model):
    """Solve two downward TCP poses once; dynamics subsequently follows joint PD targets."""
    body = model.body_label.index("fr3/fr3_link7")
    position = ik.IKObjectivePosition(
        link_index=body,
        link_offset=wp.vec3(TCP_OFFSET),
        target_positions=wp.array([wp.vec3(0.45, 0, 0.10)], dtype=wp.vec3, device=model.device),
    )
    rotation = ik.IKObjectiveRotation(
        link_index=body,
        link_offset_rotation=wp.quat_rpy(0.0, 0.0, -np.pi / 4),
        target_rotations=wp.array([wp.vec4(1, 0, 0, 0)], dtype=wp.vec4, device=model.device),
    )
    limits = ik.IKObjectiveJointLimit(
        joint_limit_lower=model.joint_limit_lower, joint_limit_upper=model.joint_limit_upper, weight=10.0
    )
    solver = ik.IKSolver(
        model=model,
        n_problems=1,
        objectives=[position, rotation, limits],
        lambda_initial=0.1,
        jacobian_mode=ik.IKJacobianType.ANALYTIC,
    )
    q = wp.array(
        np.array([[0, -0.5, 0, -2.2, 0, 1.7, 0.7854, 0.04, 0.04]], np.float32), dtype=float, device=model.device
    )
    poses = []
    errors = []
    rotation_errors = []
    for z in (0.10, 0.025):
        position.set_target_position(0, wp.vec3(0.45, 0, z))
        solver.step(q, q, iterations=200)
        result = q.numpy()[0].astype(float)
        result[7:] = model.joint_limit_upper.numpy()[7:]
        state = model.state()
        state.joint_q.assign(result.astype(np.float32))
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        tcp = wp.transform_point(wp.transform(*state.body_q.numpy()[body]), wp.vec3(TCP_OFFSET))
        error = float(np.linalg.norm(np.array(tcp) - [0.45, 0, z]))
        orient = np.array(wp.quat(*state.body_q.numpy()[body, 3:]) * wp.quat_rpy(0.0, 0.0, -np.pi / 4), dtype=float)
        orient /= np.linalg.norm(orient)
        rotation_error = float(2 * np.arccos(np.clip(abs(orient[0]), 0, 1)))
        if (
            error > 1e-5
            or rotation_error > 1e-4
            or np.any(result < model.joint_limit_lower.numpy())
            or np.any(result > model.joint_limit_upper.numpy())
        ):
            raise ValueError(f"Franka target unreachable or outside limits: {error}")
        poses.append(result)
        errors.append(error)
        rotation_errors.append(rotation_error)
    return *poses, {
        "tcp_positions_m": [[0.45, 0, 0.10], [0.45, 0, 0.025]],
        "tcp_position_errors_m": errors,
        "tcp_rotation_errors_rad": rotation_errors,
        "high": poses[0].tolist(),
        "low": poses[1].tolist(),
        "interpolation": "cubic smoothstep in joint space",
    }


FRICTION_FIELDS = ("mu", "mu_torsional", "mu_rolling")
E4_RECIPE = "scripts/monolithic_reference/fixtures/friction_e4_franka_v1.json"


def load_friction_recipe(path):
    """Read a material-mode friction recipe (P9f E4): the solver's ``contact_friction`` option and the value every
    Model shape takes for each of ``mu``, ``mu_torsional`` and ``mu_rolling`` (all three stated, U16). Returns the
    recipe and the sha256 of the bytes it parsed."""
    data = Path(path).read_bytes()
    recipe = json.loads(data)
    option, fields = recipe.get("contact_friction"), recipe.get("shape_material")
    if not isinstance(option, dict) or option.get("source") != "model":
        raise ValueError(f"{path}: contact_friction must be a dict with source 'model', got {option!r}")
    if not isinstance(fields, dict) or set(fields) != set(FRICTION_FIELDS):
        raise ValueError(f"{path}: shape_material must state exactly {list(FRICTION_FIELDS)}, got {fields!r}")
    for name, value in fields.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
            raise ValueError(f"{path}: shape_material {name} must be a finite nonnegative number, got {value!r}")
    return recipe, hashlib.sha256(data).hexdigest()


def source_hashes(repo=REPO):
    """sha256 of every Python file under ``newton/`` and ``scripts/monolithic_reference/`` of the checkout."""
    return {
        str(p.relative_to(repo)): sha(p)
        for folder in ("newton", "scripts/monolithic_reference")
        for p in sorted((Path(repo) / folder).rglob("*.py"))
    }


def checkout_identity(repo=REPO, modules=("newton", "scripts.monolithic_reference")):
    """The checkout a run comes from, read with git: HEAD, its uncommitted changes (untracked files included) and the
    sha256 of the E4 recipe committed at HEAD. ``error`` names what keeps a run from being bound to it: a git command
    that failed (the keys read before it stay), ``repo`` not being the top level of its checkout, or one of
    ``modules`` imported from outside ``repo`` (see ``module_problems``)."""
    identity = {}
    for key, command in (
        ("toplevel", ("rev-parse", "--show-toplevel")),
        ("head", ("rev-parse", "HEAD")),
        ("git_status", ("--no-optional-locks", "status", "--porcelain", "--untracked-files=all")),
        ("e4_recipe_sha256", ("show", f"HEAD:{E4_RECIPE}")),
    ):
        try:
            result = subprocess.run(["git", "-C", str(repo), *command], capture_output=True, check=False)
        except OSError as error:
            return {**identity, "error": f"git {' '.join(command)} could not run in {repo}: {error}"}
        if result.returncode != 0:
            message = result.stderr.decode(errors="replace").strip()
            return {**identity, "error": f"git {' '.join(command)} failed in {repo}: {message}"}
        if key == "e4_recipe_sha256":
            identity[key] = hashlib.sha256(result.stdout).hexdigest()
        else:
            identity[key] = result.stdout.decode() if key == "git_status" else result.stdout.decode().strip()
    errors = []
    if Path(identity["toplevel"]).resolve() != Path(repo).resolve():
        errors.append(f"{repo} is not the top level of its git checkout {identity['toplevel']}")
    errors += module_problems(repo, modules)
    return {**identity, "error": "; ".join(errors)} if errors else identity


def module_problems(repo, modules):
    """Each of ``modules`` that is not imported from ``repo``. A module or regular package is located by its file; a
    namespace package (no ``__init__.py``, as ``scripts.monolithic_reference``) by every directory it spans."""
    problems = []
    for name in modules:
        spec = importlib.util.find_spec(name)
        if spec is None:
            problems.append(f"{name} cannot be imported")
            continue
        locations = [spec.origin] if spec.origin is not None else list(spec.submodule_search_locations or [])
        outside = [str(p) for p in locations if not Path(p).resolve().is_relative_to(Path(repo).resolve())]
        if not locations or outside:
            problems.append(f"{name} is imported from {outside or 'nowhere'}, outside {repo}")
    return problems


def friction_recipe_identity(path, recipe, sha256, checkout):
    """What a run records about its friction recipe: path, the sha256 of the bytes it parsed, status and checkout.

    The run is bound to the frozen E4 recipe (``recipe_bound``) only when the recipe is FROZEN, its bytes are the E4
    recipe committed at the checkout's HEAD and the checkout has no uncommitted changes; ``not_bound`` says why not.
    P9f has no E4 acceptance judge, so a bound run is still diagnostic (``scripts.monolithic_reference.friction_e4``).
    """
    reasons = []
    if recipe.get("status") != "FROZEN":
        reasons.append(f"the recipe status is {recipe.get('status')!r}, not FROZEN")
    if "error" in checkout:
        reasons.append(checkout["error"])
    if "e4_recipe_sha256" in checkout and sha256 != checkout["e4_recipe_sha256"]:
        reasons.append(f"the recipe bytes differ from {E4_RECIPE} at HEAD {checkout['head']}")
    if checkout.get("git_status"):
        reasons.append("the checkout has uncommitted changes")
    return {
        "path": str(path),
        "sha256": sha256,
        "status": recipe.get("status"),
        "checkout": checkout,
        "recipe_bound": not reasons,
        "not_bound": reasons,
    }


def material_mode(path, factory, repo=REPO):
    """Material mode of a Franka run (P9f E4): the recipe at ``path``, ``factory`` wrapped for it, the run's friction
    identity and the source-file hashes at the start. Warns on stderr when the run is not bound to the frozen E4
    recipe."""
    recipe, digest = load_friction_recipe(path)
    identity = friction_recipe_identity(path, recipe, digest, checkout_identity(repo))
    if not identity["recipe_bound"]:
        print(
            f"warning: this run with friction recipe {path} is not bound to the frozen E4 recipe: "
            + "; ".join(identity["not_bound"]),
            file=sys.stderr,
        )
    return recipe, material_friction(factory, recipe), identity, source_hashes(repo)


def end_friction_identity(identity, start_hashes, repo=REPO):
    """The friction identity at the end of a run: the checkout and the source files are read again, and any change
    during the run ends the binding."""
    end, hashes = checkout_identity(repo), source_hashes(repo)
    changed = sorted(k for k in set(hashes) | set(start_hashes) if hashes.get(k) != start_hashes.get(k))
    reasons = list(identity["not_bound"])
    if end != identity["checkout"]:
        reasons.append("the checkout changed during the run")
    if changed:
        reasons.append(f"{len(changed)} source files changed during the run")
    return {
        **identity,
        "checkout_end": end,
        "source_files_changed_during_run": changed,
        "recipe_bound": not reasons,
        "not_bound": reasons,
    }


def material_friction(factory, recipe):
    """Wrap a solver factory for a friction recipe: every Model shape takes the recipe's coefficients and the solver
    the recipe's ``contact_friction`` option; the wrapped factory's other attributes stay reachable."""

    def build(model, **options):
        if "contact_friction" in options:
            raise ValueError("The friction recipe sets contact_friction; the scene must not set it too")
        for name in FRICTION_FIELDS:
            getattr(model, "shape_material_mu" if name == "mu" else f"shape_material_{name}").fill_(
                float(recipe["shape_material"][name])
            )
        return factory(model, **options, contact_friction=recipe["contact_friction"])

    build.wrapped = factory
    return build


def _alignment_options(box_smoothing, alignment_policy=None, alignment_smoothing=None):
    """Resolve the example's historical defaults and validate supported contact choices."""
    if not np.isfinite(box_smoothing) or box_smoothing < 0:
        raise ValueError("BOX smoothing must be finite and nonnegative")
    policy = ("frozen" if box_smoothing > 0 else "mask") if alignment_policy is None else alignment_policy
    width = (0.1 if box_smoothing > 0 else 0.0) if alignment_smoothing is None else alignment_smoothing
    if policy not in ("mask", "frozen"):
        raise ValueError("Alignment policy must be mask or frozen")
    if not np.isfinite(width) or not 0 <= width < 1:
        raise ValueError("Alignment smoothing must be finite and in [0, 1)")
    if (box_smoothing > 0 or width > 0) and policy != "frozen":
        raise ValueError("Contact smoothing requires frozen alignment")
    return policy, width


class FrankaGrasp:
    """One experimental scene with an endpoint controller.

    Positive ``box_smoothing`` [m] selects the existing LogSumExp BOX field and
    frozen alignment with transition width 0.1 unless alignment options are
    explicit. Zero preserves the original mask policy by default. Smoothing
    requires frozen alignment and changes the contact model, not the tolerance.
    """

    def __init__(
        self,
        cache,
        device="cuda:0",
        *,
        precision="fp64",
        solver_factory=SolverMonolithic,
        material="reference",
        frozen_independent_fingers=False,
        paper_stiffness_scale=1.0,
        linear_max_iterations=200,
        newton_max_iterations=10,
        box_smoothing=0.0,
        alignment_policy=None,
        alignment_smoothing=None,
    ):
        alignment_policy, alignment_smoothing = _alignment_options(box_smoothing, alignment_policy, alignment_smoothing)
        cache = Path(cache)
        cache.mkdir(parents=True, exist_ok=True)
        self.model, self.metadata = build_model(
            cache,
            device=device,
            material=material,
            paper_stiffness_scale=paper_stiffness_scale,
            frozen_independent_fingers=frozen_independent_fingers,
        )
        self.high, self.low, plan = plan_poses(self.model)
        smooth, checks = smooth_fields(self.model)
        self.metadata.update(
            plan=plan,
            sdf_checks=checks,
            sdf_identity=smooth.identity,
            sdf_geometric_certification="not yet certified for new Franka assets",
            publish_policy="current_iterate",
            dt=DT,
            duration=float(TIMES[-1]),
        )
        widths = (0.01,) * 7 + (0.001,) * 2
        shell = material == "paper-box"
        properties = self.metadata["material"]
        cloth = (
            (
                SolverMonolithic.ClothInput(
                    triangle_ids=tuple(range(self.model.tri_count)),
                    bending=properties["bending_Nm"],
                    thickness=properties["thickness_m"],
                    surface_density=properties["surface_density_kg_m2"],
                ),
            )
            if shell
            else ()
        )
        self.solver = solver_factory(
            self.model,
            alignment_policy=alignment_policy,
            box_smoothing=box_smoothing,
            alignment_smoothing=alignment_smoothing,
            linear_max_iterations=linear_max_iterations,
            newton_max_iterations=newton_max_iterations,
            publish_policy="current_iterate",
            friction_velocity_scale=0.01,
            contact_stiffness=1e7,
            friction_coefficient=0.5,
            normal_smoothing=1e-4,
            material_model="smith_log_stabilized",
            mass_mode="lumped" if shell else "consistent",
            cloth_inputs=cloth,
            tet_rest_density=wp.full(
                self.model.tet_count,
                properties["density_kg_m3"],
                dtype=float,
                device=self.model.device,
            )
            if not shell
            else None,
            joint_terms=SolverMonolithic.JointTerms(
                implicit_pd=True, limits=True, friction=True, limit_width=widths, friction_velocity_scale=widths
            ),
            pcg_mode="production",
            use_cuda_graph=True,
            smooth_sdf=smooth,
            precision=precision,
        )
        source = self.model.state()
        source.joint_q.assign(self.high.astype(np.float32))
        source.joint_qd.zero_()
        newton.eval_fk(self.model, source.joint_q, source.joint_qd, source)
        self.state = self.solver.create_state(dt=DT, source=source)
        self.control = self.model.control()
        self.steps = 0
        self.failed = False
        self.phase = "settle"
        self.metadata["solver_recipe"] = {
            "linear_max_iterations": self.solver.linear_max_iterations,
            "newton_max_iterations": self.solver.newton_max_iterations,
            "box_smoothing_m": self.solver._contact.box_smoothing,
            "alignment_policy": self.solver._contact.alignment_policy,
            "alignment_smoothing": self.solver._contact.alignment_smoothing,
        }
        self.metadata["actual_config"] = self.solver._config
        self.metadata["config_digest"] = self.solver._kinematics.digest.hex()

    def step(self):
        if self.failed or self.steps >= round(TIMES[-1] / DT):
            return None
        q, v, self.phase = targets(self.high, self.low, (self.steps + 1) * DT)
        self.control.joint_target_q.assign(q.astype(np.float32))
        self.control.joint_target_qd.assign(v.astype(np.float32))
        self.solver.step(self.state, self.state, self.control, dt=DT)
        self.failed = self.solver.last_stats.rolled_back
        if not self.failed:
            self.steps += 1
        return self.solver.last_stats
