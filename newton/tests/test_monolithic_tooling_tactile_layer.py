# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The tactile layer reference, runner and judge (P14 E1, E1T, E1b), mostly on synthetic records.

A synthetic gel press compresses the slab uniformly; its load is the reaction of the bonded face and the reference
table holds the recorded travel, so the unedited record passes and every edit has one reason to fail or be refused.
"""

import copy
import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import warp as wp

import newton
from scripts.monolithic_reference import feature_verdict, run_tactile_layer
from scripts.monolithic_reference import tactile_layer_criteria as C
from scripts.monolithic_reference import tactile_layer_scenes as scenes
from scripts.monolithic_reference import tactile_reference as reference
from scripts.monolithic_reference.tet_stress_scenes import lame, tet_volumes

FIXTURES = "scripts/monolithic_reference/fixtures"
COMMITTED = Path(__file__).resolve().parents[2] / FIXTURES
DEPTH, STRAIN, GAP = 1.0e-3, 0.2, 2.0e-5
GEL = {
    "thickness_m": 0.005,
    "young_pa": 5.0e5,
    "density_kg_m3": 1000.0,
    "layers": 2,
    "cell_m": 0.002,
    "fine_half_width_m": 0.002,
    "growth": 1.5,
    "half_width_m": 0.004,
}
COMMON = {
    "schema": "tactile-layer-recipe/1",
    "status": "frozen",
    "steps_per_second": 240,
    "start_gap_m": GAP,
    "frame_stride": 2,
    "ramp_steps": 4,
    "hold_steps": 4,
    "gel": GEL,
    "solver": {"normal_smoothing_m": 1.0e-6, "newton_max_iterations": 30, "linear_max_iterations": 3000},
}
GATES = {
    "schema": "tactile-layer-gates/1",
    "status": "frozen",
    "max_stopped_steps": 0,
    "min_det_f": 0.2,
    "settled": 1.0e-3,
    "balance": 1.0e-3,
    "depth": {"soft": 0.05, "scalar": 0.05, "table": 0.05, "plane": 0.01},
    "side_share": 0.005,
    "active_side_share": 0.02,
    "reference_own_error": 1.0e-3,
    "same_travel": {"table": {"as": "scalar", "limit": 1.0e-3}},
    "controls": {
        "E1": [{"variant": "soft", "without": "volume_average", "gate": "depth", "direction": "shallow"}],
        "E1T": [{"variant": "table", "without": "stiffness_table", "gate": "depth", "direction": "deep"}],
        "E1b": [{"variant": "plane", "without": "projected_area", "gate": "side_share", "also": ["depth"]}],
    },
}
NAMES = {
    "E1": "tactile_layer_e1_frozen_v1",
    "E1T": "tactile_layer_e1t_frozen_v1",
    "E1b": "tactile_layer_e1b_frozen_v1",
    "gates": "tactile_layer_gates_frozen_v1",
    "reference": "tactile_layer_reference_frozen_v1",
    # Committed variants of the files above.
    "draft-gates": "tactile_layer_gates_frozen_v2",
    "no-limit": "tactile_layer_gates_frozen_v3",
    "other-reference": "tactile_layer_reference_frozen_v2",
    "rough-reference": "tactile_layer_reference_frozen_v3",
    "loose": "loose_gates",
    "no-control": "tactile_layer_gates_frozen_v4",
    "no-direction": "tactile_layer_gates_frozen_v5",
    "all-reported": "tactile_layer_e1_frozen_v2",
    "no-pair": "tactile_layer_gates_frozen_v6",
    "misnamed-pair": "tactile_layer_gates_frozen_v7",
    "foreign-pair": "tactile_layer_gates_frozen_v8",
    "unknown-field": "tactile_layer_gates_frozen_v9",
    "other-schema": "tactile_layer_reference_frozen_v4",
}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _slab_topology(spec):
    points, tets = scenes.gel_slab(GEL, spec.get("layers", GEL["layers"]))
    mu, lam = lame(GEL["young_pa"], spec["poisson"])
    fixed = points[:, 2] < -GEL["thickness_m"] + 1e-9
    lumps = np.repeat(GEL["density_kg_m3"] * tet_volumes(points, tets) / 4, 4)
    mass = np.where(fixed, 0.0, np.bincount(tets.ravel(), lumps))
    return {
        "rest_positions": points,
        "tet_indices": tets,
        "tet_mu": np.full(len(tets), mu),
        "tet_lambda": np.full(len(tets), lam),
        "particle_mass": mass,
        "fixed": fixed,
    }


def _compressed(points, strain):
    """The slab with its height reduced by ``strain``; the bonded face stays."""
    out = points.copy()
    out[:, 2] = -GEL["thickness_m"] + (points[:, 2] + GEL["thickness_m"]) * (1 - strain)
    return out


def _recipes():
    soft = {"poisson": 0.49, "contact_stiffness_pa_m": 1.0e10, "features": {"volume_average": True}}
    topology = _slab_topology(soft)
    load = C.Gel(topology, True).base_reaction(_compressed(topology["rest_positions"], STRAIN))
    soft["loads_n"] = [load]
    ball = {**COMMON, "indenter": {"kind": "ball", "radius_m": 0.01, "mass_kg": 0.1}}
    table = {**soft, "features": {"volume_average": True, "stiffness_table": True}}
    table["stiffness_table"] = {"default_pa_m": 1.0e8}
    return {
        "E1": {
            **ball,
            "scene": "E1",
            "variants": {"soft": soft, "soft-3layers": {**soft, "layers": 3, "report_only": True}},
        },
        "E1T": {**ball, "scene": "E1T", "variants": {"scalar": soft, "table": table}},
        "E1b": {
            **COMMON,
            "scene": "E1b",
            "indenter": {"kind": "punch", "radius_m": 0.005, "mass_kg": 0.1},
            "variants": {
                "plane": {
                    "target": "plane",
                    "indenter": {"fillet_m": 0.0},
                    "loads_n": [2.0, 5.0],
                    "contact_stiffness_pa_m": 1.0e9,
                    "features": {"projected_area": True},
                }
            },
        },
    }


class _Repo:
    """A throwaway git repository with the committed recipes, gates and reference tables."""

    def __init__(self, root):
        self.root = Path(root)
        (self.root / FIXTURES).mkdir(parents=True)
        (self.root / "newton").mkdir()
        (self.root / "newton/__init__.py").write_text("")
        self.recipes = _recipes()
        rows = [
            {
                "input": reference.row_input(self.recipes["E1"], name, spec["loads_n"][0]),
                "depth_m": DEPTH,
                "own_error": 1e-4,
            }
            for name, spec in self.recipes["E1"]["variants"].items()
        ]
        reported = copy.deepcopy(self.recipes["E1"])
        reported["variants"]["soft"]["report_only"] = True
        self.recipes["all-reported"] = reported
        directionless = copy.deepcopy(GATES)
        del directionless["controls"]["E1"][0]["direction"]
        table = {"schema": reference.SCHEMA, "rows": rows}
        other, rough = copy.deepcopy(table), copy.deepcopy(table)
        for row in other["rows"]:
            row["input"]["poisson"] = 0.45
        for row in rough["rows"]:
            row["own_error"] = 0.01
        files = {
            **self.recipes,
            "gates": GATES,
            "reference": table,
            "draft-gates": {**GATES, "status": "draft"},
            "no-limit": {**GATES, "depth": {"plane": 0.01}},
            "other-reference": other,
            "rough-reference": rough,
            "loose": GATES,
            "no-control": {**GATES, "controls": {"E1B": GATES["controls"]["E1b"], "E1": []}},
            "no-direction": directionless,
            "no-pair": {key: value for key, value in GATES.items() if key != "same_travel"},
            "misnamed-pair": {**GATES, "same_travel": {"tables": GATES["same_travel"]["table"]}},
            "foreign-pair": {**GATES, "same_travel": {"table": {"as": "soft", "limit": 1.0e-3}}},
            "unknown-field": {**GATES, "same_depth": {}},
            "other-schema": {**table, "schema": "tactile-reference/0"},
        }
        for key, value in files.items():
            self.path(key).write_text(json.dumps(value))
        self.git("init", "-q")
        self.commit("fixtures")
        self.sha = self.git("rev-parse", "HEAD").strip()

    def path(self, key):
        return self.root / FIXTURES / f"{NAMES[key]}.json"

    def git(self, *command):
        return subprocess.run(["git", *command], cwd=self.root, check=True, capture_output=True, text=True).stdout

    def commit(self, message):
        self.git("add", "-A")
        self.git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", message)

    def manifest(self, scene, variant, without, arguments):
        recipe, data = self.recipes[scene], self.path(scene).read_bytes()
        features = run_tactile_layer.enabled_features(recipe, variant, without)
        spec = recipe["variants"][variant]
        options = scenes.feature_options(features, spec, stiffness=spec["contact_stiffness_pa_m"])
        identity = {"source_sha": self.sha, "tree": "tree", "clean": True, "code_sha256": "code", "inputs": {}}
        given = {"recipe": str(self.path(scene)), "variant": variant, "without": without, "precision": "fp32"}
        given |= {"device": "cuda:0", "graph": True, "max_steps": None, "output": "out", **arguments}
        return {
            "source": str(self.root),
            "source_sha": self.sha,
            "git_status": "",
            "untracked_files_sha256": {},
            "arguments": given,
            "recipe": json.loads(data),
            "recipe_path": f"{FIXTURES}/{NAMES[scene]}.json",
            "recipe_sha256": _sha(data),
            "identity_start": identity,
            "identity_end": dict(identity),
            "source_files_changed_during_run": [],
            "environment": {
                "python": "3.12.0",
                "numpy": "2.0.0",
                "warp": "1.0.0",
                "newton": str(self.root / "newton/__init__.py"),
            },
            "device": given["device"],
            "solver_precision": given["precision"],
            "features": features,
            "solver_options": {
                "alignment_policy": options.get("alignment_policy", "guard"),
                "contact_stiffness": C._plain(options["contact_stiffness"]),
                "tet_volume_average": options.get("tet_volume_average"),
                "normal_smoothing": 1.0e-6,
                "material_model": "smith_log_stabilized",
                "friction_coefficient": 0.0,
                "newton_max_iterations": 30,
                "linear_max_iterations": 3000,
            },
        }


class TestMonolithicTactileLayerJudge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.repo = _Repo(Path(cls._tmp.name) / "repo")

    def setUp(self):
        self.work = Path(tempfile.mkdtemp(dir=self._tmp.name))
        clean = {"file": "judge", "sha256": {}, "source_sha": self.repo.sha, "file_status": ""}
        clean["newton"] = str(Path(newton.__file__).resolve())
        patcher = mock.patch.object(C, "evaluator_identity", return_value=clean)
        self.identity = patcher.start()
        self.addCleanup(patcher.stop)

    # ---- synthetic records

    def run_(self, scene, variant, *, without=(), depth=1.0, side=0.0, edit=None, published=None, **arguments):
        """A record; ``depth`` scales the travel, ``side`` is the share of the wall, ``edit(record)`` changes it."""
        recipe = self.repo.recipes[scene]
        spec = recipe["variants"][variant]
        loads, period = spec["loads_n"], recipe["ramp_steps"] + recipe["hold_steps"]
        published = len(loads) * period if published is None else published
        load = [0.0]
        load += [
            scenes.scheduled_load(loads, recipe["ramp_steps"], recipe["hold_steps"], s + 1) for s in range(published)
        ]
        steps = run_tactile_layer.frame_steps(4, 4, len(loads), recipe["frame_stride"], published)
        topology = {"dt": np.array([1 / 240]), "start_gap": np.array([GAP])}
        frames, samples = {"step": np.array(steps)}, []
        if spec.get("target", "gel") == "gel":
            topology |= _slab_topology(spec)
            travel = [DEPTH * depth * load[s] / loads[-1] for s in steps]
            native = np.float64 if arguments.get("precision") == "fp64" else np.float32
            topology["rest_positions"] = topology["rest_positions"].astype(np.float32).astype(float)
            frames["x"] = np.stack(
                [_compressed(topology["rest_positions"], STRAIN * load[s] / loads[-1]) for s in steps]
            ).astype(native)
            frames["x"][:, topology["fixed"]] = topology["rest_positions"][topology["fixed"]]
            frames["x"][0] = topology["rest_positions"]
        else:
            points, faces = scenes.punch_mesh(0.005, 0.0)
            topology |= {"indenter_points": points, "indenter_faces": faces}
            area = C.flat_area(topology)
            travel = [depth * load[s] / (spec["contact_stiffness_pa_m"] * area) for s in steps]
            for held in loads[: published // period]:
                force = held * np.array([0.5 - side / 2, 0.5 - side / 2, side])
                normal = np.array([[0, 0, -1.0], [0, 0, -1.0], [1.0, 0, 0]])
                samples.append({"normal_force": force, "normal": normal})
        frames["joint_q"] = -GAP - np.array(travel)[:, None]
        frames["joint_q"][0] = 0.0
        frames["joint_qd"] = np.zeros_like(frames["joint_q"])
        rows = [
            {"step": s, "publication_status": "CONVERGED", "load_n": load[s], "contact_force_n": load[s]}
            | {"graph_captures": 2, "graph_replays": 2 + 3 * s}
            for s in range(1, published + 1)
        ]
        counts = {"CONVERGED": published, "STOPPED_ACCEPTED": 0, "HARD_FAILURE": 0}
        summary = {"status": "COMPLETE", "error": None, "variant": variant, "published_steps": published}
        summary |= {"attempted_steps": published, "publication_counts": counts, "stopped_steps": []}
        record = {
            "manifest": self.repo.manifest(scene, variant, list(without), arguments),
            "summary": summary,
            "steps": rows,
            "topology": topology,
            "frames": frames,
            "samples": samples,
        }
        if edit is not None:
            edit(record)
        directory = Path(tempfile.mkdtemp(dir=self.work))
        for name in ("manifest", "summary"):
            (directory / f"{name}.json").write_text(json.dumps(record[name]))
        (directory / "steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in record["steps"]))
        np.savez(directory / "topology.npz", **record["topology"])
        np.savez(directory / "frames.npz", **record["frames"])
        for level, sample in enumerate(record["samples"]):
            np.savez(directory / f"contact-{level}.npz", **sample)
        return C.load_run(directory)

    def judge_gel(self, *, edit=None, control="default", depth=1.0, gates="gates", table="reference", **arguments):
        runs = [
            self.run_("E1", "soft", edit=edit, depth=depth, **arguments),
            self.run_("E1", "soft-3layers", depth=0.8, **arguments),
        ]
        if control == "default":
            control = [self.run_("E1", "soft", without=["volume_average"], depth=0.75, **arguments)]
        return C.evaluate("E1", runs, self.repo.path(gates), self.repo.path(table), control)

    def judge_plane(self, *, control_side=0.05, control_depth=None, side=0.0, **options):
        depth = 1 - control_side if control_depth is None else control_depth
        control = [self.run_("E1b", "plane", without=["projected_area"], side=control_side, depth=depth)]
        run = self.run_("E1b", "plane", side=side, **options)
        return C.evaluate("E1b", [run], self.repo.path("gates"), self.repo.path("reference"), control)

    def judge_table(self, *, depth=1.0, control_depth=1.8, edit=None, names=("scalar", "table"), gates="gates"):
        control = [self.run_("E1T", "table", without=["stiffness_table"], depth=control_depth)]
        options = {"scalar": {}, "table": {"depth": depth, "edit": edit}}
        runs = [self.run_("E1T", name, **options[name]) for name in names]
        return C.evaluate("E1T", runs, self.repo.path(gates), self.repo.path("reference"), control)

    def assertRefused(self, criteria, label):
        self.assertEqual(criteria["verdict"], "REFUSED")
        self.assertIn(label, [item["label"] for item in criteria["refusals"]])

    def assertFails(self, criteria, gate):
        self.assertEqual((criteria["verdict"], criteria["refusals"]), ("FAIL", []))
        failed = {name for name, value in criteria["gates"].items() if not value["pass"]}
        self.assertEqual(failed | set(criteria["missing_gates"]), {gate})

    # ---- verdicts

    def test_complete_records_pass(self):
        gel, plane = self.judge_gel(), self.judge_plane()
        for criteria, gates in ((gel, C.GATES["gel"]), (plane, C.GATES["plane"])):
            self.assertEqual((criteria["verdict"], criteria["refusals"]), ("PASS", []), criteria["diagnostic_reasons"])
            name = "soft" if criteria is gel else "plane"
            self.assertEqual(set(criteria["gates"]), {f"{name}/{gate}" for gate in gates})
        layers3 = gel["per_run"][1]
        self.assertTrue(layers3["report_only"])
        self.assertAlmostEqual(layers3["levels"][0]["depth_error"], -0.2, places=6)
        path = self.work / "criteria.json"
        path.write_text(json.dumps(plane))
        self.assertEqual(feature_verdict.verdict("tactile-layer", path)["status"], "PASS")

    def test_each_physical_gate_fails_alone(self):
        def stopped(record):
            record["steps"][2]["publication_status"] = "STOPPED_ACCEPTED"
            record["summary"]["publication_counts"].update(CONVERGED=7, STOPPED_ACCEPTED=1)
            record["summary"]["stopped_steps"] = [{"step": 3, "reason": "nonlinear_max_iterations"}]

        def moving(record):
            record["frames"]["joint_q"][-2] += 2.0e-6

        def folded(record):
            record["frames"]["x"][2, np.argmax(record["frames"]["x"][2, :, 2]), 2] -= 0.004

        def light(record):
            record["steps"][-1]["contact_force_n"] *= 0.998

        def released(record):
            record["frames"]["x"][-1] = _compressed(record["topology"]["rest_positions"], 0.99 * STRAIN)

        cases = {"stopped": stopped, "settled": moving, "min_det_f": folded, "balance": light}
        for gate, edit in cases.items():
            with self.subTest(gate=gate):
                self.assertFails(self.judge_gel(edit=edit), f"soft/{gate}")
        with self.subTest(gate="balance of the bonded face"):
            self.assertFails(self.judge_gel(edit=released), "soft/balance")
        self.assertFails(self.judge_gel(depth=0.94), "soft/depth")
        self.assertFails(self.judge_plane(side=0.01), "plane/side_share")
        self.assertFails(self.judge_plane(depth=1.02), "plane/depth")

    def test_missing_hard_gate_fails(self):
        self.assertFails(self.judge_gel(gates="no-limit", control=[]), "soft/depth")
        runs = [self.run_("E1", "soft-3layers")]
        criteria = C.evaluate("E1", runs, self.repo.path("gates"), self.repo.path("reference"))
        self.assertFails(criteria, "soft/complete")

    def test_nonfinite_gate_fails(self):
        def edit(record):
            record["steps"][-1]["contact_force_n"] = float("nan")

        self.assertFails(self.judge_gel(edit=edit), "soft/balance")

    def test_hard_failure_fails(self):
        def failed(record):
            row = {"step": 5, "publication_status": "HARD_FAILURE"}
            load = self.repo.recipes["E1"]["variants"]["soft"]["loads_n"][0]
            record["steps"].append({**row, "load_n": load, "graph_captures": 2, "graph_replays": 20})
            record["summary"].update(status="HARD_FAILURE", error="step 5", attempted_steps=5)
            record["summary"]["publication_counts"]["HARD_FAILURE"] = 1

        criteria = self.judge_gel(edit=failed, published=4, control=[])
        self.assertEqual(criteria["verdict"], "REFUSED")  # the report-only run of the helper is short as well
        run = self.run_("E1", "soft", edit=failed, published=4)
        criteria = C.evaluate("E1", [run], self.repo.path("gates"), self.repo.path("reference"))
        self.assertEqual((criteria["verdict"], criteria["refusals"]), ("FAIL", []))
        self.assertIn("soft/complete", criteria["missing_gates"])

    def test_every_load_is_judged(self):
        """A press that is right at the last load only."""

        def edit(record):
            record["frames"]["joint_q"][record["frames"]["step"] <= 8] *= 1.05

        self.assertFails(self.judge_plane(edit=edit), "plane/depth")

    def test_samples_must_carry_the_load(self):
        """The wall carries 5% but its samples say nothing: the sum of the samples misses it."""

        def silent(record):
            for sample in record["samples"]:
                sample["normal_force"][-1] = 0.0

        self.assertFails(self.judge_plane(side=0.05, edit=silent), "plane/balance")
        for value in (np.zeros(0), np.array([1.0, np.nan, 0.0])):

            def edit(record, value=value):
                record["samples"][0]["normal_force"] = value
                record["samples"][0]["normal"] = record["samples"][0]["normal"][: len(value)]

            self.assertRefused(self.judge_plane(edit=edit), "BROKEN_RECORD")

        def pulling(record):
            """The sum is still the load: a pull on the wall hides behind more push under the flat face."""
            for sample in record["samples"]:
                sample["normal_force"] += np.array([0.1, 0.0, -0.1])

        self.assertRefused(self.judge_plane(edit=pulling), "BROKEN_RECORD")

    def test_stiffness_table_needs_its_comparison(self):
        """A forgotten or misspelt rule was once skipped without a word."""
        for gates, message in (
            ("no-pair", "travel of table with no other"),
            ("misnamed-pair", "travel of table with no other"),
            ("foreign-pair", "compares table with 'soft'"),
        ):
            with self.subTest(gates=gates), self.assertRaisesRegex(ValueError, message):
                self.judge_table(gates=gates)

    def test_stiffness_table_is_compared_with_the_scalar_press(self):
        criteria = self.judge_table()
        self.assertEqual((criteria["verdict"], criteria["refusals"]), ("PASS", []), criteria["diagnostic_reasons"])
        self.assertIn("table/same_travel", criteria["gates"])
        # Five times too soft a contact stays within the depth limit; only the comparison sees it.
        self.assertFails(self.judge_table(depth=1.03), "table/same_travel")
        self.assertRefused(self.judge_table(control_depth=0.7), "WRONG_CONTROL")
        criteria = self.judge_table(names=("table",))
        self.assertEqual(criteria["verdict"], "FAIL")
        self.assertEqual(set(criteria["missing_gates"]), {"scalar/complete", "table/same_travel"})

        def scalar(record):
            record["manifest"]["solver_options"]["contact_stiffness"] = 1.0e10

        self.assertRefused(self.judge_table(edit=scalar), "FEATURE_MISMATCH")

    def test_a_scene_without_control_or_judged_variant_is_no_pass(self):
        run = self.run_("E1", "soft")
        for gates, message in (("no-control", "no negative control"), ("no-direction", "direction")):
            with self.subTest(gates=gates), self.assertRaisesRegex(ValueError, message):
                C.evaluate("E1", [run], self.repo.path(gates), self.repo.path("reference"))
        with self.assertRaisesRegex(ValueError, "no negative control"):
            plane = self.run_("E1b", "plane")
            C.evaluate("E1b", [plane], self.repo.path("no-control"), self.repo.path("reference"))
        runs = [self.run_("all-reported", name) for name in ("soft", "soft-3layers")]
        criteria = C.evaluate("E1", runs, self.repo.path("gates"), self.repo.path("reference"))
        self.assertRefused(criteria, "NOTHING_JUDGED")

    def test_failed_report_only_run_is_diagnostic(self):
        def failed(record):
            load = self.repo.recipes["E1"]["variants"]["soft"]["loads_n"][0]
            record["steps"].append({"step": 5, "publication_status": "HARD_FAILURE", "load_n": load})
            record["summary"].update(status="HARD_FAILURE", error="step 5", attempted_steps=5)
            record["summary"]["publication_counts"]["HARD_FAILURE"] = 1

        runs = [self.run_("E1", "soft"), self.run_("E1", "soft-3layers", edit=failed, published=4)]
        control = self.gel_control()
        criteria = C.evaluate("E1", runs, self.repo.path("gates"), self.repo.path("reference"), control)
        self.assertEqual((criteria["verdict"], criteria["refusals"]), ("PASS_DIAGNOSTIC", []))
        self.assertTrue(any("soft-3layers: run status" in reason for reason in criteria["diagnostic_reasons"]))

    # ---- source, recipe, gates, reference

    def test_refuses_wrong_sha(self):
        def edit(record):
            record["manifest"]["source_sha"] = "0" * 40

        self.assertRefused(self.judge_gel(edit=edit), "SOURCE_CHANGED")

    def test_refuses_dirty_tree(self):
        def edit(record):
            record["manifest"]["git_status"] = " M newton/_src/solvers/monolithic/contact.py"

        self.assertRefused(self.judge_gel(edit=edit), "DIRTY_SOURCE")

    def test_refuses_source_change_during_run(self):
        def edit(record):
            record["manifest"]["identity_end"]["code_sha256"] = "other"

        self.assertRefused(self.judge_gel(edit=edit), "SOURCE_CHANGED")

    def test_refuses_foreign_newton_import(self):
        def edit(record):
            record["manifest"]["environment"]["newton"] = "/elsewhere/newton/__init__.py"

        self.assertRefused(self.judge_gel(edit=edit), "FOREIGN_NEWTON")
        self.identity.return_value = {**self.identity.return_value, "newton": "/elsewhere/newton/__init__.py"}
        self.assertRefused(self.judge_gel(), "FOREIGN_NEWTON")

    def test_verdict_records_evaluator_identity(self):
        self.assertEqual(self.judge_gel()["evaluator"], self.identity.return_value)
        mock.patch.stopall()
        identity = C.evaluator_identity()
        self.assertIn("tactile_layer_criteria.py", identity["sha256"])
        self.assertEqual(identity["newton"], str(Path(newton.__file__).resolve()))
        changed = {"file": "judge", "sha256": {}, "source_sha": "1" * 40, "file_status": " M judge.py"}
        changed["newton"] = identity["newton"]
        with mock.patch.object(C, "evaluator_identity", return_value=changed):
            criteria = self.judge_gel()
        self.assertEqual((criteria["verdict"], len(criteria["diagnostic_reasons"])), ("PASS_DIAGNOSTIC", 2))

    def test_refuses_changed_recipe(self):
        def edit(record):
            record["manifest"]["recipe"]["ramp_steps"] = 3

        self.assertRefused(self.judge_gel(edit=edit), "MODIFIED_RECIPE")

    def test_refuses_changed_gates_or_reference(self):
        for key, label in (("gates", "MODIFIED_GATES"), ("reference", "MODIFIED_REFERENCE")):
            path = self.repo.path(key)
            original = path.read_bytes()
            self.addCleanup(path.write_bytes, original)
            path.write_bytes(original + b"\n")
            self.assertRefused(self.judge_gel(), label)
            path.write_bytes(original)

    def test_refuses_files_it_does_not_understand(self):
        with self.assertRaisesRegex(ValueError, "same_depth"):
            self.judge_gel(gates="unknown-field")
        with self.assertRaisesRegex(ValueError, reference.SCHEMA):
            self.judge_gel(table="other-schema")

    def test_unfrozen_or_loose_files_are_diagnostic(self):
        for gates in ("draft-gates", "loose"):
            criteria = self.judge_gel(gates=gates)
            self.assertEqual((criteria["verdict"], len(criteria["diagnostic_reasons"])), ("PASS_DIAGNOSTIC", 1))

    def test_refuses_reference_with_other_material(self):
        self.assertRefused(self.judge_gel(table="other-reference"), "MISSING_REFERENCE")

    def test_refuses_inaccurate_reference(self):
        self.assertRefused(self.judge_gel(table="rough-reference"), "INACCURATE_REFERENCE")

    # ---- scene, options, configuration

    def test_refuses_scene_that_differs_from_recipe(self):
        def softer(record):
            record["topology"]["tet_mu"] = record["topology"]["tet_mu"] * 0.9

        def moved(record):
            record["topology"]["rest_positions"][5] += 1.0e-5

        def loose(record):
            record["topology"]["fixed"][:] = False

        def slower(record):
            record["topology"]["dt"] = np.array([1 / 120])

        def closer(record):
            record["topology"]["start_gap"] = np.array([1.0e-5])

        def reordered(record):
            record["topology"]["tet_indices"] = record["topology"]["tet_indices"][::-1]

        def heavier(record):
            record["topology"]["particle_mass"] = record["topology"]["particle_mass"] * 1.1

        def punch(record):
            record["topology"]["indenter_points"][3] += 1.0e-5

        for edit in (softer, moved, loose, slower, closer, reordered, heavier):
            with self.subTest(edit=edit.__name__):
                self.assertRefused(self.judge_gel(edit=edit), "SCENE_MISMATCH")
        self.assertRefused(self.judge_plane(edit=punch), "SCENE_MISMATCH")

    def test_refuses_feature_the_solver_did_not_run(self):
        def edit(record):
            record["manifest"]["solver_options"]["tet_volume_average"] = None

        self.assertRefused(self.judge_gel(edit=edit), "FEATURE_MISMATCH")

        for name, value in (
            ("contact_stiffness", 2.0e9),
            ("normal_smoothing", 1.0e-4),
            ("material_model", "kim_stable_no_log"),
            ("friction_coefficient", 0.5),
            ("newton_max_iterations", 10),
            ("linear_max_iterations", 200),
        ):

            def other(record, name=name, value=value):
                record["manifest"]["solver_options"][name] = value

            with self.subTest(option=name):
                self.assertRefused(self.judge_gel(edit=other), "FEATURE_MISMATCH")

        def listed(record):
            record["manifest"]["features"] = {"volume_average": False}

        self.assertRefused(self.judge_gel(edit=listed), "FEATURE_MISMATCH")

        def policy(record):
            record["manifest"]["solver_options"]["alignment_policy"] = "guard"

        self.assertRefused(self.judge_plane(edit=policy), "FEATURE_MISMATCH")

    def test_refuses_configuration_mismatch(self):
        def precision(record):
            record["manifest"]["solver_precision"] = "fp64"

        def device(record):
            record["manifest"]["device"] = "cpu"

        def variant(record):
            record["summary"]["variant"] = "soft-3layers"

        for edit in (precision, device, variant):
            with self.subTest(edit=edit.__name__):
                self.assertRefused(self.judge_gel(edit=edit), "CONFIGURATION_MISMATCH")

        def doubled(record):
            record["frames"]["x"] = record["frames"]["x"].astype(np.float64)

        self.assertRefused(self.judge_gel(edit=doubled), "BROKEN_RECORD")

    def test_refuses_runs_that_do_not_belong_together(self):
        gates, table = self.repo.path("gates"), self.repo.path("reference")
        plane = self.run_("E1b", "plane")
        self.assertRefused(C.evaluate("E1", [plane], gates, table), "WRONG_SCENE")
        runs = [self.run_("E1", "soft"), self.run_("E1", "soft-3layers", precision="fp64")]
        self.assertRefused(C.evaluate("E1", runs, gates, table), "MIXED_RUNS")
        runs = [self.run_("E1", "soft"), self.run_("E1", "soft")]
        self.assertRefused(C.evaluate("E1", runs, gates, table), "MIXED_RUNS")

    def test_refuses_unlisted_flag(self):
        self.assertRefused(self.judge_gel(line_search="none"), "UNRECORDED_FLAG")

    def test_outside_acceptance_configuration_is_diagnostic(self):
        for arguments in ({"precision": "fp64"}, {"device": "cpu"}, {"graph": False}, {"max_steps": 8}):
            with self.subTest(**arguments):
                criteria = self.judge_gel(**arguments)
                self.assertEqual((criteria["verdict"], criteria["refusals"]), ("PASS_DIAGNOSTIC", []))

        def no_replays(record):
            for row in record["steps"]:
                row["graph_replays"] = row["graph_captures"]

        self.assertEqual(self.judge_gel(edit=no_replays)["verdict"], "PASS_DIAGNOSTIC")

    # ---- completeness

    def test_refuses_missing_step(self):
        self.assertRefused(self.judge_gel(edit=lambda record: record["steps"].pop(3)), "BROKEN_RECORD")

    def test_refuses_stops_the_summary_does_not_list(self):
        """Three stopped rows with matching counts and an empty list were once judged as converged."""

        def edit(record):
            for row in record["steps"][2:5]:
                row["publication_status"] = "STOPPED_ACCEPTED"
            record["summary"]["publication_counts"].update(CONVERGED=5, STOPPED_ACCEPTED=3)

        self.assertRefused(self.judge_gel(edit=edit), "BROKEN_RECORD")

        def counted(record):
            record["summary"]["publication_counts"].update(CONVERGED=7, STOPPED_ACCEPTED=1)

        self.assertRefused(self.judge_gel(edit=counted), "BROKEN_RECORD")

        def unknown(record):
            record["steps"].insert(3, {**record["steps"][3], "publication_status": "ROLLED_BACK"})
            record["summary"]["attempted_steps"] += 1

        self.assertRefused(self.judge_gel(edit=unknown), "BROKEN_RECORD")

        def failed(record):
            record["steps"][-1]["publication_status"] = "HARD_FAILURE"
            record["summary"]["published_steps"] = 7
            record["summary"]["publication_counts"].update(CONVERGED=7, HARD_FAILURE=1)
            record["frames"] = {key: value[:-1] for key, value in record["frames"].items()}

        details = [item["detail"] for item in self.judge_gel(edit=failed)["refusals"]]
        self.assertTrue(any("1 hard failure rows in a COMPLETE run" in detail for detail in details), details)

        def late(record):
            record["steps"].append({**record["steps"][-1], "step": 9, "publication_status": "HARD_FAILURE"})
            record["summary"].update(status="HARD_FAILURE", attempted_steps=9)
            record["summary"]["publication_counts"]["HARD_FAILURE"] = 1

        self.assertRefused(self.judge_gel(edit=late), "BROKEN_RECORD")

    def test_refuses_moved_base_or_start(self):
        """The reaction of the bonded face is the same when gel and indenter move together."""

        def slipped(record):
            record["frames"]["x"][2:, :, 2] -= 1.0e-4
            record["frames"]["joint_q"][2:] -= 1.0e-4

        def pressed(record):
            record["frames"]["x"][0] = record["frames"]["x"][1]

        def lowered(record):
            record["frames"]["joint_q"][0] = -1.0e-5

        def moving(record):
            record["frames"]["joint_qd"][0] = -1.0e-3

        for edit in (slipped, pressed, lowered, moving):
            with self.subTest(edit=edit.__name__):
                self.assertRefused(self.judge_gel(edit=edit), "BROKEN_RECORD")

    def test_refuses_other_load_schedule(self):
        def edit(record):
            record["steps"][1]["load_n"] *= 1.01

        self.assertRefused(self.judge_gel(edit=edit), "BROKEN_RECORD")

    def test_refuses_wrong_stride(self):
        def edit(record):
            record["frames"] = {key: np.delete(value, 1, axis=0) for key, value in record["frames"].items()}

        self.assertRefused(self.judge_gel(edit=edit), "BROKEN_RECORD")

    def test_refuses_nonfinite_frame(self):
        def edit(record):
            record["frames"]["x"][1, 0, 0] = np.nan

        self.assertRefused(self.judge_gel(edit=edit), "BROKEN_RECORD")

    def test_refuses_truncated_run(self):
        def edit(record):
            record["summary"]["status"] = "PARTIAL"

        run = self.run_("E1", "soft", published=6, max_steps=6, edit=edit)
        criteria = C.evaluate("E1", [run], self.repo.path("gates"), self.repo.path("reference"))
        self.assertRefused(criteria, "TRUNCATED_RUN")

    def test_refuses_missing_contact_record(self):
        self.assertRefused(self.judge_plane(edit=lambda record: record["samples"].pop()), "BROKEN_RECORD")

    # ---- negative controls

    def gel_control(self, **options):
        return [self.run_("E1", "soft", **{"without": ["volume_average"], "depth": 0.75, **options})]

    def test_missing_control_is_diagnostic(self):
        criteria = self.judge_gel(control=[])
        self.assertEqual((criteria["verdict"], len(criteria["diagnostic_reasons"])), ("PASS_DIAGNOSTIC", 1))

    def test_refuses_control_from_other_commit(self):
        self.repo.git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "next")
        later = self.repo.git("rev-parse", "HEAD").strip()

        def edit(record):
            record["manifest"]["source_sha"] = later
            for key in ("identity_start", "identity_end"):
                record["manifest"][key]["source_sha"] = later

        criteria = self.judge_gel(control=self.gel_control(edit=edit))
        self.assertEqual([item["label"] for item in criteria["refusals"]], ["CONTROL_MISMATCH"])

    def test_control_is_bound_like_a_tested_run(self):
        def options(record):
            record["manifest"]["solver_options"]["contact_stiffness"] = 1.0e9

        def dirty(record):
            record["manifest"]["git_status"] = " M newton/_src/solvers/monolithic/contact.py"

        self.assertRefused(self.judge_gel(control=self.gel_control(edit=options)), "FEATURE_MISMATCH")
        self.assertRefused(self.judge_gel(control=self.gel_control(edit=dirty)), "DIRTY_SOURCE")

        def upgraded(record):
            record["manifest"]["environment"]["warp"] = "1.0.1"

        self.assertRefused(self.judge_gel(control=self.gel_control(edit=upgraded)), "CONTROL_MISMATCH")

        def idle(record):
            for row in record["steps"]:
                row["graph_replays"] = 0

        criteria = self.judge_gel(control=self.gel_control(edit=idle))
        self.assertEqual((criteria["verdict"], len(criteria["diagnostic_reasons"])), ("PASS_DIAGNOSTIC", 1))
        self.assertIn("no growing replays", criteria["diagnostic_reasons"][0])

    def test_refuses_control_that_fails_for_another_reason(self):
        def stopped(record):
            for row in record["steps"]:
                row["publication_status"] = "STOPPED_ACCEPTED"
            listed = [{"step": row["step"], "reason": "nonlinear_max_iterations"} for row in record["steps"]]
            record["summary"]["publication_counts"].update(CONVERGED=0, STOPPED_ACCEPTED=len(listed))
            record["summary"]["stopped_steps"] = listed

        def light(record):
            record["steps"][-1]["contact_force_n"] *= 0.1

        for edit in (stopped, light):
            with self.subTest(edit=edit.__name__):
                self.assertRefused(self.judge_gel(control=self.gel_control(edit=edit)), "BROKEN_CONTROL")
        # Locking makes the press too shallow; one that is too deep shows something else.
        self.assertRefused(self.judge_gel(control=self.gel_control(depth=3.0)), "WRONG_CONTROL")

    def test_refuses_unfinished_control(self):
        def failed(record):
            record["steps"].append({"step": 9, "publication_status": "HARD_FAILURE", "load_n": 2.75})
            record["summary"].update(status="HARD_FAILURE", error="step 9", attempted_steps=9)
            record["summary"]["publication_counts"]["HARD_FAILURE"] = 1

        control = self.run_("E1b", "plane", without=["projected_area"], side=0.05, edit=failed, published=8)
        runs, paths = [self.run_("E1b", "plane")], (self.repo.path("gates"), self.repo.path("reference"))
        self.assertRefused(C.evaluate("E1b", runs, *paths, [control]), "BROKEN_CONTROL")

    def test_refuses_control_with_second_change(self):
        self.assertRefused(self.judge_gel(control=self.gel_control(precision="fp64")), "CONTROL_MISMATCH")

    def test_refuses_control_nobody_asked_for(self):
        self.assertRefused(self.judge_gel(control=self.gel_control() + self.gel_control()), "CONTROL_MISMATCH")

    def test_refuses_control_that_passes(self):
        self.assertRefused(self.judge_gel(control=self.gel_control(depth=0.97)), "CONTROL_PASSES")

    def test_refuses_inactive_control(self):
        self.assertRefused(self.judge_plane(control_side=0.01), "INACTIVE_CONTROL")

    def test_wall_control_must_miss_the_depth_it_gives_to_the_wall(self):
        self.assertEqual(self.judge_plane()["verdict"], "PASS")
        for depth in (1.0, 1.05, 0.9):
            with self.subTest(depth=depth):
                self.assertRefused(self.judge_plane(control_depth=depth), "WRONG_CONTROL")

    def test_feature_left_out_of_a_tested_run_is_diagnostic(self):
        run = self.run_("E1", "soft", without=["volume_average"])
        criteria = C.evaluate("E1", [run], self.repo.path("gates"), self.repo.path("reference"))
        self.assertEqual(criteria["verdict"], "PASS_DIAGNOSTIC")
        self.assertTrue(any("left out" in reason for reason in criteria["diagnostic_reasons"]))


class TestMonolithicTactileLayerTools(unittest.TestCase):
    def test_gel_forces_are_the_energy_gradient(self):
        rng = np.random.default_rng(0)
        topology = _slab_topology({"poisson": 0.45})
        x = _compressed(topology["rest_positions"], 0.1) + 1.0e-4 * rng.standard_normal((len(topology["fixed"]), 3))
        for averaged in (False, True):
            gel = C.Gel(topology, averaged)

            def energy(x, gel=gel, averaged=averaged):
                f, det = gel.determinants(x)
                change = det - 1
                volumetric = gel.volume * change**2
                if averaged:
                    share = np.zeros((2, gel.count))
                    for row, value in zip(share, (gel.volume, gel.volume * change), strict=True):
                        np.add.at(row, gel.tets, (value / 4)[:, None])
                    volumetric = share[1] ** 2 / share[0]
                invariant = (f**2).sum((1, 2))
                shear = gel.mu_hat / 2 * (invariant - 3 - np.log((invariant + 1) / 4))
                shear += gel.mu * (change**2 / 12 - change)
                return (gel.volume * shear).sum() + gel.bulk[0] / 2 * volumetric.sum()

            force = gel.forces(x)
            for _ in range(3):
                direction = rng.standard_normal(x.shape)
                slope = (energy(x + 1e-8 * direction) - energy(x - 1e-8 * direction)) / 2e-8
                self.assertAlmostEqual(slope / (force * direction).sum(), 1.0, places=5)

    def test_reference_system_is_the_derivative_of_the_energy(self):
        layer = reference.BondedLayer({"kind": "ball", "radius_m": 0.01}, 0.005, 5.0e5, 0.45, 1.0e10)
        rng = np.random.default_rng(0)
        x = 2.0e-6 * rng.standard_normal(layer.size + 1)
        x[-1] = 2.0e-4
        direction = rng.standard_normal(x.shape)
        residual, matrix = layer.system(x, 1.0)
        step = 1.0e-9
        ahead, behind = (layer.system(x + s * step * direction, 1.0)[0] for s in (1, -1))
        slope = (layer.energy(x + step * direction, 1.0) - layer.energy(x - step * direction, 1.0)) / (2 * step)
        self.assertAlmostEqual(slope / (residual @ direction), 1.0, places=5)
        change = (ahead - behind) / (2 * step)
        self.assertLess(np.linalg.norm(matrix @ direction - change), 1e-4 * np.linalg.norm(change))

    def test_reference_table_covers_the_committed_recipes(self):
        table = json.loads((COMMITTED / f"{NAMES['reference']}.json").read_text())
        gates = json.loads((COMMITTED / f"{NAMES['gates']}.json").read_text())
        self.assertLessEqual(set(gates), C.GATE_FIELDS)
        for scene in C.PRESSES:
            recipe = json.loads((COMMITTED / f"tactile_layer_{scene.lower()}_frozen_v1.json").read_text())
            self.assertEqual(recipe["scene"], scene)
            self.assertTrue(gates["controls"][scene])
            self.assertTrue(any(not spec.get("report_only") for spec in recipe["variants"].values()))
            C.check_pairs(recipe, gates)
            for control in gates["controls"][scene]:
                self.assertTrue(recipe["variants"][control["variant"]]["features"][control["without"]])
            for name, spec in recipe["variants"].items():
                self.assertTrue(spec.get("report_only") or name in gates["depth"], name)
                for load in spec["loads_n"] if spec.get("target", "gel") == "gel" else ():
                    self.assertLess(abs(C.reference_depth(table, recipe, name, load)[1]), gates["reference_own_error"])

    def test_reference_table_is_reproduced(self):
        """The committed table comes from this version of its script; the coarse solution of a row fits its error."""
        table = json.loads((COMMITTED / f"{NAMES['reference']}.json").read_text())
        self.assertEqual(table["script_sha256"], reference.script_sha256())
        row = table["rows"][0]
        self.assertEqual((row["input"]["indenter"]["kind"], row["input"]["poisson"]), ("ball", 0.3))
        coarse = reference.travels([row["input"]], 1)[0]
        self.assertAlmostEqual(coarse / row["depth_m"] - 1, row["own_error"], places=6)
        other = {**row["input"], "poisson": 0.45}
        self.assertGreater(abs(reference.travels([other], 1)[0] / row["depth_m"] - 1), 0.05)

    def test_meshes_are_closed_and_fill_their_volume(self):
        points, faces = scenes.punch_mesh(0.005, 5.0e-4)
        edges = np.concatenate([faces[:, [a, b]] for a, b in ((0, 1), (1, 2), (2, 0))])
        self.assertEqual({tuple(e) for e in edges}, {tuple(e[::-1]) for e in edges})
        self.assertEqual(len(np.unique(edges, axis=0)), len(edges))
        tri = points[faces]
        volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6
        self.assertAlmostEqual(volume / (np.pi * 0.005**2 * 4.0e-3), 1.0, delta=0.01)
        points, tets = scenes.gel_slab(GEL, 3)
        edges = points[tets[:, 1:]] - points[tets[:, :1]]
        volumes = np.linalg.det(edges) / 6
        self.assertGreater(volumes.min(), 0)
        self.assertAlmostEqual(volumes.sum() / np.prod(np.ptp(points, axis=0)), 1.0, places=9)

    def test_travel_is_the_depth_of_the_lowest_point(self):
        """The judge once added the start gap instead of removing it: 40 um too deep in every run."""
        for scene, variant in (("E1b", "plane"), ("E1", "nu045")):
            recipe = json.loads((COMMITTED / f"tactile_layer_{scene.lower()}_frozen_v1.json").read_text())
            options = {"device": "cpu", "precision": "fp64", "use_cuda_graph": False}
            press = scenes.PressScene(recipe, variant, {}, **options)
            for slide in (0.0, -1.0e-4):
                state = press.model.state()
                slides = (wp.array([value], dtype=float, device="cpu") for value in (slide, 0.0))
                newton.eval_fk(press.model, *slides, state)
                height = state.body_q.numpy()[0, 2] - (0.01 if scene == "E1" else 0.0)
                self.assertAlmostEqual(scenes.travel(slide, recipe["start_gap_m"]), -height, places=8)

    def test_runner_records_a_press_the_judge_can_read(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "run"
            recipe = COMMITTED / f"{NAMES['E1b']}.json"
            command = ["--recipe", str(recipe), "--variant", "plane", "--without", "projected_area", "--max-steps", "2"]
            run_tactile_layer.main([*command, "--precision", "fp32", "--device", "cpu", "--output", str(output)])
            run = C.load_run(output)
        self.assertEqual(run.summary["publication_counts"], {"CONVERGED": 2, "STOPPED_ACCEPTED": 0, "HARD_FAILURE": 0})
        self.assertEqual(C.record_problems(run), [])
        spec = run.manifest["recipe"]["variants"]["plane"]
        self.assertEqual(C.scene_problems(run.topology, run.manifest["recipe"], spec), [])
        features = run.manifest["features"]
        self.assertEqual(features, {"projected_area": False})
        self.assertEqual(C.option_problems(run.manifest["solver_options"], run.manifest["recipe"], spec, features), [])
        reasons = C.acceptance_problems(run)
        self.assertEqual(len(reasons), 4, reasons)


if __name__ == "__main__":
    unittest.main()
