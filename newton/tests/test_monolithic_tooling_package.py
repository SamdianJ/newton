# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The delivery wheel holds one clean commit and only acceptance records that support it."""

import json
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts.monolithic_reference import package_delivery

GATE = {"passed": True, "value": 0.0, "limit": 1.0}


def git(root, *args):
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True)


def zip_package(source, output, files=(), needs="warp-lang>=1.0", version=None):
    """Stand-in for ``uv build``, which needs its build backend from the network."""
    version = version or package_delivery.re.search(r'version = "(.+)"', (source / "pyproject.toml").read_text())[1]
    content = {str(path.relative_to(source)): path.read_bytes() for path in (source / "newton").rglob("*.py")}
    info = f"newton-{version}.dist-info"
    content[f"{info}/WHEEL"] = b"Wheel-Version: 1.0\nGenerator: stand-in 1\n"
    content[f"{info}/METADATA"] = (
        f"Metadata-Version: 2.4\nName: newton\nVersion: {version}\nRequires-Dist: {needs}\n"
        "Requires-Dist: pyglet>=2 ; extra == 'examples'\n\ntext\n"
    ).encode()
    content.update(files)
    with zipfile.ZipFile(output / "newton-1.0-py3-none-any.whl", "w") as wheel:
        for name, data in content.items():
            if data is not None:
                wheel.writestr(name, data)


class TestPackageDelivery(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)
        self.root, self.output = self.scratch / "checkout", self.scratch / "delivery"
        (self.root / "newton").mkdir(parents=True)
        (self.root / "newton/__init__.py").write_text("x = 1\n")
        (self.root / "pyproject.toml").write_text(
            '[project]\nname = "newton"\nversion = "1.0.dev0"\ndependencies = [\n    "warp-lang>=1.0",\n]\n'
        )
        git(self.root, "init", "-q")
        git(self.root, "add", "-A")
        git(self.root, "commit", "-qm", "first")
        self.commit = package_delivery.clean_commit(self.root)

    def record(self, scene="E1", name=None, warp="1.17.0", result=(), run=(), **changes):
        """Files of an accepted scene as the runner, the judge and ``feature_verdict`` leave them."""
        folder = self.scratch / (name or scene)
        (folder / "press").mkdir(parents=True)
        manifest = folder / "press/manifest.json"
        manifest.write_text(json.dumps({"environment": {"python": "3.12.1", "warp": warp, "numpy": "2.5.0"}}))
        (folder / "press/frames.npz").write_bytes(b"frames")
        files = {name: package_delivery._sha256(folder / "press" / name) for name in ("manifest.json", "frames.npz")}
        identity = {"source_sha": self.commit, "precision": "fp32", "device": "cuda:0", "run_status": "COMPLETE"}
        identity.update(run)
        judged = {"scene": scene, "verdict": "PASS", **identity}
        judged["record_sha256"] = {"/elsewhere/press": files}
        judged.update(result)
        (folder / "criteria.json").write_text(json.dumps(judged))
        record = {
            "schema": "feature-verdict/1",
            "family": "tactile-layer",
            "status": "PASS",
            "gates": {"depth": GATE},
            "result": {
                "path": "/elsewhere/criteria.json",
                "sha256": package_delivery._sha256(folder / "criteria.json"),
            },
            "run": identity,
        }
        record.update(changes)
        path = folder / "verdict.json"
        path.write_text(json.dumps(record))
        return path

    def package(self, records=(), build=zip_package):
        return package_delivery.package(self.root, self.output, records, build)

    def test_wheel_names_its_commit_and_records(self):
        delivery = self.package([self.record(scene) for scene in reversed(package_delivery.SCENES)])
        self.assertEqual(delivery, json.loads((self.output / "delivery.json").read_text()))
        self.assertEqual(delivery["version"], f"1.0.dev0+g{self.commit[:9]}")
        self.assertEqual((delivery["commit"], delivery["status"]), (self.commit, "ACCEPTED"))
        self.assertEqual((delivery["files_equal_to_commit"], delivery["built_by"]), (1, "stand-in 1"))
        self.assertEqual([entry["scene"] for entry in delivery["records"]], list(package_delivery.SCENES))
        self.assertEqual(delivery["records"][0]["runs"], ["press"])
        self.assertEqual(delivery["sha256"], package_delivery._sha256(self.output / delivery["wheel"]))
        # The environment is that of the accepted runs, whatever runs this test.
        self.assertEqual(delivery["environment"], {"python": "3.12.1", "warp-lang": "1.17.0", "numpy": "2.5.0"})
        self.assertIn("warp-lang==1.17.0 numpy==2.5.0", delivery["install"])
        # The version changes in the export only.
        self.assertEqual(package_delivery.clean_commit(self.root), self.commit)

    def test_without_every_scene_it_is_a_development_build(self):
        self.assertEqual(self.package()["status"], "DEVELOPMENT")
        self.output = self.scratch / "partial"
        delivery = self.package([self.record("E1"), self.record("E3")])
        self.assertEqual(delivery["status"], "DEVELOPMENT")
        self.assertEqual(delivery["scenes_without_record"], ["E1T", "E1b", "E2"])

    def test_uncommitted_files_are_refused(self):
        for name in ("newton/__init__.py", "newton/new.py"):
            with self.subTest(name):
                (self.root / name).write_text("x = 2\n")
                with self.assertRaisesRegex(ValueError, f"(?s)uncommitted files.*{name}"):
                    self.package()
                self.assertFalse(self.output.exists())
                git(self.root, "checkout", "-q", ".")

    def test_records_that_do_not_support_the_wheel_are_refused(self):
        cases = {
            "is of commit": {"run": {"source_sha": "0" * 40}},
            "of fp64 on cuda:0, not": {"run": {"precision": "fp64"}},
            "of fp32 on cpu, not": {"run": {"device": "cpu"}},
            "says FAIL, COMPLETE": {"status": "FAIL"},
            "says PASS, PARTIAL": {"run": {"run_status": "PARTIAL"}},
            r"not passed: \['depth'\]": {"gates": {"depth": GATE | {"passed": False}}},
            r"not passed: \['force'\]": {"gates": {"depth": GATE, "force": GATE | {"passed": None}}},
            r"not passed: \[\]": {"gates": {}},
            "not a record of feature_verdict": {"schema": "other"},
            "on the tactile layer": {"family": "cloth-observation"},
            "rests on FAIL of scene E1": {"result_file": {"verdict": "FAIL"}},
            "rests on PASS of scene E2F": {"result_file": {"scene": "E2F"}},
            "rests on PASS of scene E1,": {"result_file": {"precision": "fp64"}},
            "names no run": {"result_file": {"record_sha256": {}}},
        }
        for number, (message, changes) in enumerate(cases.items()):
            with self.subTest(message):
                judged = changes.pop("result_file", {})
                with self.assertRaisesRegex(ValueError, message):
                    self.package([self.record("E1", str(number), result=judged, **changes)])
                self.assertFalse(self.output.exists())

    def test_records_that_do_not_belong_together_are_refused(self):
        with self.assertRaisesRegex(ValueError, "a second record of E1"):
            self.package([self.record("E1"), self.record("E1", "again")])
        with self.assertRaisesRegex(ValueError, "used different environments.*1.18.0"):
            self.package([self.record("E2"), self.record("E3", warp="1.18.0")])
        path = self.record("E1b")
        for file in ("press/manifest.json", "press/frames.npz", "criteria.json"):
            with self.subTest(file):
                text = (path.parent / file).read_text()
                (path.parent / file).write_text(text + " ")
                with self.assertRaisesRegex(ValueError, f"{file} has changed since"):
                    self.package([path])
                (path.parent / file).write_text(text)
        (path.parent / "press/frames.npz").unlink()
        with self.assertRaisesRegex(ValueError, "frames.npz is missing"):
            self.package([path])

    def test_a_wheel_that_differs_from_the_commit_is_refused(self):
        def line_ends(source, output):
            """The export itself is changed, as a git configuration or a build step could do."""
            (source / "newton/__init__.py").write_bytes(b"x = 1\r\n")
            zip_package(source, output)

        def twice(source, output):
            zip_package(source, output)
            with zipfile.ZipFile(output / "newton-1.0-py3-none-any.whl", "a") as wheel, self.assertWarns(UserWarning):
                wheel.writestr("newton/__init__.py", "x = 1\n")

        def build(**options):
            return lambda source, output: zip_package(source, output, **options)

        differ = "differ from the commit, first newton/__init__.py"
        cases = {
            "missing": (differ, build(files={"newton/__init__.py": None})),
            "changed": (differ, build(files={"newton/__init__.py": b"x = 3\n"})),
            "line ends": (differ, line_ends),
            "added": ("differ from the commit, first newton/more.py", build(files={"newton/more.py": b""})),
            "twice": ("holds a file twice", twice),
            "path file": ("beside the package, first extra.pth", build(files={"extra.pth": b""})),
            "other package": ("first warp/__init__.py", build(files={"warp/__init__.py": b""})),
            "data": ("first newton-1.data/", build(files={"newton-1.data/purelib/newton/__init__.py": b""})),
            "dependency": ("the commit something else", build(needs="warp-lang==0.1")),
            "version": ("beside the package, first newton-0.0.dist-info", build(version="0.0")),
        }
        for name, (message, make) in cases.items():
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, message):
                    self.package(build=make)
                self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
