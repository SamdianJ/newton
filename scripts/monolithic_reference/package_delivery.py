# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Build the wheel that another project installs, from a clean commit, with a record of what it holds.

    python -m scripts.monolithic_reference.package_delivery --output <new directory> [--record <verdict.json> ...]

The wheel is built from an export of HEAD, so untracked files cannot get in and the checkout stays as it is. Its version
ends in ``+g<commit>``, which ``newton.__version__`` returns after installation. The files under ``newton/`` are then
compared with the blobs of the commit, and the wheel may hold nothing else but its own metadata, whose name, version and
dependencies without an extra must be those of the commit: what was accepted in the checkout is what the wheel installs.

``delivery.json`` beside the wheel names the commit, the wheel's sha256, the acceptance records and the environment to
install it with. A record is a PASS of ``feature_verdict`` on a scene of the tactile layer, for this commit, in FP32 on
CUDA, with the judged result and the runs in the folder of the verdict, unchanged. Anything else is refused. The wheel is
``ACCEPTED`` with a record of every scene in ``SCENES``, and its environment is then that of the accepted runs.
Otherwise it is a ``DEVELOPMENT`` build, whose results are diagnostic.
"""

import argparse
import email
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "monolithic-delivery/1"
SCENES = ("E1", "E1T", "E1b", "E2", "E3")
"""Scenes whose acceptance the stage requires."""
PINNED = {"warp-lang": "warp", "numpy": "numpy"}
"""Distributions that the install command pins, and their names in the manifest of a run."""


def _git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout.strip()


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean_commit(root):
    """The HEAD of ``root``, which must have no changed or untracked file."""
    dirty = _git(root, "status", "--porcelain")
    if dirty:
        raise ValueError(f"{root} has uncommitted files, commit them first:\n{dirty}")
    return _git(root, "rev-parse", "HEAD")


def _check(path, digest, what):
    """Require the file at ``path`` to have the digest that ``what`` recorded."""
    if not path.is_file():
        raise ValueError(f"{path} is missing; {what} refers to it")
    if _sha256(path) != digest:
        raise ValueError(f"{path} has changed since {what} was written")


def accepted(paths, commit):
    """The records at ``paths`` as they enter ``delivery.json``, and the environment that their runs share."""
    entries, environments = {}, {}
    for path in map(Path, paths):
        record = json.loads(path.read_text())
        if record.get("schema") != "feature-verdict/1" or record.get("family") != "tactile-layer":
            raise ValueError(f"{path} is not a record of feature_verdict on the tactile layer")
        run, gates = record["run"], record["gates"]
        if run.get("source_sha") != commit:
            raise ValueError(f"{path} is of commit {run.get('source_sha')}, the wheel of {commit}")
        if run.get("precision") != "fp32" or not str(run.get("device")).startswith("cuda"):
            raise ValueError(f"{path} is of {run.get('precision')} on {run.get('device')}, not of fp32 on CUDA")
        open_gates = sorted(name for name, gate in gates.items() if gate.get("passed") is not True)
        if record["status"] != "PASS" or run.get("run_status") != "COMPLETE" or open_gates or not gates:
            raise ValueError(f"{path} says {record['status']}, {run.get('run_status')}, gates not passed: {open_gates}")
        judged = path.parent / Path(record["result"]["path"]).name
        _check(judged, record["result"]["sha256"], path.name)
        result = json.loads(judged.read_text())
        scene = result.get("scene")
        same = all(result.get(key) == run[key] for key in ("source_sha", "precision", "device", "run_status"))
        if scene not in SCENES or result.get("verdict") != "PASS" or not same:
            raise ValueError(f"{path} rests on {result.get('verdict')} of scene {scene}, which does not support it")
        if scene in entries:
            raise ValueError(f"{path} is a second record of {scene}")
        if not result["record_sha256"]:
            raise ValueError(f"{path} names no run")
        for folder, files in result["record_sha256"].items():
            folder_here = path.parent / Path(folder).name
            for name, digest in files.items():
                _check(folder_here / name, digest, path.name)
            manifest = json.loads((folder_here / "manifest.json").read_text())
            environments[f"{scene}/{Path(folder).name}"] = {
                "python": manifest["environment"]["python"],
                **{name: manifest["environment"][key] for name, key in PINNED.items()},
            }
        entries[scene] = {
            "scene": scene,
            "file": path.name,
            "sha256": _sha256(path),
            "precision": run["precision"],
            "device": run["device"],
            "runs": sorted(Path(folder).name for folder in result["record_sha256"]),
            "gates": len(gates),
        }
    if len({tuple(environment.values()) for environment in environments.values()}) > 1:
        raise ValueError(f"The accepted runs used different environments: {environments}")
    return [entries[scene] for scene in SCENES if scene in entries], next(iter(environments.values()), None)


def export(root, commit, target):
    """Write the tree of ``commit`` to ``target`` with the commit in its version, which is returned."""
    archive = target.with_suffix(".tar")
    _git(root, "archive", "--format=tar", f"--output={archive}", commit)
    with tarfile.open(archive) as tar:
        tar.extractall(target, filter="data")
    archive.unlink()
    project = target / "pyproject.toml"
    text, count = re.subn(
        r'^version = "([^"+]+)"$', rf'version = "\1+g{commit[:9]}"', project.read_text(), count=1, flags=re.M
    )
    if count != 1:
        raise ValueError(f"No plain version line in pyproject.toml of {commit}")
    project.write_text(text)
    return re.search(r'^version = "([^"]+)"$', text, flags=re.M)[1]


def dependencies(root, commit):
    """The packages that ``pyproject.toml`` of ``commit`` requires without an extra, spaces removed."""
    block = re.search(r"^dependencies = \[(.*?)^\]", _git(root, "show", f"{commit}:pyproject.toml"), flags=re.M | re.S)
    return sorted(re.sub(r"\s", "", line) for line in re.findall(r'^\s*"([^"]+)"', block[1] if block else "", re.M))


def check_wheel(wheel, root, commit, version):
    """Compare ``wheel`` with ``commit`` and return the number of its package files and the tool that built it."""
    expected = {}
    for line in _git(root, "ls-tree", "-r", "-z", commit, "--", "newton/").split("\0"):
        if line:
            head, name = line.split("\t", 1)
            expected[name] = head.split()[2]
    info = f"newton-{version}.dist-info/"
    with zipfile.ZipFile(wheel) as archive:
        names = [name for name in archive.namelist() if not name.endswith("/")]
        if len(set(names)) != len(names):
            raise ValueError(f"{wheel.name} holds a file twice")
        foreign = sorted(name for name in names if not name.startswith(("newton/", info)))
        if foreign:
            raise ValueError(f"{wheel.name} holds {len(foreign)} files beside the package, first {foreign[0]}")
        found = {}
        for name in names:
            if name.startswith("newton/"):
                data = archive.read(name)
                found[name] = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # what git calls the file
        different = sorted(n for n in expected.keys() | found.keys() if expected.get(n) != found.get(n))
        if different:
            raise ValueError(f"{len(different)} files of {wheel.name} differ from the commit, first {different[0]}")
        metadata, tags = (email.message_from_bytes(archive.read(info + name)) for name in ("METADATA", "WHEEL"))
    needs = [need for need in metadata.get_all("Requires-Dist", []) if "extra ==" not in need]
    stated = (metadata["Name"], metadata["Version"], sorted(re.sub(r"\s", "", need) for need in needs))
    if stated != ("newton", version, dependencies(root, commit)):
        raise ValueError(f"The metadata of {wheel.name} says {stated}, the commit something else")
    return len(found), tags["Generator"]


def _build(source, output):
    environment = {key: value for key, value in os.environ.items() if not key.startswith(("UV_", "PYTHON"))}
    subprocess.run(
        ["uv", "build", "--no-config", "--wheel", "--out-dir", str(output), str(source)], check=True, env=environment
    )


def package(root, output, records=(), build=_build):
    """Build the wheel of ``root`` into the new directory ``output`` and return its ``delivery.json``."""
    commit = clean_commit(root)
    entries, environment = accepted(records, commit)
    missing = [scene for scene in SCENES if scene not in {entry["scene"] for entry in entries}]
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"{output} exists already")
    with tempfile.TemporaryDirectory() as scratch:
        source, built = Path(scratch) / "newton-export", Path(scratch) / "built"
        built.mkdir()
        version = export(root, commit, source)
        build(source, built)
        (wheel,) = built.glob("*.whl")
        files, builder = check_wheel(wheel, root, commit, version)
        # Only a wheel that passed leaves the scratch directory.
        output.mkdir(parents=True)
        wheel = Path(shutil.move(wheel, output / wheel.name))
    if environment is None:
        environment = {
            "python": platform.python_version(),
            **{name: importlib.metadata.version(name) for name in PINNED},
        }
    delivery = {
        "schema": SCHEMA,
        "wheel": wheel.name,
        "sha256": _sha256(wheel),
        "version": version,
        "commit": commit,
        "tree": _git(root, "rev-parse", f"{commit}^{{tree}}"),
        "built_by": builder,
        "files_equal_to_commit": files,
        "status": "DEVELOPMENT" if missing else "ACCEPTED",
        "records": entries,
        "scenes_without_record": missing,
        "environment_of": "accepted runs" if entries else "packaging interpreter, nothing was accepted with it",
        "environment": environment,
        "install": " ".join(["uv pip install", wheel.name, *(f"{name}=={environment[name]}" for name in PINNED)]),
    }
    (output / "delivery.json").write_text(json.dumps(delivery, indent=1) + "\n")
    return delivery


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="a directory that does not exist yet")
    parser.add_argument("--record", type=Path, action="append", default=[], help="feature_verdict output of one scene")
    args = parser.parse_args(argv)
    print(json.dumps(package(ROOT, args.output, args.record), indent=1))


if __name__ == "__main__":
    main()
