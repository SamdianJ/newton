# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test tiers of the Monolithic component tests: which tests a unit run selects (stage TT, PRD section 3).

    python -m scripts.monolithic_reference.test_tiers select --kind cpu-unit|cpu-affected|cuda-affected [--base B] [--head H]
    python -m scripts.monolithic_reference.test_tiers affected --base B [--head H]

Every test in ``newton/tests/test_monolithic_*.py`` is a unit test unless the slow list
(``newton/tests/monolithic_slow_tests.json``) names it; slow tests run only in the suite and the daily run.
``selection(kind, *, base, head)`` returns ``{"tests": [...], "expected_skips": [...], "slow": [...]}``:

- ``cpu-unit``: every test collected with CUDA hidden, minus the slow list (``base`` is ignored);
- ``cpu-affected``: the tests of the test files that ``base..head`` affects, collected with CUDA hidden, minus the
  slow list (``ci.py dev``);
- ``cuda-affected``: the CUDA tests (full name containing ``cuda`` or ``CUDA``, as ``-k cuda -k CUDA`` selects
  them) of the test files that ``base..head`` affects, collected with CUDA visible, minus the slow list.

``slow`` lists the slow-list tests the kind would otherwise select (reported as not run, never as skipped).

Test ids are ``Class.test_name``, as the newton.tests junit writes them; a duplicated id raises. A test file is
affected when it changed, or when it depends on a changed (also added or deleted) Python module directly or through
other modules at any depth: by an import (function-level imports and the runtime
``newton.solvers.experimental.monolithic`` alias included), or by a string literal that names the module (dotted,
as for ``python -m``, or as a path; a string naming a package depends on every module under it, as a code string
run in a child interpreter or ``pkgutil`` over the package does, for the Monolithic solver and reference script
packages only; docstrings do not count; a relative
``import_module(".x", __package__)`` is an import). A changed data file under ``newton/``, ``scripts/`` or
``asset/`` starts from every Python file whose source names it; a changed ``pyproject.toml`` or ``uv.lock`` affects
every test. The same rules as the harness's ``affected_tests.py``. ``cuda-affected`` needs CUDA in the collecting
process (without it no CUDA test is collected).

Expected skips are the selected tests skipped by a decorator where they are collected (CUDA-only classes, device
placeholders) and those the expected-skip list (``newton/tests/monolithic_expected_skips.json``) names for the
kind: tests that skip at run time for an environmental reason (an external asset, a CUDA-only path of a
CPU-registered test). A skip outside both is unexpected.

With ``head`` the checkout must be at that commit with a clean tree (the E2 judge also checks this); ``head=None``
uses the working tree as it is, uncommitted and untracked files included (``ci.py dev`` during development).
"""

import argparse
import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEST_DIR = "newton/tests"
TEST_PATTERN = "test_monolithic_*.py"
SLOW_LIST = "newton/tests/monolithic_slow_tests.json"
EXPECTED_SKIPS = "newton/tests/monolithic_expected_skips.json"
KINDS = ("cpu-unit", "cpu-affected", "cuda-affected")
REQUIRE_CUDA = True  # cuda-affected refuses a collecting process without CUDA (tooling tests turn it off)
# Modules a runtime import makes available under another name (newton/solvers.py loads the package lazily).
ALIASES = {"newton.solvers.experimental.monolithic": "newton._src.solvers.monolithic"}
SOURCE_ROOTS = ("newton", "scripts")
DEPENDENCY_FILES = ("pyproject.toml", "uv.lock")
DATA_ROOTS = (*SOURCE_ROOTS, "asset")
# A string naming one of these packages (or a package under them) depends on every module under it: they are the
# packages code iterates or imports by name (pkgutil, import_module, provenance hashing). Other package names in
# strings are file paths (ROOT / "newton") and add no dependency.
EXPANDED_PACKAGES = ("newton._src.solvers.monolithic", "scripts.monolithic_reference")
NAME = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+|(?:newton|scripts)/[\w./-]+")

COLLECT = r"""
import json, sys, unittest

loader = unittest.TestLoader()
suite = loader.discover(sys.argv[1], pattern=sys.argv[2], top_level_dir=".")


def walk(node):
    for item in node:
        if isinstance(item, unittest.TestSuite):
            yield from walk(item)
        else:
            yield item


rows = []
for case in walk(suite):
    name = type(case).__name__
    if name in ("_FailedTest", "ModuleImportFailure", "_ErrorHolder"):
        raise SystemExit(f"test collection failed: {case.id()}: {getattr(case, '_exception', '')}")
    method = getattr(case, case._testMethodName, None)
    skipped = bool(getattr(case, "__unittest_skip__", False) or getattr(method, "__unittest_skip__", False))
    rows.append({"id": f"{name}.{case._testMethodName}", "full": case.id(), "module": type(case).__module__,
                 "decorator_skip": skipped})
import warp as wp

print("TT_COLLECT_CUDA " + json.dumps(wp.is_cuda_available()))
print("COLLECT " + json.dumps(rows))
"""


def _git(*args):
    done = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed in {ROOT}: {done.stderr.strip()}")
    return done.stdout


def _check_head(head):
    if head is None:
        return
    current = _git("rev-parse", "HEAD").strip()
    status = _git("status", "--porcelain").splitlines()  # an untracked test file would be collected too
    if current != _git("rev-parse", "--verify", f"{head}^{{commit}}").strip() or status:
        raise RuntimeError(f"the checkout {ROOT} is at {current} with changes {status[:3]}, not a clean {head}")


def collect(cuda, *, require_cuda=False):
    """[{"id", "full", "module", "decorator_skip"}] of every Monolithic test, collected with CUDA visible or hidden;
    with ``require_cuda`` a collecting process that sees no CUDA device raises (it would collect no CUDA test)."""
    env = dict(os.environ)
    if cuda and env.get("CUDA_VISIBLE_DEVICES") == "":  # an inherited hidden GPU; a chosen device is kept
        del env["CUDA_VISIBLE_DEVICES"]
    if not cuda:
        env["CUDA_VISIBLE_DEVICES"] = ""
    done = subprocess.run(
        [sys.executable, "-B", "-c", COLLECT, TEST_DIR, TEST_PATTERN],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [line for line in done.stdout.splitlines() if line.startswith("COLLECT ")]
    if done.returncode != 0 or len(lines) != 1:
        raise RuntimeError(f"test collection failed ({done.returncode}): {done.stderr[-2000:]}")
    rows = json.loads(lines[0][len("COLLECT ") :])
    cuda_seen = [line for line in done.stdout.splitlines() if line.startswith("TT_COLLECT_CUDA ")]
    if require_cuda and cuda_seen != ["TT_COLLECT_CUDA true"]:
        raise RuntimeError("cuda-affected needs CUDA: the collecting process sees no CUDA device, so no CUDA test runs")
    seen = {}
    for row in rows:
        seen[row["id"]] = seen.get(row["id"], 0) + 1
    duplicated = sorted(i for i, n in seen.items() if n > 1)
    if duplicated:
        raise ValueError(f"duplicated test ids (rename a test class): {duplicated[:5]}")
    return rows


def _load_list(path, key, fields):
    """Entries of a tier list file; a malformed file raises naming the entry."""
    data = json.loads((ROOT / path).read_text())
    if data.get("schema") != 1 or not isinstance(data.get(key), list):
        raise ValueError(f"{path}: expected schema 1 with a list '{key}'")
    entries = {}
    for entry in data[key]:
        missing = [f for f in fields if not entry.get(f)]
        if missing or entry["id"] in entries:
            raise ValueError(f"{path}: entry {entry.get('id')!r} {'misses ' + str(missing) if missing else 'repeats'}")
        entries[entry["id"]] = entry
    return entries


def slow_tests():
    """{test id: entry} of the slow list (measured seconds, reason, what guards the function in the fast tier); an
    entry kept whole in slow must also name its fast-tier gap."""
    entries = _load_list(SLOW_LIST, "tests", ("id", "seconds", "reason", "guarded_by"))
    missing = sorted(i for i, e in entries.items() if e.get("disposition") == "whole" and not e.get("gap"))
    if missing:
        raise ValueError(f"{SLOW_LIST}: whole slow entries without a 'gap': {missing[:5]}")
    return entries


def runtime_skips(kind):
    """Test ids the expected-skip list allows to skip at run time in ``kind``."""
    entries = _load_list(EXPECTED_SKIPS, "skips", ("id", "kinds", "reason"))
    return {i for i, entry in entries.items() if kind in entry["kinds"]}


def changed_files(base, head):
    """Repository paths changed from ``base`` to ``head`` (or to the working tree, untracked files included)."""
    if head is None:
        changed = _git("diff", "--name-only", "--no-renames", base).splitlines()
        changed += _git("ls-files", "--others", "--exclude-standard").splitlines()
    else:
        changed = _git("diff", "--name-only", "--no-renames", base, head).splitlines()
    return sorted(set(changed))


def _module_name(path):
    parts = list(Path(path).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _imports(path, module, source):
    """Module names a file imports, at any level of the file, relative imports resolved; a relative
    ``importlib.import_module(".x", __package__)`` counts as an import."""
    package = module if path.endswith("__init__.py") else module.rpartition(".")[0]
    found = set()
    for node in ast.walk(ast.parse(source, filename=path)):
        if (
            isinstance(node, ast.Call)
            and getattr(node.func, "attr", getattr(node.func, "id", None)) == "import_module"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and node.args[0].value.startswith(".")
        ):
            name = node.args[0].value
            level = len(name) - len(name.lstrip("."))
            anchor = package.split(".")
            anchor = anchor[: len(anchor) - (level - 1)] if level > 1 else anchor
            found.add(".".join([*anchor, name.lstrip(".")]) if name.lstrip(".") else ".".join(anchor))
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                anchor = package.split(".")
                anchor = anchor[: len(anchor) - (node.level - 1)] if node.level > 1 else anchor
                base = ".".join([*anchor, node.module] if node.module else anchor)
            else:
                base = node.module or ""
            found.add(base)
            found.update(f"{base}.{alias.name}" for alias in node.names)
    return found


def _docstrings(tree):
    """The constant nodes that are module, class or function docstrings."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                found.add(id(first.value))
    return found


def _string_names(tree):
    """Dotted names and repository paths in a file's string literals (docstrings left out), as module candidates."""
    found, docstrings = set(), _docstrings(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            for token in NAME.findall(node.value):
                name = token
                if "/" in token:
                    name = token.rstrip("/").removesuffix(".py").removesuffix("/__init__").replace("/", ".")
                found.add(ALIASES.get(name, name))
    return found


def affected_test_files(changed, *, untracked=False):
    """Test files (repository paths) that the changed paths affect (the rules are in the module docstring); with
    ``untracked`` the working tree's untracked files are part of the graph.

    Importing ``a.b.c`` also runs the package ``a.b``; that edge counts only when the package's ``__init__.py``
    itself changed and is not followed further: the Monolithic package imports the whole solver, so following it
    would make every test depend on every solver module.
    """
    paths = [p for p in _git("ls-files", *SOURCE_ROOTS).splitlines() if p.endswith(".py")]
    if untracked:
        paths += _git("ls-files", "--others", "--exclude-standard", *SOURCE_ROOTS).splitlines()
    paths = sorted({p for p in paths if p.endswith(".py") and (ROOT / p).is_file()})
    tests = {p for p in paths if p.startswith(TEST_DIR + "/test_monolithic_") and "/" not in p[len(TEST_DIR) + 1 :]}
    if any(p in DEPENDENCY_FILES for p in changed):
        return sorted(tests)
    sources = {p: (ROOT / p).read_text(errors="replace") for p in paths}
    trees = {p: ast.parse(source, filename=p) for p, source in sources.items()}
    origins = {_module_name(p) for p in changed if p.endswith(".py") and p.split("/")[0] in SOURCE_ROOTS}
    known = {_module_name(p) for p in paths} | origins
    packages = {_module_name(p) for p in paths if p.endswith("__init__.py")}
    packages |= {_module_name(p) for p in changed if p.endswith("__init__.py")}
    importers, package_importers = {}, {}
    for path in paths:
        for imported in _imports(path, _module_name(path), sources[path]):
            name = ALIASES.get(imported, imported)
            if name in known:
                importers.setdefault(name, set()).add(path)
            parts = name.split(".")
            for i in range(1, len(parts)):
                if ".".join(parts[:i]) in packages:
                    package_importers.setdefault(".".join(parts[:i]), set()).add(path)
        for name in _string_names(trees[path]):
            # A package with or without __init__.py (scripts.monolithic_reference is a namespace package).
            below = [m for m in known if m.startswith(name + ".")] if name.startswith(EXPANDED_PACKAGES) else []
            if below and (name in packages or name not in known):
                targets = [name, *below] if name in known else below
            else:
                parts = name.split(".")
                prefix = next(
                    (".".join(parts[:i]) for i in range(len(parts), 0, -1) if ".".join(parts[:i]) in known), None
                )
                targets = [prefix] if prefix and prefix not in packages else []
            for target in targets:
                importers.setdefault(target, set()).add(path)
    queue = [i for origin in origins for i in importers.get(origin, ())]
    queue += [p for p in changed if p in sources]
    queue += [i for p in changed if p.endswith("__init__.py") for i in package_importers.get(_module_name(p), ())]
    for path in changed:
        if not path.endswith(".py") and path.split("/")[0] in DATA_ROOTS:
            name = Path(path).name
            queue += [p for p, source in sources.items() if name in source]
    reached = set()
    while queue:
        path = queue.pop()
        if path in reached:
            continue
        reached.add(path)
        queue.extend(importers.get(_module_name(path), ()))
    return sorted(reached & tests)


def _cuda_name(row):
    return "cuda" in row["full"] or "CUDA" in row["full"]


def selection(kind, *, base, head):
    """{"tests": [Class.test_name, ...], "expected_skips": [...]} a ``kind`` unit run selects at ``head``."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; expected one of {KINDS}")
    _check_head(head)
    slow = set(slow_tests())
    if kind == "cpu-unit":
        rows = collect(cuda=False)
    else:
        if base is None:
            raise ValueError(f"{kind} needs a base commit")
        files = {_module_name(p) for p in affected_test_files(changed_files(base, head), untracked=head is None)}
        if kind == "cpu-affected":
            rows = [r for r in collect(cuda=False) if r["module"] in files]
        else:
            rows = [r for r in collect(cuda=True, require_cuda=REQUIRE_CUDA) if r["module"] in files and _cuda_name(r)]
    allowed = runtime_skips("cpu-unit" if kind == "cpu-affected" else kind)
    selected = [r for r in rows if r["id"] not in slow]
    return {
        "tests": [r["id"] for r in selected],
        "expected_skips": sorted(r["id"] for r in selected if r["decorator_skip"] or r["id"] in allowed),
        "slow": sorted(r["id"] for r in rows if r["id"] in slow),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("select", help="print the selection as JSON")
    s.add_argument("--kind", choices=KINDS, required=True)
    s.add_argument("--base")
    s.add_argument("--head")
    a = sub.add_parser("affected", help="print the affected test files, one per line")
    a.add_argument("--base", required=True)
    a.add_argument("--head")
    args = parser.parse_args(argv)
    if args.command == "select":
        print(json.dumps(selection(args.kind, base=args.base, head=args.head), indent=1))
    else:
        _check_head(args.head)
        for path in affected_test_files(changed_files(args.base, args.head), untracked=args.head is None):
            print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
