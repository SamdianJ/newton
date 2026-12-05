# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Report unit tests over the time budget and slow tests that have become fast, from suite junit files.

    python -m scripts.monolithic_reference.check_test_budget <junit.xml> [<junit.xml> ...] [--budget 30]

Reads the junit files of a suite run (warm cache, so the times are test time, not compilation) and the slow list
(``newton/tests/monolithic_slow_tests.json``). Prints, sorted by time:

- ``OVER <seconds> <test id> <junit>``: a unit test (not in the slow list) that took longer than the budget;
- ``FAST <seconds> <test id> <junit>``: a slow-list test that ran within the budget (a candidate to return to unit);
- ``ABSENT <test id>``: a slow-list test that none of the junit files ran (renamed, removed, or not run);

then ``BUDGET over=<n> fast=<n> absent=<n> budget=<seconds>``. It only reports; the slow list changes only with
the user's approval (stage TT, PRD section 3). Skipped, failed and errored tests and junit ``_SubTest`` entries
are ignored. Exit 1 with a message on an unreadable junit or slow list.
"""

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from scripts.monolithic_reference import test_tiers

BUDGET_S = 30.0


def junit_times(path):
    """{test id: seconds} of the tests a junit file ran and passed (skipped, failed and errored tests and subtest
    entries left out: a slow test that fails early is not fast)."""
    times = {}
    for case in ET.parse(path).getroot().iter("testcase"):
        if case.get("classname") == "_SubTest" or any(
            case.find(t) is not None for t in ("skipped", "failure", "error")
        ):
            continue
        times[f"{case.get('classname')}.{case.get('name')}"] = float(case.get("time") or 0.0)
    return times


def report(junits, slow, budget=BUDGET_S):
    """(over, fast, absent): [(seconds, id, junit)], [(seconds, id, junit)], [id]."""
    over, fast, ran = [], [], set()
    for path in junits:
        for test, seconds in junit_times(path).items():
            ran.add(test)
            if test in slow and seconds <= budget:
                fast.append((seconds, test, str(path)))
            elif test not in slow and seconds > budget:
                over.append((seconds, test, str(path)))
    return sorted(over, reverse=True), sorted(fast, reverse=True), sorted(set(slow) - ran)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("junit", nargs="+", type=Path)
    parser.add_argument("--budget", type=float, default=BUDGET_S, help="seconds per unit test (default 30)")
    args = parser.parse_args(argv)
    try:
        slow = test_tiers.slow_tests()
        over, fast, absent = report(args.junit, slow, args.budget)
    except (OSError, ET.ParseError, ValueError) as error:
        print(f"check_test_budget: {error}", file=sys.stderr)
        return 1
    for seconds, test, path in over:
        print(f"OVER {seconds:.1f} {test} {path}")
    for seconds, test, path in fast:
        print(f"FAST {seconds:.1f} {test} {path}")
    for test in absent:
        print(f"ABSENT {test}")
    print(f"BUDGET over={len(over)} fast={len(fast)} absent={len(absent)} budget={args.budget:g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
