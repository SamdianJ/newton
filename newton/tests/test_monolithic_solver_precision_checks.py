# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Hold the FP32 solver to both sides of the precision check set.

Each required case must cover its real rounding noise (no stall) and still
resolve its small load (a Newton update and the FP64 or physical response).
Cases join this list when a change makes them pass; none is ever removed to
obtain a pass. The full set, including cases not yet required, is run by
``scripts.monolithic_reference.run_precision_checks``.
"""

import unittest

import warp as wp

from scripts.monolithic_reference.run_precision_checks import FAMILIES, iter_cases

# Short CPU cases; the n=128 cantilevers and stiff-bulk tet run only in the full set.
REQUIRED = (
    "cable_cantilever/0deg/n16/ramp_first",
    "cable_cantilever/0deg/n16/full",
    # PR-02: split-form curvature and its operand bound (failed at 3b3c7417).
    "cable_cantilever/30deg/n16/ramp_first",
    "cable_cantilever/45deg/n16/ramp_first",
    "cable_twist/0deg/n16",
    "cable_twist/45deg/n16",
    "shell_patch/0deg/small",
    "shell_patch/30deg/small",
    "moving_tet/g0.05/vx0",
    "moving_tet/g9.81/vx0",
    "moving_tet/g9.81/vx1",
    # PR-05: relative tolerances follow the predictor's residual (failed at 3b3c7417).
    "moving_tet/g0.05/vx1",
    "moving_tet/g0.05/vx100",
    "moving_tet/g9.81/vx100",
    "tet_noise/nu0.3/stretch1",
    "tet_noise/nu0.3/stretch1.2",
    "tet_noise/nu0.49/stretch1",
    "tet_noise/nu0.499/stretch1",
    # PR-04: split volume and area changes with step-sized rounding bounds. The noise
    # cases failed at 3b3c7417 (tet) or before the membrane change (shell); the
    # resolution cases failed with a bound taken from the full strain's operands.
    "tet_noise/nu0.49/stretch1.2",
    "tet_noise/nu0.499/stretch1.2",
    *(f"tet_resolution/nu{nu}/stretch1/strain{s}" for nu in ("0.3", "0.49", "0.499") for s in ("1e-06", "0.0001")),
    *(f"tet_resolution/nu{nu}/stretch1.2/strain0.0001" for nu in ("0.3", "0.49", "0.499")),
    *(f"shell_noise/nu{nu}/stretch{t}" for nu in ("0.3", "0.49") for t in ("1", "1.2")),
    *(f"shell_resolution/nu{nu}/stretch1/strain{s}" for nu in ("0.3", "0.49") for s in ("1e-06", "0.0001")),
    *(f"shell_resolution/nu{nu}/stretch1.2/strain0.0001" for nu in ("0.3", "0.49")),
    # PR-07: elements turned without strain. The tet stress terms round with the
    # rotation in h, not with the cancelled stress (noise failed at 62fb5f9d up to
    # 12x); a 1e-6 strain on a turned tet is below that rounding (P8b2-L3).
    *(
        f"tet_noise/nu{nu}/stretch{t}/rot{r}"
        for r in ("30", "90")
        for nu in ("0.3", "0.49", "0.499")
        for t in ("1", "1.2")
    ),
    *(
        f"tet_resolution/nu{nu}/stretch{t}/strain0.0001/rot{r}"
        for r in ("30", "90")
        for nu in ("0.3", "0.49", "0.499")
        for t in ("1", "1.2")
    ),
    # P14 PR-01b: turned about a coordinate axis, where the cofactor's own terms cancel (noise failed at 4e45297c
    # up to 11x).
    *(
        f"{family}/rot{r}"
        for r in ("x30", "y30", "z30", "z90")
        for nu in ("0.3", "0.49", "0.499")
        for t in ("1", "1.2")
        for family in (f"tet_noise/nu{nu}/stretch{t}", f"tet_resolution/nu{nu}/stretch{t}/strain0.0001")
    ),
    *(f"shell_noise/nu{nu}/stretch{t}/rot{r}" for r in ("30", "90") for nu in ("0.3", "0.49") for t in ("1", "1.2")),
    *(
        f"shell_resolution/nu{nu}/stretch1/strain{s}/rot{r}"
        for r in ("30", "90")
        for nu in ("0.3", "0.49")
        for s in ("1e-06", "0.0001")
    ),
    *(f"shell_resolution/nu{nu}/stretch1.2/strain0.0001/rot{r}" for r in ("30", "90") for nu in ("0.3", "0.49")),
)


# The required cases run in one class per group, so a parallel CPU job runs the groups side by side; together the
# groups check every required case exactly once per device. One frozen case takes about 26 s on CPU by itself, so
# it is a group of its own (user decision 2026-12-06): {group: (check-set families, case filter)}.
LONG_CASE = "cable_cantilever/0deg/n16/full"
GROUPS = {
    "cable_n16_full": (("cable_cantilever",), lambda name: name == LONG_CASE),
    "cable_patch_and_moving_tet": (
        ("cable_cantilever", "cable_twist", "shell_patch", "moving_tet"),
        lambda name: name != LONG_CASE,
    ),
    "tet_and_shell": (("tet_noise", "tet_resolution", "shell_noise", "shell_resolution"), lambda name: True),
}


def required_cases(group):
    """The required cases of one group, in the order of ``REQUIRED``."""
    families, keep = GROUPS[group]
    return [name for name in REQUIRED if name.split("/", 1)[0] in families and keep(name)]


class TestPrecisionCheckGroups(unittest.TestCase):
    def test_groups_partition_required(self):
        """Check every required case in exactly one group, of known families."""
        self.assertEqual(len(REQUIRED), len(set(REQUIRED)))
        self.assertIn(LONG_CASE, REQUIRED)
        self.assertLessEqual({family for families, _ in GROUPS.values() for family in families}, set(FAMILIES))
        self.assertEqual(sorted(name for group in GROUPS for name in required_cases(group)), sorted(REQUIRED))


class _RequiredCases:
    device = "cpu"
    group = None

    def test_required_cases_pass_both_sides(self):
        """Pass coverage and resolution on every required case of this group."""
        required = required_cases(self.group)
        self.assertTrue(required)
        cases = {name: run for name, _, run in iter_cases(families=GROUPS[self.group][0], device=self.device)}
        self.assertLessEqual(set(required), set(cases))
        for name in required:
            with self.subTest(case=name):
                judgement = cases[name]()["judgement"]
                self.assertTrue(judgement["PASS"], judgement)


class TestPrecisionChecksCableN16Full(_RequiredCases, unittest.TestCase):
    group = "cable_n16_full"


class TestPrecisionChecksCablePatchAndMovingTet(_RequiredCases, unittest.TestCase):
    group = "cable_patch_and_moving_tet"


class TestPrecisionChecksTetAndShell(_RequiredCases, unittest.TestCase):
    group = "tet_and_shell"


@unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
class TestPrecisionChecksCableN16FullCUDA(TestPrecisionChecksCableN16Full):
    device = "cuda:0"


@unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
class TestPrecisionChecksCablePatchAndMovingTetCUDA(TestPrecisionChecksCablePatchAndMovingTet):
    device = "cuda:0"


@unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
class TestPrecisionChecksTetAndShellCUDA(TestPrecisionChecksTetAndShell):
    device = "cuda:0"


if __name__ == "__main__":
    unittest.main()
