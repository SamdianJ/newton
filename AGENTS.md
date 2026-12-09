# Newton Development Guidelines

Read and follow the canonical [source code and public API guidelines](CODING_GUIDELINES.rst) before changing or reviewing Newton code. This file contains agent-specific workflow instructions; the linked guide is authoritative for coding and API design.
For reviews, also read and apply the [review guidelines](REVIEW_GUIDELINES.rst) and follow `.claude/skills/code-review-newton/SKILL.md`.

- Create a feature branch on your fork before committing—never commit directly to `main`. Give the pull request a concise, descriptive title.
- Use imperative mood in commit messages ("Fix X", not "Fixed X"), with a roughly 50-character subject and a body wrapped at 72 characters that explains what and why.
- Verify regression tests fail without the fix before committing.

Run `uvx pre-commit run -a` to lint and format before committing. Use `uv` for all commands; fall back to `venv` or `conda` only if `uv` is unavailable.

```bash
# Examples
uv sync --extra examples
uv run -m newton.examples basic_pendulum
```

## Tests

### Monolithic test policy

#### Admittance task publications

Admittance task runners may continue from valid `STOPPED_ACCEPTED`
publications under `current_iterate`. Count and report CONVERGED,
STOPPED_ACCEPTED and HARD_FAILURE separately, including stopped step
indices and reasons. Do not label STOPPED as converged. Apply physical
and task gates to every published frame; rollbacks, invalid feedback and
violated gates remain failures.

This task-specific policy does not change generic robot acceptance.
The default Franka/Sharpa physical recipe remains `physical_gates_v2.json`,
including its frozen stopped-fraction limits. Numerical component tests
still verify the mathematical properties they claim.

For Monolithic work, apply the following scope rules to the general testing instructions above. The authoritative stage workflow, directory layout, component map and commands are in [project.md](../../dev/monolithic/project.md).

- Give each development stage (including a substage such as P4j) its own worktree and branch from `SamiulJ/monolithic-refactor`. Define the goal and a stage PRD with at least one E2E test, then split it into PRs. Update stage documents and commit each completed PR. After stage-goal review, pass the PRD E2E and full-scene gates before merging into the integration branch.
- Organize tests around currently supported functionality: joint, tet, contact, collision, linear, SDF, solver lifecycle, assets, controls and tooling. Use functional names such as `test_monolithic_<component>_*.py`; do not introduce development-phase names such as `p2`, `p3` or `p4` for new tests.
- During development, run the unit tests a change affects (`ci.py dev` in the workspace: the `scripts.monolithic_reference.test_tiers` selection by imports at any depth, slow tests left out; add `--cuda` when a change touches CUDA paths). End every PR with the pr tier (`ci.py pr`): the CPU unit set, the CUDA unit tests affected since the trunk merge base, the quick regression windows and the frozen feature short E2E cases (`scripts/monolithic_reference/fixtures/pr_e2e_cases_frozen_v*.json`). The feature short E2E cases are a required regression check at every PR close. Ordinary CI discovers these tests through the existing Newton test runner. CPU and CUDA results, unavailable assets and skips must be reported accurately. Do not substitute a complete robot trajectory for a small regression reproducer.
- Every merged feature registers its guards in `scripts/monolithic_reference/fixtures/feature_guards.json`: unit test ids per device, a pr short E2E case and its daily CI job, or a recorded exemption with its reason; `check_feature_guards` checks the registry. A unit test that takes more than 30 s on CPU moves to `newton/tests/monolithic_slow_tests.json` with its reason recorded for the user's review; slow tests run in the suite and the daily, not in the unit tier.
- The quick regression (part of the pr tier) uses `scripts.monolithic_reference.run_quick_regression` to replay frozen snapshot windows (`scripts/monolithic_reference/fixtures/quick_cases_v*.json`) in FP64 and FP32 against frozen gates; the workspace launcher in project.md also runs the small tet cantilevers and the remote-tree task. The full suite (unit and slow tests), the FP32 stage set and each registered feature's full E2E run in the manually triggered daily CI run; the FP64 stage set and helix run in the manually triggered weekly. Neither runs after every PR.
- When a suite, stage, daily or weekly run exposes a new failure or a clear regression, its disposition must say whether it can be distilled into a mechanism component test, a quick snapshot window or a feature short E2E case, or why not (for example, it only appears after long trajectory accumulation). New or changed quick cases, short E2E cases, gate limits and snapshot captures are recorded with their evidence for the user's review; never loosen a frozen limit to obtain PASS.
- Maintain development documents under workspace `dev/monolithic/<stage>/` and current script usage under `dev/scripts/`. Keep test source in each stage worktree’s `newton/tests/` and existing scene runners in `scripts/monolithic_reference/`; do not migrate or duplicate test implementations into the workspace. Preserve Newton discovery and CI. Store results under workspace `dev/monolithic/test/results/<stage>/<PR-or-stage>/<run-id>/` and verify imports come from the tested worktree. External workspace documents and results are not included by a worktree commit; record their identity in the PR.
- Retire tests whose only purpose is guarding historical reports, obsolete diagnostic accounting, frozen source snapshots or retired implementations. Check imports, test registration and callers first. Move any still-valid mathematical, input-validation or safety assertions to the appropriate functional test before removing the historical file. Keep independent oracles, failure rollback and explicitly supported state/checkpoint compatibility coverage.
- The solver supports only C-IE contact, ArmijoOrResNorm acceptance and the spatial contact dataflow. Do not parameterize tests, oracles or runners over the retired C-EE/C-II laws, Armijo/ResNorm-only acceptance or the legacy dataflow. The complete-candidate pooled objective is an offline audit oracle only, constructed through `scripts.monolithic_reference.contact_routes.pooled_audit_route()`.
- The production Franka and recorded Sharpa FP64 trajectories (C-IE, ArmijoOrResNorm, CUDA production graphs) and the 64-box collision scene are a **manually triggered overnight regression**, entered with `scripts.monolithic_reference.run_regression --profile nightly`. The `dev` and `full` profiles run the two robot trajectories; `nightly` adds the collision scene. The default is FP64; `--precision fp32` runs the same cases on the same physical gates for per-scene FP32 qualification. Robot runs qualify on the frozen physical plausibility gates (`scripts/monolithic_reference/fixtures/physical_gates_v2.json`); comparison with the retained reference trajectories is diagnostic only, and new results need not match them. These profiles are explicit long runs, not a default local, commit or ordinary CI gate, and `dev` is not the small integration tier. Do not automatically launch any profile after a refactor, documentation change or component test failure. Do not add a schedule or provision runners as part of routine development.
- Run the overnight matrix serially on one GPU and inspect `summary.json`, `RESULTS.md` and case receipts after it finishes. A failed case must not prevent collection of the other cases. Preserve source/input/reference identities and the frozen physical gates; never weaken them to obtain PASS. Filtered runs remain PARTIAL; mixed source/input identities must not produce an aggregate PASS.
- Keep the retained reference trajectories immutable. The retained index still holds the ten historical FP64 recordings; only the C-IE/ArmijoOrResNorm Franka and Sharpa recordings are bound to current runs. By default, successful new recordings are deleted after their summaries and comparison results are saved; failed recordings remain for diagnosis. Use `--retain-recordings all` only when full new recordings are needed, and clean diagnostic output after review. Do not accumulate duplicate successful trajectories or commit large assets/logs.
- Report component checks and overnight results separately. Mark unexecuted checks NOT_RUN and bind results to the actual tested version; do not reuse another commit's PASS. Stopped is not convergence. FP32 runs (`--precision fp32`) and FP32 performance experiments are reported separately from the default FP64 regression, while current precision-safety component checks remain in the component suite.
- Respect explicit user instructions not to run tests. Static checks are not runtime acceptance. Commit each completed reviewable batch; push only when requested.

The commands below are general Newton examples; they do not authorize an automatic Monolithic long run.

```bash
uv run --extra dev -m newton.tests
uv run --extra dev -m newton.tests -k test_viewer_log_shapes           # specific test
uv run --extra dev -m newton.tests -k test_basic.example_basic_shapes  # example test
uv run --extra dev --extra torch-cu12 -m newton.tests                  # with PyTorch
```

```bash
# Benchmarks
uvx --with virtualenv asv run --launch-method spawn main^!
```

## PR Instructions

- If opening a pull request on GitHub, use the template in `.github/PULL_REQUEST_TEMPLATE.md`.
- Follow `changelog/README.md`: add a Towncrier fragment for user-facing changes instead of editing `CHANGELOG.md` directly. A `.skip` reason is optional for changes without user-facing impact.
- Preview fragments with `uvx --from towncrier==25.8.0 towncrier build --draft --version X.Y.Z --date YYYY-MM-DD`.

## Examples

- Follow the `Example` class format.
  - Implement `test_final()` or `test_post_step()`; an example may implement both.
  - In test mode, `test_post_step()` runs after each simulation step and `test_final()` runs after the example completes.
- Register the example in `README.md` with its `python -m newton.examples <name>` command and a 320x320 JPEG screenshot.
