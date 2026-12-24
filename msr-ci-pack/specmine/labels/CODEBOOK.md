# SpecMine CI codebook (v2, frozen 2026-12-14)

The same wording is used in three places: the labelling page, the LLM prompt (`specmine_ci.py`, `PROMPT_VERSION = "sm-v1"`) and the paper. v2 adds the three rules settled in the 30-spec pilot. Do not change it after the LLM run or after looking at results.

Read the excerpt shown in the page (the same text the LLMs see), not the live GitHub file.

| label | when | pilot examples |
|---|---|---|
| **ci** | The text describes or requires CI: a CI job, GitHub Actions or another CI workflow, a pipeline that runs automatically (on push, PR or release), required status checks or branch protection, or a design decision that relies on what runs in CI. One sentence is enough if it states such a decision or requirement. | "CI carries the cheap exactness regressions"; "must skip cleanly when no provider is available in CI"; downloading artifacts from GitHub Actions runs |
| **local_only** | Checks or tests, but no CI system or pipeline: run lint, tests, typecheck, build or coverage on a developer machine (often as a task or verification step), tasks that add or update automated tests, or "tests and linters must pass" without saying where they run. If CI is named only as a motivation, decide by the checks in the rest of the text (tick Borderline). | `make build` / `make lint` / `make test` pass; "add unit tests in tests/unit/"; "PRs need passing tests and linters" |
| **not_ci** | Not about CI or checks: false alarms (pipeline or workflow meaning something else, file or type names such as lint.go or CoverageTable, "CI Agent"), no check or test content, acceptance scenarios that describe behaviour without commands or test code (spec-kit "Independent Test"), product features that install hooks or gates for the tool's users, or CI named only in passing with no checks either (tick Borderline). | document-extraction "pipeline"; a spec-kit spec with only acceptance scenarios; `specweave init` installing pre-commit hooks for its users |

## Pilot rules (v1 → v2)

1. **Writing tests counts as checks.** Tasks that add or update automated tests are local_only, even when they don't say to run them.
2. **One sentence can be enough for ci** when it states a design decision or requirement about what runs in CI.
3. **Acceptance scenarios without commands or test code are not_ci.**
