# SpecMine: CI and testing requirements in spec-driven development

One script, `specmine_ci.py`. Your supervisor runs it on the full dataset (see `../SUPERVISOR_RUN.md`). You do the human labelling meanwhile, then finish the analysis on your laptop.

## Research questions

| RQ | Question | Data |
|---|---|---|
| RQ1 | How many specs mention CI or testing requirements, and does this differ by SDD tool? | Keyword screen over all ~736k specs and OpenSpec artifacts; LLM labels on a stratified sample, weighted back to the population |
| RQ2 | Do those mentions turn into real CI, test files and completed test tasks? | Traceability index (`spec_links`, `openspec_code_refs`), task checkboxes, and each repo's CI config at the crawl end (GitHub API) |
| RQ3 | On the spec-touching PRs, do specs with CI mentions go with different CI outcomes or fewer fix-up commits? | PR layer (`pull_requests`, `pr_files`) plus check states and commit messages from the GitHub API |

## The label (codebook v2, frozen after the 30-spec pilot)

One label per spec: **ci** (describes or requires CI), **local_only** (checks or tests, but no CI), **not_ci**. The definitions are in `labels/CODEBOOK.md`. The same wording is used in the LLM prompt (`PROMPT_VERSION = "sm-v1"`) and in the labelling page.

## Your part: human labels (while the lab PC runs)

1. Open **`labels/specmine_label_tool.html`** in Chrome. This is your page with the pilot rules added to the definitions; the items are unchanged.
   *If you already labelled some items in the old page:* export the CSV there first, then load it here with **Restore / merge**. The browser keeps labels per file, so they don't carry over on their own.
2. Set **main** (310 items) as Coder 1. Label without looking at any model output. Export the CSV after every session into `labels/` (the name starts with `specmine_labels_`).
3. A second person labels the **103 items marked for Coder 2** (choose Coder 2 in the page) and exports their CSV into `labels/` too.

The `pilot30` labels in `labels/specmine_labels_c1_claude_pilot_draft.csv` were drafted by Claude and checked by Max. They only shaped the codebook and are never used as results (`score` uses the main set only).

## After the run: finish on your laptop

Copy the `outputs/full/` and `cache/full/` folders your supervisor sends into this folder, then:

```
pip install -r requirements.txt
python specmine_ci.py gold-import --mode full     merges the human CSVs; human-human kappa on the double-coded items
python specmine_ci.py score --mode full           LLMs and keywords vs your labels (the validation table)
```

If `agree` left split items (no judge model on the lab PC), it wrote **`labels/specmine_splits_tool.html`**. Label that set, export the CSV into `labels/`, and run `gold-import --mode full` again. Then:

```
python specmine_ci.py rq1 --mode full
python specmine_ci.py rq2 --mode full
python specmine_ci.py rq3 --mode full
python specmine_ci.py summary --mode full         every number in outputs/full/SUMMARY.md
```

## Design notes for the paper

* **Strata.** The keyword screen puts each spec in one of four strata: **explicit** (names a CI system, CI config or gate), **ci_word_only** (the bare word "CI"), **weak_only** (pipeline, workflow, lint, coverage, pre-commit, "tests must pass"), and **none**. The LLM sample is drawn per stratum × SDD tool, with a minimum per tool. Estimates are weighted back to the population: stratified ratio estimator with linearised 95% CIs.
* **Human items.** The 340 page items are labelled by the LLMs with exactly the excerpt the coders saw. They are used only for validation, never pooled into the estimates. They were drawn with the page's own strata, which agree with this script's on 84% of items; `score` reports both keyword baselines.
* **Excerpts.** The first 6,000 characters, plus up to 1,500 characters around later lines with CI or check words. A CI section near the end of a long spec is therefore not cut off.
* **RQ3 exposure.** A PR "mentions CI" when any spec it touches is in the explicit or ci_word_only stratum. `rq3_exposure_check.csv` shows how well that matches the LLM labels of 400 PR-touched specs.
* **Limitations to report.** Kiro specs are excluded (no content in the v1.0 archive). The traceability index lists code files only, never workflow YAML, so "links to CI" counts CI infrastructure code under `.github/`. Repo CI config is read at the last commit on or before the crawl end (2026-07-11). Fix-up commits are matched by a regex on commit headlines (`FIXUP` in the script), within the last 100 commits of each PR.

## Testing without models

`--dry-run` replaces the models with fake keyword "models". Use it on the sample (`--mode sample`, after `setup`) to try every step. Afterwards delete `outputs/sample/`.
