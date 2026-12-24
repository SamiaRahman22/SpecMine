#!/usr/bin/env python3
"""
SpecMine: CI and testing requirements in spec-driven development (MSR 2027 Mining Challenge)
==========================================================================================

One script, one step per command. Every step saves its output, so you can stop and rerun.

    python specmine_ci.py setup            check packages, download the data, print row counts
    python specmine_ci.py screen           keyword screen over every spec -> strata (no LLM)
    python specmine_ci.py prepare          pick the items the LLMs label (stratified sample + the human items)
    python specmine_ci.py llm-test         2 items per model, to check Ollama works
    python specmine_ci.py label            every model labels every item (resumable)
    python specmine_ci.py agree            Fleiss' kappa, 3-of-4 consensus, judge or hand-settled splits
    python specmine_ci.py github           GitHub API: repo CI config (RQ2) and PR checks/commits (RQ3); needs a token
    python specmine_ci.py rq1              RQ1: how many specs mention CI / testing, by SDD tool
    python specmine_ci.py rq2              RQ2: do the mentions turn into real CI, test files and done test tasks?
    python specmine_ci.py rq3              RQ3: PRs: CI outcomes and fix-up commits, by CI mention
    python specmine_ci.py gold-import      merge the human label CSVs (main set, second coder, splits)
    python specmine_ci.py score            LLMs and keywords vs the human labels
    python specmine_ci.py summary          SUMMARY.md with every number for the paper
    python specmine_ci.py all              setup screen prepare label agree github rq1 rq2 rq3 summary

Options:  --mode sample|full   (default: sample)     --dry-run  (fake keyword "models", to test the LLM steps)
          --models m1,m2       (label: only these models)

Units: every spec file of the broad census (spec_files + spec contents) and every OpenSpec change artifact
(proposal.md / design.md / tasks.md, table openspec_artifact_files). Kiro artifacts are not used: the v1.0
archive ships them without content.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", module="statsmodels")

# =====================================================================================================
# 0. SETTINGS  -- the only part you normally edit
# =====================================================================================================
SETTINGS = dict(
    SAMPLE_REPO="https://github.com/shyamagarwal13/specmine-official",
    HF_REPO="ShyAgarwal/specmine",           # Parquet mirror of the full dataset
    ZENODO_RECORD="22102779",                # full dataset, also has the spec-contents JSONL
    FULL_DIR=os.environ.get("SM_FULL_DIR", ""),   # folder with the full dataset; "" = data/full
    DATASET_VERSION="SpecMine v1.0 (July 2026 snapshot), Zenodo DOI 10.5281/zenodo.22102779",
    CRAWL_END="2026-07-11",

    # --- LLM panel (free, local, through Ollama) ---
    LLM_BACKEND="ollama",
    OLLAMA_HOST=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
    OLLAMA_MODELS=["llama3.1:8b", "gemma3:12b", "mistral:7b", "phi4:14b"],
    OLLAMA_JUDGE=None,                       # e.g. "gemma3:27b" on a GPU with >= 24 GB; None = settle splits by hand
    OLLAMA_WORKERS=4,                        # parallel requests (set OLLAMA_NUM_PARALLEL to the same number)
    OLLAMA_NUM_CTX=8192,
    LLM_ACCEPT_SHARE=0.75,                   # 3 of 4 models must agree

    # --- what the LLMs label ---
    PER_STRATUM={"sample": 150, "full": 600},  # random specs per keyword stratum (RQ1 prevalence)
    MIN_PER_TOOL=15,                         # each SDD tool gets at least this many per stratum (if it has them)
    PR_SPECS={"sample": 150, "full": 400},   # extra random PR-touched specs (checks the keyword exposure in RQ3)
    EXCERPT_HEAD=6000,                       # characters from the top of the spec ...
    EXCERPT_TAIL=1500,                       # ... plus up to this many characters around later CI/test lines

    # --- GitHub API (RQ2 repo CI config, RQ3 PR checks); token: GITHUB_TOKEN env var or .env file ---
    GH_REPO_BATCH=25,
    GH_PR_BATCH=15,
    RQ2_MAX_REPOS={"sample": None, "full": 4000},

    RANDOM_SEED=2027,
)
PROMPT_VERSION = "sm-v1"   # sm-v1: codebook after the 30-spec pilot (2026-12-14)


def configure(mode: str):
    c = SimpleNamespace(**SETTINGS)
    c.MODE = mode
    c.PROJECT_DIR = Path(__file__).resolve().parent
    c.DATA_DIR = {"sample": c.PROJECT_DIR / "data" / "specmine-official",
                  "full": Path(c.FULL_DIR) if c.FULL_DIR else c.PROJECT_DIR / "data" / "full"}[mode]
    c.OUT_DIR = c.PROJECT_DIR / "outputs" / mode
    c.LLM_DIR = c.OUT_DIR / "llm"
    c.CACHE_DIR = c.PROJECT_DIR / "cache" / mode
    c.LABEL_DIR = c.PROJECT_DIR / "labels"
    for d in (c.OUT_DIR, c.LLM_DIR, c.CACHE_DIR, c.LABEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
    return c


config = configure("sample")


def show(df, title: str = ""):
    if title:
        print(f"\n--- {title} ---")
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.max_colwidth", 60):
        print(df if not isinstance(df, pd.DataFrame) else df.to_string())


def record(key: str, value):
    p = config.OUT_DIR / "results.json"
    d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    d[key] = value.item() if hasattr(value, "item") else value
    p.write_text(json.dumps(d, indent=1, sort_keys=True), encoding="utf-8")


def save(df: pd.DataFrame, name: str):
    df.to_csv(config.OUT_DIR / f"{name}.csv", index=False, encoding="utf-8")
    print(f"  saved outputs/{config.MODE}/{name}.csv")


def item_id(repo: str, path: str) -> str:
    """Same id as the SpecMine labelling page: "S" + md5("repo|path")[:10]."""
    return "S" + hashlib.md5(f"{repo}|{path}".encode("utf-8")).hexdigest()[:10]


# =====================================================================================================
# 1. DATA
# =====================================================================================================
TABLES = ["spec_files", "spec_links", "openspec_artifact_files", "openspec_code_refs", "pull_requests", "pr_files"]


def _table_files(name: str) -> list[Path]:
    """Parquet files of one table, whatever the layout (data/<t>.parquet, <t>/part-0.parquet, <t>-00000-of-00003.parquet)."""
    out = []
    rx = re.compile(rf"^{re.escape(name)}(?:[-_.](?:\d|part|train|of).*)?$")
    for p in config.DATA_DIR.rglob("*.parquet"):
        parts = [q for q in p.relative_to(config.DATA_DIR).parts[:-1]]
        if name in parts or rx.match(p.stem):
            out.append(p)
    return sorted(out)


def read_table(name: str, columns: list[str] | None = None, where: str = "") -> pd.DataFrame:
    import duckdb
    files = _table_files(name)
    if not files:
        raise FileNotFoundError(f"table {name}: no parquet files under {config.DATA_DIR}")
    lst = ", ".join("'" + f.as_posix().replace("'", "''") + "'" for f in files)
    have = set(duckdb.sql(f"DESCRIBE SELECT * FROM read_parquet([{lst}], union_by_name=true)").df().column_name)
    cols = "*" if columns is None else ", ".join(c for c in columns if c in have)
    return duckdb.sql(f"SELECT {cols} FROM read_parquet([{lst}], union_by_name=true) {where}").df()


def iter_table(name: str, columns: list[str], where: str = "", chunk: int = 20000):
    import duckdb
    files = _table_files(name)
    lst = ", ".join("'" + f.as_posix().replace("'", "''") + "'" for f in files)
    con = duckdb.connect()
    res = con.execute(f"SELECT {', '.join(columns)} FROM read_parquet([{lst}], union_by_name=true) {where}")
    while True:
        df = res.fetch_df_chunk(max(1, chunk // 2048))
        if df is None or len(df) == 0:
            break
        yield df


def _spec_text_sources():
    """Where the raw spec Markdown lives: specs.jsonl(.gz) (sample, Zenodo) or a Parquet table with
    file_url_sha16 + content (if a mirror ships it that way)."""
    js = [p for p in config.DATA_DIR.rglob("*.jsonl*") if "spec" in p.name.lower() and "kiro" not in p.name.lower()]
    if js:
        return "jsonl", sorted(js)
    import pyarrow.parquet as pq
    hits = []
    for p in config.DATA_DIR.rglob("*.parquet"):
        try:
            names = set(pq.read_schema(p).names)
        except Exception:
            continue
        if {"file_url_sha16", "content"} <= names:
            hits.append(p)
    return ("parquet", sorted(hits)) if hits else (None, [])


def iter_spec_texts():
    """Yield {file_url_sha16, repo_name, file_path, spec_tool, spec_role, content} for every broad-census spec."""
    kind, files = _spec_text_sources()
    if kind == "jsonl":
        for f in files:
            op = gzip.open if f.suffix == ".gz" else open
            with op(f, "rt", encoding="utf-8") as fh:
                for line in fh:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue
    elif kind == "parquet":
        import pyarrow.parquet as pq
        for f in files:
            pf = pq.ParquetFile(f)
            cols = [c for c in ("file_url_sha16", "repo_name", "file_path", "spec_tool", "spec_role", "content")
                    if c in pf.schema_arrow.names]
            for b in pf.iter_batches(batch_size=5000, columns=cols):
                yield from b.to_pylist()
    else:
        raise FileNotFoundError("No spec contents found (specs.jsonl.gz). Run setup, or put the file in " + str(config.DATA_DIR))


def iter_units(only: set[str] | None = None):
    """Every unit with its text: broad-census specs, then OpenSpec change artifacts.
    only = a set of item_ids to keep (for building excerpts)."""
    meta = read_table("spec_files", ["file_url_sha16", "repo_name", "file_path", "spec_tool"])
    meta = meta.set_index("file_url_sha16")
    for r in iter_spec_texts():
        h = r.get("file_url_sha16")
        repo, path, tool = r.get("repo_name"), r.get("file_path"), r.get("spec_tool")
        if (not repo or not path or not tool) and h in meta.index:
            m = meta.loc[h]
            repo, path, tool = repo or m.repo_name, path or m.file_path, tool or m.spec_tool
        if not repo or not path:
            continue
        iid = item_id(repo, path)
        if only is not None and iid not in only:
            continue
        yield dict(item_id=iid, layer="spec", sha16=h, repo_name=repo, file_path=path, tool=tool or "unknown",
                   kind=r.get("spec_role") or "spec.md", text=r.get("content") or "")
    for df in iter_table("openspec_artifact_files", ["repo_name", "file_path", "kind", "content"],
                         "WHERE content IS NOT NULL"):
        for repo, path, kind, text in df.itertuples(index=False, name=None):
            iid = item_id(repo, path)
            if only is not None and iid not in only:
                continue
            yield dict(item_id=iid, layer="openspec_artifact", sha16=None, repo_name=repo, file_path=path,
                       tool="openspec", kind=kind, text=text or "")


# =====================================================================================================
# 2. KEYWORD SCREEN (strata), TASKS, PATHS
# =====================================================================================================
R = lambda p: re.compile(p, re.I | re.M)
# explicit: names a CI system, CI config or CI gate
STRONG = R(r"\bCI/CD\b|\bgithub actions?\b|\.github/workflows|\bgitlab[- ]?ci\b|\bjenkins(?:file)?\b|\bcircle ?ci\b|"
           r"\btravis(?:-ci)?\b|\bcontinuous (?:integration|delivery|deployment)\b|\bstatus checks?\b|"
           r"\brequired checks?\b|\bbranch protection\b|\bazure pipelines\b|\bbuildkite\b")
CI_WORD = re.compile(r"\bCI\b")                                   # case-sensitive: the bare acronym
# weak: words that often but not always mean checks or CI
WEAK = R(r"\bpipelines?\b|\bworkflows?\b|\bpre-commit\b|\bhusky\b|\blint\w*|\bcoverage\b|\btests? (?:must|should|shall) pass")
# testing vocabulary (for the keyword "testing mention" baseline)
TESTING = R(r"\b(?:unit|integration|e2e|end[- ]to[- ]end|regression|smoke|snapshot|contract|acceptance|component) tests?\b|"
            r"\btest (?:suite|cases?|harness|fixtures?|runner|coverage)\b|\b(?:pytest|jest|vitest|mocha|playwright|cypress|"
            r"junit|rspec|phpunit|xunit|nunit|go test|cargo test)\b|\b(?:npm|pnpm|yarn|bun) (?:run )?test\b|\bmake test\b|"
            r"\b(?:tdd|test[- ]driven)\b")
STRATA = ["explicit", "ci_word_only", "weak_only", "none"]
STRATUM_RANK = {s: i for i, s in enumerate(STRATA)}


def stratum_of(text: str) -> str:
    if STRONG.search(text):
        return "explicit"
    if CI_WORD.search(text):
        return "ci_word_only"
    if WEAK.search(text):
        return "weak_only"
    return "none"


_TASK = re.compile(r"^\s*[-*+]\s+\[([ xX])\]\s+(.*)$")
_FENCE = re.compile(r"^\s*(```|~~~)")
TEST_TASK = R(r"\b(?:tests?|testing|tested|e2e|end-to-end|coverage|pytest|jest|vitest|playwright|regression|lint\w*|typecheck|tsc)\b")
CI_TASK = re.compile(STRONG.pattern + r"|(?-i:\bCI\b)|\bworkflows?\b|\bpipelines?\b|\bpre-commit\b|\bhusky\b", re.I | re.M)


def task_counts(md: str) -> dict:
    n = d = nt = ntd = nc = ncd = 0
    fence = False
    for line in (md or "").splitlines():
        if _FENCE.match(line):
            fence = not fence
            continue
        m = None if fence else _TASK.match(line)
        if not m:
            continue
        done = m.group(1).lower() == "x"
        n += 1; d += done
        if TEST_TASK.search(m.group(2)):
            nt += 1; ntd += done
        if CI_TASK.search(m.group(2)):
            nc += 1; ncd += done
    return dict(n_tasks=n, n_tasks_done=d, n_test_tasks=nt, n_test_tasks_done=ntd, n_ci_tasks=nc, n_ci_tasks_done=ncd)


# paths in a repository (spec links, OpenSpec code refs, PR files)
TEST_PATH = re.compile(r"(?:^|/)(?:tests?|__tests__|e2e|testing|integration[-_]tests?)/|(?:_test|\.test|_spec|\.spec)\.[A-Za-z]+$|"
                       r"(?:^|/)test_[^/]+\.py$|Tests?\.(?:java|kt|cs|swift)$", re.I)
CI_PATH = re.compile(r"(?:^|/)\.github/workflows/|(?:^|/)\.gitlab-ci\.ya?ml$|(?:^|/)\.circleci/|(?:^|/)\.travis\.ya?ml$|"
                     r"(?:^|/)Jenkinsfile$|(?:^|/)azure-pipelines\.ya?ml$|(?:^|/)\.buildkite/|(?:^|/)bitbucket-pipelines\.ya?ml$|"
                     r"(?:^|/)\.(?:forgejo|gitea)/workflows/|(?:^|/)\.drone\.ya?ml$|(?:^|/)\.woodpecker", re.I)
HOOK_PATH = re.compile(r"(?:^|/)\.pre-commit-config\.ya?ml$|(?:^|/)\.husky/|(?:^|/)lefthook\.ya?ml$|(?:^|/)\.lintstagedrc", re.I)


def is_test_path(p) -> int:
    return int(bool(TEST_PATH.search(str(p or ""))) and not re.search(r"(?:^|/)specs?/", str(p or ""), re.I))


def is_ci_path(p) -> int:
    return int(bool(CI_PATH.search(str(p or ""))))


# spec_links only indexes code files (.js, .py, ...), never workflow YAML, so for links we count CI infrastructure
# code too: scripts and actions under .github/ (workflow scripts, composite actions, generated-workflow sources)
CI_INFRA = re.compile(CI_PATH.pattern + r"|(?:^|/)\.github/(?:workflows[^/]*|actions|scripts)/", re.I)


def is_ci_infra_path(p) -> int:
    return int(bool(CI_INFRA.search(str(p or ""))))


# =====================================================================================================
# 3. LLM LABELLING (codebook, items, backends, consensus)
# =====================================================================================================
RELEVANCE = {
    "ci": "The text describes or requires CI: a CI job, GitHub Actions or another CI workflow, a pipeline that runs "
          "automatically (on push, PR or release), required status checks or branch protection, or a design decision "
          "that relies on what runs in CI (for example 'CI runs only the fast tests', 'the test must skip cleanly in CI'). "
          "One sentence is enough if it states such a decision or requirement.",
    "local_only": "Checks or tests, but no CI system or pipeline: run lint, tests, typecheck, build or coverage on a "
                  "developer machine (often as a task or a verification step), tasks that add or update automated tests, "
                  "or 'tests and linters must pass' without saying where they run. If CI is named only as a motivation, "
                  "decide by the checks in the rest of the text.",
    "not_ci": "Not about CI or checks: false alarms ('pipeline' or 'workflow' meaning something else, file or type names "
              "such as lint.go or CoverageTable, 'CI Agent'), no check or test content, acceptance scenarios that "
              "describe behaviour without commands or test code (e.g. spec-kit 'Independent Test'), product features "
              "that install hooks or gates for the tool's users, or CI named only in passing (as an example, a motivation, "
              "a persona or out of scope) with no checks either.",
}
LABELS = list(RELEVANCE)
SYSTEM_PROMPT = ("You are a senior software engineer and a careful research annotator. You read specifications written "
                 "for spec-driven development with AI coding agents (spec.md, proposal.md, design.md, tasks.md) and "
                 "decide whether they describe or require continuous integration (CI) or local checks. Judge only what "
                 "the text says; do not infer. Return only JSON.")


def user_prompt(item: dict) -> str:
    rel = "\n".join(f'- "{k}": {v}' for k, v in RELEVANCE.items())
    return (f"Classify this specification. Choose exactly one label:\n{rel}\n\n"
            f"Also give evidence: copy the single sentence that decided your label, at most 25 words, or \"\".\n\n"
            f"--- SPEC ---\nfile: {item.get('name') or ''}\nabout: {item.get('description') or ''}\n"
            f"text:\n{item['excerpt']}\n--- END ---\n\n"
            f"Answer with one JSON object with the keys: label, evidence.")


JSON_SCHEMA = {"type": "object",
               "properties": {"label": {"type": "string", "enum": LABELS}, "evidence": {"type": "string"}},
               "required": ["label", "evidence"]}

_HIT = re.compile(STRONG.pattern + "|" + CI_WORD.pattern + "|" + WEAK.pattern + "|" + TESTING.pattern, re.I | re.M)


def build_excerpt(md: str) -> str:
    """Top of the spec, plus the lines around later CI/check words (so a CI section near the end is not cut off)."""
    md = md or ""
    head_n, tail_n = config.EXCERPT_HEAD, config.EXCERPT_TAIL
    if len(md) <= head_n + tail_n:
        return md
    head = md[:head_n]
    rest = md[head_n:].splitlines()
    keep, size = [], 0
    for i, line in enumerate(rest):
        if _HIT.search(line):
            piece = "\n".join(rest[max(0, i - 1): i + 2])
            if keep and piece in keep[-1]:
                continue
            keep.append(piece); size += len(piece)
            if size > tail_n:
                break
    more = len(md) - head_n
    tail = ("\n\n[... later lines that mention CI or checks ...]\n" + "\n[...]\n".join(keep)) if keep else ""
    return f"{head}{tail}\n\n[... file continues: {more:,} more characters ...]"


class OllamaBackend:
    def __init__(self, model: str, host: str, num_ctx: int = 8192, timeout: int = 600):
        self.model, self.host, self.num_ctx, self.timeout, self.name = model, host, num_ctx, timeout, model

    def __call__(self, item: dict) -> str:
        import requests
        r = requests.post(f"{self.host}/api/chat", timeout=self.timeout, json={
            "model": self.model, "stream": False, "format": JSON_SCHEMA,
            "options": {"temperature": 0, "seed": 42, "num_ctx": self.num_ctx},
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt(item)}]})
        r.raise_for_status()
        return r.json()["message"]["content"]


class StubBackend:
    """Keyword rules + random flips. ONLY to test the pipeline without a GPU."""
    def __init__(self, name: str, flip: float = 0.08):
        self.name, self.flip = name, flip

    def __call__(self, item: dict) -> str:
        t = item["excerpt"]
        lab = "ci" if (STRONG.search(t) or CI_WORD.search(t)) else ("local_only" if (WEAK.search(t) or TESTING.search(t)) else "not_ci")
        rnd = random.Random(int(hashlib.md5((self.name + item["item_id"]).encode()).hexdigest(), 16))
        if rnd.random() < self.flip:
            lab = rnd.choice([x for x in LABELS if x != lab])
        return json.dumps({"label": lab, "evidence": ""})


def parse_answer(raw: str) -> dict | None:
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    lab = str(d.get("label", d.get("relevance", ""))).strip().lower().replace(" ", "_").replace("-", "_")
    if lab not in RELEVANCE:
        return None
    return {"label": lab, "evidence": str(d.get("evidence", ""))[:300]}


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def run_model(items: pd.DataFrame, backend, workers: int = 4, retries: int = 3, every: int = 50) -> Path:
    path = config.LLM_DIR / f"raw_{_safe(backend.name)}__{PROMPT_VERSION}.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                if r.get("parsed") is not None:
                    done.add(r["item_id"])
            except json.JSONDecodeError:
                pass
    todo = [r for r in items.to_dict("records") if r["item_id"] not in done]
    print(f"{backend.name}: {len(done)} done, {len(todo)} to go")

    def one(it):
        last = None
        for a in range(retries):
            try:
                t0 = time.time(); raw = backend(it); dt = time.time() - t0
                p = parse_answer(raw)
                if p is not None:
                    return {"item_id": it["item_id"], "model": backend.name, "prompt": PROMPT_VERSION, "parsed": p,
                            "raw": raw[:1000], "seconds": round(dt, 2)}
                last = raw
            except Exception as e:
                last = repr(e); time.sleep(2 * (a + 1))
        return {"item_id": it["item_id"], "model": backend.name, "prompt": PROMPT_VERSION, "parsed": None,
                "raw": str(last)[:1000], "seconds": None}

    t0, n = time.time(), 0
    with open(path, "a", encoding="utf-8") as fh, ThreadPoolExecutor(workers) as ex:
        for fut in as_completed([ex.submit(one, it) for it in todo]):
            fh.write(json.dumps(fut.result()) + "\n"); fh.flush(); n += 1
            if n % every == 0:
                rate = n / (time.time() - t0)
                print(f"  {n}/{len(todo)}  ({rate:.2f} items/s, ~{(len(todo) - n) / max(rate, 1e-9) / 60:.0f} min left)")
    return path


def load_labels(models: list[str] | None = None) -> pd.DataFrame:
    rows = []
    for p in sorted(config.LLM_DIR.glob(f"raw_*__{PROMPT_VERSION}.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("parsed") is None or r.get("prompt") != PROMPT_VERSION:
                continue
            if models and r["model"] not in models:
                continue
            rows.append({"item_id": r["item_id"], "model": r["model"], **r["parsed"]})
    df = pd.DataFrame(rows, columns=["item_id", "model", "label", "evidence"])
    return df.drop_duplicates(["item_id", "model"], keep="last")


def _panel(dry: bool, only: list[str] | None = None):
    if dry:
        return [StubBackend(f"stub-{c}", flip=0.06 + 0.02 * i) for i, c in enumerate("abcd")]
    return [OllamaBackend(m, config.OLLAMA_HOST, config.OLLAMA_NUM_CTX) for m in (only or config.OLLAMA_MODELS)]


def _judge(dry: bool):
    if dry:
        return StubBackend("stub-judge", flip=0.02)
    return OllamaBackend(config.OLLAMA_JUDGE, config.OLLAMA_HOST, config.OLLAMA_NUM_CTX) if config.OLLAMA_JUDGE else None


def panel_names(dry: bool) -> list[str]:
    return [b.name for b in _panel(dry)]


def _ollama_ready(models: list[str]) -> bool:
    import requests
    try:
        have = {m["name"] for m in requests.get(f"{config.OLLAMA_HOST}/api/tags", timeout=10).json().get("models", [])}
    except Exception:
        print(f"Ollama is not reachable at {config.OLLAMA_HOST}. Start the Ollama app (or run: ollama serve).")
        return False
    miss = [m for m in models if m not in have and f"{m}:latest" not in have]
    for m in miss:
        print(f"Model missing. Run:  ollama pull {m}")
    return not miss


# =====================================================================================================
# 4. STATISTICS
# =====================================================================================================
def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def domain_ratio(df: pd.DataFrame, y: str, d: str | None, cell: str = "cell", ncell: str = "N_cell"):
    """Stratified estimate of mean(y) within the domain d (1/0 column; None = everyone), with a 95% CI.
    Cells are the sampling strata (keyword stratum x tool); N_cell = population size of the cell.
    Linearised variance of a ratio estimator; rows with y missing are dropped."""
    x = df[df[y].notna()].copy()
    x["_d"] = 1.0 if d is None else x[d].astype(float)
    x["_yd"] = x[y].astype(float) * x["_d"]
    g = x.groupby(cell).agg(n=("_d", "size"), N=(ncell, "first"), md=("_d", "mean"), myd=("_yd", "mean"))
    den = (g.N * g.md).sum()
    if den <= 0:
        return dict(est=np.nan, lo=np.nan, hi=np.nan, n=int(x["_d"].sum()))
    r = (g.N * g.myd).sum() / den
    x["_z"] = (x[y].astype(float) - r) * x["_d"]
    s2 = x.groupby(cell)["_z"].var(ddof=1).fillna(0)
    # floor for cells where every sampled unit got the same answer (else the CI collapses to a point):
    # Bernoulli variance at the Agresti-Coull-adjusted share of the cell
    k = x.groupby(cell)["_yd"].sum(); nd = x.groupby(cell)["_d"].sum()
    pa = (k + 1) / (nd + 2)
    s2 = np.maximum(s2, g.md * pa * (1 - pa) * (g.md > 0))
    var = ((g.N ** 2) / g.n * s2).sum() / den ** 2
    se = math.sqrt(max(var, 0))
    return dict(est=r, lo=max(0, r - 1.96 * se), hi=min(1, r + 1.96 * se), n=int(x["_d"].sum()))


def fmt(e: dict, digits: int = 1) -> str:
    return "n/a" if pd.isna(e["est"]) else f"{100 * e['est']:.{digits}f}% [{100 * e['lo']:.{digits}f}, {100 * e['hi']:.{digits}f}]"


def cohen_kappa(a, b) -> float:
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(list(map(str, a)), list(map(str, b))))


def cliffs_delta(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) == 0 or len(y) == 0:
        return np.nan
    gt = sum((xi > y).sum() for xi in x); lt = sum((xi < y).sum() for xi in x)
    return (gt - lt) / (len(x) * len(y))


def gee_logit(formula: str, data: pd.DataFrame, groups: str):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    return smf.gee(formula, groups=groups, data=data, family=sm.families.Binomial(),
                   cov_struct=sm.cov_struct.Independence()).fit()


def odds_table(res) -> pd.DataFrame:
    ci = res.conf_int()
    return pd.DataFrame({"odds_ratio": np.exp(res.params).round(3), "ci_low": np.exp(ci[0]).round(3),
                         "ci_high": np.exp(ci[1]).round(3), "p": res.pvalues.round(4)})


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def savefig(fig, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(config.OUT_DIR / f"{name}.{ext}", bbox_inches="tight")
    print(f"  saved outputs/{config.MODE}/{name}.pdf/.png")


# =====================================================================================================
# 5. GITHUB API (GraphQL, cached, resumable)
# =====================================================================================================
def github_token() -> str | None:
    t = os.environ.get("GITHUB_TOKEN")
    if t:
        return t.strip()
    env = config.PROJECT_DIR / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("GITHUB_TOKEN="):
                return line.split("=", 1)[1].strip().strip('"')
    return None


def github_graphql(query: str, token: str, max_tries: int = 6) -> dict:
    import requests
    for a in range(max_tries):
        try:
            r = requests.post("https://api.github.com/graphql", timeout=90, json={"query": query},
                              headers={"Authorization": f"bearer {token}", "User-Agent": "specmine-ci-study"})
            if r.status_code in (403, 429, 502, 503, 504):
                wait = 60 * (a + 1)
                print(f"  HTTP {r.status_code}, retry in {wait}s"); time.sleep(wait); continue
            if r.status_code == 401:
                raise RuntimeError("GitHub token rejected (401). Check GITHUB_TOKEN.")
            resp = r.json()
            rl = (resp.get("data") or {}).get("rateLimit") or {}
            if rl and rl.get("remaining", 1000) < 100:
                wait = max(0, pd.Timestamp(rl["resetAt"]).timestamp() - time.time()) + 5
                print(f"  rate limit low, sleeping {wait / 60:.1f} min"); time.sleep(wait)
            return resp
        except RuntimeError:
            raise
        except Exception as e:
            print(f"  {type(e).__name__}, retry"); time.sleep(10 * (a + 1))
    raise RuntimeError("GitHub GraphQL kept failing")


def _check(resp: dict) -> dict:
    """Stop on query errors (e.g. a schema problem) instead of silently saving empty records.
    Errors for single repos/PRs (deleted, renamed, private) are normal and leave the others intact."""
    data = resp.get("data")
    errs = resp.get("errors") or []
    fatal = [e for e in errs if e.get("type") not in ("NOT_FOUND", "FORBIDDEN") and not e.get("path")]
    if data is None or fatal:
        print("GitHub returned an error:", json.dumps(errs[:3], indent=1)[:1500])
        raise SystemExit("Stopped. Send this message to Max.")
    return data


def _gq(s: str) -> str:
    return json.dumps(s)


def _cached(path: Path, key: str) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line); out[r[key]] = r
            except Exception:
                pass
    return out


CI_TOP = {".gitlab-ci.yml", ".gitlab-ci.yaml", ".travis.yml", "Jenkinsfile", "azure-pipelines.yml", ".circleci",
          "bitbucket-pipelines.yml", ".buildkite", ".drone.yml", ".woodpecker", ".woodpecker.yml"}
HOOK_TOP = {".pre-commit-config.yaml", ".pre-commit-config.yml", ".husky", "lefthook.yml", ".lefthook.yml"}


def fetch_repo_ci(repos: list[str], token: str) -> pd.DataFrame:
    """CI config of each repo at the crawl end (last default-branch commit on or before CRAWL_END)."""
    path = config.CACHE_DIR / "github_repo_ci.jsonl"
    done = _cached(path, "repo")
    todo = [r for r in repos if r not in done]
    print(f"repo CI config: {len(done)} cached, {len(todo)} to fetch")
    until = f"{config.CRAWL_END}T23:59:59Z"
    B = config.GH_REPO_BATCH
    with open(path, "a", encoding="utf-8") as fh:
        for i in range(0, len(todo), B):
            batch = todo[i:i + B]
            parts = []
            for j, full in enumerate(batch):
                if "/" not in full:
                    continue
                o, n = full.split("/", 1)
                parts.append(f"""r{j}: repository(owner: {_gq(o)}, name: {_gq(n)}) {{ defaultBranchRef {{ target {{ ... on Commit {{
                  history(first: 1, until: {_gq(until)}) {{ nodes {{ oid committedDate tree {{ entries {{ name }} }}
                    gh: file(path: ".github/workflows") {{ object {{ ... on Tree {{ entries {{ name }} }} }} }}
                    fj: file(path: ".forgejo/workflows") {{ object {{ ... on Tree {{ entries {{ name }} }} }} }}
                    gt: file(path: ".gitea/workflows") {{ object {{ ... on Tree {{ entries {{ name }} }} }} }} }} }} }} }} }} }}""")
            resp = github_graphql("query { rateLimit { remaining resetAt } " + " ".join(parts) + " }", token)
            data = _check(resp)
            for j, full in enumerate(batch):
                node = data.get(f"r{j}")
                rec = {"repo": full, "status": "ok"}
                try:
                    c = node["defaultBranchRef"]["target"]["history"]["nodes"][0]
                    top = {e["name"] for e in (c.get("tree") or {}).get("entries", [])}
                    wf = []
                    for k in ("gh", "fj", "gt"):
                        obj = (c.get(k) or {}).get("object") or {}
                        wf += [e["name"] for e in obj.get("entries", []) if re.search(r"\.ya?ml$", e["name"])]
                    rec.update(commit=c["oid"], committed=c["committedDate"], n_workflows=len(wf),
                               has_ci=int(bool(wf) or bool(top & CI_TOP)), has_hooks=int(bool(top & HOOK_TOP)))
                except Exception:
                    rec["status"] = "missing" if node is None else "empty"
                fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if (i // B) % 20 == 0:
                print(f"  {min(i + B, len(todo))}/{len(todo)}")
    return pd.DataFrame(_cached(path, "repo").values())


FIXUP = R(r"^(?:fixup!|squash!|amend!)|\bfix(?:es|ed|ing)?\b[^\n]{0,40}\b(?:ci|lint\w*|tests?|typecheck|types?|"
          r"build|format\w*|ruff|eslint|clippy|mypy|prettier|checks?|pipeline|workflow)\b|"
          r"\b(?:ci|lint|tests?|build|format\w*|typecheck)\s*(?:fix|fixes|fixed)\b|\bmake (?:ci|tests?|checks?|build) (?:pass|green)\b")


def fetch_prs(prs: pd.DataFrame, token: str) -> pd.DataFrame:
    """Per PR: commit headlines and the check state of each commit (last 100 commits)."""
    path = config.CACHE_DIR / "github_prs.jsonl"
    prs = prs.assign(key=prs.repo_name + "#" + prs.pr_number.astype(str))
    done = _cached(path, "key")
    todo = prs[~prs.key.isin(done)]
    print(f"PRs: {len(done)} cached, {len(todo)} to fetch")
    B = config.GH_PR_BATCH
    rows = todo[["key", "repo_name", "pr_number"]].to_dict("records")
    with open(path, "a", encoding="utf-8") as fh:
        for i in range(0, len(rows), B):
            batch = rows[i:i + B]
            parts = []
            for j, r in enumerate(batch):
                o, n = r["repo_name"].split("/", 1)
                parts.append(f"""p{j}: repository(owner: {_gq(o)}, name: {_gq(n)}) {{ pullRequest(number: {int(r['pr_number'])}) {{
                  commits(last: 100) {{ totalCount nodes {{ commit {{ messageHeadline committedDate
                    statusCheckRollup {{ state }} }} }} }} }} }}""")
            resp = github_graphql("query { rateLimit { remaining resetAt } " + " ".join(parts) + " }", token)
            data = _check(resp)
            for j, r in enumerate(batch):
                node = (data.get(f"p{j}") or {}).get("pullRequest")
                rec = {"key": r["key"], "status": "ok" if node else "missing"}
                if node:
                    cs = [x["commit"] for x in node["commits"]["nodes"]]
                    states = [(c.get("statusCheckRollup") or {}).get("state") for c in cs]
                    heads = [c.get("messageHeadline") or "" for c in cs]
                    rec.update(n_commits=node["commits"]["totalCount"], states=states, heads=[h[:200] for h in heads])
                fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if (i // B) % 20 == 0:
                print(f"  {min(i + B, len(rows))}/{len(rows)}")
    return pd.DataFrame(_cached(path, "key").values())


# =====================================================================================================
# 6. HUMAN LABELS (the SpecMine labelling page and its CSV exports)
# =====================================================================================================
PAGE = "specmine_label_tool.html"


def page_items(page: Path | None = None) -> pd.DataFrame:
    page = page or (config.LABEL_DIR / PAGE)
    if not page.exists():
        print(f"(no {page.name} in labels/: the human items are skipped)")
        return pd.DataFrame(columns=["item_id", "set", "second_coder", "name", "description", "repo_name", "file_path",
                                     "page_stratum", "excerpt"])
    s = page.read_text(encoding="utf-8")
    m = re.search(r"const DATA = (\[.*?\]);\n", s, re.S)
    d = pd.DataFrame(json.loads(m.group(1)))
    return d.rename(columns={"stratum": "page_stratum"})


def write_page(items: pd.DataFrame, out: Path, set_name: str, storage_key: str, title: str):
    """A labelling page for extra items (e.g. split votes), built from the same template as the team's page."""
    tpl = (config.LABEL_DIR / PAGE).read_text(encoding="utf-8")
    data = [dict(item_id=r.item_id, set=set_name, row=i, second_coder=0, name=r.name, description=r.description,
                 repo_name=r.repo_name, file_path=r.file_path, stratum=r.stratum, excerpt=r.excerpt)
            for i, r in enumerate(items.itertuples())]
    js = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    s = re.sub(r"const DATA = \[.*?\];\n", lambda _: f"const DATA = {js};\n", tpl, count=1, flags=re.S)
    s = s.replace('"sm_labels"', f'"{storage_key}"').replace("SpecMine · CI labelling", title)
    out.write_text(s, encoding="utf-8")


def read_human() -> pd.DataFrame:
    """All label CSVs exported from the pages: latest answer per (coder, item, set)."""
    rows = []
    for f in sorted(config.LABEL_DIR.glob("specmine_labels_*.csv")):
        try:
            d = pd.read_csv(f, dtype=str, encoding="utf-8-sig").fillna("")
        except Exception as e:
            print(f"  skip {f.name}: {e}"); continue
        d["file"] = f.name
        rows.append(d)
    if not rows:
        return pd.DataFrame(columns=["item_id", "set", "coder", "relevance", "borderline", "notes", "ts"])
    h = pd.concat(rows, ignore_index=True)
    h = h[h.relevance.isin(LABELS)]
    return h.sort_values("ts").drop_duplicates(["coder", "item_id", "set"], keep="last")


# =====================================================================================================
# 7. STEPS
# =====================================================================================================
def step_setup():
    missing = []
    for m in ["pandas", "numpy", "pyarrow", "duckdb", "statsmodels", "sklearn", "matplotlib", "requests"]:
        try:
            __import__(m)
        except ImportError:
            missing.append(m)
    if missing:
        print("Missing packages:", " ".join(missing)); print("Run:  pip install -r requirements.txt"); sys.exit(1)
    d = config.DATA_DIR
    if config.MODE == "sample":
        if not d.exists():
            if shutil.which("git") is None:
                print("Git is not installed (https://git-scm.com)."); sys.exit(1)
            d.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "clone", "--depth", "1", config.SAMPLE_REPO, str(d)], check=True)
    else:
        d.mkdir(parents=True, exist_ok=True)
        if not _table_files("spec_files"):
            from huggingface_hub import snapshot_download
            print(f"Downloading the Parquet tables from Hugging Face ({config.HF_REPO}) to {d} ...")
            try:
                snapshot_download(repo_id=config.HF_REPO, repo_type="dataset", local_dir=str(d / "hf"))
            except Exception as e:
                print(f"Hugging Face download failed ({type(e).__name__}: {e}). Download the tables by hand "
                      f"(huggingface.co/datasets/{config.HF_REPO}, or Zenodo record {config.ZENODO_RECORD}) into {d}.")
        if _spec_text_sources()[0] is None:
            _download_spec_contents(d)
    ok = True
    for t in TABLES:
        f = _table_files(t)
        print(f"  {t:<26} {len(f)} file(s)")
        ok &= bool(f)
    kind, files = _spec_text_sources()
    print(f"  {'spec contents':<26} {kind}: {', '.join(p.name for p in files[:3])}")
    if not ok or kind is None:
        print("\nSomething is missing. Download the full dataset from " + config.DATASET_VERSION.split("DOI ")[-1]
              + " into " + str(d) + " and run setup again."); sys.exit(1)
    n_spec = read_table("spec_files", ["file_url_sha16"]).shape[0]
    n_os = read_table("openspec_artifact_files", ["repo_name"]).shape[0]
    n_pr = read_table("pull_requests", ["repo_name", "pr_number"]).drop_duplicates().shape[0]
    print(f"\nspec_files {n_spec:,}   openspec artifacts {n_os:,}   PRs {n_pr:,}")
    print("Expected: sample 28,583 / 22,992 / 5,322;  full about 470,795 / 266,230 / 5,979")
    record("data.spec_files", n_spec); record("data.openspec_artifacts", n_os); record("data.prs", n_pr)
    if not github_token():
        print("\nNo GITHUB_TOKEN found: the 'github' step (RQ2 repo CI, RQ3 PR checks) will be skipped. See the README.")


def _download_spec_contents(d: Path):
    """The full spec Markdown is only in the Zenodo archive: find a file named like specs*.jsonl* and download it."""
    import requests
    url = f"https://zenodo.org/api/records/{config.ZENODO_RECORD}"
    print(f"Looking for the spec-contents file in Zenodo record {config.ZENODO_RECORD} ...")
    try:
        rec = requests.get(url, timeout=60).json()
    except Exception as e:
        print(f"  could not reach Zenodo ({e})"); return
    files = rec.get("files") or (rec.get("entries") or [])
    cand = [f for f in files if re.search(r"spec.*\.jsonl(\.gz)?$", f.get("key", ""), re.I) and "kiro" not in f.get("key", "").lower()]
    if not cand:
        print("  no specs*.jsonl* file listed; files are:", [f.get("key") for f in files][:30]); return
    for f in cand:
        link = (f.get("links") or {}).get("self") or (f.get("links") or {}).get("content")
        out = d / f["key"]
        print(f"  downloading {f['key']} ({(f.get('size') or 0) / 1e9:.1f} GB) ...")
        with requests.get(link, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(out, "wb") as fh:
                for chunk in r.iter_content(1 << 22):
                    fh.write(chunk)


def step_screen():
    """Keyword screen over every unit -> outputs/<mode>/population.parquet (no text kept)."""
    t0 = time.time()
    rows, n = [], 0
    stars = read_table("spec_files", ["repo_name", "repo_stars"]).groupby("repo_name").repo_stars.max()
    for u in iter_units():
        t = u["text"]
        if not t.strip():
            continue
        rows.append(dict(item_id=u["item_id"], layer=u["layer"], sha16=u["sha16"], repo_name=u["repo_name"],
                         file_path=u["file_path"], tool=u["tool"], kind=u["kind"], n_chars=len(t),
                         stratum=stratum_of(t), testing_kw=int(bool(TESTING.search(t))), **task_counts(t)))
        n += 1
        if n % 50000 == 0:
            print(f"  {n:,} units ({time.time() - t0:.0f} s)")
    pop = pd.DataFrame(rows).drop_duplicates("item_id")
    pop["repo_stars"] = pop.repo_name.map(stars)
    pop.to_parquet(config.OUT_DIR / "population.parquet", index=False)
    print(f"{len(pop):,} units in {time.time() - t0:.0f} s  ->  outputs/{config.MODE}/population.parquet")
    t = pd.crosstab(pop.tool, pop.stratum).reindex(columns=STRATA, fill_value=0)
    t["total"] = t.sum(axis=1)
    t = t.sort_values("total", ascending=False)
    show(t.head(25), "units per SDD tool and keyword stratum")
    save(t.reset_index(), "screen_tool_by_stratum")
    for s in STRATA:
        record(f"screen.{s}.pct", round(100 * (pop.stratum == s).mean(), 2))
    record("screen.units", len(pop)); record("screen.repos", int(pop.repo_name.nunique()))


def load_population() -> pd.DataFrame:
    p = config.OUT_DIR / "population.parquet"
    if not p.exists():
        print("Run the 'screen' step first."); sys.exit(1)
    return pd.read_parquet(p)


def _tool_group(pop: pd.DataFrame, min_units: int = 200) -> pd.Series:
    """Small SDD tools are pooled into 'other' so every sampling cell has enough units."""
    vc = pop.tool.value_counts()
    keep = set(vc[vc >= min_units].index)
    return pop.tool.where(pop.tool.isin(keep), "other")


def step_prepare():
    pop = load_population()
    rng = np.random.default_rng(config.RANDOM_SEED)
    pop["tool_g"] = _tool_group(pop, 50 if config.MODE == "sample" else 200)
    pop["cell"] = pop.stratum + "|" + pop.tool_g
    N_cell = pop.cell.value_counts()
    gold = page_items()
    gold_ids = set(gold.item_id)

    # 1. prevalence sample: per stratum, allocate across tools (proportional, at least MIN_PER_TOOL)
    S = config.PER_STRATUM[config.MODE]
    picks = []
    for s in STRATA:
        sub = pop[(pop.stratum == s) & ~pop.item_id.isin(gold_ids)]
        if not len(sub):
            continue
        sizes = sub.cell.value_counts()
        alloc = {c: int(min(n, max(config.MIN_PER_TOOL, round(S * n / sizes.sum())))) for c, n in sizes.items()}
        for c, k in alloc.items():
            pool = sub[sub.cell == c]
            picks.append(pool.sample(k, random_state=int(rng.integers(1e9))))
    prev = pd.concat(picks)
    prev["in_prev"] = 1
    n_cell_s = prev.cell.value_counts()
    prev["N_cell"] = prev.cell.map(N_cell)
    prev["n_cell"] = prev.cell.map(n_cell_s)
    prev["weight"] = prev.N_cell / prev.n_cell

    # 2. PR-touched specs (to check the keyword exposure used in RQ3)
    pf = read_table("pr_files", ["repo_name", "file_path", "is_spec"], "WHERE is_spec = 1").drop_duplicates(["repo_name", "file_path"])
    pr_ids = {item_id(r, p) for r, p in zip(pf.repo_name, pf.file_path)}
    pr_pool = pop[pop.item_id.isin(pr_ids) & ~pop.item_id.isin(set(prev.item_id) | gold_ids)]
    k = config.PR_SPECS[config.MODE]
    per = max(1, k // len(STRATA))
    prs = pd.concat([g.sample(min(per, len(g)), random_state=config.RANDOM_SEED) for _, g in pr_pool.groupby("stratum")]) if len(pr_pool) else pr_pool
    prs = prs.assign(in_pr_sample=1)

    items = pd.concat([prev, prs], ignore_index=True)
    items["in_prev"] = items.get("in_prev", 0).fillna(0).astype(int)
    items["in_pr_sample"] = items.get("in_pr_sample", 0).fillna(0).astype(int)
    items["in_gold"] = 0
    ids = set(items.item_id)
    texts = {u["item_id"]: u["text"] for u in iter_units(only=ids)}
    items["excerpt"] = items.item_id.map(lambda i: build_excerpt(texts.get(i, "")))
    items["name"] = items.file_path.str.split("/").str[-1]
    items["description"] = items.tool + " · " + items.kind.astype(str) + " · " + items.n_chars.map("{:,} chars".format)

    # 3. the human items, with exactly the excerpt the coders saw
    if len(gold):
        g = gold.merge(pop[["item_id", "layer", "tool", "kind", "stratum", "n_chars", "repo_stars"]], on="item_id", how="left")
        g = g.assign(in_gold=1, in_prev=0, in_pr_sample=0, gold_set=g["set"])
        items = pd.concat([items, g[[c for c in g.columns if c not in ("set", "row")]]], ignore_index=True)
    items["in_pr_specs"] = items.item_id.isin(pr_ids).astype(int)
    keep = ["item_id", "layer", "repo_name", "file_path", "tool", "tool_g", "kind", "stratum", "page_stratum", "cell",
            "N_cell", "n_cell", "weight", "in_prev", "in_pr_sample", "in_pr_specs", "in_gold", "gold_set",
            "second_coder", "repo_stars", "n_chars", "name", "description", "excerpt"]
    items = items.reindex(columns=keep)
    items.to_parquet(config.LLM_DIR / "items.parquet", index=False)
    t = pd.DataFrame({"prevalence sample": items[items.in_prev == 1].stratum.value_counts(),
                      "PR specs": items[items.in_pr_sample == 1].stratum.value_counts(),
                      "human items": items[items.in_gold == 1].stratum.value_counts()}).reindex(STRATA).fillna(0).astype(int)
    show(t, f"items for the LLMs ({len(items):,} in all)")
    chars = items.apply(lambda r: len(SYSTEM_PROMPT) + len(user_prompt(r.to_dict())), axis=1)
    print(f"about {chars.sum() / 4 / 1e6:.1f}M input tokens per model (avg {chars.mean() / 4:.0f} per item)")
    record("llm.items", len(items))


def load_items() -> pd.DataFrame:
    p = config.LLM_DIR / "items.parquet"
    if not p.exists():
        print("Run the 'prepare' step first."); sys.exit(1)
    return pd.read_parquet(p)


def step_llm_test(dry: bool):
    items = load_items().sample(2, random_state=1)
    if not dry and not _ollama_ready(config.OLLAMA_MODELS + ([config.OLLAMA_JUDGE] if config.OLLAMA_JUDGE else [])):
        sys.exit(1)
    for b in _panel(dry) + ([_judge(dry)] if _judge(dry) else []):
        for it in items.to_dict("records"):
            t0 = time.time()
            try:
                raw = b(it)
            except Exception as e:
                raw = repr(e)
            print(f"{b.name:<16} {time.time() - t0:5.1f}s parsed={parse_answer(raw) is not None}  {raw[:90]!r}")


def step_label(dry: bool, models: list[str] | None):
    items = load_items()
    if not dry and not _ollama_ready(models or config.OLLAMA_MODELS):
        sys.exit(1)
    for b in _panel(dry, models):
        run_model(items, b, workers=config.OLLAMA_WORKERS)


def step_agree(dry: bool):
    from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa
    items = load_items()
    panel = panel_names(dry)
    lab = load_labels(panel)
    full = lab.groupby("item_id").model.nunique()
    complete = full[full == len(panel)].index
    if len(complete) < 0.95 * len(items):
        print(f"Label every item with every model first ({len(complete)} of {len(items)} complete)."); return
    w = lab[lab.item_id.isin(complete)].pivot(index="item_id", columns="model", values="label")[panel]
    codes = w.apply(lambda c: c.map({l: i for i, l in enumerate(LABELS)})).astype(int)
    tab, _ = aggregate_raters(codes.values)
    fk = fleiss_kappa(tab)
    print(f"Fleiss' kappa (4 models, {len(w):,} items): {fk:.3f}")
    record("llm.fleiss_kappa", round(fk, 3))
    pk = pd.DataFrame(index=panel, columns=panel, dtype=float)
    for a in panel:
        for b in panel:
            pk.loc[a, b] = 1.0 if a == b else round(cohen_kappa(w[a], w[b]), 2)
    show(pk, "pairwise Cohen's kappa"); pk.to_csv(config.OUT_DIR / "llm_pairwise_kappa.csv", encoding="utf-8")

    def vote(row):
        vc = row.value_counts()
        share = vc.iloc[0] / len(row)
        return pd.Series({"label": vc.index[0] if share >= config.LLM_ACCEPT_SHARE else np.nan, "share": share,
                          "votes": "; ".join(f"{k} {v}" for k, v in vc.items())})
    cons = w.apply(vote, axis=1).reset_index()
    cons["band"] = np.where(cons.share == 1, "unanimous", np.where(cons.label.notna(), "majority", "split"))
    show(cons.band.value_counts(normalize=True).mul(100).round(1), "agreement bands (% of items)")
    for b, v in cons.band.value_counts(normalize=True).items():
        record(f"llm.band.{b}.pct", round(100 * v, 1))
    cons["source"] = np.where(cons.label.notna(), "consensus", "")
    judge = _judge(dry)
    split = cons[cons.label.isna()]
    if len(split) and judge is not None:
        print(f"judge {judge.name} on {len(split)} split items")
        run_model(items[items.item_id.isin(split.item_id)], judge, workers=config.OLLAMA_WORKERS)
        j = load_labels([judge.name]).set_index("item_id").label
        m = cons.label.isna() & cons.item_id.isin(j.index)
        cons.loc[m, "label"] = cons.loc[m, "item_id"].map(j)
        cons.loc[m, "source"] = "judge"
    elif len(split):
        sp = items[items.item_id.isin(split.item_id)].merge(split[["item_id", "votes"]], on="item_id")
        sp["description"] = "model votes: " + sp.votes + " · " + sp.description
        write_page(sp, config.LABEL_DIR / "specmine_splits_tool.html", "splits", "sm_splits", "SpecMine · split votes")
        print(f"{len(split)} items without a 3-of-4 majority and no judge: label them in labels/specmine_splits_tool.html, "
              f"export the CSV into labels/, then run gold-import.")
    cons["panel"] = ",".join(panel)
    final = cons.merge(items.drop(columns=["excerpt"]), on="item_id", how="left")
    final.to_parquet(config.LLM_DIR / "final_labels.parquet", index=False)
    record("llm.unresolved", int(final.label.isna().sum()))
    show(final[final.in_prev == 1].label.value_counts(dropna=False), "final labels (prevalence sample, unweighted)")


def load_final(require: bool = True) -> pd.DataFrame | None:
    p = config.LLM_DIR / "final_labels.parquet"
    if not p.exists():
        if require:
            print("Run the 'agree' step first."); sys.exit(1)
        return None
    return pd.read_parquet(p)


def step_gold_import():
    h = read_human()
    if not len(h):
        print("No labels/specmine_labels_*.csv files yet."); return
    pi = page_items()
    main = h[(h.set != "splits")]
    print("human labels per set and coder:"); print(main.groupby(["set", "coder"]).size().to_string())
    # second coder agreement on the main set
    a = main[(main.coder == "c1") & (main.set == "main")].set_index("item_id").relevance
    b = main[(main.coder == "c2") & (main.set == "main")].set_index("item_id").relevance
    both = a.index.intersection(b.index)
    if len(both) >= 10:
        k = cohen_kappa(a[both], b[both])
        print(f"\nhuman-human (c1 vs c2) on {len(both)} main items: agreement {100 * (a[both] == b[both]).mean():.0f}%, kappa {k:.2f}")
        record("human.kappa_c1_c2", round(k, 3)); record("human.n_double", len(both))
    gm = main[main.coder == "c1"][["item_id", "set", "relevance", "borderline", "notes"]].rename(columns={"relevance": "human"})
    gm = gm.merge(pi[["item_id", "page_stratum", "second_coder"]], on="item_id", how="left")
    gm.to_csv(config.LABEL_DIR / "gold_merged.csv", index=False, encoding="utf-8")
    print(f"saved labels/gold_merged.csv ({len(gm)} items)")
    # hand-settled splits
    sp = h[h.set == "splits"]
    final = load_final(require=False)
    if len(sp) and final is not None:
        m = sp.set_index("item_id").relevance
        hit = final.label.isna() & final.item_id.isin(m.index)
        final.loc[hit, "label"] = final.loc[hit, "item_id"].map(m)
        final.loc[hit, "source"] = "manual adjudication"
        final.to_parquet(config.LLM_DIR / "final_labels.parquet", index=False)
        print(f"applied {int(hit.sum())} hand-settled split labels; {int(final.label.isna().sum())} still unresolved")


def step_score(dry: bool):
    g = config.LABEL_DIR / "gold_merged.csv"
    if not g.exists():
        print("Run gold-import first."); return
    gold = pd.read_csv(g, dtype=str)
    gold = gold[gold.set == "main"]                     # the pilot only shaped the codebook
    final = load_final()
    panel = panel_names(dry)
    lab = load_labels(panel)
    w = lab.pivot(index="item_id", columns="model", values="label")
    preds = {m: w[m] for m in panel if m in w}
    preds["majority vote"] = w[panel].mode(axis=1)[0] if len(w) else pd.Series(dtype=str)
    preds["final (consensus + adjudication)"] = final.set_index("item_id").label
    kw = {"explicit": "ci", "ci_word_only": "ci", "weak_only": "local_only", "none": "not_ci"}
    items = load_items().set_index("item_id")
    preds["keywords (our strata)"] = items.stratum.map(kw)
    preds["keywords (page strata)"] = items.page_stratum.map(kw)
    rows, conf = [], None
    from sklearn.metrics import precision_recall_fscore_support
    for name, p in preds.items():
        x = gold.set_index("item_id").human.to_frame().join(p.rename("pred"), how="inner").dropna()
        if len(x) < 5:
            continue
        pr, rc, f1, _ = precision_recall_fscore_support(x.human, x.pred, labels=LABELS, zero_division=0)
        r = {"predictor": name, "items": len(x), "accuracy": round((x.human == x.pred).mean(), 3),
             "kappa": round(cohen_kappa(x.human, x.pred), 3), "macro_F1": round(float(np.mean(f1)), 3)}
        for i, l in enumerate(LABELS):
            r[f"{l}_P"], r[f"{l}_R"], r[f"{l}_F1"] = round(pr[i], 2), round(rc[i], 2), round(f1[i], 2)
        rows.append(r)
        if name.startswith("final"):
            conf = pd.crosstab(x.human, x.pred).reindex(index=LABELS, columns=LABELS, fill_value=0)
            record("score.final.kappa", r["kappa"]); record("score.final.accuracy", r["accuracy"])
            record("score.final.macro_f1", r["macro_F1"]); record("score.items", len(x))
        if name == "keywords (our strata)":
            record("score.keywords.kappa", r["kappa"]); record("score.keywords.accuracy", r["accuracy"])
    t = pd.DataFrame(rows)
    show(t, "LLMs and keywords vs your labels (main set)")
    save(t, "score_main")
    if conf is not None:
        show(conf, "confusion: rows = human, columns = final LLM label")
        conf.to_csv(config.OUT_DIR / "score_confusion.csv", encoding="utf-8")


def _prev(final: pd.DataFrame) -> pd.DataFrame:
    p = final[(final.in_prev == 1)].copy()
    for l in LABELS:
        p[f"is_{l}"] = (p.label == l).astype(float).where(p.label.notna())
    p["is_mention"] = p.label.isin(["ci", "local_only"]).astype(float).where(p.label.notna())
    return p


def step_rq1():
    style()
    import matplotlib.pyplot as plt
    pop = load_population()
    final = load_final()
    p = _prev(final)
    print(f"prevalence sample: {len(p):,} labelled specs ({int(p.label.isna().sum())} unresolved, left out)")
    rows = []
    for y, name in [("is_ci", "Describes or requires CI"), ("is_local_only", "Local checks only"),
                    ("is_mention", "CI or local checks (any)"), ("is_not_ci", "Not about CI or checks")]:
        e = domain_ratio(p, y, None)
        rows.append(dict(measure=name, estimate=fmt(e), est=e["est"]))
        record(f"rq1.{y}.pct", round(100 * e["est"], 2))
        record(f"rq1.{y}.ci", [round(100 * e["lo"], 2), round(100 * e["hi"], 2)])
    t = pd.DataFrame(rows)
    show(t[["measure", "estimate"]], f"RQ1: all {len(pop):,} specs (LLM labels, weighted to the population)")
    save(t, "rq1_prevalence")
    # keyword view of the whole population, for comparison
    kwt = pop.stratum.value_counts(normalize=True).reindex(STRATA).mul(100).round(2)
    show(kwt, "keyword strata over the whole population (%)")

    # by tool
    rows = []
    for tool, g in p.groupby("tool_g"):
        d = p.assign(_d=(p.tool_g == tool).astype(int))
        e_ci, e_m = domain_ratio(d, "is_ci", "_d"), domain_ratio(d, "is_mention", "_d")
        rows.append(dict(tool=tool, units=int((pop.assign(tg=_tool_group(pop, 50 if config.MODE == "sample" else 200)).tg == tool).sum()),
                         labelled=len(g), ci=fmt(e_ci), ci_or_local=fmt(e_m), ci_est=e_ci["est"], m_est=e_m["est"]))
    bt = pd.DataFrame(rows).sort_values("units", ascending=False)
    show(bt.drop(columns=["ci_est", "m_est"]), "RQ1 by SDD tool (weighted %, 95% CI)")
    save(bt, "rq1_by_tool")
    # do tools differ? Wald test on a weighted GEE logit (robust SEs, clustered by repo)
    try:
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
        q = p.dropna(subset=["is_mention"]).copy()
        q["w"] = q.weight / q.weight.mean()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = smf.gee("is_mention ~ C(tool_g)", groups="repo_name", data=q, weights=q.w,
                          family=sm.families.Binomial(), cov_struct=sm.cov_struct.Independence()).fit()
            names = [n for n in res.params.index if n.startswith("C(tool_g)")]
            wt = res.wald_test(" = 0, ".join(names) + " = 0", scalar=True)
        print(f"\nDo tools differ (CI or local checks)? Wald chi2 = {float(wt.statistic):.1f}, df = {len(names)}, p = {float(wt.pvalue):.4g}")
        record("rq1.tools_differ.p", float(wt.pvalue))
    except Exception as e:
        print(f"(tool test skipped: {e})")
    by_layer = []
    for layer, g in p.groupby("layer"):
        d = p.assign(_d=(p.layer == layer).astype(int))
        by_layer.append(dict(layer=layer, ci=fmt(domain_ratio(d, "is_ci", "_d")), ci_or_local=fmt(domain_ratio(d, "is_mention", "_d"))))
    show(pd.DataFrame(by_layer), "RQ1 by artifact type")
    # figure
    top = bt[bt.labelled >= 20].head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.5, 0.32 * len(top) + 0.8))
    ax.barh(top.tool, 100 * top.m_est, color="#9fbfdf", label="CI or local checks")
    ax.barh(top.tool, 100 * top.ci_est, color="#2f6db5", label="CI")
    ax.set_xlabel("% of specs (weighted)"); ax.legend(frameon=False, loc="lower right")
    savefig(fig, "fig_rq1_by_tool")


def _links_per_unit(pop: pd.DataFrame) -> pd.DataFrame:
    """Traceability facts per unit: code links to test files / CI infrastructure code (spec_links), OpenSpec task refs to test files
    that exist at the anchoring commit (openspec_code_refs)."""
    out = pop[["item_id"]].copy()
    sl = read_table("spec_links", ["spec_url_sha16", "rel", "target"], "WHERE rel = 'code'")
    sl["test"] = sl.target.map(is_test_path); sl["ci"] = sl.target.map(is_ci_infra_path)
    a = sl.groupby("spec_url_sha16")[["test", "ci"]].max()
    out["link_test"] = pop.sha16.map(a.test).fillna(0).astype(int).values
    out["link_ci"] = pop.sha16.map(a.ci).fillna(0).astype(int).values
    out.loc[pop.layer.values != "spec", ["link_test", "link_ci"]] = np.nan
    cr = read_table("openspec_code_refs", ["repo_name", "artifact_path", "code_path", "exists_at_anchor"])
    cr["iid"] = [item_id(r, p) for r, p in zip(cr.repo_name, cr.artifact_path)]
    cr["test"] = cr.code_path.map(is_test_path)
    t = cr[cr.test == 1]
    out["test_ref"] = out.item_id.isin(set(t.iid)).astype(int)
    out["test_ref_exists"] = out.item_id.isin(set(t[t.exists_at_anchor == 1].iid)).astype(int)
    out.loc[pop.layer.values != "openspec_artifact", ["test_ref", "test_ref_exists"]] = np.nan
    return out


def step_rq2():
    pop = load_population()
    final = load_final()
    p = _prev(final)
    facts = _links_per_unit(pop)
    pop = pop.merge(facts, on="item_id", how="left")
    pop["test_tasks_done_share"] = (pop.n_test_tasks_done / pop.n_test_tasks).where(pop.n_test_tasks > 0)
    pop["ci_tasks_done_share"] = (pop.n_ci_tasks_done / pop.n_ci_tasks).where(pop.n_ci_tasks > 0)
    pop["has_test_task"] = (pop.n_test_tasks > 0).astype(int)
    pop["all_test_tasks_done"] = (pop.n_test_tasks_done == pop.n_test_tasks).astype(float).where(pop.n_test_tasks > 0)
    pop["all_ci_tasks_done"] = (pop.n_ci_tasks_done == pop.n_ci_tasks).astype(float).where(pop.n_ci_tasks > 0)

    # (a) whole population, by keyword stratum (no LLM, no API)
    agg = pop.groupby("stratum").agg(units=("item_id", "size"),
                                     link_test=("link_test", "mean"), link_ci=("link_ci", "mean"),
                                     test_ref_exists=("test_ref_exists", "mean"), has_test_task=("has_test_task", "mean"),
                                     all_test_tasks_done=("all_test_tasks_done", "mean"),
                                     all_ci_tasks_done=("all_ci_tasks_done", "mean")).reindex(STRATA)
    agg.iloc[:, 1:] = (100 * agg.iloc[:, 1:]).round(1)
    show(agg, "RQ2a: traceability by keyword stratum, whole population (%)")
    save(agg.reset_index(), "rq2_traceability_by_stratum")

    # (b) labelled sample, by LLM label (weighted)
    q = p.merge(pop[["item_id", "link_test", "link_ci", "test_ref_exists", "has_test_task", "all_test_tasks_done",
                     "all_ci_tasks_done"]], on="item_id", how="left")
    # repo CI config from the GitHub step, if fetched
    rc_path = config.CACHE_DIR / "github_repo_ci.jsonl"
    if rc_path.exists():
        rc = pd.DataFrame(_cached(rc_path, "repo").values())
        rc = rc[rc.status == "ok"].set_index("repo")
        q["repo_has_ci"] = q.repo_name.map(rc.has_ci).astype(float)
        q["repo_has_hooks"] = q.repo_name.map(rc.has_hooks).astype(float)
    else:
        print("(no GitHub data yet: run the 'github' step for repo CI config)")
    measures = [c for c in ["repo_has_ci", "repo_has_hooks", "link_test", "link_ci", "test_ref_exists",
                            "has_test_task", "all_test_tasks_done", "all_ci_tasks_done"] if c in q]
    rows = []
    for lab in LABELS:
        d = q.assign(_d=(q.label == lab).astype(int))
        r = {"label": lab, "specs": int(d._d.sum())}
        for mcol in measures:
            e = domain_ratio(d, mcol, "_d")
            r[mcol] = fmt(e, 0)
            record(f"rq2.{lab}.{mcol}.pct", None if pd.isna(e["est"]) else round(100 * e["est"], 1))
        rows.append(r)
    t = pd.DataFrame(rows)
    show(t, "RQ2b: by LLM label (weighted %, 95% CI)")
    save(t, "rq2_by_label")
    if "repo_has_ci" in q and q.repo_has_ci.notna().sum() > 30:
        mdl = q.dropna(subset=["repo_has_ci", "label"]).copy()
        mdl["log_stars"] = np.log1p(mdl.repo_stars.fillna(0))
        mdl["is_ci"] = (mdl.label == "ci").astype(int); mdl["is_local"] = (mdl.label == "local_only").astype(int)
        try:
            ot = odds_table(gee_logit("repo_has_ci ~ is_ci + is_local + log_stars", mdl, groups="repo_name"))
            show(ot, "RQ2: repo has CI config ~ spec label (GEE logit, clustered by repo; reference = not_ci)")
            save(ot.reset_index().rename(columns={"index": "term"}), "rq2_model")
            record("rq2.model.or_ci", float(ot.loc["is_ci", "odds_ratio"]))
        except Exception as e:
            print(f"(model skipped: {e})")


def step_github():
    tok = github_token()
    if not tok:
        print("No GITHUB_TOKEN. Create a fine-grained token (public repositories, read-only) and either\n"
              "  PowerShell:  $env:GITHUB_TOKEN=\"github_pat_...\"\n  or put  GITHUB_TOKEN=github_pat_...  in a .env file next to this script.")
        return
    items = load_items()
    repos = sorted(set(items.repo_name.dropna()))
    cap = config.RQ2_MAX_REPOS[config.MODE]
    if cap and len(repos) > cap:
        repos = sorted(random.Random(config.RANDOM_SEED).sample(repos, cap))
    fetch_repo_ci(repos, tok)
    prs = read_table("pull_requests", ["repo_name", "pr_number"]).drop_duplicates()
    fetch_prs(prs, tok)


def step_rq3():
    pop = load_population()
    prs = read_table("pull_requests", ["tool", "repo_name", "pr_number", "is_merged", "n_files", "additions",
                                       "deletions", "n_code_files", "touches_code", "created_at"])
    prs = prs.sort_values("tool").groupby(["repo_name", "pr_number"], as_index=False).agg(
        tool=("tool", "first"), is_merged=("is_merged", "max"), n_files=("n_files", "max"), additions=("additions", "max"),
        deletions=("deletions", "max"), touches_code=("touches_code", "max"), created_at=("created_at", "first"))
    pf = read_table("pr_files", ["repo_name", "pr_number", "file_path", "is_spec"])
    pf["test"] = pf.file_path.map(is_test_path); pf["ci"] = pf.file_path.map(is_ci_path)
    pf["hook"] = pf.file_path.map(lambda x: int(bool(HOOK_PATH.search(str(x)))))
    ch = pf.groupby(["repo_name", "pr_number"])[["test", "ci", "hook"]].max().add_prefix("changes_").reset_index()
    sp = pf[pf.is_spec == 1][["repo_name", "pr_number", "file_path"]].copy()
    sp["item_id"] = [item_id(r, p) for r, p in zip(sp.repo_name, sp.file_path)]
    sp = sp.merge(pop[["item_id", "stratum"]], on="item_id", how="left")
    sp["rank"] = sp.stratum.map(STRATUM_RANK)
    ex = sp.groupby(["repo_name", "pr_number"]).agg(best=("rank", "min"), matched=("rank", lambda s: s.notna().sum())).reset_index()
    ex["exposure"] = ex.best.map(lambda r: "unmatched" if pd.isna(r) else STRATA[int(r)])
    d = prs.merge(ex, on=["repo_name", "pr_number"], how="left").merge(ch, on=["repo_name", "pr_number"], how="left")
    d["exposure"] = d.exposure.fillna("unmatched")
    d["mentions_ci"] = d.exposure.isin(["explicit", "ci_word_only"]).astype(int)
    d["size"] = np.log1p(d.additions.fillna(0) + d.deletions.fillna(0))
    d["log_files"] = np.log1p(d.n_files.fillna(0))
    print(f"{len(d):,} PRs; exposure (most CI-like spec the PR touches):")
    print(d.exposure.value_counts().to_string())

    # validity of the keyword exposure: LLM labels of PR-touched specs
    final = load_final(require=False)
    if final is not None:
        v = final[(final.in_pr_specs == 1) & final.label.notna()]
        if len(v):
            vt = pd.crosstab(v.stratum, v.label, normalize="index").reindex(index=STRATA, columns=LABELS).mul(100).round(1)
            show(vt, f"LLM label of PR-touched specs by keyword stratum (% of {len(v)} specs)")
            save(vt.reset_index(), "rq3_exposure_check")

    # GitHub outcomes
    gp = config.CACHE_DIR / "github_prs.jsonl"
    if gp.exists():
        g = pd.DataFrame(_cached(gp, "key").values())
        g = g[g.status == "ok"].copy()
        g["has_checks"] = g.states.map(lambda s: int(any(x for x in s)))
        g["final_green"] = g.states.map(lambda s: float(s[-1] == "SUCCESS") if s and s[-1] else np.nan)
        g["ever_red"] = g.states.map(lambda s: int(any(x in ("FAILURE", "ERROR") for x in s)))
        g["n_fixup"] = g.heads.map(lambda hs: sum(bool(FIXUP.search(h)) for h in hs[1:]))
        g["has_fixup"] = (g.n_fixup > 0).astype(int)
        d["key"] = d.repo_name + "#" + d.pr_number.astype(str)
        d = d.merge(g[["key", "n_commits", "has_checks", "final_green", "ever_red", "n_fixup", "has_fixup"]], on="key", how="left")
    else:
        print("(no GitHub PR data yet: run the 'github' step for CI outcomes and fix-up commits)")
    d.to_parquet(config.OUT_DIR / "rq3_prs.parquet", index=False)

    groups = [("specs mention CI (explicit or 'CI')", d.mentions_ci == 1),
              ("weak words only", d.exposure == "weak_only"), ("no CI words", d.exposure == "none")]
    cols = [c for c in ["changes_test", "changes_ci", "changes_hook", "has_checks", "ever_red", "final_green", "has_fixup"] if c in d]
    rows = []
    for name, m in groups:
        x = d[m]
        r = {"group": name, "PRs": len(x), "repos": x.repo_name.nunique()}
        for c in cols:
            base = x if c not in ("ever_red", "final_green") else x[x.has_checks == 1]
            k, n = int(base[c].sum()), int(base[c].notna().sum())
            pe, lo, hi = wilson(k, n)
            r[c] = "n/a" if n == 0 else f"{100 * pe:.1f}% [{100 * lo:.0f}, {100 * hi:.0f}]"
        if "n_fixup" in d:
            r["fixup_mean"] = round(x.n_fixup.mean(), 2)
        rows.append(r)
    t = pd.DataFrame(rows)
    show(t, "RQ3: PRs by the CI words in the specs they touch (Wilson 95% CI)")
    save(t, "rq3_by_exposure")
    if "n_fixup" in d:
        a, b = d[d.mentions_ci == 1].n_fixup.dropna(), d[d.exposure == "none"].n_fixup.dropna()
        cd = cliffs_delta(a, b)
        print(f"fix-up commits, CI-mention vs no-CI-word PRs: Cliff's delta = {cd:.3f}")
        record("rq3.fixup.cliffs_delta", round(cd, 3))
    mdl = d[d.exposure != "unmatched"].copy()
    mdl["tool_g"] = mdl.tool.where(mdl.tool.map(mdl.tool.value_counts()) >= 100, "other")
    for y, base in [("changes_test", mdl), ("changes_ci", mdl), ("ever_red", mdl[mdl.get("has_checks", 0) == 1] if "has_checks" in mdl else None),
                    ("has_fixup", mdl[mdl.get("has_checks", 0) == 1] if "has_checks" in mdl else None)]:
        if base is None or y not in base or base[y].notna().sum() < 50:
            continue
        try:
            ot = odds_table(gee_logit(f"{y} ~ mentions_ci + size + log_files + C(tool_g)", base.dropna(subset=[y]), groups="repo_name"))
            show(ot.loc[["mentions_ci", "size", "log_files"]], f"RQ3 model: {y} (GEE logit, clustered by repo)")
            save(ot.reset_index().rename(columns={"index": "term"}), f"rq3_model_{y}")
            record(f"rq3.model.{y}.or_mentions_ci", float(ot.loc["mentions_ci", "odds_ratio"]))
            record(f"rq3.model.{y}.p", float(ot.loc["mentions_ci", "p"]))
        except Exception as e:
            print(f"(model {y} skipped: {e})")
    record("rq3.prs", len(d)); record("rq3.prs_mention_ci", int(d.mentions_ci.sum()))


def step_summary():
    p = config.OUT_DIR / "results.json"
    r = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    lines = [f"# SpecMine CI study: results ({config.MODE})", "", f"Dataset: {config.DATASET_VERSION}",
             f"Prompt: {PROMPT_VERSION}; models: {', '.join(config.OLLAMA_MODELS)}; judge: {config.OLLAMA_JUDGE or 'none (hand-settled)'}", ""]
    lines += ["| key | value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sorted(r.items())]
    lines += ["", "Tables: outputs/<mode>/*.csv. Figures: fig_*.pdf."]
    (config.OUT_DIR / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"saved outputs/{config.MODE}/SUMMARY.md ({len(r)} numbers)")


# =====================================================================================================
def main():
    global config
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step")
    ap.add_argument("--mode", default="sample", choices=["sample", "full"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--models", default="")
    a = ap.parse_args()
    config = configure(a.mode)
    models = [m for m in a.models.split(",") if m] or None
    t0 = time.time()
    steps = {
        "setup": step_setup, "screen": step_screen, "prepare": step_prepare,
        "llm-test": lambda: step_llm_test(a.dry_run), "label": lambda: step_label(a.dry_run, models),
        "agree": lambda: step_agree(a.dry_run), "github": step_github, "rq1": step_rq1, "rq2": step_rq2,
        "rq3": step_rq3, "gold-import": step_gold_import, "score": lambda: step_score(a.dry_run), "summary": step_summary,
    }
    if a.step == "all":
        for s in ["setup", "screen", "prepare", "label", "agree", "github", "rq1", "rq2", "rq3", "summary"]:
            print(f"\n================ {s} ================"); steps[s]()
    elif a.step in steps:
        steps[a.step]()
    else:
        print(__doc__); sys.exit(1)
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
