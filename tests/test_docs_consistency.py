"""Automated, hermetic documentation consistency and doc-to-code parity checks."""

from __future__ import annotations

import csv
import json
import re
import tomllib
from pathlib import Path

import pytest

from final_project.cli import build_parser
from final_project.serving.api import app

REPO_ROOT = Path(__file__).resolve().parent.parent

EXCLUDED_DIRS = {".venv", ".git", ".pytest_cache", ".ruff_cache", ".ua", "mlruns"}
EXCLUDED_LIVING_FILES = {"docs/Human/projects.md"}

REQUIRED_LIVING_DOCS = (
    "README.md",
    "AGENTS.md",
    "docs/architecture.md",
    "docs/presentation.md",
    "docs/deployment/azure.md",
    "reports/evaluation_report.md",
)

# Paths retired during remediation; must never reappear in living documentation.
UNCONDITIONALLY_BANNED_PATHS = (
    "remediation-plan.md",
    "architecture-deep-dive.md",
    "handoff-churnops.md",
    "data/retraining/",
    "notebooks/data/",
    "tests/fixtures/",
)

# Legacy-fallback / retirement-notice allowances for otherwise retired paths.
BEST_MODEL_FALLBACK_ALLOWED_FILES = {
    "AGENTS.md",
    "docs/adr/0001-simulator-uses-production-model.md",
    "docs/adr/0002-committed-model-artifacts.md",
}

MLRUNS_ALLOWED_FILE = "docs/architecture.md"

STALE_REGRESSION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("stale 0.12 cutoff claim", re.compile(r"(?<![\d.])0\.12(?![\d.])")),
    ("stale $21,860 savings claim", re.compile(r"\$?\b21,?860\b")),
    ("retired SEVERE risk tier", re.compile(r"\bSEVERE\b")),
    ("retired benchmark_smote_baseline symbol", re.compile(r"\bbenchmark_smote_baseline\b")),
    ("retired 5-Page Application Shell reference", re.compile(r"5-Page Application Shell", re.IGNORECASE)),
    ("retired High Risk New Customer synthetic preset", re.compile(r"High Risk New Customer")),
    ("stale 251/251 test count", re.compile(r"\b251/251\b")),
    ("stale 269/269 test count", re.compile(r"\b269/269\b")),
    (
        "retired glassmorphism design system reference",
        re.compile(r"glassmorphism design system", re.IGNORECASE),
    ),
)

FILE_URI_PATTERN = re.compile(r"file:///", re.IGNORECASE)
FENCE_PATTERN = re.compile(r"^\s*(`{3,}|~{3,})")
INLINE_CODE_PATTERN = re.compile(r"`[^`]*`")
HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
HTML_ANCHOR_PATTERN = re.compile(r'<a\s+[^>]*(?:id|name)=["\']([^"\']+)["\']', re.IGNORECASE)
# Matches standard [text](target), badge [![alt](img)](target), and image ![alt](target).
MARKDOWN_LINK_PATTERN = re.compile(
    r"!?\[((?:[^\[\]]|\[[^\]]*\])*)\]\(([^)\s]+(?:\s+[\"'][^\"']*[\"'])?)\)"
)


def discover_living_markdown_files(repo_root: Path = REPO_ROOT) -> list[Path]:
    """Return all living markdown files under repo_root, excluding curriculum brief and caches."""
    files: list[Path] = []
    for path in sorted(repo_root.rglob("*.md")):
        rel = path.relative_to(repo_root).as_posix()
        if any(part in EXCLUDED_DIRS for part in path.relative_to(repo_root).parts):
            continue
        if rel in EXCLUDED_LIVING_FILES:
            continue
        files.append(path)
    return files


def strip_fenced_code_blocks(text: str) -> str:
    """Replace fenced code block lines with blanks while preserving line numbers."""
    out_lines: list[str] = []
    fence_char: str | None = None
    fence_len = 0
    for line in text.splitlines():
        match = FENCE_PATTERN.match(line)
        if match:
            marker = match.group(1)
            if fence_char is None:
                fence_char = marker[0]
                fence_len = len(marker)
                out_lines.append("")
                continue
            if marker[0] == fence_char and len(marker) >= fence_len:
                fence_char = None
                fence_len = 0
                out_lines.append("")
                continue
        out_lines.append("" if fence_char is not None else line)
    return "\n".join(out_lines)


def slugify_github_heading(heading_text: str) -> str:
    """Convert a markdown heading to a GitHub-style anchor slug."""
    # Unwrap markdown links [label](url) -> label and strip inline code/emphasis markers.
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", heading_text)
    cleaned = cleaned.replace("`", "").replace("*", "").lower()
    cleaned = re.sub(r"[^\w\s-]", "", cleaned).strip()
    return cleaned.replace(" ", "-")


def extract_heading_anchors(markdown_text: str) -> set[str]:
    """Extract all GitHub-style heading anchors and explicit HTML anchors from markdown."""
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    unmasked = strip_fenced_code_blocks(markdown_text)

    for line in unmasked.splitlines():
        for html_match in HTML_ANCHOR_PATTERN.finditer(line):
            anchors.add(html_match.group(1).lower())
        heading_match = HEADING_PATTERN.match(line)
        if not heading_match:
            continue
        base_slug = slugify_github_heading(heading_match.group(2))
        if not base_slug:
            continue
        seen = counts.get(base_slug, 0)
        slug = base_slug if seen == 0 else f"{base_slug}-{seen}"
        counts[base_slug] = seen + 1
        anchors.add(slug)
    return anchors


def extract_relative_links(markdown_text: str) -> list[tuple[int, str]]:
    """Return (1-based line number, raw link target) for all non-external links outside code."""
    results: list[tuple[int, str]] = []
    unmasked = strip_fenced_code_blocks(markdown_text)
    for lineno, raw_line in enumerate(unmasked.splitlines(), start=1):
        # Strip inline code spans so syntax examples like `[x](y)` are ignored.
        line = INLINE_CODE_PATTERN.sub("", raw_line)
        for match in MARKDOWN_LINK_PATTERN.finditer(line):
            raw_target = match.group(2).strip()
            # Drop optional markdown title: target "title"
            target = raw_target.split()[0].strip("<>")
            if target.startswith(("http://", "https://", "mailto:", "tel:", "data:")):
                continue
            results.append((lineno, target))
    return results


def validate_markdown_links(md_files: list[Path], repo_root: Path = REPO_ROOT) -> list[str]:
    """Validate that no file:/// URIs exist and every relative link/anchor resolves cleanly."""
    errors: list[str] = []
    anchor_cache: dict[Path, set[str]] = {}
    root_resolved = repo_root.resolve()

    for md_path in md_files:
        rel_src = md_path.relative_to(repo_root).as_posix()
        text = md_path.read_text(encoding="utf-8")

        for lineno, line in enumerate(text.splitlines(), start=1):
            if FILE_URI_PATTERN.search(line):
                errors.append(f"{rel_src}:{lineno}: non-portable file:/// URI is forbidden")

        for lineno, target in extract_relative_links(text):
            path_part, has_hash, anchor = target.partition("#")
            if path_part == "":
                target_path = md_path.resolve()
            else:
                target_path = (md_path.parent / path_part).resolve()

            try:
                target_path.relative_to(root_resolved)
            except ValueError:
                errors.append(f"{rel_src}:{lineno}: link '{target}' escapes repository root")
                continue

            if not target_path.exists():
                errors.append(f"{rel_src}:{lineno}: broken relative link '{target}'")
                continue

            if has_hash and anchor:
                if target_path.is_dir():
                    errors.append(
                        f"{rel_src}:{lineno}: anchor '#{anchor}' cannot target directory '{path_part}'"
                    )
                    continue
                if target_path not in anchor_cache:
                    anchor_cache[target_path] = extract_heading_anchors(
                        target_path.read_text(encoding="utf-8")
                    )
                if anchor.lower() not in anchor_cache[target_path]:
                    errors.append(
                        f"{rel_src}:{lineno}: broken heading anchor '#{anchor}' in '{target}'"
                    )
    return errors


def validate_retired_paths_and_regressions(
    md_files: list[Path], repo_root: Path = REPO_ROOT
) -> list[str]:
    """Scan living docs for retired paths and known stale factual claims."""
    errors: list[str] = []
    for md_path in md_files:
        rel = md_path.relative_to(repo_root).as_posix()
        text = md_path.read_text(encoding="utf-8")
        lines = text.splitlines()

        for banned in UNCONDITIONALLY_BANNED_PATHS:
            if banned in text:
                errors.append(f"{rel}: contains retired path '{banned}'")

        for lineno, line in enumerate(lines, start=1):
            if "specs/" in line:
                allowed_retirement_note = (
                    rel == "docs/agents/issue-tracker.md" and "retired" in line.lower()
                )
                if not allowed_retirement_note:
                    errors.append(f"{rel}:{lineno}: contains retired path 'specs/'")

            if "best_model.joblib" in line:
                allowed_fallback = rel in BEST_MODEL_FALLBACK_ALLOWED_FILES and (
                    "fallback" in line.lower() or "falling back" in line.lower()
                )
                if not allowed_fallback:
                    errors.append(
                        f"{rel}:{lineno}: contains retired artifact reference 'best_model.joblib'"
                    )

            if "mlruns" in line:
                allowed_mlruns = rel == MLRUNS_ALLOWED_FILE and (
                    "falls back" in line.lower() or ".dockerignore" in line.lower()
                )
                if not allowed_mlruns:
                    errors.append(
                        f"{rel}:{lineno}: references './mlruns' outside fallback/.dockerignore context"
                    )

            for label, pattern in STALE_REGRESSION_PATTERNS:
                if pattern.search(line):
                    errors.append(f"{rel}:{lineno}: contains {label}: {line.strip()}")

    return errors


def _extract_cli_subcommands() -> set[str]:
    parser = build_parser()
    for action in parser._actions:
        if hasattr(action, "choices") and isinstance(action.choices, dict):
            return set(action.choices.keys())
    raise AssertionError("CLI parser has no subcommands")


def _extract_api_routes() -> set[tuple[str, str]]:
    routes: set[tuple[str, str]] = set()
    for route in app.routes:
        methods = getattr(route, "methods", None)
        path = getattr(route, "path", "")
        if not methods or path.startswith(("/openapi", "/docs", "/redoc")):
            continue
        for method in methods:
            if method != "HEAD":
                routes.add((method, path))
    return routes


def _extract_section(text: str, heading_prefix: str) -> str:
    """Return markdown section content starting at heading_prefix until next '## ' heading."""
    lines = text.splitlines()
    start_idx: int | None = None
    for idx, line in enumerate(lines):
        if line.startswith(heading_prefix):
            start_idx = idx + 1
            break
    assert start_idx is not None, f"Missing expected section '{heading_prefix}'"
    end_idx = len(lines)
    for idx in range(start_idx, len(lines)):
        if lines[idx].startswith("## "):
            end_idx = idx
            break
    return "\n".join(lines[start_idx:end_idx])


def _extract_pyproject_info() -> tuple[set[str], set[str]]:
    """Return (core_dependency_names, console_script_names) from pyproject.toml."""
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = {
        re.split(r"[<>=!~;\[\s]", spec.strip(), maxsplit=1)[0]
        for spec in data["project"]["dependencies"]
    }
    scripts = set(data["project"]["scripts"].keys())
    return deps, scripts


def validate_cli_and_api_doc_parity(
    *,
    cli_subcommands: set[str] | None = None,
    api_routes: set[tuple[str, str]] | None = None,
) -> list[str]:
    """Check CLI subcommands, API routes, scripts, and dependencies match living docs."""
    errors: list[str] = []
    arch_text = (REPO_ROOT / "docs/architecture.md").read_text(encoding="utf-8")
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    pres_text = (REPO_ROOT / "docs/presentation.md").read_text(encoding="utf-8")
    azure_text = (REPO_ROOT / "docs/deployment/azure.md").read_text(encoding="utf-8")
    agents_text = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")

    # 1. CLI subcommands parity
    live_subcommands = cli_subcommands if cli_subcommands is not None else _extract_cli_subcommands()
    cli_sections = (
        ("docs/architecture.md", "## 4. CLI Entrypoints", r"^\|\s*`([a-z0-9_-]+)`\s*\|"),
        ("README.md", "## 💻 CLI Command Reference", r"\buv run churn ([a-z0-9_-]+)\b"),
    )
    for doc_name, heading, pattern in cli_sections:
        source_text = arch_text if doc_name == "docs/architecture.md" else readme_text
        documented = set(re.findall(pattern, _extract_section(source_text, heading), re.MULTILINE))
        if documented != live_subcommands:
            errors.append(
                f"{doc_name} CLI commands {sorted(documented)} != cli.py {sorted(live_subcommands)}"
            )

    # 2. FastAPI routes parity
    live_routes = api_routes if api_routes is not None else _extract_api_routes()
    route_sections = (
        (
            "docs/architecture.md",
            "## 5. FastAPI Serving Contract",
            r"^\|\s*`(GET|POST|PUT|DELETE|PATCH)\s+(/[^`]+)`\s*\|",
        ),
        (
            "README.md",
            "## 🌐 REST API Endpoints",
            r"^\|\s*`(GET|POST|PUT|DELETE|PATCH)`\s*\|\s*`(/[^`]+)`\s*\|",
        ),
    )
    for doc_name, heading, pattern in route_sections:
        source_text = arch_text if doc_name == "docs/architecture.md" else readme_text
        documented = set(re.findall(pattern, _extract_section(source_text, heading), re.MULTILINE))
        if documented != live_routes:
            errors.append(
                f"{doc_name} API routes {sorted(documented)} != serving/api.py {sorted(live_routes)}"
            )

    for _, path in sorted(live_routes):
        if path not in pres_text:
            errors.append(f"docs/presentation.md is missing documented API route '{path}'")

    for endpoint in ("/health", "/ready", "/predict", "/explain"):
        if endpoint not in azure_text:
            errors.append(f"docs/deployment/azure.md is missing documented API route '{endpoint}'")

    # 3. pyproject.toml dependencies & scripts parity
    deps, scripts = _extract_pyproject_info()
    dep_line_match = re.search(r"Core dependencies:\s*(.+?)\.", agents_text)
    if not dep_line_match:
        errors.append("AGENTS.md is missing 'Core dependencies:' line")
    else:
        documented_deps = set(re.findall(r"`([a-zA-Z0-9_-]+)`", dep_line_match.group(1)))
        if documented_deps != deps:
            errors.append(
                f"AGENTS.md core dependencies {sorted(documented_deps)} != pyproject.toml {sorted(deps)}"
            )

    for script_name in sorted(scripts):
        if script_name not in agents_text:
            errors.append(f"AGENTS.md is missing pyproject script '{script_name}'")
        if script_name not in arch_text:
            errors.append(f"docs/architecture.md is missing pyproject script '{script_name}'")

    return errors


def _assert_tokens_in_docs(
    docs: dict[str, str],
    tokens: tuple[str, ...],
    *,
    source_label: str,
    numeric_boundary: bool = False,
) -> None:
    """Assert each token appears in every document with optional numeric-boundary matching."""
    for doc_name, doc_text in docs.items():
        for token in tokens:
            if numeric_boundary:
                cents_opt = r"(?:\.00)?" if token.startswith("$") else ""
                pattern = rf"(?<![\d.]){re.escape(token)}{cents_opt}(?!(?:\.\d|\d))"
                matched = re.search(pattern, doc_text) is not None
            else:
                matched = token in doc_text
            assert matched, f"{doc_name} is missing {source_label} value '{token}'"


def test_required_living_docs_exist() -> None:
    """All core living documentation files are present."""
    for rel in REQUIRED_LIVING_DOCS:
        assert (REPO_ROOT / rel).is_file(), f"Missing living document: {rel}"


def test_living_markdown_links_and_anchors() -> None:
    """All relative markdown links and heading anchors resolve, and file:/// URIs are absent."""
    md_files = discover_living_markdown_files()
    errors = validate_markdown_links(md_files)
    assert not errors, "Markdown link/anchor violations:\n" + "\n".join(errors)


def test_no_retired_paths_or_stale_regressions_in_living_docs() -> None:
    """Living docs must not reference retired files/paths or stale factual regressions."""
    md_files = discover_living_markdown_files()
    errors = validate_retired_paths_and_regressions(md_files)
    assert not errors, "Retired path / stale regression violations:\n" + "\n".join(errors)


def test_presentation_guide_contains_current_storyboard_and_preflight_tokens() -> None:
    """docs/presentation.md contains the current 3-view, persona, Copilot, and pre-flight tokens."""
    pres_text = (REPO_ROOT / "docs/presentation.md").read_text(encoding="utf-8")
    required_presentation_tokens = (
        "Executive overview",
        "Customer triage",
        "Model & drift ops",
        "Operations & Retention Copilot",
        "API Connected",
        "Standalone",
        "uv run churn demo",
        "4873-ILOLJ",
        "2386-OWURY",
        "3831-YCPUO",
        "LightGBM (Balanced)",
        "Draft a retention action summary for 4873-ILOLJ",
        "Why did the Performance Decay Trigger fire and when?",
        "GEMINI_API_KEY",
        "OPENROUTER_API_KEY",
        "GROQ_API_KEY",
        "277/277",
    )
    for token in required_presentation_tokens:
        assert token in pres_text, f"docs/presentation.md is missing required token '{token}'"


def test_cli_api_and_dependency_doc_parity() -> None:
    """Documented CLI subcommands, API routes, scripts, and dependencies match source truth."""
    errors = validate_cli_and_api_doc_parity()
    assert not errors, "Doc-to-code parity violations:\n" + "\n".join(errors)


def test_metadata_metrics_and_threshold_doc_parity() -> None:
    """Living docs match calibrated metrics, threshold, algorithm, and split sizes in metadata.json."""
    meta = json.loads((REPO_ROOT / "models/metadata.json").read_text(encoding="utf-8"))
    docs = {
        name: (REPO_ROOT / name).read_text(encoding="utf-8")
        for name in (
            "README.md",
            "docs/architecture.md",
            "docs/presentation.md",
            "docs/deployment/azure.md",
            "reports/evaluation_report.md",
            "GLOSSARY.md",
        )
    }

    algo = meta["algorithm"]
    cutoff_str = f"{meta['optimal_threshold']:.2f}"
    roc_str = f"{meta['holdout_roc_auc']:.4f}"
    pr_str = f"{meta['holdout_pr_auc']:.4f}"
    brier_str = f"{meta['holdout_brier_score']:.4f}"
    savings_str = f"${int(round(meta['cost_savings'])):,}"
    optimal_loss_str = f"${int(round(meta['cost_at_optimal'])):,}"
    default_loss_str = f"${int(round(meta['cost_at_default'])):,}"
    f1_cutoff_str = f"{meta['threshold_comparison']['f1_optimal']['threshold']:.2f}"
    f1_loss_str = f"${int(round(meta['threshold_comparison']['f1_optimal']['cost'])):,}"
    optimal_fn_str = str(meta["threshold_comparison"]["cost_optimal"]["fn"])
    optimal_fp_str = str(meta["threshold_comparison"]["cost_optimal"]["fp"])

    eval_docs = {
        name: docs[name]
        for name in ("README.md", "docs/presentation.md", "reports/evaluation_report.md")
    }
    _assert_tokens_in_docs(eval_docs, (algo,), source_label="metadata.json")
    _assert_tokens_in_docs(
        eval_docs,
        (
            cutoff_str,
            roc_str,
            pr_str,
            brier_str,
            savings_str,
            optimal_loss_str,
            default_loss_str,
            f1_cutoff_str,
            f1_loss_str,
            optimal_fn_str,
            optimal_fp_str,
            f"{meta['pre_refit_train_samples']:,}",
            f"{meta['val_samples']:,}",
            f"{meta['test_samples']:,}",
        ),
        source_label="metadata.json",
        numeric_boundary=True,
    )
    # Threshold must appear in an explicit threshold/cutoff line, not just an unrelated 0.10.
    for doc_name, doc_text in eval_docs.items():
        assert any(
            re.search(r"(?:cutoff|threshold)", line, re.IGNORECASE)
            and re.search(rf"(?<![\d.]){re.escape(cutoff_str)}(?![\d.])", line)
            for line in doc_text.splitlines()
        ), f"{doc_name} does not state optimal threshold '{cutoff_str}' in a threshold/cutoff context"

    split_docs = {"docs/architecture.md": docs["docs/architecture.md"]}
    _assert_tokens_in_docs(
        split_docs,
        (
            f"{meta['pre_refit_train_samples']:,}",
            f"{meta['val_samples']:,}",
            f"{meta['test_samples']:,}",
            f"{meta['train_samples']:,}",
            str(meta["feature_count"]),
        ),
        source_label="metadata.json",
        numeric_boundary=True,
    )

    assert meta["model_sha256"] in docs["README.md"], "README.md model_sha256 mismatch"
    assert meta["timestamp"] in docs["README.md"], "README.md model timestamp mismatch"
    assert meta["timestamp"] in docs["docs/deployment/azure.md"], "azure.md model timestamp mismatch"
    assert algo in docs["docs/deployment/azure.md"], "azure.md algorithm mismatch"
    assert cutoff_str in docs["docs/deployment/azure.md"], "azure.md optimal_threshold mismatch"
    assert "sqlite:///mlflow.db" in docs["README.md"], "README.md must document sqlite:///mlflow.db"
    assert "models/metadata.json" in docs["GLOSSARY.md"]


def test_drift_metrics_doc_parity() -> None:
    """Living docs match zero-leakage drift/retraining values in data/drift/drift_metrics.csv."""
    with (REPO_ROOT / "data/drift/drift_metrics.csv").open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    assert "never_retrain_auc_live" in fieldnames, (
        "drift_metrics.csv is missing 'never_retrain_auc_live' column"
    )

    by_week = {int(r["week"]): r for r in rows}
    labeled_rows = [r for r in rows if int(r["n_labeled"]) > 0]
    assert labeled_rows, "drift_metrics.csv has no labeled weeks"
    for r in labeled_rows:
        assert r["never_retrain_auc_live"] not in (None, ""), (
            f"Week {r['week']} is missing non-null never_retrain_auc_live"
        )

    retrained_weeks = [w for w, r in sorted(by_week.items()) if r["retrained"] == "True"]
    drift_start_week = 5
    assert all(w > drift_start_week for w in retrained_weeks), (
        f"False pre-drift or immediate-onset retrain detected in CSV: {retrained_weeks}"
    )
    assert 3 not in retrained_weeks and 5 not in retrained_weeks, (
        f"Unexpected pre-drift/Week 5 retrain in CSV: {retrained_weeks}"
    )
    assert 7 in retrained_weeks, f"Expected Week 7 retrain in CSV, got {retrained_weeks}"

    w5 = by_week[5]
    w7 = by_week[7]
    w8 = by_week[8]
    assert float(w8["retrain_model_auc_recent"]) > float(w8["never_retrain_auc_live"]), (
        f"Expected Week 8 honest recovery (retrained > frozen live baseline), "
        f"got {w8['retrain_model_auc_recent']} <= {w8['never_retrain_auc_live']}"
    )

    never_retrain_ref_auc = f"{float(w5['never_retrain_auc_reference']):.4f}"
    w7_w8_auc_tokens = (
        f"{float(w7['retrain_model_auc_recent']):.4f}",
        f"{float(w7['best_retrain_auc']):.4f}",
        f"{float(w8['retrain_model_auc_recent']):.4f}",
        f"{float(w8['never_retrain_auc_live']):.4f}",
    )
    psi_tokens = (
        f"{float(w5['psi_max']):.4f}",
        f"{float(w5['psi_mean']):.4f}",
    )

    docs = {
        name: (REPO_ROOT / name).read_text(encoding="utf-8")
        for name in ("AGENTS.md", "README.md", "docs/presentation.md")
    }
    for doc_name, doc_text in docs.items():
        for week in retrained_weeks:
            assert re.search(rf"\bweeks?\b[^\n]*\b{week}\b", doc_text, re.IGNORECASE), (
                f"{doc_name} is missing retrained week {week} from drift_metrics.csv"
            )

    _assert_tokens_in_docs(
        docs, (never_retrain_ref_auc,), source_label="drift_metrics.csv", numeric_boundary=True
    )
    _assert_tokens_in_docs(
        docs,
        w7_w8_auc_tokens,
        source_label="drift_metrics.csv",
        numeric_boundary=True,
    )
    _assert_tokens_in_docs(
        docs,
        psi_tokens,
        source_label="drift_metrics.csv",
        numeric_boundary=True,
    )


def test_documented_test_module_count_matches_repo() -> None:
    """Test module counts documented in living docs stay aligned with tests/test_*.py."""
    actual_modules = len(list((REPO_ROOT / "tests").glob("test_*.py")))
    agents_text = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    arch_text = (REPO_ROOT / "docs/architecture.md").read_text(encoding="utf-8")

    assert f"across {actual_modules} test modules" in agents_text
    assert f"across {actual_modules} modules" in readme_text
    assert f"across `{actual_modules}` `tests/test_*.py` files" in arch_text


def test_glossary_and_adr_0001_day1_terms() -> None:
    """GLOSSARY.md and ADR 0001 define Day 1 domain terms and zero-leakage simulation rules."""
    glossary_text = (REPO_ROOT / "GLOSSARY.md").read_text(encoding="utf-8")
    adr_text = (
        REPO_ROOT / "docs/adr/0001-simulator-uses-production-model.md"
    ).read_text(encoding="utf-8")

    for term in (
        "**Operational Risk Tier**",
        "**Operations & Retention Copilot**",
        "**Counterfactual What-If Simulation**",
        "**Live AUC**",
    ):
        assert term in glossary_text, f"GLOSSARY.md is missing term {term}"

    assert "prequential" in glossary_text.lower(), "GLOSSARY.md Live AUC must specify prequential scoring"
    assert "test-then-train" in glossary_text.lower(), "GLOSSARY.md Live AUC must specify test-then-train"
    assert "never_retrain_auc_live" in glossary_text, "GLOSSARY.md Live AUC must reference never_retrain_auc_live"

    assert "30%" in adr_text, "ADR 0001 must document the disjoint 30% baseline partition"
    assert "disjoint" in adr_text.lower(), "ADR 0001 must document disjoint partitioning"
    assert "clone" in adr_text.lower(), "ADR 0001 must document fitting a clean baseline clone"
    assert "prequential" in adr_text.lower(), "ADR 0001 must document prequential scoring"
    assert "test-then-train" in adr_text.lower(), "ADR 0001 must document test-then-train scoring"


def test_slugify_github_heading_strips_emoji_without_leading_hyphen() -> None:
    """Emoji-prefixed headings slugify cleanly without leading hyphens or stripped underscores."""
    assert slugify_github_heading("## 💻 CLI Command Reference".lstrip("# ")) == "cli-command-reference"
    assert slugify_github_heading("model_sha256 Verification") == "model_sha256-verification"


@pytest.mark.parametrize(
    ("bad_markdown", "expected_substr"),
    [
        ("See [missing](does/not/exist.md) for details.", "broken relative link"),
        ("Jump to [missing section](README.md#no-such-heading).", "broken heading anchor"),
        ("Bad local link [log](file:///tmp/out.log).", "file:/// URI is forbidden"),
    ],
)
def test_link_validator_rejects_broken_links(
    tmp_path: Path, bad_markdown: str, expected_substr: str
) -> None:
    """Introducing a broken link, bad anchor, or file:/// URI fails with a clear diagnostic."""
    readme = tmp_path / "README.md"
    readme.write_text("# Valid Heading\n", encoding="utf-8")
    doc = tmp_path / "doc.md"
    doc.write_text(bad_markdown, encoding="utf-8")

    errors = validate_markdown_links([readme, doc], repo_root=tmp_path)
    assert errors and any(expected_substr in err for err in errors)


@pytest.mark.parametrize(
    ("bad_content", "expected_substr"),
    [
        ("Legacy plan at specs/implementation_plan.md.", "specs/"),
        ("Old artifact models/best_model.joblib.", "best_model.joblib"),
        ("Use threshold 0.12 for optimal recall.", "0.12 cutoff"),
        ("Net savings of $21,860 on holdout.", "$21,860"),
        ("Risk tier is SEVERE.", "SEVERE"),
        ("Run benchmark_smote_baseline() first.", "benchmark_smote_baseline"),
        ("Tracking URI is ./mlruns by default.", "mlruns"),
    ],
)
def test_regression_validator_rejects_stale_claims(
    tmp_path: Path, bad_content: str, expected_substr: str
) -> None:
    """Introducing any retired path or stale factual claim fails with a clear diagnostic."""
    doc = tmp_path / "README.md"
    doc.write_text(bad_content, encoding="utf-8")

    errors = validate_retired_paths_and_regressions([doc], repo_root=tmp_path)
    assert errors and any(expected_substr in err for err in errors)


def test_parity_validator_rejects_undocumented_cli_and_api() -> None:
    """Undocumented CLI subcommands or FastAPI routes fail with clear diagnostic messages."""
    extra_cli = _extract_cli_subcommands() | {"undocumented-cmd"}
    cli_errors = validate_cli_and_api_doc_parity(cli_subcommands=extra_cli)
    assert cli_errors and any("undocumented-cmd" in err for err in cli_errors)

    extra_routes = _extract_api_routes() | {("GET", "/undocumented-route")}
    api_errors = validate_cli_and_api_doc_parity(api_routes=extra_routes)
    assert api_errors and any("/undocumented-route" in err for err in api_errors)
