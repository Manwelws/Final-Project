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
    # Unwrap markdown links [label](url) -> label and remove inline formatting markers.
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", heading_text)
    cleaned = cleaned.replace("`", "").replace("*", "").replace("_", "").strip().lower()
    cleaned = re.sub(r"[^\w\s-]", "", cleaned)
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


def _extract_pyproject_dependencies() -> tuple[set[str], set[str]]:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = set()
    for spec in data["project"]["dependencies"]:
        pkg = re.split(r"[<>=!~;\[\s]", spec.strip(), maxsplit=1)[0]
        deps.add(pkg)
    scripts = set(data["project"]["scripts"].keys())
    return deps, scripts


def validate_cli_and_api_doc_parity(
    *,
    arch_text: str | None = None,
    readme_text: str | None = None,
    pres_text: str | None = None,
    agents_text: str | None = None,
    cli_subcommands: set[str] | None = None,
    api_routes: set[tuple[str, str]] | None = None,
) -> list[str]:
    """Check CLI subcommands, API routes, and dependencies match living docs."""
    errors: list[str] = []
    arch_text = arch_text if arch_text is not None else (REPO_ROOT / "docs/architecture.md").read_text(encoding="utf-8")
    readme_text = readme_text if readme_text is not None else (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    pres_text = pres_text if pres_text is not None else (REPO_ROOT / "docs/presentation.md").read_text(encoding="utf-8")
    agents_text = agents_text if agents_text is not None else (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")

    # 1. CLI subcommands parity
    live_subcommands = cli_subcommands if cli_subcommands is not None else _extract_cli_subcommands()
    arch_cli_sec = _extract_section(arch_text, "## 4. CLI Entrypoints")
    arch_cli_cmds = set(re.findall(r"^\|\s*`([a-z0-9_-]+)`\s*\|", arch_cli_sec, re.MULTILINE))
    if arch_cli_cmds != live_subcommands:
        errors.append(
            f"docs/architecture.md CLI table {sorted(arch_cli_cmds)} != cli.py {sorted(live_subcommands)}"
        )

    readme_cli_sec = _extract_section(readme_text, "## 💻 CLI Command Reference")
    readme_cli_cmds = set(re.findall(r"\buv run churn ([a-z0-9_-]+)\b", readme_cli_sec))
    if readme_cli_cmds != live_subcommands:
        errors.append(
            f"README.md CLI section {sorted(readme_cli_cmds)} != cli.py {sorted(live_subcommands)}"
        )

    # 2. FastAPI routes parity
    live_routes = api_routes if api_routes is not None else _extract_api_routes()
    arch_api_sec = _extract_section(arch_text, "## 5. FastAPI Serving Contract")
    arch_api_routes = set(
        re.findall(r"^\|\s*`(GET|POST|PUT|DELETE|PATCH)\s+(/[^`]+)`\s*\|", arch_api_sec, re.MULTILINE)
    )
    if arch_api_routes != live_routes:
        errors.append(
            f"docs/architecture.md API table {sorted(arch_api_routes)} != serving/api.py {sorted(live_routes)}"
        )

    readme_api_sec = _extract_section(readme_text, "## 🌐 REST API Endpoints")
    readme_api_routes = set(
        re.findall(
            r"^\|\s*`(GET|POST|PUT|DELETE|PATCH)`\s*\|\s*`(/[^`]+)`\s*\|",
            readme_api_sec,
            re.MULTILINE,
        )
    )
    if readme_api_routes != live_routes:
        errors.append(
            f"README.md API table {sorted(readme_api_routes)} != serving/api.py {sorted(live_routes)}"
        )

    for _, path in sorted(live_routes):
        if path not in pres_text:
            errors.append(f"docs/presentation.md is missing documented API route '{path}'")

    # 3. pyproject.toml dependencies & scripts parity
    deps, scripts = _extract_pyproject_dependencies()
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


def test_cli_api_and_dependency_doc_parity() -> None:
    """Documented CLI subcommands, API routes, scripts, and dependencies match source truth."""
    errors = validate_cli_and_api_doc_parity()
    assert not errors, "Doc-to-code parity violations:\n" + "\n".join(errors)


def test_metadata_metrics_and_threshold_doc_parity() -> None:
    """Living docs match calibrated metrics, threshold, algorithm, and split sizes in metadata.json."""
    meta = json.loads((REPO_ROOT / "models/metadata.json").read_text(encoding="utf-8"))
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    pres_text = (REPO_ROOT / "docs/presentation.md").read_text(encoding="utf-8")
    azure_text = (REPO_ROOT / "docs/deployment/azure.md").read_text(encoding="utf-8")
    report_text = (REPO_ROOT / "reports/evaluation_report.md").read_text(encoding="utf-8")
    glossary_text = (REPO_ROOT / "GLOSSARY.md").read_text(encoding="utf-8")

    algo = meta["algorithm"]
    cutoff = f"{meta['optimal_threshold']:.2f}"
    roc_4 = f"{meta['holdout_roc_auc']:.4f}"
    pr_4 = f"{meta['holdout_pr_auc']:.4f}"
    brier_4 = f"{meta['holdout_brier_score']:.4f}"
    savings_int = f"${int(round(meta['cost_savings'])):,}"
    opt_loss_int = f"${int(round(meta['cost_at_optimal'])):,}"
    def_loss_int = f"${int(round(meta['cost_at_default'])):,}"
    f1_cutoff = f"{meta['threshold_comparison']['f1_optimal']['threshold']:.2f}"
    f1_loss_int = f"${int(round(meta['threshold_comparison']['f1_optimal']['cost'])):,}"
    opt_fn = str(meta["threshold_comparison"]["cost_optimal"]["fn"])
    opt_fp = str(meta["threshold_comparison"]["cost_optimal"]["fp"])

    for doc_name, doc_text in (
        ("README.md", readme_text),
        ("docs/presentation.md", pres_text),
        ("reports/evaluation_report.md", report_text),
    ):
        for expected in (
            algo,
            cutoff,
            roc_4,
            pr_4,
            brier_4,
            savings_int,
            opt_loss_int,
            def_loss_int,
            f1_cutoff,
            f1_loss_int,
            opt_fn,
            opt_fp,
        ):
            assert expected in doc_text, (
                f"{doc_name} is missing metadata-aligned value '{expected}'"
            )

    assert meta["model_sha256"] in readme_text, "README.md model_sha256 mismatch"
    assert meta["timestamp"] in readme_text, "README.md model timestamp mismatch"
    assert meta["timestamp"] in azure_text, "docs/deployment/azure.md model timestamp mismatch"
    assert algo in azure_text, "docs/deployment/azure.md algorithm mismatch"
    assert cutoff in azure_text, "docs/deployment/azure.md optimal_threshold mismatch"
    assert "sqlite:///mlflow.db" in readme_text, "README.md must document sqlite:///mlflow.db"
    assert "models/metadata.json" in glossary_text

    # Split counts
    train_pre = f"{meta['pre_refit_train_samples']:,}"
    val_n = f"{meta['val_samples']:,}"
    test_n = f"{meta['test_samples']:,}"
    for doc_name, doc_text in (
        ("README.md", readme_text),
        ("docs/presentation.md", pres_text),
        ("reports/evaluation_report.md", report_text),
    ):
        for split_token in (train_pre, val_n, test_n):
            assert split_token in doc_text, (
                f"{doc_name} is missing split size '{split_token}' from metadata.json"
            )


def test_drift_metrics_doc_parity() -> None:
    """Living docs match drift/retraining values recorded in data/drift/drift_metrics.csv."""
    with (REPO_ROOT / "data/drift/drift_metrics.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_week = {int(r["week"]): r for r in rows}
    retrained_weeks = [w for w, r in sorted(by_week.items()) if r["retrained"] == "True"]
    assert retrained_weeks == [3, 5, 7], f"Unexpected retrained weeks in CSV: {retrained_weeks}"

    w5 = by_week[5]
    w7 = by_week[7]
    baseline_auc = f"{float(w5['never_retrain_auc_reference']):.4f}"
    retrain_auc_tokens = (
        f"{float(w5['retrain_model_auc_recent']):.4f}",
        f"{float(w5['best_retrain_auc']):.4f}",
        f"{float(w7['retrain_model_auc_recent']):.4f}",
    )
    psi_tokens = (
        f"{float(w5['psi_max']):.4f}",
        f"{float(w5['psi_mean']):.4f}",
    )

    for doc_name in ("AGENTS.md", "README.md", "docs/presentation.md"):
        doc_text = (REPO_ROOT / doc_name).read_text(encoding="utf-8")
        assert baseline_auc in doc_text, (
            f"{doc_name} is missing drift_metrics.csv baseline AUC '{baseline_auc}'"
        )

    for doc_name in ("AGENTS.md", "docs/presentation.md"):
        doc_text = (REPO_ROOT / doc_name).read_text(encoding="utf-8")
        for token in retrain_auc_tokens:
            assert token in doc_text, (
                f"{doc_name} is missing drift_metrics.csv AUC value '{token}'"
            )

    for doc_name in ("README.md", "docs/presentation.md"):
        doc_text = (REPO_ROOT / doc_name).read_text(encoding="utf-8")
        for token in psi_tokens:
            assert token in doc_text, (
                f"{doc_name} is missing drift_metrics.csv PSI value '{token}'"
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
