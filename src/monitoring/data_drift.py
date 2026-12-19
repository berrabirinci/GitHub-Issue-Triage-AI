"""Create an Evidently report comparing training and validation issue data."""

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.models.text_features import build_issue_text


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_FILE = PROJECT_ROOT / "data" / "processed" / "github_issues_categorized.jsonl"
VALIDATION_FILE = (
    PROJECT_ROOT / "data" / "processed" / "github_issues_validation_split.jsonl"
)
TEST_FILE = PROJECT_ROOT / "data" / "processed" / "github_issues_test_split.jsonl"
OUTPUT_FILE = PROJECT_ROOT / "reports" / "data_drift_validation.html"

CATEGORIES = {"bug", "documentation", "feature request", "question"}
WORD_PATTERN = re.compile(r"\b\w+\b", flags=re.UNICODE)


def issue_key(issue: dict[str, Any]) -> tuple[str, str] | None:
    repository = issue.get("repository")
    issue_number = issue.get("issue_number")
    if repository is None or issue_number is None:
        return None
    return str(repository), str(issue_number)


def read_issues(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    issues = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                issue = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path}, line {line_number}") from error
            if isinstance(issue, dict):
                issues.append(issue)
    return issues


def monitoring_frame(issues: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for issue in issues:
        category = issue.get("category")
        if category not in CATEGORIES:
            continue

        title = str(issue.get("title") or "")
        body = str(issue.get("body") or "")
        model_text = build_issue_text(title, body, str(issue.get("text") or ""))
        if not model_text:
            continue
        rows.append(
            {
                "category": category,
                "repository": str(issue.get("repository") or "unknown"),
                "title_chars": len(title),
                "body_chars": len(body),
                "issue_chars": len(model_text),
                "title_word_count": len(WORD_PATTERN.findall(title)),
                "body_word_count": len(WORD_PATTERN.findall(body)),
                "model_input_chars": len(model_text),
                "model_input_word_count": len(WORD_PATTERN.findall(model_text)),
                "has_body": bool(body.strip()),
            }
        )

    if not rows:
        raise ValueError("No labeled issues from the four supported categories were found.")
    return pd.DataFrame(rows)


def make_report(
    reference_path: Path = TRAIN_FILE,
    current_path: Path = VALIDATION_FILE,
    output_path: Path = OUTPUT_FILE,
) -> Path:
    reference_issues = read_issues(reference_path)

    # Match the training script: held-out examples must not appear in the
    # reference/training distribution.
    held_out_keys: set[tuple[str, str]] = set()
    for held_out_path in (VALIDATION_FILE, TEST_FILE):
        if not held_out_path.exists():
            continue
        for issue in read_issues(held_out_path):
            key = issue_key(issue)
            if key is not None:
                held_out_keys.add(key)

    reference_issues = [
        issue
        for issue in reference_issues
        if issue_key(issue) is None or issue_key(issue) not in held_out_keys
    ]
    current_issues = read_issues(current_path)

    reference_data = monitoring_frame(reference_issues)
    current_data = monitoring_frame(current_issues)

    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(
        reference_data=reference_data,
        current_data=current_data,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(output_path))

    print(f"Reference issues: {len(reference_data)} ({reference_path.name})")
    print(f"Current issues: {len(current_data)} ({current_path.name})")
    print(f"Drift report saved to: {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare issue data distributions and save an Evidently HTML report."
    )
    parser.add_argument("--reference", type=Path, default=TRAIN_FILE)
    parser.add_argument("--current", type=Path, default=VALIDATION_FILE)
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    args = parser.parse_args()
    make_report(args.reference, args.current, args.output)


if __name__ == "__main__":
    main()
