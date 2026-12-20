"""Assign broad categories to processed GitHub issues and count them."""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "github_issues.jsonl"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "github_issues_categorized.jsonl"

CATEGORY_NAMES = (
    "feature request",
    "bug",
    "documentation",
    "question",
)


def categorize_labels(labels: list[str]) -> tuple[str | None, str]:
    """Return one category, or mark the labels ambiguous/unclassified."""
    found = set()

    for label in labels:
        if not isinstance(label, str):
            continue

        label = label.lower()

        if "bug" in label:
            found.add("bug")
        if "feature" in label or "enhancement" in label:
            found.add("feature request")
        if "doc" in label:
            found.add("documentation")
        if "question" in label:
            found.add("question")

    if len(found) == 1:
        return found.pop(), "categorized"
    if len(found) > 1:
        return None, "ambiguous"
    return None, "uncategorized"


def main(input_file: Path = INPUT_FILE, output_file: Path = OUTPUT_FILE) -> None:
    if not input_file.exists():
        raise FileNotFoundError(f"Processed data file not found: {input_file}")

    counts = Counter()
    existing_keys: set[tuple[str, str]] = set()
    skipped_existing = 0

    if output_file.exists():
        with output_file.open("r", encoding="utf-8") as existing_file:
            for line in existing_file:
                if not line.strip():
                    continue
                existing_issue = json.loads(line)
                key = (
                    str(existing_issue.get("repository")),
                    str(existing_issue.get("issue_number")),
                )
                existing_keys.add(key)

    with input_file.open("r", encoding="utf-8") as source, output_file.open(
        "a", encoding="utf-8"
    ) as destination:
        for line in source:
            if not line.strip():
                continue

            issue: dict[str, Any] = json.loads(line)
            key = (
                str(issue.get("repository")),
                str(issue.get("issue_number")),
            )
            if key in existing_keys:
                skipped_existing += 1
                continue
            existing_keys.add(key)

            category, status = categorize_labels(issue.get("labels", []))

            issue["category"] = category
            issue["category_status"] = status

            destination.write(
                json.dumps(issue, ensure_ascii=False) + "\n"
            )

            counts[category or status] += 1

    print(f"Newly categorized: {sum(counts.values())} issues")
    print(f"Already present, skipped: {skipped_existing}")
    print("Category counts:")

    for category in CATEGORY_NAMES:
        print(f"  {category}: {counts[category]}")

    print(f"  ambiguous: {counts['ambiguous']}")
    print(f"  uncategorized: {counts['uncategorized']}")
    print(f"Saved categorized issues to: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Categorize processed GitHub issues.")
    parser.add_argument("--input", type=Path, default=INPUT_FILE)
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    args = parser.parse_args()
    main(args.input, args.output)
