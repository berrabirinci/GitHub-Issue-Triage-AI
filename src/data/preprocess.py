"""Prepare raw GitHub issues for model training."""

import argparse
import json
from pathlib import Path
from typing import Any

RAW_PATH = Path("data/raw/github_issues.jsonl")
PROCESSED_PATH = Path("data/processed/github_issues.jsonl")


def clean_text(value: Any) -> str:
    """Trim whitespace while keeping paragraph breaks."""
    if not isinstance(value, str):
        return ""

    lines = [line.strip() for line in value.splitlines()]
    return "\n".join(line for line in lines if line)


def preprocess(raw_path: Path = RAW_PATH, processed_path: Path = PROCESSED_PATH) -> None:
    seen: set[tuple[str, str]] = set()
    if processed_path.exists():
        with processed_path.open("r", encoding="utf-8") as existing_file:
            for line in existing_file:
                if not line.strip():
                    continue
                issue = json.loads(line)
                key = (
                    str(issue.get("repository")),
                    str(issue.get("issue_number")),
                )
                seen.add(key)
    processed: list[dict[str, Any]] = []

    raw_count = 0
    duplicate_count = 0
    unlabeled_count = 0
    invalid_count = 0

    with raw_path.open("r", encoding="utf-8") as raw_file:
        for line in raw_file:
            if not line.strip():
                continue

            raw_count += 1

            try:
                issue = json.loads(line)
            except json.JSONDecodeError:
                invalid_count += 1
                continue

            repository = issue.get("repository")
            issue_number = issue.get("issue_number")

            if not repository or issue_number is None:
                invalid_count += 1
                continue

            key = (str(repository), str(issue_number))
            if key in seen:
                duplicate_count += 1
                continue
            seen.add(key)

            title = clean_text(issue.get("title"))
            body = clean_text(issue.get("body"))

            labels = issue.get("labels") or []
            labels = sorted(
                {
                    str(label).strip().lower()
                    for label in labels
                    if str(label).strip()
                }
            )

            # A supervised model needs at least one label to learn from.
            if not labels:
                unlabeled_count += 1
                continue

            text = "\n\n".join(part for part in (title, body) if part)
            if not text:
                invalid_count += 1
                continue

            processed.append(
                {
                    "repository": repository,
                    "issue_number": issue_number,
                    "title": title,
                    "body": body,
                    "text": text,
                    "labels": labels,
                    "state": issue.get("state"),
                    "html_url": issue.get("html_url"),
                }
            )

    processed_path.parent.mkdir(parents=True, exist_ok=True)

    with processed_path.open("a", encoding="utf-8", newline="\n") as output_file:
        for issue in processed:
            output_file.write(json.dumps(issue, ensure_ascii=False) + "\n")

    print(f"Raw kayıt: {raw_count}")
    print(f"İşlenen kayıt: {len(processed)}")
    print(f"Etiketsiz atlanan: {unlabeled_count}")
    print(f"Tekrar atlanan: {duplicate_count}")
    print(f"Bozuk kayıt: {invalid_count}")
    print(f"Kaynak: {raw_path}")
    print(f"Kaydedildi: {processed_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean GitHub issue JSONL data.")
    parser.add_argument("--input", type=Path, default=RAW_PATH)
    parser.add_argument("--output", type=Path, default=PROCESSED_PATH)
    args = parser.parse_args()
    preprocess(args.input, args.output)


if __name__ == "__main__":
    main()
