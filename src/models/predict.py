"""Predict a triage category for a GitHub issue."""

import argparse
import os
from pathlib import Path

import joblib

from src.models.text_features import build_issue_text


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_FILE = PROJECT_ROOT / "models" / "issue_classifier.joblib"
CATEGORIES = {"feature request", "bug", "documentation", "question"}


def predict_issue(title: str, body: str, model_path: Path = MODEL_FILE) -> str:
    """Load the saved classifier and return one triage category."""
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found: {model_path}")

    model = joblib.load(model_path)
    text = build_issue_text(title, body)
    category = str(model.predict([text])[0])
    if category not in CATEGORIES:
        raise ValueError(f"Unexpected model category: {category}")
    return category


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--title", default=os.environ.get("ISSUE_TITLE", ""))
    parser.add_argument("--body", default=os.environ.get("ISSUE_BODY", ""))
    parser.add_argument(
        "--github-output",
        action="store_true",
        help="Write the category in GitHub Actions output format.",
    )
    args = parser.parse_args()

    category = predict_issue(args.title, args.body)
    if args.github_output:
        output_file = os.environ.get("GITHUB_OUTPUT")
        if not output_file:
            raise RuntimeError("GITHUB_OUTPUT is not set; run inside GitHub Actions.")
        with open(output_file, "a", encoding="utf-8") as file:
            file.write(f"category={category}\n")
    else:
        print(f"Suggested category: {category}")


if __name__ == "__main__":
    main()
