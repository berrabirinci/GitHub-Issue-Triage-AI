"""Evaluate the saved issue classifier on the separate test dataset."""

import json
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import mlflow
from sklearn.metrics import classification_report, confusion_matrix

from src.models.text_features import build_issue_text


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "github_issues_test_split.jsonl"
)
MODEL_FILE = PROJECT_ROOT / "models" / "issue_classifier.joblib"
MLFLOW_TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
MLFLOW_EXPERIMENT = "github-issue-triage"

CATEGORIES = ("bug", "documentation", "feature request", "question")


def main() -> None:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Test data file not found: {DATA_FILE}")
    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Saved model not found: {MODEL_FILE}")

    texts: list[str] = []
    actual_categories: list[str] = []

    with DATA_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            issue: dict[str, Any] = json.loads(line)
            category = issue.get("category")
            if category not in CATEGORIES:
                continue

            text = build_issue_text(
                issue.get("title"),
                issue.get("body"),
                issue.get("text", ""),
            )
            if not text:
                continue

            texts.append(text)
            actual_categories.append(category)

    if not texts:
        raise ValueError("No labeled test issues with text were found.")

    model = joblib.load(MODEL_FILE)
    predicted_categories = model.predict(texts)

    report_text = classification_report(
        actual_categories,
        predicted_categories,
        labels=list(CATEGORIES),
        target_names=list(CATEGORIES),
        zero_division=0,
    )
    report = classification_report(
        actual_categories,
        predicted_categories,
        labels=list(CATEGORIES),
        target_names=list(CATEGORIES),
        zero_division=0,
        output_dict=True,
    )
    counts = Counter(actual_categories)

    print(f"Test issues: {len(texts)}")
    print("Category counts:")
    for category in CATEGORIES:
        print(f"  {category}: {counts[category]}")
    print("\nEvaluation on separate test data:")
    print(report_text)
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(confusion_matrix(actual_categories, predicted_categories, labels=list(CATEGORIES)))

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    with mlflow.start_run(run_name="test-tfidf-logistic-regression") as run:
        mlflow.set_tag("stage", "test")
        mlflow.log_params({"test_dataset": DATA_FILE.name})
        mlflow.log_param("test_issues", len(texts))
        for category in CATEGORIES:
            mlflow.log_param(
                f"test_{category.replace(' ', '_')}_count",
                counts[category],
            )

        metrics = {
            "test_accuracy": report["accuracy"],
            "test_macro_f1": report["macro avg"]["f1-score"],
            "test_weighted_f1": report["weighted avg"]["f1-score"],
        }
        for category in CATEGORIES:
            for metric_name in ("precision", "recall", "f1-score"):
                metrics[
                    f"test_{category.replace(' ', '_')}_"
                    f"{metric_name.replace('-', '_')}"
                ] = report[category][metric_name]
        mlflow.log_metrics(metrics)

        print(f"MLflow run ID: {run.info.run_id}")
        print(f"MLflow tracking database: {PROJECT_ROOT / 'mlflow.db'}")


if __name__ == "__main__":
    main()
