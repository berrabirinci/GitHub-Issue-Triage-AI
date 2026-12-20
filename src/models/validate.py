"""Evaluate the saved issue classifier on the separate validation dataset."""

import argparse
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
    / "github_issues_validation_split.jsonl"
)
REVIEWED_DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "github_issues_validation_split_reviewed.jsonl"
)
MODEL_FILE = PROJECT_ROOT / "models" / "issue_classifier.joblib"
MLFLOW_TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
MLFLOW_EXPERIMENT = "github-issue-triage"

CATEGORIES = ("bug", "documentation", "feature request", "question")


def main(
    data_file: Path = DATA_FILE,
    validation_label_source: str = "github_label_derived",
) -> None:
    if not data_file.exists():
        raise FileNotFoundError(f"Validation data file not found: {data_file}")
    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Saved model not found: {MODEL_FILE}")

    texts: list[str] = []
    actual_categories: list[str] = []

    with data_file.open("r", encoding="utf-8") as file:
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
        raise ValueError("No labeled validation issues with text were found.")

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

    print(f"Validation issues: {len(texts)}")
    print("Category counts:")
    for category in CATEGORIES:
        print(f"  {category}: {counts[category]}")
    print("\nEvaluation on separate validation data:")
    print(report_text)
    matrix = confusion_matrix(actual_categories, predicted_categories, labels=list(CATEGORIES))
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(matrix)

    metric_values = {
        "accuracy": report["accuracy"],
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
    }
    for category in CATEGORIES:
        metric_values[category] = {
            metric_name: report[category][metric_name]
            for metric_name in ("precision", "recall", "f1-score")
        }

    report_file = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / f"validation_{validation_label_source}_metrics.json"
    )
    report_data = {
        "validation_dataset": data_file.name,
        "validation_label_source": validation_label_source,
        "issue_count": len(texts),
        "category_counts": dict(counts),
        "metrics": metric_values,
        "confusion_matrix_labels": list(CATEGORIES),
        "confusion_matrix": matrix.tolist(),
    }
    report_file.write_text(
        json.dumps(report_data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved validation report to: {report_file}")

    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)

        with mlflow.start_run(
            run_name=f"validation-tfidf-logistic-regression-{validation_label_source}"
        ) as run:
            mlflow.set_tag("stage", "validation")
            mlflow.set_tag("validation_label_source", validation_label_source)
            mlflow.log_params({"validation_dataset": data_file.name})
            mlflow.log_param("validation_issues", len(texts))
            for category in CATEGORIES:
                mlflow.log_param(
                    f"validation_{category.replace(' ', '_')}_count",
                    counts[category],
                )

            mlflow_metrics = {
                "validation_accuracy": report["accuracy"],
                "validation_macro_f1": report["macro avg"]["f1-score"],
                "validation_weighted_f1": report["weighted avg"]["f1-score"],
            }
            for category in CATEGORIES:
                for metric_name in ("precision", "recall", "f1-score"):
                    mlflow_metrics[
                        f"validation_{category.replace(' ', '_')}_"
                        f"{metric_name.replace('-', '_')}"
                    ] = report[category][metric_name]
            mlflow.log_metrics(mlflow_metrics)

            print(f"MLflow run ID: {run.info.run_id}")
            print(f"Validation data: {data_file}")
            print(f"MLflow tracking database: {PROJECT_ROOT / 'mlflow.db'}")
    except Exception as error:
        print(f"MLflow logging failed; validation report is saved locally: {error}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the saved model on validation data.")
    parser.add_argument(
        "--reviewed",
        action="store_true",
        help="Use the separately human-reviewed validation labels.",
    )
    args = parser.parse_args()
    if args.reviewed:
        main(REVIEWED_DATA_FILE, "human_reviewed")
    else:
        main(DATA_FILE, "github_label_derived")
