"""Train a baseline issue triage classifier."""

import json
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from src.models.text_features import TITLE_REPEAT, build_issue_text


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = (
    PROJECT_ROOT / "data" / "processed" / "github_issues_categorized.jsonl"
)
MODEL_FILE = PROJECT_ROOT / "models" / "issue_classifier.joblib"
MLFLOW_TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
MLFLOW_EXPERIMENT = "github-issue-triage"

CATEGORIES = {
    "feature request",
    "bug",
    "documentation",
    "question",
}

HELD_OUT_FILES = (
    PROJECT_ROOT / "data" / "processed" / "github_issues_validation_split.jsonl",
    PROJECT_ROOT / "data" / "processed" / "github_issues_test_split.jsonl",
)


def issue_key(issue: dict[str, Any]) -> tuple[str, str] | None:
    """Return a stable key for excluding held-out issues from training."""
    repository = issue.get("repository")
    issue_number = issue.get("issue_number")
    if repository is None or issue_number is None:
        return None
    return str(repository), str(issue_number)


def load_held_out_issue_keys() -> set[tuple[str, str]]:
    """Load issue identities only; held-out text and labels are never used."""
    keys: set[tuple[str, str]] = set()
    for path in HELD_OUT_FILES:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                key = issue_key(json.loads(line))
                if key is not None:
                    keys.add(key)
    return keys


def main() -> None:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Categorized data file not found: {DATA_FILE}")

    texts: list[str] = []
    categories: list[str] = []
    held_out_issue_keys = load_held_out_issue_keys()
    excluded_held_out_issues = 0

    with DATA_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            issue: dict[str, Any] = json.loads(line)
            key = issue_key(issue)
            if key is not None and key in held_out_issue_keys:
                excluded_held_out_issues += 1
                continue

            category = issue.get("category")

            # Belirsiz ve kategorisiz issue'ları eğitim dışında bırak.
            if category not in CATEGORIES:
                continue

            text = build_issue_text(
                issue.get("title"),
                issue.get("body"),
                issue.get("text", ""),
            )

            if text:
                texts.append(text)
                categories.append(category)

    counts = Counter(categories)
    print(f"Training issues: {len(texts)}")
    print(f"Excluded validation/test duplicates: {excluded_held_out_issues}")
    print("Category counts:")
    for category in sorted(CATEGORIES):
        print(f"  {category}: {counts[category]}")

    if len(counts) < 2 or min(counts.values()) < 2:
        raise ValueError("Not enough examples to train at least two categories.")

    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        categories,
        test_size=0.2,
        random_state=42,
        stratify=categories,
    )

    model = Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        (
                            "word",
                            TfidfVectorizer(
                                lowercase=True,
                                stop_words=None,
                                ngram_range=(1, 2),
                                max_features=100_000,
                            ),
                        ),
                        (
                            "char",
                            TfidfVectorizer(
                                lowercase=True,
                                analyzer="char_wb",
                                ngram_range=(3, 5),
                                max_features=100_000,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    with mlflow.start_run(
        run_name=f"tfidf-word-char-logistic-regression-title-x{TITLE_REPEAT}"
    ) as run:
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)

        report_text = classification_report(
            y_test,
            predictions,
            zero_division=0,
        )
        report = classification_report(
            y_test,
            predictions,
            zero_division=0,
            output_dict=True,
        )

        print("\nEvaluation on held-out data:")
        print(report_text)

        mlflow.log_params(
            {
                "model": "LogisticRegression",
                "vectorizer": "word and char_wb TfidfVectorizer",
                "ngram_range": "(1, 2)",
                "max_features": 100_000,
                "max_iter": 1000,
                "class_weight": "balanced",
                "stop_words": "none",
                "title_repeat": TITLE_REPEAT,
                "test_size": 0.2,
                "random_state": 42,
                "training_issues": len(texts),
                "excluded_held_out_issues": excluded_held_out_issues,
                "evaluation_train_issues": len(x_train),
                "evaluation_test_issues": len(x_test),
                "final_model_fit_issues": len(texts),
            }
        )

        metrics = {
            "accuracy": report["accuracy"],
            "macro_f1": report["macro avg"]["f1-score"],
            "weighted_f1": report["weighted avg"]["f1-score"],
        }
        for category in CATEGORIES:
            category_metrics = report.get(category, {})
            category_key = category.replace(" ", "_")
            for metric_name in ("precision", "recall", "f1-score"):
                if metric_name in category_metrics:
                    metrics[f"{category_key}_{metric_name.replace('-', '_')}"] = (
                        category_metrics[metric_name]
                    )
        mlflow.log_metrics(metrics)

        # Use the holdout split above for evaluation, then train the final
        # saved model on every training example. Validation/test data stays out.
        model.fit(texts, categories)

        MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_FILE)
        mlflow.sklearn.log_model(
            sk_model=model,
            name="issue-triage-classifier",
            serialization_format="pickle",
        )

        print(f"Saved local model to: {MODEL_FILE}")
        print(f"MLflow run ID: {run.info.run_id}")
        print(f"MLflow tracking database: {PROJECT_ROOT / 'mlflow.db'}")


if __name__ == "__main__":
    main()
