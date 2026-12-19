"""FastAPI interface for the saved GitHub issue triage model."""

from functools import lru_cache
from typing import Literal

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models.predict import CATEGORIES, MODEL_FILE
from src.models.text_features import build_issue_text


Category = Literal["bug", "feature request", "documentation", "question"]

app = FastAPI(
    title="GitHub Issue Triage API",
    description="Suggests one of four triage categories from an issue title and body.",
    version="0.1.0",
)


class IssueRequest(BaseModel):
    title: str = Field(description="GitHub issue title")
    body: str = Field(default="", description="GitHub issue description")


class PredictionResponse(BaseModel):
    category: Category


@lru_cache(maxsize=1)
def load_model():
    """Load the model once per API process."""
    if not MODEL_FILE.is_file():
        raise FileNotFoundError(f"Trained model not found: {MODEL_FILE}")
    return joblib.load(MODEL_FILE)


@app.get("/health")
def health() -> dict[str, str]:
    """Report whether the saved model is available."""
    if not MODEL_FILE.is_file():
        raise HTTPException(status_code=503, detail="Trained model file is missing.")
    return {"status": "ok", "model": "available"}


@app.post("/predict", response_model=PredictionResponse)
def predict(issue: IssueRequest) -> PredictionResponse:
    """Return the model's suggested category for an issue."""
    if not issue.title.strip() and not issue.body.strip():
        raise HTTPException(
            status_code=422,
            detail="Provide at least a non-empty title or issue body.",
        )

    try:
        model = load_model()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    text = build_issue_text(issue.title, issue.body)
    category = str(model.predict([text])[0])
    if category not in CATEGORIES:
        raise HTTPException(status_code=500, detail="The model returned an unknown category.")
    return PredictionResponse(category=category)
