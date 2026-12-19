FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN pip install --no-cache-dir \
    fastapi==0.162.0 \
    uvicorn==0.54.0 \
    joblib==1.6.0 \
    scikit-learn==1.9.1

COPY src/ ./src/
COPY models/issue_classifier.joblib ./models/issue_classifier.joblib

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
