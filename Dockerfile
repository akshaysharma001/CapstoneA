# Hospital Readmission Prediction — inference service
# 3.12, not 3.11: the pinned evidently==0.7.20 requires cryptography>=43.0.1, which no
# longer publishes a wheel for 3.11. Matches the interpreter the project is built with.
FROM python:3.12-slim

# libgomp1 is required by xgboost at runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py config.py ./
COPY src ./src
COPY artifacts ./artifacts

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
