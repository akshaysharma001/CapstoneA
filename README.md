# Hospital Readmission Prediction — Starter

Build a **guided healthcare MLOps** pipeline for 30-day readmission prediction on the
Diabetes 130-US Hospitals dataset. 

Complete every `# TODO` in the three notebooks and in the `.py` modules they import.

## File ownership (what to change vs leave alone)
- **Provided — no modification expected (supporting assets):** `config.py` (paths, target, column
  lists, params), `requirements.txt`, `Dockerfile`, `.github/workflows/ci.yml`, `tests/`,
  `src/evaluate.py`, `src/generate_current_batch.py`.
- **You build (deliverables):** the 3 notebooks; `src/data_prep.py`, `src/train.py`,
`src/monitoring.py`, `src/evaluate.py`, `src/retrain.py`, `app.py`; and the MLOps report.

## How the tasks are laid out
Each notebook stage opens with a **Markdown sub-task checklist** — every sub-task shows its ID and marks
(e.g. `2.1.1 — Missing value handling [2]`) so you can see exactly what each mark rewards; the code
cells below carry only short `# TODO` pointers.

## Setup
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt          # on Mac also: brew install libomp
Place `diabetic_data.csv` in `data/` (Kaggle: Diabetes 130-US Hospitals).

## Build order (four progressive steps)

    # Stages 1-2: Business Understanding and Data Preparation
    # Stage 3: Model Development and Experiment Tracking
    # Stage 4: Productionisation and Operations

## What you submit (files only — no ZIP, no GitHub URL)
Upload these individual files; all 100 marks are graded from them:
1. `Hospital_Readmission_MLOps_Report` as **PDF/DOCX** (Stages 1, 3, 4 + Stage-4 evidence).
2. `Data_Preparation.ipynb` (executed, with outputs).
3. `Model_Development_and_Tracking.ipynb` (executed, with outputs).
4. `Operations_Monitoring_and_Evidence.ipynb` (executed, with outputs).
5. `src/data_prep.py`
6. `src/train.py`
7. `src/evaluate.py`
8. `src/monitoring.py`
9. `src/retrain.py`
10. `app.py`

**Stage-4 operational evidence** (Docker build, CI green check, MLflow UI, drift report, prediction
log) must be **captured inside the operations notebook and/or the report** as screenshots, code
output and summaries — we do not accept repositories, ZIPs, HTML or JSON files. 
