# Runbook — Hospital Readmission MLOps

## FIRST, EVERY TIME: change into the project root

    cd "C:\Akshay\Python Programs\Capstone A\MLOps - Starter Files\MLOps 1 - Starter"

Every command below assumes that directory. Run them from the parent `Capstone A` folder and
you get `File not found: requirements.txt`, `No module named 'src'` and `No module named
pytest` — the project is one level down, inside `MLOps - Starter Files\MLOps 1 - Starter`.

All commands are PowerShell. `python` below always means the venv interpreter
`.\.venv\Scripts\python.exe` — never the system Python 3.14, which cannot install the
pinned requirements.

---

## Step 0 — Prerequisites (one time)

- **Python 3.12.** The pinned `requirements.txt` will not install on 3.11 (no `cryptography`
  wheel for `evidently==0.7.20`) or on 3.14 (no wheels for the pinned numpy/pandas/sklearn).
  `uv` supplies 3.12 without a system install.
- **Docker Desktop** — only needed for Step 9.
- **A GitHub account** — only needed for Step 10.

## Step 1 — Create the environment (one time, ~5 min)

    uv venv --python 3.12 .venv

    uv pip install --python .venv\Scripts\python.exe -r requirements.txt

    uv pip install --python .venv\Scripts\python.exe "sqlalchemy<2.1" ipykernel nbclient nbformat httpx python-docx

Why the extra line: `mlflow==3.1.4` imports a SQLAlchemy symbol removed in 2.1, and
`requirements.txt` does not pin SQLAlchemy, so pip resolves 2.1.x and MLflow breaks on import.
The rest are notebook/test tooling that `requirements.txt` does not carry.

Register the kernel so the notebooks run against this interpreter:

    .\.venv\Scripts\python.exe -m ipykernel install --user --name capstone-a --display-name "Python 3.12 (Capstone A)"

## Step 2 — Put the dataset in place (one time)

    Copy-Item "..\..\diabetic_data.csv" data\diabetic_data.csv

Verify: `data\diabetic_data.csv` should be ~19 MB.

## Step 3 — Validate the data pipeline

    .\.venv\Scripts\python.exe -m src.data_prep

Expect: `69,973 rows x 40 cols, positive rate 8.97%`, three stratified splits all at 8.97%,
`11 numeric + 28 categorical = 39 features`, and `OK`. The asserts fail loudly if anything
drifts from that.

## Step 4 — Train, track, register, promote (~12 min)

    .\.venv\Scripts\python.exe -m src.train

Trains all six candidates, logs each to MLflow, selects on validation ROC-AUC, registers the
winner and moves the `production` alias. Expect Random Forest to win near 0.6676.
Writes `artifacts\`: `best_model.pkl`, `metrics.json`, `input_columns.json`,
`reference_sample.csv`.

**Run this before Steps 5-9** — the API, the tests and the monitor all read those artefacts.

## Step 4b — Change the operating threshold (optional)

The threshold is chosen on validation by `train.py` and written to
`artifacts/threshold.json`. The default rule is `capacity:0.30` (flag at most 30% of
discharges, maximise recall within that), which lands on 0.50.

To train with a different rule:

    $env:THRESHOLD_RULE = "capacity:0.20"; .\.venv\Scripts\python.exe -m src.train

Rules: `capacity:<rate>`, `youden`, `f1`.

To override at serving time, with no retraining and no rebuild:

    $env:READMISSION_THRESHOLD = "0.45"; .\.venv\Scripts\python.exe -m uvicorn app:app

    docker run -d -p 8000:8000 -e READMISSION_THRESHOLD=0.45 readmission-api:local

Precedence is env var, then `artifacts/threshold.json`, then 0.5.

## Step 5 — Inspect MLflow (screenshot source for 3.4 and 3.5)

    .\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db

Open http://localhost:5000. Screenshot (a) the experiment run comparison showing all six runs
with parameters and metrics, and (b) the **Models** tab showing `readmission_classifier`
version history with the `production` alias. Stop with Ctrl+C.

## Step 6 — Run the test suite (evidence for 4.3.2)

    .\.venv\Scripts\python.exe -m pytest tests\ -v

Expect 3 passed. This is the same command the CI job runs.

## Step 7 — Serve the API (evidence for 4.1)

    .\.venv\Scripts\python.exe -m uvicorn app:app --reload

Then in a second terminal:

    curl.exe http://localhost:8000/health

    curl.exe -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "@artifacts/sample_request.json"

Interactive docs: http://localhost:8000/docs. Stop with Ctrl+C.
(The notebook demonstrates the same calls via `TestClient`, so this step is optional.)

## Step 8 — Monitoring and retraining (4.4, 4.5)

    .\.venv\Scripts\python.exe -m src.generate_current_batch

    .\.venv\Scripts\python.exe -m src.monitoring

Expect `6/39 columns drifted (share 0.1538), dataset_drift=False` and prediction
`PSI 0.3630`. Writes `artifacts\drift_summary.json` and `artifacts\drift_report.html` —
open the HTML in a browser and screenshot the Data Drift table.

    .\.venv\Scripts\python.exe -m src.retrain

PSI 0.3630 exceeds the 0.20 threshold, so this retrains, registers a new version, moves the
alias and writes `artifacts\retraining_decision.json`. Takes ~12 min (it retrains all six).

## Step 9 — Docker (4.2)

    docker build -t readmission-api:local . > artifacts\docker_build.log 2>&1

Check it succeeded (PowerShell): `$LASTEXITCODE` should be 0. Then:

    docker run -d -p 8000:8000 --name readmission-api readmission-api:local

    curl.exe http://localhost:8000/health

    curl.exe -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "@artifacts/sample_request.json"

Save that terminal output into `artifacts\docker_run.log`, then re-run cell 4.2 of the
operations notebook — it displays both logs once the build log records success. Append the
marker the notebook looks for:

    Add-Content artifacts\docker_build.log "BUILD_EXIT=0"

Tear down:

    docker rm -f readmission-api

**Note:** this build downloads ~400 MB of wheels (xgboost alone is 223 MB). On a slow link it
can take an hour. It is not needed for any other step.

## Step 10 — GitHub Actions (4.3.2)

    git init; git add -A; git commit -m "MLOps capstone: hospital readmission prediction"

Create an empty repository on GitHub, then:

    git remote add origin https://github.com/<your-user>/<your-repo>.git; git branch -M main; git push -u origin main

`.github/workflows/ci.yml` runs on that push: installs the pinned deps, runs pytest, builds the
image. Screenshot the green run. `.gitignore` already excludes `.venv/`, `mlruns/`, `mlflow.db`
and the dataset; `artifacts/best_model.pkl`, `input_columns.json` and `reference_sample.csv`
**are** committed, because the tests read them.

## Step 11 — Execute the notebooks

In Jupyter — pick the **Python 3.12 (Capstone A)** kernel, then Run All on each, in order:

    .\.venv\Scripts\jupyter.exe lab

1. `Data_Preparation.ipynb`
2. `Model_Development_and_Tracking.ipynb`
3. `Operations_Monitoring_and_Evidence.ipynb`

Or headless, which is what was used to produce the submitted outputs:

    .\.venv\Scripts\python.exe -c "import nbformat; from nbclient import NotebookClient; nb=nbformat.read('Data_Preparation.ipynb',as_version=4); NotebookClient(nb,timeout=3600,kernel_name='python3',resources={'metadata':{'path':'.'}}).execute(); nbformat.write(nb,'Data_Preparation.ipynb')"

Run notebook 2 before notebook 3 — notebook 3 reads the artefacts notebook 2 produces.
Notebook 3 takes ~15 min because cell 4.5 triggers a full retrain.

## Step 12 — Produce the report PDF

`Hospital_Readmission_MLOps_Report.docx` is generated from the `.md`. Open it in Word, paste
the screenshots at the marked `[Insert screenshot: ...]` points, then **File > Export > PDF**.

To regenerate the DOCX after editing the Markdown:

    .\.venv\Scripts\python.exe md2docx.py Hospital_Readmission_MLOps_Report.md Hospital_Readmission_MLOps_Report.docx

---

## Order that matters

    Step 1 -> 2 -> 3 -> 4 -> (5, 6, 7, 8, 9, 10 in any order) -> 11 -> 12

Step 4 must precede 5-9 and notebook 3. Everything is seeded with `random_state=42`, so
re-running reproduces the same numbers — except the MLflow registry version number, which
increments on every training run by design.

## What to submit (10 files)

`Hospital_Readmission_MLOps_Report.pdf`, the three executed notebooks, `app.py`,
`src/data_prep.py`, `src/train.py`, `src/evaluate.py`, `src/monitoring.py`, `src/retrain.py`.
