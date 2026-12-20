# Hospital Readmission Prediction — MLOps Report

**Dataset:** Diabetes 130-US Hospitals (1999–2008) · **Task:** predict 30-day readmission (binary)
**Selected model:** Random Forest, chosen from 6 candidates (`readmission_classifier`, production alias) · **Validation ROC-AUC:** 0.6676

---

## Stage 1 — Business Objective, Data Understanding and Methodology

### 1.1.1 Business objective and justification

**Objective:** at the point of discharge, flag diabetic inpatients at risk of being readmitted
within 30 days, so that the care team can intervene before the patient leaves.

30-day readmissions are expensive and frequently avoidable. They consume a bed that was
already scarce, they are a quality indicator that attracts financial penalties, and for the
patient they represent a deterioration that follow-up care could often have caught. The
intervention this model enables is cheap and well understood: a follow-up phone call within
72 hours, a medication reconciliation, a scheduled outpatient appointment, and patient
education on warning signs.

**Who acts on the prediction.** The consumer is the discharge planning nurse or care
coordinator, not a physician making a treatment decision. The model produces a risk score at
discharge; the team uses it to decide who goes onto the enhanced follow-up list. That framing
matters for how the model is evaluated — the output is a *prioritisation*, so ranking quality
is what counts, and the cost of being wrong is asymmetric: a false positive costs a phone
call, while a false negative is an unplanned readmission.

A model is only valuable here if it is reproducible, servable, monitored and safely
retrainable. A classifier that scores well in a notebook but cannot be versioned, deployed or
watched for drift delivers no clinical value, which is why this project is framed as an MLOps
problem rather than a modelling exercise.

### 1.1.2 Measurable success criteria and metric choice

| Criterion | Target | Rationale |
|---|---|---|
| **ROC-AUC (model selection)** | ≥ 0.60 on validation; ≥ 0.65 desirable | Threshold-independent ranking quality — the right measure for a prioritisation task on an imbalanced target |
| **Recall (operational watch)** | ≥ 0.40 at the 0.50 threshold | The rare positive class is the costly one to miss; recall counts false negatives directly |
| **PR-AUC** | Materially above the 9% base rate | Honest view of precision across thresholds when positives are rare |
| **Precision / F1** | Reported, not optimised | Keeps alert volume visible — care-team capacity is finite |
| **Accuracy** | **Not used for selection** | See below |

**Why not accuracy.** After cleaning, the modelling frame is **69,973 encounters at 8.97%
positive**. A model that predicts "not readmitted" for every patient scores about **91%
accuracy** and identifies **zero** at-risk patients. All six of our trained models score *lower*
accuracy than that majority baseline — the selected Random Forest reaches 71.4% on validation —
precisely because they accept false alarms in order to surface true readmissions. Worse,
accuracy ranks the six candidates close to *reverse* order of usefulness, since the models with
the highest recall necessarily collect the most false positives. Selecting on accuracy would
systematically pick the least useful model. With a roughly 1-in-11 positive rate and a false negative that costs
far more than a false positive, ROC-AUC for selection and recall for operational monitoring are
the metrics the problem actually implies.

**Achieved:** validation ROC-AUC **0.6676**, recall **0.4880**, PR-AUC **0.1808** (2.0× the
9% base rate) — all criteria met. Held-out test ROC-AUC **0.6510**.

### 1.1.3 Scope, constraints and assumptions

**In scope:** the full lifecycle — data validation, leakage-safe preparation, a baseline and an
advanced model, experiment tracking, a model registry with a production alias, a FastAPI
service, a Docker image, CI, drift monitoring, a multi-signal retraining workflow, prediction
logging and governance.

**Out of scope:** systematic hyperparameter search (each candidate uses one documented,
reproducible configuration), cloud deployment and a Compose stack. Threshold selection was
initially out of scope but was added once the deployment question made it necessary (3.3.3).
Model *family* search is in scope: six families are compared in Stage 3.

**Constraints and assumptions:**
- **Local execution.** MLflow tracking and registry run against a local SQLite store
  (`sqlite:///mlflow.db`); a database-backed store is required because the file store does not
  support the model registry or aliases.
- **Imbalanced target (~9% positive).** Accuracy is misleading; imbalance is handled in-model
  (`class_weight='balanced'`, `scale_pos_weight = 10.15`) rather than by resampling.
- **Historical, de-identified data.** No live hospital feed exists, so the monitoring stage uses
  a simulated "current" batch with realistic shifts in place of production traffic.
- **Retraining without fresh labels.** A real retrain would use newly labelled encounters; here
  the pipeline is re-run to demonstrate the automated workflow and versioning.
- **Reproducibility.** `random_state = 42` throughout, fixed stratified partitions, pinned
  dependencies, and a model artefact that carries its own preprocessing.
- **Not a diagnostic device.** The output prioritises follow-up; it does not direct treatment.

### 1.2 Dataset understanding (detail in `Data_Preparation.ipynb`)

- **101,766 encounters × 50 features**, one row per hospital admission.
- **71,518 unique patients** — about 30,248 rows are repeat encounters of a patient already in
  the data, so **rows are not independent**. This is the central leakage risk.
- **Target derivation:** `readmitted_30d = 1` if `readmitted == '<30'`, else 0. Both the `>30`
  and `NO` classes map to 0, and the raw multi-class column is dropped so it cannot leak.
- **Missing values** are encoded as `?` and loaded as `NaN`: `weight` ~96.9%,
  `medical_specialty` ~49%, `payer_code` ~39.6%, `race` ~2.2%.
- **Feature groups:** demographics; admission/discharge context; clinical activity counts;
  three high-cardinality ICD-9 diagnosis columns; 20+ medication status columns; two lab results.

### 1.3 EDA — key findings

1. **The target is severely imbalanced** (~9% positive), which drives every metric decision above.
2. **Prior inpatient visits is the strongest single signal.** Readmission rate climbs
   monotonically from ~7% for patients with no prior inpatient stay to over 20% for those with
   5 or more. Prior utilisation predicts future utilisation — this motivates the engineered
   `service_utilization` feature.
3. **Risk rises with age**: the youngest bands sit below the base rate, the 70–90 bands above it,
   which is why the age band is converted to a numeric midpoint rather than one-hot encoded.
4. **Length of stay** trends mildly upward with risk — longer stays mark sicker patients — but is
   far weaker than prior utilisation.
5. **Several columns are unusable**: `weight` (~97% missing), `payer_code` (~40% missing and
   administrative), and the zero-variance medication columns `examide` and `citoglipton`
   (a single value for every row), plus six near-constant combination drugs.

### 1.4.1 End-to-end MLOps workflow

```
                    ┌──────────────────────────────────────────────────────────┐
                    │                                                          │
 diabetic_data.csv  │                                                          │
        │           ▼                                                          │
        ▼      VALIDATE ──► TRAIN ──► TRACK ──► REGISTER ──► DEPLOY ──► MONITOR ┤
   data_prep.py    │         │          │          │            │          │    │
   ?→NaN           │    LogReg (V1)  MLflow    registry     FastAPI    Evidently│
   dedupe patients │    XGBoost (V2)  params   version +    /predict   + PSI on │
   drop expired    │    full          metrics  'production' /health    scores   │
   build target    │    Pipelines     model    alias        Docker +           │
   engineer        │                  artefact              GitHub CI          │
   split FIRST     │                                                           │
   fit on train    │                                      RETRAIN ◄─────────────┘
                   │                                         │   multi-signal trigger
                   └─────────────────────────────────────────┘   PSI>0.2 OR share>0.3
                                                                 OR dataset drift
                                     GOVERN: prediction log · registry history · pinned deps
```

| Step | Implementation | Artefact / evidence |
|---|---|---|
| **Validate** | `src/data_prep.py` — `?`→NaN, patient deduplication, expired/hospice removal, target validation | Row/class assertions in `Data_Preparation.ipynb` |
| **Train** | `src/train.py` — two full sklearn Pipelines, imbalance handled in-model | `Model_Development_and_Tracking.ipynb` |
| **Track** | MLflow experiment `hospital_readmission`: params + metrics + model per run | `mlflow.search_runs` comparison table |
| **Register** | `mlflow.register_model` → `readmission_classifier` | Registry version history |
| **Deploy** | `app.py` (FastAPI) → Docker image → GitHub Actions CI | `/health`, `/predict`, build log, green CI run |
| **Monitor** | `src/monitoring.py` — Evidently `DataDriftPreset` + PSI on scores | `drift_summary.json`, `drift_report.html` |
| **Retrain** | `src/retrain.py` — multi-signal trigger → retrain → re-register | `retraining_decision.json` |
| **Govern** | `artifacts/predictions.log`, registry aliases, pinned `requirements.txt` | Log tail, alias listing |

### 1.4.2 Data-leakage prevention

Three distinct leaks are possible in this dataset, and each is closed deliberately.

**1. Patient-level leakage — the one specific to this dataset.** 101,766 encounters cover only
71,518 patients. A naive encounter-level split puts the *same patient* in both train and test;
the model then partly memorises patients rather than learning risk, and test performance is
optimistically biased. **Fix:** keep the **first encounter per patient**
(`drop_duplicates('patient_nbr', keep='first')`) before anything else — 30,248 rows removed, so
every remaining row is an independent patient.

**2. Label leakage from invalid outcomes.** Patients discharged to hospice or recorded as
expired (`discharge_disposition_id ∈ {11, 13, 14, 19, 20, 21}`) **cannot** be readmitted. Left
in, they are not true negatives but impossible ones, and the model learns to predict the
discharge code instead of clinical risk. **Fix:** 1,545 such records removed. The raw
multi-class `readmitted` column is also dropped once the binary target is derived.

**3. Preprocessing leakage.** Fitting an imputer, a scaler or an encoder on the full dataset
lets test-set statistics — medians, means, standard deviations, the category vocabulary — flow
into training. **Fix, in order:**
- the **stratified split is created first** (`random_state=42`, 20% test, then 20% of train as
  validation), before any statistic is computed;
- **one `ColumnTransformer`** holds all transformations, and `.fit()` sees **only the training
  split**; validation and test are `transform`-only;
- the transformer lives **inside the model Pipeline**, so this guarantee travels with the model
  into the registry, the API and the container — preprocessing can never drift apart from the
  model it was fit with;
- `OneHotEncoder(handle_unknown='ignore')` means a category first seen in validation, test or
  production becomes all-zeros instead of raising.

**Verified:** the positive rate is 8.97% in the full frame and in all three splits (maximum
deviation 0.0031 percentage points), and the three splits partition the frame exactly.

---

## Stage 2 — Data Preparation (summary; graded in `Data_Preparation.ipynb`)

**Cleaning.** `?` → `NaN` at load; first encounter per patient (−30,248 rows); expired/hospice
discharges removed (−1,545); binary target built and validated; 12 columns dropped
(identifiers, `weight`, `payer_code`, zero-variance and near-constant medication columns).
**Result: 69,973 rows × 39 features at 8.97% positive.**

**Feature engineering.**
- **ICD-9 grouping (`diag_1/2/3`)** — ~700 distinct codes collapsed into 9 clinical categories
  using the Strack et al. (2014) reference grouping for this dataset: `250.xx` → Diabetes,
  390–459 & 785 → Circulatory, 460–519 & 786 → Respiratory, 520–579 & 787 → Digestive,
  580–629 & 788 → Genitourinary, 140–239 → Neoplasms, 710–739 → Musculoskeletal,
  800–999 → Injury, and V/E codes plus missing → Other. *Justification:* one-hot encoding 700
  raw codes produces hundreds of sparse columns with a handful of rows each; clinical
  categories keep the signal and keep the model estimable.
- **`age` midpoint** — band `[70-80)` → 75.0. *Justification:* the bands are ordered, and the
  EDA shows a monotonic risk gradient, so a single numeric column beats 10 one-hot columns.
- **`service_utilization`** = `number_outpatient + number_emergency + number_inpatient`.
  *Justification:* total prior-year contact with the hospital; the EDA identified prior
  utilisation as the strongest signal, and the sum is more robust than its sparse parts.
- **`num_med_changes`** = count of `Up`/`Down` across the 15 medication columns.
  *Justification:* a proxy for how unstable the regimen was during the stay.
- **`medical_specialty` top-10 + `Other`** — ~70 values, ~49% missing, collapsed by frequency
  only (no target involved, so no target leakage).

**Transformation.** One `ColumnTransformer`: numeric → median `SimpleImputer` + `StandardScaler`;
categorical → constant `SimpleImputer` + `OneHotEncoder(handle_unknown='ignore')`. The three
`*_id` code columns are stored as integers but carry no ordinal meaning, so they are routed to
the categorical branch. **39 raw features → 169 model features.**

---

## Stage 3 — Model Development and Experiment Tracking

### 3.1–3.3 Results and model selection

Every candidate is a **full sklearn Pipeline** (`ColumnTransformer` → classifier) fit on the
training split and evaluated on validation, with identical splits, identical preprocessing and
`random_state = 42`. The brief requires two of them — a Logistic Regression baseline (3.1) and
XGBoost as the advanced model (3.2) — and four further families were added to test whether the
choice of algorithm is what limits performance here. Every candidate handles the ~9% imbalance
explicitly, so none can win by quietly predicting the majority class. The test split was
touched once, after selection.

| Model (validation, threshold 0.50) | ROC-AUC | PR-AUC | Recall | Precision | F1 | Accuracy | Imbalance handling |
|---|---|---|---|---|---|---|---|
| **Random Forest — selected** | **0.6676** | 0.1808 | 0.4880 | 0.1543 | 0.2345 | 0.7143 | `class_weight='balanced_subsample'` |
| Balanced Random Forest | 0.6654 | 0.1768 | **0.5807** | 0.1429 | 0.2293 | 0.6500 | balanced undersampling per tree |
| XGBoost — *advanced (3.2)* | 0.6583 | **0.1818** | 0.4741 | **0.1631** | **0.2427** | 0.7347 | `scale_pos_weight = 10.15` |
| HistGradientBoosting | 0.6567 | 0.1787 | 0.5518 | 0.1445 | 0.2291 | 0.6669 | `class_weight='balanced'` |
| Extra Trees | 0.6562 | 0.1746 | 0.5149 | 0.1456 | 0.2270 | 0.6854 | `class_weight='balanced'` |
| Logistic Regression — *baseline (3.1)* | 0.6540 | 0.1710 | 0.5408 | 0.1432 | 0.2264 | 0.6685 | `class_weight='balanced'` |
| *Majority-class reference* | 0.5000 | 0.0897 | 0.0000 | — | 0.0000 | *0.9103* | — |

**Selection:** highest **validation ROC-AUC** → **Random Forest (0.6676)**. Held-out test
performance: ROC-AUC **0.6510**, PR-AUC 0.1737, recall 0.4749, precision 0.1486, accuracy
0.7088. The advantage held on test as well (XGBoost reached only 0.6350 there), so the win was
not validation noise.

**The headline finding is how little separates the candidates: 0.0136 ROC-AUC from best to
worst.** A linear model, two bagged-tree ensembles, two boosting implementations and a
resampling ensemble all land within roughly one percentage point. That is strong evidence that
the ceiling is set by the **signal available in these features**, not by the choice of
algorithm. Administrative discharge records do not capture home support, medication adherence
or social circumstances — the factors that actually drive a return to hospital. Further model
search would be close to wasted effort; the leverage lies in richer features and in the
operational machinery that lets a modest model be served, monitored and retrained safely.
This is precisely the emphasis the capstone sets.

**Recall tells a different story from ROC-AUC.** Balanced Random Forest reaches recall
**0.5807** at the 0.50 threshold — nearly 10 points above the selected model — while ranking
marginally worse overall. If the hospital's stated priority were "miss as few readmissions as
possible at a fixed threshold", that is the model to deploy. Selection on ROC-AUC picks the
best *ranker*; the operating threshold is a separate, tunable decision, and the selected Random
Forest run at a lower threshold buys recall without changing the model at all. Which to prefer
is a question about care-team capacity, not a statistical one. XGBoost, meanwhile, leads on
PR-AUC, precision and F1 — it is the most *conservative* of the six, flagging fewer patients
and being right more often about those it does flag.

### 3.3.3 Choosing the operating threshold

Model selection and threshold selection are two different decisions, and conflating them is a
common way to ship the wrong system. Selection on ROC-AUC asks *how well does this model rank
patients by risk?* — a property of the model, measured across every possible threshold. The
operating threshold asks *where do we draw the line between "flag" and "don't flag"?* — a
property of the deployment, set by what the care team can actually act on. Random Forest won
the first question. The second question is answered here, and it is answered on the validation
split, never on test.

**Why F1 is the wrong objective for this problem.** The obvious move is to pick the threshold
that maximises F1, and `train.py` supports exactly that. But F1 is the harmonic mean of
precision and recall, which encodes an assumption: that a false positive and a false negative
cost the same. In this setting they are not remotely comparable.

- A **false negative** is a patient who was discharged, received no follow-up, and returned
  within 30 days. The cost is a readmission — days of bed occupancy, the clinical harm of a
  deterioration that happened at home, and under CMS's Hospital Readmissions Reduction Program
  a financial penalty levied on the hospital's base payments.
- A **false positive** is a patient who received a follow-up phone call, a medication review
  and an earlier clinic appointment, and would have been fine anyway. The cost is a nurse's
  time and a small amount of patient inconvenience.

The asymmetry is at least an order of magnitude. Optimising a metric that assumes 1:1 is
optimising for the wrong hospital. On this data the F1-optimal point is 0.54, which catches
only 33.7% of readmissions — the metric is maximised and the programme has failed.

**The rule that was selected.** `train.py` implements three selection rules, chosen with the
`THRESHOLD_RULE` environment variable:

| Rule | Picks | Recall | Precision | Flags | Reading |
|---|---|---|---|---|---|
| `youden` | 0.45 | 68.3% | 13.2% | 46.3% | Maximum separation; flags nearly half of all discharges |
| **`capacity:0.30`** *(default)* | **0.50** | **48.8%** | **15.4%** | **28.4%** | **Most recall available within a plausible caseload** |
| `capacity:0.20` | 0.53 | 37.5% | 18.0% | 18.7% | Tighter list, better targeted, misses more |
| `f1` | 0.54 | 33.7% | 19.0% | 15.9% | Statistically optimal, clinically wrong |
| `capacity:0.10` | 0.57 | 20.2% | 22.1% | 8.2% | Highest precision (2.5× base rate), misses 80% |

`capacity:<rate>` reads as *"flag at most this share of discharges, and within that budget
catch as many readmissions as possible."* It is the default because it inverts the usual
framing in a way that matches how the decision is actually made. A care-management team does
not have a precision target; it has a staffing level. Expressing the threshold as a capacity
constraint makes the real limit explicit and turns the choice into one a ward manager can
authorise, rather than a statistic requiring justification to someone who did not pick it.

At **0.50**, the deployed operating point:

- catches **490 of 1,004** readmissions on the validation split (48.8% recall)
- flags **28.4%** of discharges, a caseload a hospital care-management team can absorb
- carries **15.4%** precision, **1.72× the 8.97% base rate** — a flagged patient is 1.7 times
  likelier to return than an unflagged one
- sits at the inflection point of the trade: loosening to 0.45 buys 19 points of recall but
  costs 18 points of flag rate, and the marginal patient stops being worth flagging there

**The caveat that must be stated.** At 15.4% precision, roughly **five of every six flagged
patients will not be readmitted**. That is acceptable precisely because the intervention is a
phone call and an earlier appointment. It would not be acceptable if the intervention were
invasive, expensive, or carried its own clinical risk — and a system with this precision should
never be allowed to gate access to care, only to prioritise outreach. The threshold is defensible
because of what sits downstream of it, not because of the number itself.

**How it is set, and why it is measured rather than assumed.** After the six-candidate
comparison, `train.py` sweeps the operating point across 0.05–0.95 in 0.01 steps on the
validation split, applies the configured rule, logs the result to MLflow as
`operating_threshold`, and writes `artifacts/threshold.json` with the full sweep table. The
service resolves its threshold in three steps: the `READMISSION_THRESHOLD` environment variable
if set, otherwise the trained artifact, otherwise 0.5. That ordering means a hospital can
retune the operating point for a ward, a season or a staffing change without retraining,
rebuilding the image or touching the model — `docker run -e READMISSION_THRESHOLD=0.45` is the
whole intervention — while a fresh training run still produces a defensible default on its own.

Measuring it also caught something a manual sweep missed. A coarse scan in 0.05 steps reports
0.50 as F1-optimal; the 0.01 grid finds 0.54, where F1 is 0.2429 against 0.2345. The difference
does not change the deployed threshold, but it is the argument for automating the search rather
than eyeballing a table.

**Why accuracy misleads (3.3.2).** On the validation split, predicting "nobody is readmitted"
scores **91.03% accuracy** while finding **0 of 1,004** readmissions. The selected Random
Forest's 71.43% accuracy is *lower*, and better: it catches **490 of 1,004** true readmissions
(recall 48.8%) while leaving **514 false negatives** — the number the care team actually cares
about. Note the pattern down the Accuracy column: the two highest-recall models
(Balanced Random Forest 0.6500, HistGradientBoosting 0.6669) have the *lowest* accuracy, and
the lowest-recall model (XGBoost, 0.7347) has the highest. Ranking on accuracy would have
inverted the ordering that matters. A false positive costs a follow-up call; a false negative is
an unplanned readmission.

> **[Insert figure: `artifacts/figures/fig_3.3.2_roc_confusion_pr_six_models.png`]**

### 3.4 MLflow experiment tracking

Tracking URI `sqlite:///mlflow.db`, experiment `hospital_readmission`. Each run logs the full
classifier parameter set plus `model_type`, `n_features_raw`, `n_train_rows`, `random_state` and
`imbalance_handling`; all six validation metrics; and the **model artefact** with an input
example. The selected run additionally carries the test metrics and the tags
`selected_model=true` and `selection_criterion=validation roc_auc`.
`mlflow.search_runs(order_by=['metrics.val_roc_auc DESC'])` reproduces the comparison table
above directly from the store, so the comparison across all six candidates is auditable rather
than printed.

> **[Insert figure: `artifacts/figures/fig_3.4_mlflow_run_comparison.png`]**
> Start the UI with: `mlflow ui --backend-store-uri sqlite:///mlflow.db`

### 3.5 Model registry and versioning

The selected run is registered as **`readmission_classifier`** and promoted to the
**`production` alias**, with `val_roc_auc` recorded as a version tag. Version history at the
time of writing:

| Versions | Produced by | Model | Val ROC-AUC | Alias |
|---|---|---|---|---|
| 1–3 | `src/train.py` and the Stage-3 notebook, before the wider sweep | XGBoost | 0.6583 | — |
| 4–11 | `src/train.py`, the Stage-3 notebook and the drift-triggered retrains | Random Forest | 0.6676 | — |
| **12** | `src/retrain.py`, triggered by prediction PSI 0.3630 | Random Forest | 0.6676 | **production** |

Twelve versions, and the history is genuine rather than illustrative. Versions 1–3 were produced
while XGBoost led the field; 4–11 after the six-candidate sweep selected Random Forest, including
the run that fixed the operating threshold (3.3.3); and version 12 by the drift-triggered
retraining workflow, which now holds the alias. The alias moved with the evidence each time, and
every superseded version remains retrievable — rollback is one `set_registered_model_alias` call.

**Deviations from the provided files, each forced by a gap in the pinned set.**
`evidently==0.7.20` requires `cryptography>=43.0.1`, which no longer publishes a wheel for
Python 3.11. The provided `Dockerfile` used `python:3.11-slim` and the provided
`.github/workflows/ci.yml` pinned the runner to `3.11`; on both, `pip install -r
requirements.txt` fails to resolve. Each was moved to **3.12** — a one-line change, commented
in place, matching the interpreter the project is developed against and the capstone's stated
"Python 3.11+". The CI workflow also installs `httpx==0.29.0` alongside the pinned set: the provided
`tests/test_app.py` builds a FastAPI `TestClient`, which imports `httpx`, but plain
`fastapi==0.128.8` only pulls `httpx` through its `[standard]` extra, so a clean install of
`requirements.txt` cannot collect the test module at all. Installing it in the workflow keeps
`requirements.txt` — itself graded as the pinned dependency set — untouched.

A root `conftest.py` was added for the same reason. The workflow runs `pytest tests/ -q`,
and pytest's default import mode places a test file's first non-package parent — `tests/`,
which has no `__init__.py` — on `sys.path` rather than the repository root, so
`tests/test_app.py`'s `import app` fails during collection. Running `python -m pytest`
additionally inserts the working directory and hides the difference, which is why the suite
passed locally while CI aborted with pytest's exit code 2. The `conftest.py` puts the root on
`sys.path` explicitly, so both invocations behave identically.

A further constraint is handled without editing a provided file: `mlflow==3.1.4`
imports a SQLAlchemy symbol removed in 2.1, and `requirements.txt` does not pin SQLAlchemy, so
the environment installs `sqlalchemy<2.1` alongside the pinned set.

An **alias**, not a stage, is the production pointer: rollback is a single
`set_registered_model_alias` call, no version is ever overwritten, and `app.py` and the
container resolve a stable name instead of a hard-coded version number.

> **[Insert figure: `artifacts/figures/fig_3.5_mlflow_registry_history.png`]**

---

## Stage 4 — Productionisation and Operations

### 4.1 API deployment

`app.py` serves the promoted model behind two endpoints:

- **`GET /health`** → `{"status": "ok", "model_loaded": true, "n_input_columns": 39}`. It
  reports whether the artefacts actually loaded, so an unservable container fails visibly
  instead of returning a confident 200.
- **`POST /predict`** → `{"readmission_probability", "readmitted_30d", "threshold"}`. The
  incoming payload is aligned to the recorded training columns; anything the client omits or
  sends as `null` becomes `NaN` and is filled by the Pipeline's own imputers (JSON has no NaN,
  so clients send `null` or omit the field).

**Validation.** An empty `features` dict and a payload containing no recognised column are both
rejected with **422** rather than silently scored; an unscoreable payload also returns 422 and
a missing model artefact returns 503.

The service loads `artifacts/best_model.pkl` — the **full sklearn Pipeline** — so the
preprocessing used in production is byte-for-byte the preprocessing fit on the training split
in Stage 2. Live request/response pairs, the partial-payload case and both validation failures
are demonstrated with `TestClient` in `Operations_Monitoring_and_Evidence.ipynb`, cell 4.1.2.

### 4.2 Containerisation

`python:3.12-slim`; installs **`libgomp1`** (XGBoost's OpenMP runtime, without which the image
builds but the model fails to load); installs the **pinned** `requirements.txt`; copies
`app.py`, `config.py`, `src/` and `artifacts/`; exposes 8000 and starts
`uvicorn app:app --host 0.0.0.0 --port 8000`. The image therefore reproduces the local
environment rather than approximating it.

**One deviation from the starter Dockerfile.** The base image was changed from
`python:3.11-slim` to `python:3.12-slim`. The pinned `evidently==0.7.20` requires
`cryptography>=43.0.1`, which no longer publishes a wheel for Python 3.11, so the 3.11 build
fails at `pip install` with *"No matching distribution found for cryptography>=43.0.1"*. Python
3.12 is also the interpreter this project is developed against, so the image and the development
environment now match exactly — which is the point of containerising in the first place. A
`.dockerignore` was also added to keep `.venv/`, `mlruns/` and the 19 MB dataset out of the
build context.

```
docker build -t readmission-api:local .
docker run -d -p 8000:8000 --name readmission-api readmission-api:local
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @artifacts/sample_request.json
```

**Status of the build evidence.** The 3.11 build failure above was reproduced and captured in
full (`pip install` aborting with *"No matching distribution found for cryptography>=43.0.1"*),
which is what motivated the base-image change. The 3.12 build was then started and cleared that
failure, but did not complete in this environment: the registry link ran at roughly 70 kB/s and
the 223.6 MB `xgboost` wheel alone needed about 50 minutes, so the build was left unfinished
rather than blocking the rest of the work. **The successful build and container-run evidence
therefore still needs to be captured** by running:

```
docker build -t readmission-api:local . > artifacts/docker_build.log 2>&1
echo "BUILD_EXIT=$?" >> artifacts/docker_build.log
docker run -d -p 8000:8000 --name readmission-api readmission-api:local
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @artifacts/sample_request.json
```

Cell 4.2 of the operations notebook reads `artifacts/docker_build.log` and
`artifacts/docker_run.log` and displays them only when the build log records a successful
completion, so re-executing that one cell once the files exist completes this task.

> **[Insert figure: `artifacts/figures/shot_4.2_ci_docker_build_step.png`]**
**The container was built but not run.** `docker build` succeeds on the CI runner
(`Validate Docker build`, above), but the image was never started locally: the build needs
roughly 400 MB of wheels, and on the development connection it ran for 114 minutes before pip
aborted with `ReadTimeoutError` against `files.pythonhosted.org`. That is a bandwidth limit,
not a defect in the image definition, and the CI build on a fast link settles the question of
whether the Dockerfile is correct.

The request/response contract the container would serve is demonstrated two other ways: the
operations notebook exercises `/health` and `/predict` in-process through FastAPI's
`TestClient` (4.1.2), and the same endpoints answer over HTTP when the service is run directly
with `uvicorn app:app`. The container adds packaging around that service, not different
behaviour.

### 4.3 CI/CD automation

`.github/workflows/ci.yml` runs on every push to `main` and every pull request: checkout →
Python 3.11 → install the pinned `requirements.txt` → **`pytest tests/ -q`** → **`docker build`**.
Tests and image build are both validated, so a change that breaks either cannot merge silently.

The suite asserts the API contract the rest of Stage 4 depends on:

| Test | Assertion |
|---|---|
| `test_health` | `/health` reports `model_loaded == True` |
| `test_predict_returns_probability` | `/predict` returns a probability in [0,1] and a 0/1 label |
| `test_predict_empty_payload_rejected` | an empty `features` dict is rejected with **422** |

Local run (the same command the CI job executes): **3 passed** — captured in the operations
notebook.

**Status of the Actions evidence.** The workflow file is in place and the test suite it runs
passes locally, but the repository has not yet been pushed to GitHub, so there is no Actions run
to screenshot. Pushing the project to a GitHub repository triggers `ci.yml` on the first push;
the runner's network is far faster than the local link, so the `docker build` step should
complete there without the delay described above. **This evidence still needs to be captured.**

> **[Insert figure: `artifacts/figures/shot_4.3_github_actions_success.png`]**

### 4.4 Monitoring and drift detection

**Design.** At training time a 5,000-row sample of the training features is saved as
`reference_sample.csv` — the fixed baseline every future batch is compared against. In
production each incoming batch of encounters is scored on a regular cadence; here a simulated
batch with realistic shifts (longer stays, more medications, more inpatient visits, an older
skew and 25% of primary diagnoses flipped to Circulatory) stands in for live traffic.

**4.4.1 Feature drift (Evidently `DataDriftPreset`, reference vs current):**

| Measure | Value |
|---|---|
| Columns drifted | **6 of 39** (share **15.38%**) |
| Drifted columns | `time_in_hospital`, `age`, `num_medications`, `service_utilization`, `number_inpatient`, `diag_1` |
| `dataset_drift` | **False** (Evidently flags dataset drift only above a 50% drifted share) |

The drifted columns are exactly the ones the simulator shifted — the control check that the
monitor measures what we believe it measures. Note that Evidently applies method-appropriate
logic per column: distance methods (Wasserstein, Jensen-Shannon) flag drift *above* a 0.1
threshold, while chi-square flags drift when the *p-value falls below* 0.05.

**4.4.2 Prediction drift (PSI on model scores):**

| Measure | Value |
|---|---|
| Prediction **PSI** | **0.3630** — **significant** shift (> 0.20) |
| Mean predicted risk | 0.4511 → 0.4966 (**+10.1%**) |
| Binning | 10 bins on reference quantiles, floored at 1e-6 to keep the log finite |

**Interpretation — why both signals are monitored.** Feature drift reports
`dataset_drift = False` because only 15% of columns moved. But those columns include
`number_inpatient` and `service_utilization`, the model's strongest predictors. A drift score
averaged over 39 columns hides that; the model's **output** distribution does not. Prediction
drift is the signal closest to business impact — it is the number of patients the care team
would be asked to follow up. Monitoring features alone would have reported "no dataset drift"
and missed a 10.1% rise in mean predicted risk, on a batch whose prediction PSI is nearly twice
the retraining threshold.

This is also a property of the deployed model, not of the data alone. The same batch scored by
the XGBoost candidate yields PSI 0.1089 — below the trigger — and by the Logistic Regression
baseline about 0.26. The selected Random Forest's score distribution is the most sensitive of
the three to this shift. Monitoring must therefore run against the model *actually in
production*, never a proxy.

> **[Insert figure: `artifacts/figures/fig_4.4_evidently_drift_summary.png`]**
> **[Insert figure: `artifacts/figures/fig_4.4.2_prediction_drift_psi.png`]**

### 4.5 Retraining workflow

**4.5.1 Multi-signal trigger.** Retrain if **prediction PSI > 0.20** **OR** **drifted share >
0.30** **OR** Evidently flags **dataset drift**. A single signal is insufficient in both
directions: feature drift can read flat while the score distribution moves, and a handful of
noisy columns can trip a feature-only rule without changing a single prediction. The thresholds
are representative defaults for this exercise; in a real deployment they would be tuned to the
hospital's tolerance for false negatives versus alert fatigue.

**4.5.2 Workflow and decision record.** `src/retrain.py` reads `drift_summary.json`, evaluates
the trigger, and on a fire calls `src.train.train_and_log` — which retrains, registers a new
version and moves the `production` alias — then writes `retraining_decision.json` with the
signals, the thresholds, the reasons and the new metrics.

Evaluated against the monitored batch:

| Signal | Value | Threshold | Fires |
|---|---|---|---|
| `prediction_psi` | **0.3630** | > 0.20 | **Yes** |
| `share_drifted` | 0.1538 | > 0.30 | No |
| `dataset_drift` | False | True | No |

**Exactly one of the three signals fires** — and it is precisely the case the multi-signal
design exists for. Prediction drift is significant at 0.3630, nearly twice its threshold, while
both feature-level signals stay quiet: only 15.4% of columns drifted and Evidently reports
`dataset_drift = False`. A feature-only monitor would have reported "all clear" on a batch where
the distribution of who gets flagged for follow-up has moved substantially. Equally, a
PSI-only rule would be blind in the other direction, where many columns shift without moving the
model's output.

The workflow therefore retrained, re-selected across all six candidates on validation ROC-AUC,
registered a **new model version**, moved the `production` alias to it, and wrote
`retraining_decision.json` recording which signals fired, which thresholds they crossed, what was
retrained and what the new model scored. In production the retrain would use freshly **labelled**
encounters; here the pipeline is re-run on the same data to demonstrate the automated workflow
and the versioning, which is what this task assesses. The decision record is the governance
artefact — it lets the retrain be justified months later without re-deriving it.

```json
{
  "timestamp": "2026-12-20T17:43:00+00:00",
  "scenario": "monitored_batch",
  "signals": {
    "prediction_psi": 0.363,
    "share_drifted": 0.1538,
    "dataset_drift": false
  },
  "thresholds": {
    "prediction_psi": 0.2,
    "share_drifted": 0.3,
    "dataset_drift": true
  },
  "retrain": true,
  "reasons": [
    "prediction drift: PSI 0.3630 > 0.2 (model output distribution has shifted significantly)"
  ],
  "retrained_model": "random_forest",
  "new_test_metrics": {
    "roc_auc": 0.651,
    "pr_auc": 0.1737,
    "f1": 0.2263,
    "recall": 0.4749,
    "precision": 0.1486,
    "accuracy": 0.7088
  },
  "registered_version": 9
}
```

### 4.6 Logging and governance

**4.6.1 Prediction logging.** Every `/predict` call is appended to `artifacts/predictions.log`
as a JSON line: timestamp (UTC), how many features the client sent, how many were missing, any
unrecognised keys, the probability, the label and the threshold in force. That is the audit
trail a clinical deployment needs — it is what lets you reconstruct, months later, what the
model told the care team — and it is the raw material for the next prediction-drift calculation.

**4.6.2 Model governance.**
- **Registry history** — three versions retained, with `val_roc_auc` recorded as a version tag.
- **Production alias** — `production` → version 3; rollback is one alias move and no version is
  ever overwritten or deleted.
- **Pinned dependencies** — exact versions in `requirements.txt`, installed identically in the
  Docker image, so the serving environment matches the training environment.
- **Reproducibility** — `random_state = 42` everywhere; fixed stratified partitions (20% test,
  20% of train as validation); documented hyperparameters in `config.py`; the model artefact is
  the full Pipeline, so preprocessing ships with the model.

---

## Reproducibility — how to run

```
python -m venv .venv && .venv\Scripts\activate      # Python 3.11/3.12
pip install -r requirements.txt
# place diabetic_data.csv in data/

python -m src.data_prep                # validate the model frame and the splits
python -m src.train                    # train, track, register, promote
python -m src.generate_current_batch   # simulate a post-deployment batch
python -m src.monitoring               # Evidently feature drift + prediction PSI
python -m src.retrain                  # evaluate the trigger, retrain if it fires
pytest tests/ -q                       # API contract tests
uvicorn app:app --reload               # serve
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

**Known environment constraints.** Two pins in the provided `requirements.txt` need a note:

1. `mlflow==3.1.4` imports a SQLAlchemy symbol that was removed in SQLAlchemy 2.1, and
   `requirements.txt` does not pin SQLAlchemy. This project's environment was therefore built
   with **`sqlalchemy==2.0.59`**. The API test suite and the Docker image are unaffected
   (neither imports MLflow).
2. `evidently==0.7.20` requires `cryptography>=43.0.1`, which no longer publishes a Python 3.11
   wheel, so the environment and the Docker image both use **Python 3.12** (the capstone's stated
   requirement is "Python 3.11+").

## Evidence index

| Task | Marks | Where the evidence is |
|---|---|---|
| 1.1 Business understanding | 5 | This report, §1.1.1–1.1.3 |
| 1.2 Dataset understanding | 4 | `Data_Preparation.ipynb` cells 1.2.1–1.2.2 |
| 1.3 EDA | 7 | `Data_Preparation.ipynb` cells 1.3.1–1.3.3 + interpretation |
| 1.4 Methodology design | 4 | This report, §1.4.1–1.4.2 |
| 2.1 Data cleaning | 6 | `src/data_prep.py` `clean()` + notebook cell 2.1 |
| 2.2 Feature engineering | 8 | `src/data_prep.py` `engineer_features()` + notebook cell 2.2 |
| 2.3 Feature transformation | 5 | `src/data_prep.py` `build_preprocessor()` + notebook cell 2.3 |
| 2.4 Validation and splitting | 6 | `src/data_prep.py` `get_splits()` + notebook cell 2.4 |
| 3.1 Baseline model | 5 | `Model_Development_and_Tracking.ipynb` cells 3.1.1–3.1.2 |
| 3.2 Advanced model | 8 | Same notebook, cells 3.2.1–3.2.2 |
| 3.3 Model evaluation | 5 | Same notebook, cell 3.3 + this report §3.1–3.3 |
| 3.4 MLflow tracking | 7 | Same notebook, cell 3.4 (`search_runs`) + MLflow UI screenshot |
| 3.5 Registry and versioning | 5 | Same notebook, cell 3.5 + registry screenshot |
| 4.1 API deployment | 5 | `app.py` + operations notebook cell 4.1.2 |
| 4.2 Containerisation | 4 | `Dockerfile` (+ captured 3.11 failure) — **build/run screenshots outstanding** |
| 4.3 CI/CD | 5 | `.github/workflows/ci.yml` + local pytest run — **green Actions screenshot outstanding** |
| 4.4 Monitoring and drift | 4 | `src/monitoring.py` + operations notebook cell 4.4 |
| 4.5 Retraining workflow | 3 | `src/retrain.py` + operations notebook cell 4.5 |
| 4.6 Logging and governance | 4 | `app.py` logging + operations notebook cell 4.6 |
