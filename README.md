# spam-detection-mlops

An end-to-end Machine Learning project focused on email spam detection, with an emphasis on building a reproducible, testable, and maintainable ML pipeline.

The project uses the **Enron Spam Dataset** to classify emails into two categories: **Spam** and **Ham** (legitimate emails).

## Project Objectives

The goal is not only to train a machine learning model, but also to apply MLOps practices throughout the ML lifecycle:

- Build a reproducible data processing pipeline.
- Validate data quality before model training.
- Implement consistent text cleaning and preprocessing.
- Prevent data leakage during dataset splitting and model training.
- Automate pipeline execution.
- Track experiments and model performance.
- Expose the trained model through an API.
- Containerize the application for deployment.

## Project Architecture

The pipeline is designed around the following stages:

```text
Raw Dataset
    |
    v
Data Ingestion
    |
    v
Data Validation
    |
    v
Text Cleaning & Preprocessing
    |
    v
Train / Test Split
    |
    v
Feature Extraction (TF-IDF)
    |
    v
Model Training
    |
    v
Model Evaluation
    |
    v
MLflow Experiment Tracking
    |
    v
Quality Gate (ACCEPT / REJECT)
    |
    v
FastAPI
    |
    v
Docker Deployment
```

## Dataset

**Source:** Enron Spam Dataset

The dataset contains email messages labeled as:

- `Spam`: Unwanted or fraudulent emails.
- `Ham`: Legitimate emails.

The dataset includes the following main columns:

| Column | Description |
|---|---|
| `text` | Email content |
| `label` | Email category |
| `message_id` | Unique email identifier |

### Data Processing Results

During preprocessing, the following operations were performed:

- Removed 51 records with missing email content.
- Removed 3,694 duplicate email texts.
- Checked label validity and data consistency.
- Applied text cleaning.
- Performed a stratified train/test split.

Final dataset:

| Dataset | Number of records |
|---|---:|
| Processed dataset | 29,971 |
| Training set (80%) | 23,976 |
| Testing set (20%) | 5,995 |

The Spam distribution is approximately 48% in both sets.

## Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| Scikit-learn | Preprocessing and machine learning |
| Pytest | Automated testing |
| GNU Make | Pipeline automation |
| MLflow | Experiment tracking |
| FastAPI | Model API (planned) |
| Docker | Containerization (planned) |
| Git & GitHub | Version control |

## Installation and environment

This project uses [uv](https://docs.astral.sh/uv/) to manage Python and project dependencies. The Python version is pinned in `.python-version`, and `uv.lock` records the resolved dependency versions.

Install the project environment on a fresh clone:

```bash
uv sync --locked
```

Run commands through the locked project environment:

```bash
uv run pytest
make test
make
```

`make install` runs `uv sync --locked`. The Makefile runs Python commands through `uv run --locked`, so it does not depend on an activated virtual environment. When changing dependencies, use `uv add` or `uv add --dev` and commit the updated `pyproject.toml` and `uv.lock` together.

## Project Structure

```text
spam-detection-mlops/
│
├── data/
│   ├── raw/
│   │   └── enron_spam.csv
│   ├── validated/
│   │   └── enron_spam.csv
│   └── processed/
│       ├── train.csv
│       └── test.csv
│
├── notebooks/
│   └── 02_check_preprocessing.ipynb
│
├── src/
│   ├── ingestion.py
│   ├── validation.py
│   ├── text_cleaning.py
│   └── preprocessing.py
│
├── tests/
│   ├── test_preprocessing.py
│   └── check_validation.py
│
├── Makefile
└── README.md
```

*The structure will evolve as the training, tracking, and deployment components are added.*

## Implemented Components

### 1. Data Ingestion

- Downloads and stores the original dataset.
- Keeps raw data separate from processed data.

Output: `data/raw/enron_spam.csv`

### 2. Data Validation

Implemented in `src/validation.py`.

The validation stage checks:

- Required columns.
- Missing values.
- Valid labels.
- Data consistency.
- Potential anomalies.

Output: `data/validated/enron_spam.csv`

### 3. Text Cleaning

Implemented in `src/text_cleaning.py`.

A shared `clean_text()` function applies:

- Lowercase conversion.
- HTML tag removal.
- URL replacement with the `url` token.
- URL counting through the `nb_urls` feature.
- Punctuation normalization.
- Whitespace normalization.
- Email text truncation (maximum 10,000 characters).

The function is designed to be reused during both training and inference to reduce **Training-Serving Skew**.

### 4. Data Preprocessing

Implemented in `src/preprocessing.py`.

Main operations:

- Remove invalid or missing labels.
- Remove duplicate message IDs.
- Remove missing or empty email content.
- Handle conflicting labels.
- Remove duplicate cleaned email texts.
- Apply text cleaning.
- Split the dataset into training and testing sets using stratification.

### 5. Automated Testing

Tests are implemented using Pytest and a standalone validation scenario script.

The test suite covers:

- Text cleaning, URL detection and edge cases.
- Missing or invalid data, duplicate records, and label conflicts.
- Dataset splitting, stratification, and reproducibility.
- Training pipeline behavior, evaluation metrics, and train-only fitting.
- Synthetic validation scenarios that check both accepted and rejected datasets.

### 6. Pipeline Automation

A `Makefile` was introduced to automate the main pipeline stages.

Available commands:

| Command | Description |
|---|---|
| `make install` | Install locked project dependencies |
| `make ingest` | Download the raw dataset if needed |
| `make validate` | Validate the raw dataset |
| `make preprocess` | Clean the data and create train/test splits |
| `make train` | Run the pipeline and train the model when needed (MLflow server required) |
| `make retrain` | Force a new training run (MLflow server required) |
| `make mlflow-server` | Start the local MLflow tracking server |
| `make server-check` | Check whether the MLflow server is reachable |
| `make test` | Run Pytest and validation scenarios |
| `make clean` | Remove processed data, model, and report outputs |
| `make gate` | Evaluate the current model and return ACCEPT or REJECT |
| `make gate-scenarios` | Write example ACCEPT and REJECT decisions to `reports/scenarios/` |
| `make` / `make all` | Build the model if needed, then run the quality gate |

Run the complete test suite:

```bash
make test
```

Run preprocessing:

```bash
make preprocess
```

Preview commands without executing them:

```bash
make -n
```

### 7. Model Training and MLflow Tracking

Install the dependencies with `make install`, then start the MLflow server in a
dedicated terminal:

```bash
make mlflow-server
```

In another terminal, start training. Make prepares the data if needed, trains
the model, and logs metrics and artifacts to MLflow:

```bash
make train
```

To create a new run even if the model is already up to date:

```bash
make retrain
```

By default, training requires code, configuration, and data changes to be
committed. During development, use `make train TRAIN_ARGS=--allow-dirty` to run
with local changes.

### 8. Quality Gate

The quality gate evaluates the outputs of the current training run. It does not
retrain the model. Its thresholds are stored in `configs/quality_gate.yaml`,
and `quality_gates/baseline_metrics.json` records the reference run, its Git
commit, and its metrics. The gate writes a detailed decision, including every
check and any rejection reasons, to `reports/quality_gate_decision.json`.

Run the gate for the current model:

```bash
make gate
```

Run both example scenarios and inspect their decision files:

```bash
make gate-scenarios
cat reports/scenarios/accept/quality_gate_decision.json
cat reports/scenarios/reject/quality_gate_decision.json
```

The scenario command overrides `min_precision` to `0.99` for the REJECT case;
the normal policy file is not changed. The gate exits with status `0` for
ACCEPT, `1` for REJECT, and `2` when an input is missing or invalid. A REJECT
still leaves its decision JSON available for review. The default `make` target
depends on `gate`, so it builds the model if needed and then checks it.

The policy checks minimum precision (`0.95`), recall (`0.97`), and F1 (`0.96`),
limits F1 and recall regression against the reference to one percentage point,
requires at least a ten percentage point accuracy gain over the always-Ham
baseline, verifies that manifest metrics match `reports/metrics.json`, and
requires the model to have been trained with a clean Git working tree.

Precision is the primary metric because a false positive can hide an important
message from its recipient; both thresholds are set about 2.5 percentage points
below the reference run.
The recall threshold limits missed spam, while F1 checks their combined
performance. The reference comparisons catch regressions from the recorded
run; the majority baseline ensures the model provides a useful improvement over
a trivial classifier. These thresholds are policy choices and can be adjusted
in `configs/quality_gate.yaml` when the project requirements change.

## Next Steps

- **API Development, Containerization & CI:** Build a FastAPI service for email classification, package it in a non-root Docker image with a healthcheck; and add a GitHub Actions workflow.
- **Model Registry and promotion:** Use MLflow Registry `challenger` and `champion` aliases, implement model promotion and rollback, and produce a `release_manifest.json` for each release.

## Key MLOps Principles

This project emphasizes several important MLOps practices:

- **Reproducibility:** Consistent processing and deterministic dataset splitting.
- **Data Quality:** Validate data before using it for training.
- **Testing:** Verify preprocessing behavior through automated tests.
- **Automation:** Use Makefile to orchestrate pipeline stages.
- **Consistency:** Reuse the same text-cleaning logic during training and inference.
- **Maintainability:** Separate each pipeline responsibility into dedicated modules.

## Author

**Nazha Hamdan**  
Software Engineering Student – ENSIAS

**Mayssa Zennou**  
Software Engineering Student – ENSIAS
