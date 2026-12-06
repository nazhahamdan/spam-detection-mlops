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
| MLflow | Experiment tracking (dependency added; integration planned) |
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

Tests are implemented using Pytest.

The test suite covers:

- Text cleaning behavior.
- URL detection and replacement.
- Missing and invalid data.
- Duplicate records.
- Dataset splitting.
- Stratification.
- Reproducibility.
- Edge cases.

**Current test results:**
- 56 unit tests passed.
- 15 validation scenarios checked.

### 6. Pipeline Automation

A `Makefile` was introduced to automate the main pipeline stages.

Available commands:

| Command | Description |
|---|---|
| `make ingest` | Run data ingestion |
| `make validate` | Run data validation |
| `make preprocess` | Run data preprocessing |
| `make test` | Execute automated tests |
| `make all` | Execute the pipeline dependencies |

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

## Next Steps

The following components are planned:

- **Feature Engineering:** Combine TF-IDF text features with numerical features such as URL counts.
- **Model Training:** Train a Logistic Regression classifier using a Scikit-learn Pipeline.
- **Model Evaluation:** Evaluate performance using accuracy, precision, recall, F1-score, and a confusion matrix.
- **Experiment Tracking:** Integrate MLflow to track parameters, metrics, and model artifacts.
- **API Development:** Build a FastAPI service for email classification.
- **Containerization:** Package the application using Docker.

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
