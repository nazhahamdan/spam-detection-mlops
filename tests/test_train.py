"""Tests unitaires de train.py (sans serveur MLflow).

Usage (depuis la racine du projet, venv actif) :
    pytest tests/test_train.py -v
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from train import (  # noqa: E402
    build_pipeline,
    class_distribution,
    evaluate,
    fit_rows,
    load_config,
    train,
    write_json,
)


@pytest.fixture(scope="module")
def config():
    return load_config(ROOT / "configs" / "train.yaml")


def make_frame(n=200):
    """Petit jeu separable : les spams contiennent des mots de spam."""
    rows = []
    for i in range(n):
        spam = i % 2
        text = f"win free prize cash now {i}" if spam else f"meeting agenda report {i}"
        rows.append({"text": text, "nb_urls": 2 * spam, "label": spam})
    df = pd.DataFrame(rows)
    return df[["text", "nb_urls"]], df["label"]


@pytest.fixture(scope="module")
def fitted(config):
    X, y = make_frame(200)
    X_train, y_train = X.iloc[:150], y.iloc[:150]
    X_test, y_test = X.iloc[150:], y.iloc[150:]
    model = train(X_train, y_train, config)
    return model, X_train, X_test, y_test


def test_config_has_required_keys(config):
    for key in ("seed", "decision_threshold", "data", "features", "mlflow", "model"):
        assert key in config
    assert 0 < config["decision_threshold"] < 1
    assert config["model"]["C"] > 0


def test_pipeline_contains_preprocessing_and_classifier(config):
    pipe = build_pipeline(config)
    assert list(pipe.named_steps) == ["preprocess", "clf"]


def test_fit_sees_only_train_rows(fitted):
    model, X_train, _, _ = fitted
    assert fit_rows(model) == len(X_train)


def test_pipeline_accepts_raw_features(fitted):
    model, _, X_test, _ = fitted
    assert len(model.predict(X_test)) == len(X_test)


def test_evaluate_outputs_are_complete(fitted, config):
    model, _, X_test, y_test = fitted
    metrics, confusion, baseline = evaluate(model, X_test, y_test, config)
    assert set(metrics) == {"accuracy", "precision", "recall", "f1"}
    assert set(confusion) == {"TN", "FP", "FN", "TP"}
    assert sum(confusion.values()) == len(y_test)
    assert all(0 <= v <= 1 for v in metrics.values())


def test_baseline_always_ham_has_zero_recall(fitted, config):
    model, _, X_test, y_test = fitted
    _, _, baseline = evaluate(model, X_test, y_test, config)
    assert baseline["recall"] == 0.0 and baseline["f1"] == 0.0


def test_threshold_one_predicts_no_spam(fitted, config):
    model, _, X_test, y_test = fitted
    strict = {**config, "decision_threshold": 1.01}
    _, confusion, _ = evaluate(model, X_test, y_test, strict)
    assert confusion["TP"] == 0 and confusion["FP"] == 0


def test_training_is_reproducible(config):
    X, y = make_frame(120)
    a = train(X, y, config)
    b = train(X, y, config)
    np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X))


def test_class_distribution_counts(config):
    _, y = make_frame(100)
    dist = class_distribution(y.iloc[:80], y.iloc[80:])
    assert dist["train"]["total"] == 80 and dist["test"]["total"] == 20
    assert dist["train"]["0"] + dist["train"]["1"] == 80
    assert 0 <= dist["test"]["spam_rate"] <= 1


def test_write_json_rejects_nan(tmp_path):
    with pytest.raises(ValueError):
        write_json(tmp_path / "x.json", {"a": float("nan")})
    write_json(tmp_path / "ok.json", {"a": 1.0})
    assert json.loads((tmp_path / "ok.json").read_text()) == {"a": 1.0}