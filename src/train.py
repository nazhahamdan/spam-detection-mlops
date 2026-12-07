"""Entrainement, evaluation et tracabilite MLflow.

Usage (serveur MLflow lance avant : make mlflow-server) :
    python src/train.py
    python src/train.py --config configs/train.yaml
    python src/train.py --allow-dirty      # developpement uniquement

Entree  : data/processed/train.csv et test.csv (sortie du pretraitement)
Sorties : models/model.joblib, models/run_manifest.json,
          reports/{metrics,confusion_matrix,baseline_metrics,class_distribution}.json
"""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "train.yaml"

# Fichiers qui doivent etre commites avant un run (le reste est genere)
TRACKED_PATHS = ["src", "configs", "pyproject.toml", "uv.lock", ".python-version", "data"]


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False))


def load_config(path=DEFAULT_CONFIG):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def dvc_md5(csv_path):
    """md5 DVC d'un fichier de donnees (lu dans le .dvc suivi par Git)."""
    dvc_file = Path(str(csv_path) + ".dvc")
    if not dvc_file.exists():
        return None
    meta = yaml.safe_load(dvc_file.read_text())
    return meta["outs"][0]["md5"]

def check_data_matches_dvc(config):
    for key in ("train_path", "test_path"):
        path = ROOT / config["data"][key]
        expected = dvc_md5(path)
        if expected is None:
            continue
        if hashlib.md5(path.read_bytes()).hexdigest() != expected:
            sys.exit(f"{path.name} differe de la version DVC : "
                     "lancez 'uv run dvc pull --force'.")

# ---------------------------------------------------------------------------
# prepare / train / evaluate
# ---------------------------------------------------------------------------
def prepare(config):
    """Lit train.csv et test.csv (deja nettoyes et splittes au pretraitement)."""
    feats = config["features"]
    columns = [feats["text_column"], *feats["numeric_columns"]]

    train_df = pd.read_csv(ROOT / config["data"]["train_path"])
    test_df = pd.read_csv(ROOT / config["data"]["test_path"])

    X_train, y_train = train_df[columns], train_df["label"]
    X_test, y_test = test_df[columns], test_df["label"]
    return X_train, X_test, y_train, y_test


def build_pipeline(config):
    """TF-IDF sur le texte + nb_urls mis a l'echelle, puis regression logistique."""
    feats = config["features"]
    tfidf = feats["tfidf"]

    preprocess = ColumnTransformer(
        [
            (
                "text",
                TfidfVectorizer(
                    max_features=tfidf["max_features"],
                    ngram_range=tuple(tfidf["ngram_range"]),
                    min_df=tfidf["min_df"],
                    sublinear_tf=tfidf["sublinear_tf"],
                ),
                feats["text_column"],
            ),
            ("num", StandardScaler(with_mean=False), feats["numeric_columns"]),
        ]
    )
    model = LogisticRegression(
        C=config["model"]["C"],
        max_iter=config["model"]["max_iter"],
        random_state=config["seed"],
    )
    return Pipeline([("preprocess", preprocess), ("clf", model)])


def train(X_train, y_train, config):
    """Ajuste le Pipeline complet sur le train UNIQUEMENT (pas de fuite)."""
    pipe = build_pipeline(config)
    pipe.fit(X_train, y_train)
    return pipe


def fit_rows(pipe):
    """Nombre de lignes vues par le pretraitement au fit (preuve anti-fuite)."""
    scaler = pipe.named_steps["preprocess"].named_transformers_["num"]
    return int(scaler.n_samples_seen_)


def compute_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def evaluate(model, X_test, y_test, config):
    """Renvoie (metrics, confusion, baseline) au decision_threshold configure."""
    positive = list(model.classes_).index(1)
    probabilities = model.predict_proba(X_test)[:, positive]
    predictions = (probabilities >= config["decision_threshold"]).astype(int)

    metrics = compute_metrics(y_test, predictions)

    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    confusion = {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}

    # Baseline : "toujours ham" (classe 0), a battre pour que le modele serve a qqch
    baseline = compute_metrics(y_test, np.zeros(len(y_test), dtype=int))
    return metrics, confusion, baseline


def class_distribution(y_train, y_test):
    def describe(y):
        counts = y.value_counts()
        total = int(len(y))
        return {
            "0": int(counts.get(0, 0)),
            "1": int(counts.get(1, 0)),
            "total": total,
            "spam_rate": float(counts.get(1, 0) / total) if total else 0.0,
        }

    return {"train": describe(y_train), "test": describe(y_test)}


# ---------------------------------------------------------------------------
# Git
# ---------------------------------------------------------------------------
def git_state():
    """Renvoie (commit, dirty). dirty ne regarde que le code, la config et les donnees."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--", *TRACKED_PATHS], cwd=ROOT, text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        sys.exit("Depot Git introuvable : faites git init puis un premier commit.")
    return commit, bool(status)


# ---------------------------------------------------------------------------
# Manifeste
# ---------------------------------------------------------------------------
def build_manifest(run_id, config, config_path, metrics, rows, commit, dirty):
    train_path = ROOT / config["data"]["train_path"]
    test_path = ROOT / config["data"]["test_path"]
    return {
        "run_id": run_id,
        "data_train_sha256": sha(train_path),
        "data_test_sha256": sha(test_path),
        "data_train_dvc_md5": dvc_md5(train_path),
        "data_test_dvc_md5": dvc_md5(test_path),
        "config_sha256": sha(config_path),
        "code_sha256": sha(Path(__file__)),
        "preprocessing_sha256": sha(ROOT / "src" / "preprocessing.py"),
        "text_cleaning_sha256": sha(ROOT / "src" / "text_cleaning.py"),
        "lock_sha256": sha(ROOT / "uv.lock"),
        "model_sha256": sha(ROOT / "models" / "model.joblib"),
        "git_commit": commit,
        "git_dirty": dirty,
        "python_version": platform.python_version(),
        "seed": config["seed"],
        "decision_threshold": config["decision_threshold"],
        "model": config["model"],
        "features": config["features"],
        "metrics": metrics,
        "artifact": "models/model.joblib",
        "fit_rows": rows,
    }



# ---------------------------------------------------------------------------
# Point d'entree
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Entrainement + suivi MLflow")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="autorise un run avec du code non commite (developpement uniquement)",
    )
    args = parser.parse_args()

    import mlflow  # import ici : les tests n'ont pas besoin de MLflow

    config = load_config(args.config)

    # Refuser un code/config non commite : sinon le commit ne decrit pas le run
    commit, dirty = git_state()
    if dirty and not args.allow_dirty:
        sys.exit(
            "Code, config ou donnees non commites : committez avant le run "
            "(ou --allow-dirty pour tester)."
        )
    check_data_matches_dvc(config)

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    try:
        mlflow.set_experiment(config["mlflow"]["experiment_name"])
    except Exception as exc:  # serveur arrete ou port incorrect
        sys.exit(f"Serveur MLflow inaccessible : lancez 'make mlflow-server'. ({exc})")

    X_train, X_test, y_train, y_test = prepare(config)
    print(f"Train : {len(X_train)} lignes | Test : {len(X_test)} lignes")

    with mlflow.start_run() as run:
        model = train(X_train, y_train, config)
        rows = fit_rows(model)
        print(f"len(X_train) = {len(X_train)} | lignes vues au fit = {rows}")
        assert rows == len(X_train), "Le pretraitement a vu autre chose que le train !"

        metrics, confusion, baseline = evaluate(model, X_test, y_test, config)
        distribution = class_distribution(y_train, y_test)

        (ROOT / "models").mkdir(exist_ok=True)
        joblib.dump(model, ROOT / "models" / "model.joblib")
        write_json(ROOT / "reports" / "metrics.json", metrics)
        write_json(ROOT / "reports" / "confusion_matrix.json", confusion)
        write_json(ROOT / "reports" / "baseline_metrics.json", baseline)
        write_json(ROOT / "reports" / "class_distribution.json", distribution)

        tfidf = config["features"]["tfidf"]
        mlflow.log_params(
            {
                "seed": config["seed"],
                "model_type": config["model"]["type"],
                "C": config["model"]["C"],
                "max_iter": config["model"]["max_iter"],
                "decision_threshold": config["decision_threshold"],
                "tfidf_max_features": tfidf["max_features"],
                "tfidf_ngram_range": str(tfidf["ngram_range"]),
                "tfidf_min_df": tfidf["min_df"],
                "train_rows": len(X_train),
                "test_rows": len(X_test),
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.log_metrics({f"baseline_{k}": v for k, v in baseline.items()})
        mlflow.set_tags({"git_commit": commit, "git_dirty": str(dirty)})

        manifest = build_manifest(
            run.info.run_id, config, args.config, metrics, rows, commit, dirty
        )
        write_json(ROOT / "models" / "run_manifest.json", manifest)

        for relative in (
            "models/model.joblib",
            "models/run_manifest.json",
            "reports/metrics.json",
            "reports/confusion_matrix.json",
            "reports/baseline_metrics.json",
            "reports/class_distribution.json",
        ):
            mlflow.log_artifact(str(ROOT / relative), artifact_path="evidence")
        mlflow.log_artifact(str(args.config), artifact_path="evidence")

    print("\nMetriques (seuil {:.2f}) :".format(config["decision_threshold"]))
    for name, value in metrics.items():
        print(f"  {name:<10} {value:.4f}   (baseline toujours ham : {baseline[name]:.4f})")
    print(f"  matrice    {confusion}")
    print(f"\nRun MLflow : {run.info.run_id}")
    print(f"Manifeste  : models/run_manifest.json (git_dirty={dirty})")


if __name__ == "__main__":
    main()