"""Modele de reference SYNTHETIQUE, pour la CI et les tests Docker (sans donnees ni MLflow).

Usage :
    python src/bootstrap_reference.py                 # ecrit release/champion/
    python src/bootstrap_reference.py --force         # ecrase un modele existant

Ce modele n'a aucune valeur metier : il prouve seulement que l'API et l'image Docker
demarrent et repondent. Il ne doit JAMAIS etre enregistre ni promu (manifeste: reference=true).
"""

import argparse
import random
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from text_cleaning import clean_text  # noqa: E402
from train import build_pipeline, compute_metrics, load_config, sha, write_json  # noqa: E402

SPAM_WORDS = "free win cash prize offer click buy cheap viagra pills discount urgent".split()
HAM_WORDS = "meeting report schedule project team lunch invoice agenda review update".split()
COMMON = "the and please thanks regards hello today tomorrow".split()


def synthetic_frame(n=800, seed=42):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        spam = rng.random() < 0.5
        words = rng.choices(SPAM_WORDS if spam else HAM_WORDS, k=6) + rng.choices(COMMON, k=4)
        raw = " ".join(words) + (" http://x.example.com/a" if spam and rng.random() < 0.6 else "")
        text, nb_urls = clean_text(raw)
        rows.append({"text": text, "nb_urls": nb_urls, "label": int(spam)})
    return pd.DataFrame(rows)


def build_reference(output_dir, force=False):
    output_dir = Path(output_dir)
    model_path = output_dir / "model.joblib"
    if model_path.exists() and not force:
        raise FileExistsError(f"{model_path} existe deja (--force pour l'ecraser)")

    config = load_config()
    config["features"]["tfidf"]["min_df"] = 1
    frame = synthetic_frame()
    train, test = frame.iloc[:600], frame.iloc[600:]
    cols = ["text", "nb_urls"]

    model = build_pipeline(config)
    model.fit(train[cols], train["label"])
    metrics = compute_metrics(test["label"], model.predict(test[cols]))

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    write_json(
        output_dir / "run_manifest.json",
        {
            "run_id": "bootstrap-reference",
            "reference": True,
            "warning": "modele synthetique de reference : ne jamais enregistrer ni promouvoir",
            "model_sha256": sha(model_path),
            "decision_threshold": config["decision_threshold"],
            "features": config["features"],
            "metrics": metrics,
            "artifact": "model.joblib",
            "fit_rows": len(train),
        },
    )
    return output_dir


def main():
    parser = argparse.ArgumentParser(description="Modele de reference synthetique")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "release" / "champion")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        out = build_reference(args.output_dir, args.force)
    except FileExistsError as exc:
        sys.exit(str(exc))
    print(f"Modele de reference synthetique ecrit dans {out}")


if __name__ == "__main__":
    main()