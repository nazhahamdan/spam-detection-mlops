"""Etape 3 du pipeline : pretraitement.

Usage :
    python src/preprocessing.py
    python src/preprocessing.py chemin/fichier.csv --output-dir data/processed

Entree  : data/validated/enron_spam.csv (sortie de la validation)
Sortie  : data/processed/train.csv et test.csv (colonnes : text, label, nb_urls)
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Permet "python src/preprocessing.py" aussi bien que "python -m src.preprocessing"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_cleaning import clean_text  # noqa: E402

DEFAULT_INPUT = Path("data/validated/enron_spam.csv")
DEFAULT_OUTPUT_DIR = Path("data/processed")

TEST_SIZE = 0.20
RANDOM_STATE = 42
USED_COLUMNS = {"text", "label", "message_id"}  # le reste n'est pas charge


def clean_dataset(df):
    """Nettoie tout le dataset.

    Renvoie (df_propre, etapes) ou etapes est une liste de tuples
    (nom_de_l_etape, lignes_supprimees, lignes_restantes).
    """
    steps = []

    def record(name, before, after):
        steps.append((name, before - after, after))
        return after

    n = len(df)

    # 1. label manquant ou hors de {0, 1} (tolere par la validation)
    df = df[df["label"].isin([0, 1])].copy()
    df["label"] = df["label"].astype(int)
    n = record("label manquant ou invalide", n, len(df))

    # 2. message_id dupliques : on garde la premiere occurrence
    if "message_id" in df.columns:
        df = df.drop_duplicates(subset="message_id")
        n = record("message_id dupliques", n, len(df))

    # 3. text manquant
    df = df.dropna(subset=["text"])
    n = record("text manquant", n, len(df))

    # 4. nettoyage du texte (meme fonction que l'API)
    cleaned = [clean_text(t) for t in df["text"]]
    df = df.assign(
        text=[c[0] for c in cleaned],
        nb_urls=[c[1] for c in cleaned],
    )

    # 5. textes devenus vides apres nettoyage
    df = df[df["text"] != ""]
    n = record("texte vide apres nettoyage", n, len(df))

    # 6. meme texte avec des labels differents (apres nettoyage) : on retire
    #    tout le groupe, on ne peut pas savoir lequel a raison
    nb_labels = df.groupby("text")["label"].transform("nunique")
    df = df[nb_labels == 1]
    n = record("textes a labels contradictoires", n, len(df))

    # 7. doublons de texte (avant le split, pour eviter la fuite train/test)
    df = df.drop_duplicates(subset="text")
    n = record("doublons de texte", n, len(df))

    return df[["text", "label", "nb_urls"]], steps


def split_dataset(df, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Split aleatoire stratifie (pas de split par date : la date est
    quasi correlee au label dans ce dataset)."""
    return train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"],
    )


def main():
    parser = argparse.ArgumentParser(description="Pretraitement des donnees")
    parser.add_argument("input", nargs="?", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Fichier introuvable : {args.input}")
        sys.exit(1)

    df = pd.read_csv(args.input, usecols=lambda c: c in USED_COLUMNS)
    print(f"{len(df)} lignes chargees depuis {args.input}\n")

    df, steps = clean_dataset(df)
    for name, removed, remaining in steps:
        print(f"{name:<50} {removed:>6} lignes supprimees ({remaining} restantes)")

    train, test = split_dataset(df)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(args.output_dir / "train.csv", index=False)
    test.to_csv(args.output_dir / "test.csv", index=False)

    print(f"\nTrain : {len(train)} lignes, {train['label'].mean():.1%} de spam")
    print(f"Test  : {len(test)} lignes, {test['label'].mean():.1%} de spam")
    print(f"Fichiers ecrits dans {args.output_dir}")


if __name__ == "__main__":
    main()