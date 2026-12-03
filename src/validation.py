"""Etape 2 du pipeline : validation des donnees.

Usage :
    python src/validation.py                      # valide data/raw/enron_spam.csv
    python src/validation.py chemin/fichier.csv   # valide un autre fichier

Code de sortie :
    0 -> aucune regle bloquante n'a echoue (le pipeline continue)
    1 -> au moins une regle bloquante a echoue (le pipeline s'arrete)
"""

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Parametres (a deplacer plus tard dans params.yaml)
# ---------------------------------------------------------------------------
DEFAULT_INPUT = Path("data/raw/enron_spam.csv")
DEFAULT_OUTPUT_DIR = Path("data/validated")

# Colonnes indispensables au modele : leur absence bloque le pipeline
REQUIRED_COLUMNS = ["text", "label"]
# Colonnes jamais chargees (inutiles pour le modele)
IGNORED_COLUMNS = {"subject", "message"}
# Colonnes utiles mais non indispensables : si elles existent, on les verifie,
# sinon on les ignore sans bloquer
OPTIONAL_COLUMNS = ["message_id", "label_text", "date"]
LABEL_MAP = {0: "ham", 1: "spam"}

MAX_MISSING_TEXT = 0.02    # bloquant au-dela de 2 % de text manquant
MAX_DUP_IDS = 0.02         # bloquant au-dela de 2 % de message_id dupliques
MAX_BAD_LABELS = 0.01      # bloquant au-dela de 1 % de label nul ou invalide
SPAM_MIN = 0.30            # bloquant si la part de spam sort de [30 %, 70 %]
SPAM_MAX = 0.70
WARN_DUPLICATES = 0.15     # avertissement au-dela de 15 % de doublons de text
BLOCK_DUPLICATES = 0.40    # bloquant au-dela de 40 %


# ---------------------------------------------------------------------------
# Rapport
# ---------------------------------------------------------------------------
class Report:
    def __init__(self):
        self.blocking_failures = 0
        self.warnings = 0

    def ok(self, message):
        print(f"[OK]    {message}")

    def fail(self, message):
        print(f"[ECHEC] {message}")
        self.blocking_failures += 1

    def warn(self, message):
        print(f"[WARN]  {message}")
        self.warnings += 1

    def check(self, condition, success_msg, failure_msg):
        """Regle bloquante : echec si la condition est fausse."""
        if condition:
            self.ok(success_msg)
        else:
            self.fail(failure_msg)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate(df):
    report = Report()
    n = len(df)

    # 1. Schema : sans les bonnes colonnes, le reste n'a pas de sens
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    report.check(
        not missing_cols,
        f"Colonnes indispensables presentes : {REQUIRED_COLUMNS}",
        f"Colonnes indispensables manquantes : {missing_cols}",
    )
    if missing_cols:
        return report  # on arrete ici, les autres regles planteraient

    absent_optional = [c for c in OPTIONAL_COLUMNS if c not in df.columns]
    if absent_optional:
        report.ok(f"Colonnes optionnelles absentes (ignorees) : {absent_optional}")

    # 2. Dataset non vide
    report.check(n > 0, f"Le dataset contient {n} lignes", "Le dataset est vide")
    if n == 0:
        return report

    # 3. message_id unique
    if "message_id" in df.columns:
        dup_ids_ratio = df["message_id"].duplicated().mean()
        report.check(
            dup_ids_ratio <= MAX_DUP_IDS,
            f"message_id dupliques : {dup_ids_ratio:.2%} "
            f"(seuil {MAX_DUP_IDS:.0%}, supprimes au pretraitement)",
            f"message_id dupliques : {dup_ids_ratio:.2%} > seuil de {MAX_DUP_IDS:.0%}",
        )

    # 4. label : pas de valeur nulle
    null_labels_ratio = df["label"].isna().mean()
    report.check(
        null_labels_ratio <= MAX_BAD_LABELS,
        f"label manquant : {null_labels_ratio:.2%} "
        f"(seuil {MAX_BAD_LABELS:.0%}, supprimes au pretraitement)",
        f"label manquant : {null_labels_ratio:.2%} > seuil de {MAX_BAD_LABELS:.0%}",
    )

    # 5. label dans {0, 1} (les valeurs nulles sont deja comptees ci-dessus)
    invalid_labels = df["label"].notna() & ~df["label"].isin(LABEL_MAP.keys())
    bad_labels_ratio = invalid_labels.mean()
    report.check(
        bad_labels_ratio <= MAX_BAD_LABELS,
        f"label hors de {{0, 1}} : {bad_labels_ratio:.2%} "
        f"(seuil {MAX_BAD_LABELS:.0%}, supprimes au pretraitement)",
        f"label hors de {{0, 1}} : {bad_labels_ratio:.2%} "
        f"> seuil de {MAX_BAD_LABELS:.0%}",
    )

    # 6. label coherent avec label_text (0 = ham, 1 = spam)
    if "label_text" in df.columns:
        valid = df[df["label"].isin(LABEL_MAP.keys())]
        nb_incoherent = int((valid["label"].map(LABEL_MAP) != valid["label_text"]).sum())
        report.check(
            nb_incoherent == 0,
            "label et label_text sont coherents",
            f"{nb_incoherent} lignes ou label et label_text se contredisent",
        )

    # 7. text manquant : bloquant seulement si la proportion est suspecte
    missing_ratio = df["text"].isna().mean()
    report.check(
        missing_ratio <= MAX_MISSING_TEXT,
        f"text manquant : {missing_ratio:.2%} (seuil {MAX_MISSING_TEXT:.0%})",
        f"text manquant : {missing_ratio:.2%} > seuil de {MAX_MISSING_TEXT:.0%}",
    )

    # 8. Part de spam dans une plage raisonnable
    spam_ratio = (df["label"] == 1).mean()
    report.check(
        SPAM_MIN <= spam_ratio <= SPAM_MAX,
        f"Part de spam : {spam_ratio:.1%} (plage {SPAM_MIN:.0%}-{SPAM_MAX:.0%})",
        f"Part de spam : {spam_ratio:.1%} hors de la plage "
        f"{SPAM_MIN:.0%}-{SPAM_MAX:.0%}",
    )

    # 9. date convertible
    if "date" in df.columns:
        bad_dates = int(pd.to_datetime(df["date"], errors="coerce").isna().sum())
        report.check(
            bad_dates == 0,
            "date : toutes les dates sont convertibles",
            f"date : {bad_dates} valeurs non convertibles",
        )

    # 10. Un meme text ne doit pas avoir deux labels differents
    texts = df.dropna(subset=["text"])
    nb_conflicts = int((texts.groupby("text")["label"].nunique() > 1).sum())
    report.check(
        nb_conflicts == 0,
        "Aucun text avec des labels contradictoires",
        f"{nb_conflicts} textes ont des labels contradictoires",
    )

    # 11. Doublons de text : avertissement, puis blocage si massif
    dup_ratio = texts["text"].duplicated().mean() if len(texts) else 0.0
    if dup_ratio > BLOCK_DUPLICATES:
        report.fail(
            f"Doublons de text : {dup_ratio:.1%} > seuil bloquant "
            f"de {BLOCK_DUPLICATES:.0%}"
        )
    elif dup_ratio > WARN_DUPLICATES:
        report.warn(
            f"Doublons de text : {dup_ratio:.1%} > {WARN_DUPLICATES:.0%} "
            "(seront supprimes au pretraitement)"
        )
    else:
        report.ok(
            f"Doublons de text : {dup_ratio:.1%} "
            "(seront supprimes au pretraitement)"
        )

    return report


# ---------------------------------------------------------------------------
# Point d'entree
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Validation des donnees")
    parser.add_argument("input", nargs="?", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    if not args.input.exists():
        print(f"[ECHEC] Fichier introuvable : {args.input}")
        sys.exit(1)

    print(f"Validation de {args.input}\n")
    # subject et message ne servent pas au modele : on ne les charge pas
    # (economie de memoire, les textes longs sont lourds)
    df = pd.read_csv(args.input, usecols=lambda c: c not in IGNORED_COLUMNS)
    report = validate(df)

    print(
        f"\nResume : {report.blocking_failures} echec(s) bloquant(s), "
        f"{report.warnings} avertissement(s)"
    )

    if report.blocking_failures > 0:
        print("Validation ECHOUEE : le pipeline s'arrete.")
        sys.exit(1)

    # Succes : on copie le fichier dans data/validated pour l'etape suivante
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / args.input.name
    shutil.copy(args.input, destination)
    print(f"Validation REUSSIE : fichier copie dans {destination}")


if __name__ == "__main__":
    main()