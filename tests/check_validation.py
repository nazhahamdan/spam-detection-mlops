"""Teste validation.py sur des donnees synthetiques saines et cassees.

Usage (depuis la racine du projet, venv actif) :
    python tests/check_validation.py

Pour chaque scenario, le script :
  1. fabrique un petit CSV (1000 lignes) dans un dossier temporaire,
  2. lance src/validation.py dessus,
  3. verifie que le resultat est celui attendu (succes ou blocage).

Les vraies donnees ne sont jamais touchees : la sortie de validation.py
est redirigee vers le dossier temporaire.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
VALIDATION = ROOT / "src" / "validation.py"
N = 1000
LABEL_MAP = {0: "ham", 1: "spam"}


def base():
    """Jeu de donnees sain : textes uniques, 50 % de spam, tout coherent."""
    ids = range(N)
    df = pd.DataFrame(
        {
            "message_id": list(ids),
            "text": [f"email number {k} about topic {k % 17}" for k in ids],
            "label": [k % 2 for k in ids],
        }
    )
    df["label_text"] = df["label"].map(LABEL_MAP)
    df["date"] = "2001-01-01"
    return df


# ---------------------------------------------------------------------------
# Scenarios : chacun modifie le jeu sain
# ---------------------------------------------------------------------------
def sain(df):
    return df


def text_manquant_tolere(df):  # 0,5 % : sous le seuil de 2 %
    df.loc[:4, "text"] = None
    return df


def text_manquant_massif(df):  # 10 % : au-dessus du seuil
    df.loc[:99, "text"] = None
    return df


def label_manquant_massif(df):  # 5 % : au-dessus du seuil de 1 %
    df["label"] = df["label"].astype(float)
    df.loc[:49, "label"] = None
    return df


def label_invalide_massif(df):  # 5 % de valeurs "2"
    df.loc[:49, "label"] = 2
    return df


def label_manquant_tolere(df):  # 0,5 % : sous le seuil de 1 %
    df["label"] = df["label"].astype(float)
    df.loc[:4, "label"] = None
    return df


def spam_trop_eleve(df):  # 95 % de spam
    df["label"] = [1 if k % 20 else 0 for k in range(N)]
    df["label_text"] = df["label"].map(LABEL_MAP)
    return df


def labels_contradictoires(df):  # meme texte, labels differents
    df.loc[1, "text"] = df.loc[0, "text"]
    return df


def doublons_text_moderes(df):  # 20 % : avertissement, pas de blocage
    df.loc[800:, "text"] = df.loc[:199, "text"].values
    return df


def doublons_text_massifs(df):  # 50 % : au-dessus du seuil bloquant de 40 %
    df.loc[500:, "text"] = df.loc[:499, "text"].values
    return df


def message_id_dupliques(df):  # ~10 %
    df.loc[:99, "message_id"] = 0
    return df


def label_text_incoherent(df):  # label_text inverse sur 5 % des lignes
    df.loc[:49, "label_text"] = df.loc[:49, "label_text"].map(
        {"ham": "spam", "spam": "ham"}
    )
    return df


def dates_invalides(df):  # 5 % de dates non convertibles
    df.loc[N - 50 :, "date"] = "pas une date"
    return df


def colonne_text_absente(df):
    return df.drop(columns=["text"])


def seulement_text_et_label(df):  # colonnes optionnelles absentes : doit passer
    return df[["text", "label"]]


# (nom, resultat attendu : 0 = succes / 1 = bloque, fonction)
SCENARIOS = [
    ("Donnees saines", 0, sain),
    ("Seulement text + label (colonnes optionnelles absentes)", 0, seulement_text_et_label),
    ("text manquant 0,5 % (toleree)", 0, text_manquant_tolere),
    ("label manquant 0,5 % (toleree)", 0, label_manquant_tolere),
    ("Doublons de text 20 % (avertissement)", 0, doublons_text_moderes),
    ("text manquant 10 %", 1, text_manquant_massif),
    ("label manquant 5 %", 1, label_manquant_massif),
    ("label invalide (valeur 2) 5 %", 1, label_invalide_massif),
    ("Part de spam 95 %", 1, spam_trop_eleve),
    ("Labels contradictoires", 1, labels_contradictoires),
    ("Doublons de text 50 %", 1, doublons_text_massifs),
    ("message_id dupliques ~10 %", 1, message_id_dupliques),
    ("label / label_text incoherents", 1, label_text_incoherent),
    ("Dates invalides 5 %", 1, dates_invalides),
    ("Colonne text absente", 1, colonne_text_absente),
]


def run_validation(df, tmp, index):
    path = tmp / f"scenario_{index}.csv"
    df.to_csv(path, index=False)
    result = subprocess.run(
        [sys.executable, str(VALIDATION), str(path), "--output-dir", str(tmp / "out")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=ROOT,
    )
    return result.returncode, result.stdout + result.stderr


def main():
    if not VALIDATION.exists():
        print(f"Introuvable : {VALIDATION}")
        sys.exit(1)

    failures = 0
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)
        for index, (name, expected, build) in enumerate(SCENARIOS):
            code, output = run_validation(build(base()), tmp, index)

            crashed = "Traceback" in output
            blocked_properly = "[ECHEC]" in output
            ok = code == expected and not crashed
            if expected == 1:
                ok = ok and blocked_properly

            status = "PASS" if ok else "FAIL"
            expected_label = "succes" if expected == 0 else "blocage"
            got_label = "succes" if code == 0 else "blocage"
            print(f"[{status}] {name} : attendu {expected_label}, obtenu {got_label}")

            # Details : les lignes qui expliquent la decision
            for line in output.splitlines():
                if line.startswith(("[ECHEC]", "[WARN]")):
                    print(f"         {line}")
            if crashed:
                print("         Le script a plante (Traceback) :")
                print(output)

            if not ok:
                failures += 1

    print()
    print(f"{len(SCENARIOS) - failures}/{len(SCENARIOS)} scenarios conformes")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()