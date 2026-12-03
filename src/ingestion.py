from pathlib import Path

import pandas as pd
from datasets import load_dataset

RAW_DIR = Path("data/raw")
OUTPUT_FILE = RAW_DIR / "enron_spam.csv"


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("SetFit/enron_spam")
    df = pd.concat(
        [ds["train"].to_pandas(), ds["test"].to_pandas()],
        ignore_index=True,
    )

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"{len(df)} lignes sauvegardées dans {OUTPUT_FILE}")
    print(df.columns.tolist())
    print(df.head())


if __name__ == "__main__":
    main()