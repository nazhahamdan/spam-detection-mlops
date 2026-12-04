"""Tests unitaires de text_cleaning.py et preprocessing.py.

Usage (depuis la racine du projet, venv actif) :
    pip install pytest
    pytest tests/test_preprocessing.py -v
"""

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from preprocessing import TEST_SIZE, clean_dataset, split_dataset  # noqa: E402
from text_cleaning import MAX_TEXT_LENGTH, URL_TOKEN, clean_text  # noqa: E402


def make_df(n=200):
    """Dataset sain : textes uniques, 50 % de spam."""
    return pd.DataFrame(
        {
            "message_id": list(range(n)),
            "text": [
                f"win prize number {i} cash" if i % 2 else f"meeting about item {i}"
                for i in range(n)
            ],
            "label": [i % 2 for i in range(n)],
        }
    )


# ===========================================================================
# clean_text : un email -> un email
# ===========================================================================
class TestCleanTextBasics:
    def test_lowercase(self):
        assert clean_text("HELLO World")[0] == "hello world"

    def test_html_tags_removed(self):
        text, _ = clean_text("<b>win</b> <a href=x>now</a>")
        assert "<" not in text and ">" not in text
        assert text.split() == ["win", "now"]

    def test_whitespace_collapsed_and_stripped(self):
        assert clean_text("  a   b \n\t c  ")[0] == "a b c"

    def test_punctuation_is_spaced(self):
        assert clean_text("now!")[0] == "now !"
        assert clean_text("a,b")[0] == "a , b"

    def test_letters_and_digits_are_split(self):
        assert clean_text("ci4lis")[0] == "ci 4 lis"
        assert clean_text("19th")[0] == "19 th"

    def test_empty_string(self):
        assert clean_text("") == ("", 0)

    def test_only_whitespace(self):
        assert clean_text("   \n ") == ("", 0)

    @pytest.mark.parametrize("value", [None, np.nan, 123, 4.5, ["a"]])
    def test_non_string_input(self, value):
        assert clean_text(value) == ("", 0)


class TestCleanTextUrls:
    def test_tokenized_www_url(self):
        text, nb = clean_text("click here www . cheap-pills-4u . com to buy now")
        assert text == f"click here {URL_TOKEN} to buy now"
        assert nb == 1

    def test_tokenized_http_url(self):
        text, nb = clean_text("visit http : / / free-prize . net / win and more words")
        assert text == f"visit {URL_TOKEN} and more words"
        assert nb == 1

    def test_raw_url_with_query_string(self):
        text, nb = clean_text("Visit http://Free-Prize.net/win?id=5 NOW")
        assert text == f"visit {URL_TOKEN} now"
        assert nb == 1

    def test_https_url(self):
        text, nb = clean_text("go to https://example.com/page")
        assert text == f"go to {URL_TOKEN}"
        assert nb == 1

    def test_several_urls_are_counted(self):
        _, nb = clean_text("www.a.com and www.b.com and http://c.org")
        assert nb == 3

    def test_no_url(self):
        text, nb = clean_text("meeting at 3 pm tomorrow")
        assert nb == 0
        assert URL_TOKEN not in text.split()

    def test_word_url_is_not_counted_as_a_link(self):
        _, nb = clean_text("please send me the url of the page")
        assert nb == 0

    def test_words_after_url_are_kept(self):
        text, _ = clean_text("see www . x . com for details about the offer")
        assert text.endswith("for details about the offer")

    def test_final_period_after_url_is_kept_as_punctuation(self):
        text, nb = clean_text("see www.x.com.")
        assert text == f"see {URL_TOKEN} ."
        assert nb == 1

    def test_url_inside_html_tag_is_removed_with_the_tag(self):
        text, _ = clean_text('<a href="http://x.com">click</a>')
        assert "http" not in text and "x.com" not in text
        assert "click" in text

    def test_different_urls_give_the_same_text(self):
        a, _ = clean_text("win now www . aaa . com")
        b, _ = clean_text("win now www . bbb . net")
        assert a == b


class TestCleanTextRobustness:
    def test_truncation(self):
        text, _ = clean_text("a " * (MAX_TEXT_LENGTH * 2))
        assert len(text) <= MAX_TEXT_LENGTH
        assert not text.endswith(" ")

    def test_short_text_not_truncated(self):
        assert clean_text("hello")[0] == "hello"

    @pytest.mark.parametrize(
        "raw",
        [
            "click here www . cheap-pills-4u . com to buy now",
            "Visit http://Free-Prize.net/win?id=5 NOW! Call 555-1234",
            "<b>WIN</b> $$$ at 19th, 2:00pm www.x.com.",
            "any software just for 15 $ - 99 $ ci4lis",
        ],
    )
    def test_idempotent(self, raw):
        once, _ = clean_text(raw)
        twice, _ = clean_text(once)
        assert once == twice

    def test_very_long_text_is_fast(self):
        raw = "word . other " * 20000 + "www . x . com"
        start = time.time()
        clean_text(raw)
        assert time.time() - start < 5

    def test_returns_str_and_int(self):
        text, nb = clean_text("hello www.x.com")
        assert isinstance(text, str) and isinstance(nb, int)


# ===========================================================================
# clean_dataset : tout le dataset
# ===========================================================================
class TestCleanDataset:
    def test_healthy_data_loses_nothing(self):
        df = make_df()
        out, steps = clean_dataset(df)
        assert len(out) == len(df)
        assert all(removed == 0 for _, removed, _ in steps)

    def test_output_columns(self):
        out, _ = clean_dataset(make_df())
        assert list(out.columns) == ["text", "label", "nb_urls"]

    def test_null_label_removed(self):
        df = make_df(10)
        df["label"] = df["label"].astype(float)
        df.loc[0, "label"] = None
        out, _ = clean_dataset(df)
        assert len(out) == 9

    def test_invalid_label_removed(self):
        df = make_df(10)
        df.loc[0, "label"] = 2
        out, _ = clean_dataset(df)
        assert len(out) == 9
        assert set(out["label"]) <= {0, 1}

    def test_label_is_integer(self):
        df = make_df(10)
        df["label"] = df["label"].astype(float)
        out, _ = clean_dataset(df)
        assert pd.api.types.is_integer_dtype(out["label"])

    def test_duplicate_message_id_keeps_first(self):
        df = pd.DataFrame(
            {
                "message_id": [1, 1, 2],
                "text": ["first email", "second email", "third email"],
                "label": [0, 1, 0],
            }
        )
        out, _ = clean_dataset(df)
        assert len(out) == 2
        assert "first email" in set(out["text"])
        assert "second email" not in set(out["text"])

    def test_works_without_message_id_column(self):
        df = make_df(10).drop(columns=["message_id"])
        out, steps = clean_dataset(df)
        assert len(out) == 10
        assert "message_id dupliques" not in [name for name, _, _ in steps]

    def test_null_text_removed(self):
        df = make_df(10)
        df.loc[0, "text"] = None
        out, _ = clean_dataset(df)
        assert len(out) == 9

    @pytest.mark.parametrize("empty_text", ["", "   ", "<b></b>"])
    def test_text_empty_after_cleaning_removed(self, empty_text):
        df = make_df(10)
        df.loc[0, "text"] = empty_text
        out, _ = clean_dataset(df)
        assert len(out) == 9
        assert (out["text"] != "").all()

    def test_contradictory_labels_after_cleaning_removed_entirely(self):
        # "Hello World" et "hello world" deviennent identiques apres nettoyage
        df = pd.DataFrame(
            {
                "message_id": [1, 2, 3],
                "text": ["Hello World", "hello world", "something else"],
                "label": [0, 1, 0],
            }
        )
        out, _ = clean_dataset(df)
        assert list(out["text"]) == ["something else"]

    def test_duplicates_created_by_cleaning_are_removed(self):
        df = pd.DataFrame(
            {
                "message_id": [1, 2, 3],
                "text": [
                    "win now www . aaa . com",
                    "win now www . bbb . net",
                    "meeting tomorrow",
                ],
                "label": [1, 1, 0],
            }
        )
        out, _ = clean_dataset(df)
        assert len(out) == 2

    def test_exact_duplicates_removed(self):
        df = pd.DataFrame(
            {
                "message_id": [1, 2],
                "text": ["same text", "same text"],
                "label": [0, 0],
            }
        )
        out, _ = clean_dataset(df)
        assert len(out) == 1

    def test_nb_urls_is_computed(self):
        df = pd.DataFrame(
            {
                "message_id": [1, 2],
                "text": ["see www.a.com and www.b.com", "no link here"],
                "label": [1, 0],
            }
        )
        out, _ = clean_dataset(df)
        counts = dict(zip(out["text"], out["nb_urls"]))
        assert counts[f"see {URL_TOKEN} and {URL_TOKEN}"] == 2
        assert counts["no link here"] == 0

    def test_steps_are_consistent(self):
        df = make_df(20)
        df.loc[0, "label"] = 2
        df.loc[1, "text"] = None
        df.loc[2, "message_id"] = 3
        out, steps = clean_dataset(df)
        assert sum(removed for _, removed, _ in steps) == len(df) - len(out)
        assert steps[-1][2] == len(out)

    def test_input_is_not_modified(self):
        df = make_df(10)
        before = df.copy()
        clean_dataset(df)
        pd.testing.assert_frame_equal(df, before)


# ===========================================================================
# split_dataset : train / test
# ===========================================================================
class TestSplitDataset:
    @pytest.fixture
    def cleaned(self):
        out, _ = clean_dataset(make_df(500))
        return out

    def test_no_row_lost(self, cleaned):
        train, test = split_dataset(cleaned)
        assert len(train) + len(test) == len(cleaned)

    def test_test_size(self, cleaned):
        _, test = split_dataset(cleaned)
        assert abs(len(test) - TEST_SIZE * len(cleaned)) <= 1

    def test_stratified(self, cleaned):
        train, test = split_dataset(cleaned)
        assert abs(train["label"].mean() - test["label"].mean()) < 0.02

    def test_no_leakage_between_train_and_test(self, cleaned):
        train, test = split_dataset(cleaned)
        assert set(train["text"]).isdisjoint(set(test["text"]))

    def test_reproducible(self, cleaned):
        a_train, a_test = split_dataset(cleaned)
        b_train, b_test = split_dataset(cleaned)
        pd.testing.assert_frame_equal(a_train, b_train)
        pd.testing.assert_frame_equal(a_test, b_test)

    def test_different_seed_gives_different_split(self, cleaned):
        a_train, _ = split_dataset(cleaned, random_state=1)
        b_train, _ = split_dataset(cleaned, random_state=2)
        assert set(a_train["text"]) != set(b_train["text"])


# ===========================================================================
# Script complet (de bout en bout)
# ===========================================================================
def run_script(*args):
    return subprocess.run(
        [sys.executable, str(ROOT / "src" / "preprocessing.py"), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=ROOT,
    )


class TestScript:
    def test_end_to_end(self, tmp_path):
        df = make_df(300)
        df.loc[0, "label"] = 2                         # sera supprime
        df.loc[1, "text"] = None                       # sera supprime
        df.loc[290:299, "text"] = df.loc[0:9, "text"].values  # doublons
        df.loc[0:9, "label"] = df.loc[290:299, "label"].values
        csv = tmp_path / "in.csv"
        df.to_csv(csv, index=False)

        result = run_script(str(csv), "--output-dir", str(tmp_path / "out"))
        assert result.returncode == 0, result.stdout + result.stderr

        train = pd.read_csv(tmp_path / "out" / "train.csv")
        test = pd.read_csv(tmp_path / "out" / "test.csv")
        assert list(train.columns) == ["text", "label", "nb_urls"]
        assert set(train["label"]) <= {0, 1}
        assert train["text"].notna().all() and test["text"].notna().all()
        assert set(train["text"]).isdisjoint(set(test["text"]))
        assert not train["text"].duplicated().any()

    def test_missing_file_exits_with_error(self, tmp_path):
        result = run_script(str(tmp_path / "does_not_exist.csv"))
        assert result.returncode == 1
        assert "Traceback" not in result.stdout + result.stderr