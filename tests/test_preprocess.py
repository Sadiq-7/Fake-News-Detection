import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

nltk_stub = types.ModuleType("nltk")
nltk_stub.download = lambda *args, **kwargs: True
corpus_stub = types.ModuleType("nltk.corpus")
stopwords_stub = types.ModuleType("nltk.corpus.stopwords")
stopwords_stub.words = lambda language: [
    "and", "is", "it", "no", "nor", "not", "never", "the", "was"
]
corpus_stub.stopwords = stopwords_stub
load_data_stub = types.ModuleType("load_data")
load_data_stub.DATA_DIR = Path(".")
load_data_stub.load_data = lambda: None

with patch.dict(
    sys.modules,
    {
        "nltk": nltk_stub,
        "nltk.corpus": corpus_stub,
        "nltk.corpus.stopwords": stopwords_stub,
        "load_data": load_data_stub,
    },
):
    import preprocess


class CleanTextTests(unittest.TestCase):
    def test_preserves_negation_and_normalizes_negative_contractions(self):
        for contraction in ("isn't", "isn’t"):
            with self.subTest(contraction=contraction):
                self.assertEqual(
                    preprocess.clean_text(
                        f"The claim {contraction} confirmed, and it is not proven."
                    ),
                    "claim not confirmed not proven",
                )

    def test_removes_reuters_dateline_without_discarding_opening_text(self):
        self.assertEqual(
            preprocess.clean_text(
                "WASHINGTON (Reuters) - Officials said the report was false."
            ),
            "officials said report false",
        )
        self.assertEqual(
            preprocess.clean_text(
                "Officials said (Reuters) - the report was false."
            ),
            "officials said report false",
        )


if __name__ == "__main__":
    unittest.main()
