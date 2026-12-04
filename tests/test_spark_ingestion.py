"""Optional regression checks for Spark CSV cleaning and the Parquet index path."""
import csv
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))


@unittest.skipUnless(importlib.util.find_spec("pyspark"), "Install requirements-spark.txt for Spark checks.")
class SparkIngestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyspark.sql import SparkSession
        os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
        cls.spark = (
            SparkSession.builder.master("local[2]").appName("corpus-preparation-regression")
            .config("spark.ui.enabled", "false")
            .config("spark.driver.bindAddress", "127.0.0.1")
            .config("spark.sql.shuffle.partitions", "2")
            .getOrCreate()
        )
        cls.spark.sparkContext.setLogLevel("ERROR")

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_csv_cleaning_round_trips_into_the_existing_index(self):
        import numpy as np
        from pyspark.errors import AnalysisException
        from prepare_corpus_spark import prepare_corpus
        from utils import HybridSearchEngine
        body = 'Memory "results", first line\nSecond line'
        rows = [
            {"doc_id":"z9", "title":"Memory", "text":body},
            {"doc_id":"a1", "title":"Memory", "text":body},
            {"doc_id":"empty", "title":"Title alone", "text":""},
            {"doc_id":"space", "title":"Blank", "text":" \t\n"},
            {"doc_id":"c1", "title":"Memory", "text":body + " "},
            {"doc_id":"b1", "title":"Different title", "text":body},
        ]
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = directory / "input.csv"
            with source.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["doc_id", "title", "text"])
                writer.writeheader()
                writer.writerows(rows)
            parquet = directory / "corpus.parquet"
            counts = prepare_corpus(self.spark, source, parquet)
            self.assertEqual(counts, {
                "input_count":6, "empty_removed_count":2,
                "duplicate_removed_count":1, "removed_count":3, "output_count":3,
            })
            # Deterministic embeddings keep this regression independent of model
            # downloads. The measured CLI run uses the actual cached MiniLM.
            with patch("utils.SentenceTransformer") as model_type:
                model_type.return_value.encode.side_effect = lambda texts, **kwargs: np.tile([1.0, 0.0], (len(texts), 1))
                engine = HybridSearchEngine(str(parquet), index_dir=str(directory / "index"))
                self.assertEqual(engine.df.doc_id.tolist(), ["a1", "b1", "c1"])
                self.assertEqual(engine.df.iloc[0]["text"], body)
                self.assertEqual(engine.df.iloc[2]["text"], body + " ")
                self.assertFalse(engine.search("memory", top_k=2).empty)
                with patch.object(HybridSearchEngine, "_encode_corpus", side_effect=AssertionError("Index must be reused")):
                    restored = HybridSearchEngine(str(parquet), index_dir=str(directory / "index"))
                self.assertEqual(restored.doc_embeddings.shape, (3, 2))
            # A published Parquet dataset is protected from accidental overwrite.
            with self.assertRaisesRegex(AnalysisException, "PATH_ALREADY_EXISTS"):
                prepare_corpus(self.spark, source, parquet)

    def test_conflicting_document_ids_cannot_silently_shrink_the_index(self):
        from prepare_corpus_spark import prepare_corpus
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = directory / "conflicts.csv"
            source.write_text("doc_id,title,text\nsame,One,First body\nsame,Two,Second body\n")
            with self.assertRaisesRegex(ValueError, "different documents"):
                prepare_corpus(self.spark, source, directory / "corpus.parquet")
            self.assertFalse((directory / "corpus.parquet").exists())
