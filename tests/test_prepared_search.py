import json
from pathlib import Path
import sys
import tempfile
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from package_public_corpus import package_run
from prepared_search import PreparedSearchEngine
from public_search import handle_request, records
from utils import HybridSearchEngine


class PreparedSearchTests(TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.model = Mock()
        self.model.get_sentence_embedding_dimension.return_value = 384
        self.model.encode.side_effect = lambda texts, **kwargs: np.ones((len(texts), 384), dtype=np.float32)
        model_patch = patch("utils.SentenceTransformer", return_value=self.model)
        model_patch.start()
        self.addCleanup(model_patch.stop)

    def source_run(self):
        directory = self.directory / "run"
        directory.mkdir()
        parquet = directory / "corpus.parquet"
        parquet.mkdir()
        pd.DataFrame([
            {"doc_id":"seed1", "title":"Memory", "text":"Exercise and memory in children.", "category":"SciFact", "source":"SciFact / S2ORC"},
            {"doc_id":"W1", "title":"Attention", "text":"Transformers use attention.", "category":"Computer Science", "source":"OpenAlex", "authors":'["Researcher"]', "publication_year":"2024", "doi":"https://doi.org/10.1234/example"},
            {"doc_id":"W2", "title":"Solar cells", "text":"Solar cells convert sunlight into electricity.", "category":"Engineering", "source":"OpenAlex"},
        ]).to_parquet(parquet / "part-00000.parquet", index=False)
        HybridSearchEngine(str(directory / "corpus.parquet"), index_dir=str(directory / "index"))
        report = {
            "execution":"local PySpark ingestion pipeline", "output_count":3,
            "input_count":4, "removed_count":1, "completed_at":"2026-12-04T00:00:00+00:00",
        }
        (directory / "report.json").write_text(json.dumps(report))
        return directory

    def test_packaged_index_serves_both_modes_and_subjects_without_catalog_requests(self):
        source = self.source_run()
        destination = self.directory / "public"
        with patch.object(HybridSearchEngine, "_encode_corpus", side_effect=AssertionError("Use the saved index")):
            summary = package_run(source, destination)
            engine = PreparedSearchEngine(destination)
        self.assertEqual(summary["document_count"], 3)
        request = {"id":"check", "path":"/search", "payload":{"query":"attention", "subject":"computer-science"}}
        with patch("openalex_search.urlopen", side_effect=AssertionError("Search must use the packaged collection")):
            response = handle_request(request, lambda: engine)["body"]
            guided = handle_request({**request, "path":"/ask/guided"}, lambda: engine)["body"]
        self.assertEqual([doc["doc_id"] for doc in response["results"]], ["W1"])
        self.assertEqual(response["results"][0]["authors"], ["Researcher"])
        self.assertEqual(response["results"][0]["publication_year"], 2024)
        self.assertEqual(response["collection"]["document_count"], 3)
        self.assertEqual(guided["outcome"], "cited excerpt")
        self.assertEqual(guided["sources"][0]["doc_id"], "W1")
        self.assertEqual(engine.for_subject("health-sciences").search("memory").iloc[0]["doc_id"], "seed1")

    def test_modified_artifact_fails_before_serving(self):
        destination = self.directory / "public"
        package_run(self.source_run(), destination)
        with (destination / "index/embeddings.npy").open("ab") as handle:
            handle.write(b"unexpected modification")
        with self.assertRaisesRegex(ValueError, "integrity check"):
            PreparedSearchEngine(destination)

    def test_missing_index_is_not_rebuilt_by_packaging(self):
        source = self.source_run()
        (source / "index/embeddings.npy").unlink()
        with patch.object(HybridSearchEngine, "_encode_corpus", side_effect=AssertionError("No rebuild during packaging")):
            with self.assertRaisesRegex(ValueError, "prepared index"):
                package_run(source, self.directory / "public")
        self.assertFalse((source / "index/embeddings.npy").exists())

    def test_missing_package_has_an_actionable_message(self):
        with self.assertRaisesRegex(ValueError, "package_public_corpus.py"):
            PreparedSearchEngine(self.directory / "missing")

    def test_parquet_metadata_is_serialized_for_the_frontend(self):
        result = records(pd.DataFrame([{
            "doc_id":"W1", "text":"Abstract", "authors":'["Researcher"]',
            "publication_year":"2024", "source_url":"",
        }]))[0]
        self.assertEqual(result["authors"], ["Researcher"])
        self.assertEqual(result["publication_year"], 2024)
        self.assertIsNone(result["source_url"])

    def test_live_discovery_includes_uncached_and_changed_papers(self):
        from openalex_search import OpenAlexSearchEngine
        from spark_embedding_cache import SparkEmbeddingCache
        destination = self.directory / "public"
        package_run(self.source_run(), destination)
        cache = SparkEmbeddingCache(destination)
        rows = [
            {"doc_id":"W1", "title":"Attention", "text":"Transformers use attention.", "source":"OpenAlex"},
            {"doc_id":"W2", "title":"Solar cells", "text":"An updated abstract about solar cells.", "source":"OpenAlex"},
            {"doc_id":"Wnew", "title":"New discovery", "text":"A paper outside the local collection.", "source":"OpenAlex"},
        ]
        self.model.reset_mock()
        engine = OpenAlexSearchEngine(model=self.model, fetcher=Mock(return_value=rows), embedding_cache=cache)
        response = handle_request({
            "id":"live", "path":"/search", "payload":{"query":"attention", "top_k":5},
        }, lambda: engine)["body"]
        self.assertEqual({row["doc_id"] for row in response["results"]}, {"W1", "W2", "Wnew"})
        self.assertEqual(response["collection"]["name"], "OpenAlex")
        self.assertEqual(response["collection"]["embedding_cache_hits"], 1)
        self.assertEqual(response["collection"]["candidate_count"], 3)
        # The unchanged cached paper is skipped, while both other candidates
        # are encoded together. The final model call encodes the query.
        encoded = self.model.encode.call_args_list[0].args[0]
        self.assertEqual(len(encoded), 2)
        self.assertTrue(any("updated abstract" in text for text in encoded))
        self.assertTrue(any("outside the local collection" in text for text in encoded))

    def test_default_website_engine_is_live_even_without_a_package(self):
        from openalex_search import OpenAlexSearchEngine
        from public_search import create_engine
        with patch("spark_embedding_cache.load_optional_cache", return_value=None):
            engine = create_engine()
        self.assertIsInstance(engine, OpenAlexSearchEngine)
        self.assertIsNone(engine.embedding_cache)

    def test_invalid_optional_cache_does_not_block_discovery(self):
        from spark_embedding_cache import load_optional_cache
        destination = self.directory / "public"
        package_run(self.source_run(), destination)
        with (destination / "index/embeddings.npy").open("ab") as handle:
            handle.write(b"changed")
        with self.assertLogs("spark_embedding_cache", level="WARNING"):
            self.assertIsNone(load_optional_cache(destination))

    def test_runtime_cache_failure_keeps_all_live_candidates(self):
        from openalex_search import OpenAlexSearchEngine
        broken_cache = Mock()
        broken_cache.encode_candidates.side_effect = ValueError("incompatible cache")
        rows = [{"doc_id":"Wnew", "title":"Attention", "text":"New transformer research.", "source":"OpenAlex"}]
        engine = OpenAlexSearchEngine(
            model=self.model, fetcher=Mock(return_value=rows), embedding_cache=broken_cache,
        )
        response = handle_request({
            "id":"live", "path":"/search", "payload":{"query":"attention"},
        }, lambda: engine)["body"]
        self.assertEqual(response["results"][0]["doc_id"], "Wnew")
        self.assertEqual(response["collection"]["embedding_cache_hits"], 0)
        self.assertIsNone(engine.embedding_cache)
