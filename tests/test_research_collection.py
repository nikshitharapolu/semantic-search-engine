import csv
import gzip
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from collect_research_corpus import collect


def fake_page(field, page):
    return [{
        "id": f"https://openalex.org/W{field}", "display_name": f"Study in field {field}",
        "abstract_inverted_index": {"Scientific": [0], "evidence": [1]},
        "publication_year": 2023,
        "authorships": [{"author": {"display_name": "Example Author"}}],
        "type": "article",
    }], f"https://api.openalex.org/works?field={field}&page={page}"


class ResearchCollectionTests(unittest.TestCase):
    def seed(self, directory):
        path = directory / "seed.csv.gz"
        with gzip.open(path, "wt", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["doc_id", "title", "text", "category"])
            writer.writeheader()
            writer.writerows([
                {"doc_id": "seed1", "title": "First", "text": "Original body", "category": "SciFact"},
                {"doc_id": "seed2", "title": "Second", "text": 'Quoted "body",\nnext line', "category": "SciFact"},
            ])
        return path

    def test_seed_metadata_and_completed_collection_are_preserved(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            directory = Path(temporary)
            seed = self.seed(directory)
            original = seed.read_bytes()
            output = directory / "collection"
            report = collect(seed, output, 6, fetcher=fake_page, interval=0)
            self.assertEqual(seed.read_bytes(), original)
            self.assertEqual(report["input_count"], 6)
            with gzip.open(output / "corpus.csv.gz", "rt", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len({row["doc_id"] for row in rows}), 6)
            self.assertEqual(rows[1]["text"], 'Quoted "body",\nnext line')
            self.assertEqual(json.loads(rows[2]["authors"]), ["Example Author"])
            no_network = Mock(side_effect=AssertionError("Completed collection must be reused"))
            self.assertEqual(collect(seed, output, 6, fetcher=no_network, interval=0), report)
            no_network.assert_not_called()
            with self.assertRaisesRegex(ValueError, "different plan"):
                collect(seed, output, 7, fetcher=no_network, interval=0)

    def test_interrupted_collection_resumes_without_fetching_saved_pages(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            directory = Path(temporary)
            seed, output = self.seed(directory), directory / "collection"
            def interrupted(field, page):
                if field == 22:
                    raise RuntimeError("Simulated provider interruption")
                return fake_page(field, page)
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                collect(seed, output, 6, fetcher=interrupted, interval=0)
            self.assertFalse((output / "corpus.csv.gz").exists())
            fetcher = Mock(side_effect=fake_page)
            report = collect(seed, output, 6, fetcher=fetcher, interval=0)
            self.assertEqual([call.args[0] for call in fetcher.call_args_list], [22, 27, 33])
            self.assertEqual(report["requests_this_attempt"], 3)
            self.assertEqual(report["input_count"], 6)
