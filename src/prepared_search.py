"""Serve a packaged Spark-prepared corpus using the existing hybrid index."""
import hashlib
import json
from pathlib import Path

from text_utils import preprocess

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_CORPUS = ROOT / "data/public-corpus"
SUBJECT_CATEGORIES = {
    "computer-science": ["Computer Science"],
    "engineering": ["Engineering"],
    "health-sciences": ["Medicine", "SciFact"],
    "life-sciences": ["SciFact"],
    "social-sciences": ["Social Sciences"],
    "physical-sciences": ["Computer Science", "Engineering"],
}


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_package(directory):
    directory = Path(directory).resolve()
    manifest_path = directory / "collection.json"
    if not manifest_path.is_file():
        raise ValueError("Prepared collection missing. Run scripts/package_public_corpus.py to create it.")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("version") != 1 or not isinstance(manifest.get("files"), dict):
        raise ValueError("Unsupported prepared collection manifest.")
    required = {"index/embeddings.npy", "index/manifest.json", "preparation.json"}
    if not required.issubset(manifest["files"]):
        raise ValueError("Prepared collection manifest is incomplete.")
    parquet_files = set()
    for relative, expected in manifest["files"].items():
        path = (directory / relative).resolve()
        if not path.is_relative_to(directory):
            raise ValueError("Invalid prepared collection artifact path.")
        if not path.is_file() or file_digest(path) != expected:
            raise ValueError("Prepared collection integrity check failed. Repackage the pipeline output.")
        if relative.startswith("corpus.parquet/") and path.suffix == ".parquet":
            parquet_files.add(path)
    actual_parquet = set((directory / "corpus.parquet").resolve().glob("*.parquet"))
    if not parquet_files or parquet_files != actual_parquet:
        raise ValueError("Prepared Parquet files do not match the package manifest.")
    return manifest


class PreparedSearchEngine:
    def __init__(self, directory=PUBLIC_CORPUS):
        directory = Path(directory).resolve()
        manifest = verify_package(directory)
        from utils import HybridSearchEngine
        self.engine = HybridSearchEngine(
            str(directory / "corpus.parquet"),
            index_dir=str(directory / "index"),
            require_prebuilt_index=True,
        )
        count = len(self.engine.df)
        if count != manifest.get("document_count"):
            raise ValueError("Prepared collection count does not match its manifest.")
        # BM25 retains the per-document term counts needed for search.
        self.engine.tokenized_corpus = []
        self.collection = {
            "name": "Spark-prepared research collection",
            "document_count": count,
            "description": f"Saved PySpark-prepared collection of {count:,} research documents from SciFact and OpenAlex. Rankings use this collection and the selected subject.",
        }

    def for_subject(self, subject):
        if subject != "all" and subject not in SUBJECT_CATEGORIES:
            raise ValueError("Choose a supported subject.")
        return PreparedSubjectSearch(self, subject)


class PreparedSubjectSearch:
    def __init__(self, prepared, subject):
        self.prepared, self.subject = prepared, subject
        self.collection = prepared.collection
        self.tokenized_corpus = []

    def search(self, query, alpha=0.5, top_k=5):
        engine = self.prepared.engine
        limit = top_k if self.subject == "all" else len(engine.df)
        ranked = engine.search(query, alpha=alpha, top_k=limit)
        if self.subject != "all":
            ranked = ranked[ranked["category"].isin(SUBJECT_CATEGORIES[self.subject])]
        result = ranked.head(top_k).reset_index(drop=True)
        self.tokenized_corpus = [
            preprocess(str(row["title"]) + " " + str(row["text"]))
            for row in result.to_dict("records")
        ]
        return result
