"""Reuse exact matching Spark-prepared embeddings during live catalog searches."""
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from prepared_search import PUBLIC_CORPUS, verify_package


def embedding_input(row):
    return str(row["title"]) + " " + str(row["text"])


def input_digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class SparkEmbeddingCache:
    def __init__(self, directory=PUBLIC_CORPUS):
        from utils import MODEL_NAME
        directory = Path(directory)
        manifest = verify_package(directory)
        index = json.loads((directory / "index/manifest.json").read_text())
        if index.get("model") != MODEL_NAME:
            raise ValueError("The prepared cache uses a different embedding model.")
        documents = pd.read_parquet(
            directory / "corpus.parquet", columns=["doc_id", "title", "text"]
        ).sort_values("doc_id", kind="stable").reset_index(drop=True)
        documents[["title", "text"]] = documents[["title", "text"]].fillna("")
        self.embeddings = np.load(directory / "index/embeddings.npy", mmap_mode="r", allow_pickle=False)
        if (
            len(documents) != manifest["document_count"]
            or self.embeddings.shape != (len(documents), index["dimensions"])
        ):
            raise ValueError("Prepared cache rows do not match the document collection.")
        self.positions = {
            input_digest(embedding_input(row)): position
            for position, row in enumerate(documents.to_dict("records"))
        }

    def encode_candidates(self, rows, model):
        if self.embeddings.shape[1] != model.get_sentence_embedding_dimension():
            raise ValueError("The prepared cache has incompatible embedding dimensions.")
        vectors = np.empty((len(rows), self.embeddings.shape[1]), dtype=np.float32)
        missing = []
        for position, row in enumerate(rows):
            cached_position = self.positions.get(input_digest(embedding_input(row)))
            if cached_position is None:
                missing.append(position)
            else:
                vectors[position] = self.embeddings[cached_position]
        if missing:
            vectors[missing] = model.encode(
                [embedding_input(rows[position]) for position in missing],
                convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False,
            )
        if not np.isfinite(vectors).all():
            raise ValueError("Prepared cache contains invalid embedding values.")
        return vectors, len(rows) - len(missing)


def load_optional_cache(directory=PUBLIC_CORPUS):
    if not (Path(directory) / "collection.json").is_file():
        return None
    try:
        return SparkEmbeddingCache(directory)
    except (OSError, ValueError, KeyError, TypeError, ImportError):
        logging.getLogger(__name__).warning(
            "Prepared embedding cache could not be loaded. Live catalog candidates will be encoded normally."
        )
        return None
