"""Prepare the existing corpus with local Spark, build its index, and search it."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import sys
import tempfile
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]


def prepare_corpus(spark, input_path: Path, parquet_path: Path) -> dict:
    from pyspark.sql import functions as F
    from pyspark.sql.window import Window

    documents = spark.read.options(
        header=True, inferSchema=False, multiLine=True,
        quote='"', escape='"', mode="FAILFAST",
    ).csv(str(input_path))
    missing = {"doc_id", "text"} - set(documents.columns)
    if missing:
        raise ValueError(f"Corpus is missing required columns: {sorted(missing)}")
    for column in ("title", "category"):
        if column not in documents.columns:
            documents = documents.withColumn(column, F.lit(""))
    documents = documents.fillna({"title": "", "category": ""}).cache()
    valid = cleaned = None
    try:
        input_count = documents.count()
        # Inspect whitespace for emptiness, preserving the actual indexed text.
        valid = documents.where(
            F.length(F.regexp_replace(F.coalesce(F.col("text"), F.lit("")), r"\s", "")) > 0
        ).cache()
        valid_count = valid.count()
        if valid.where(F.col("doc_id").isNull() | (F.length(F.trim("doc_id")) == 0)).limit(1).count():
            raise ValueError("Nonempty documents must have a doc_id.")

        # Exact document content means identical title AND body. Select the
        # smallest ID deterministically, even if duplicate copies have new IDs.
        order_columns = ["doc_id"] + sorted(set(valid.columns) - {"doc_id", "title", "text"})
        ranking = Window.partitionBy("title", "text").orderBy(*order_columns)
        cleaned = (
            valid.withColumn("_duplicate_rank", F.row_number().over(ranking))
            .where(F.col("_duplicate_rank") == 1)
            .drop("_duplicate_rank")
            .cache()
        )
        output_count = cleaned.count()
        if output_count == 0:
            raise ValueError("No nonempty documents remain. An index cannot be built.")
        if cleaned.groupBy("doc_id").count().where(F.col("count") > 1).limit(1).count():
            raise ValueError("A doc_id refers to different documents. Resolve conflicting IDs before indexing.")
        cleaned.orderBy("doc_id").write.mode("errorifexists").parquet(str(parquet_path))
        return {
            "input_count": input_count,
            "empty_removed_count": input_count - valid_count,
            "duplicate_removed_count": valid_count - output_count,
            "removed_count": input_count - output_count,
            "output_count": output_count,
        }
    finally:
        for frame in (cleaned, valid, documents):
            if frame is not None:
                frame.unpersist()


def run_pipeline(input_path: Path, output_run: Path, query: str, top_k: int) -> dict:
    from pyspark.sql import SparkSession

    input_path, output_run = input_path.resolve(), output_run.resolve()
    if not input_path.is_file():
        raise ValueError(f"Input corpus not found: {input_path}")
    if output_run.exists():
        raise ValueError(f"Output run already exists: {output_run}. Choose a new run directory.")
    if not query.strip() or not 1 <= top_k <= 20:
        raise ValueError("Provide a nonempty query and top-k between 1 and 20.")
    output_run.parent.mkdir(parents=True, exist_ok=True)

    # Publish the Parquet, index and report together only after search succeeds.
    # A failed run leaves previous successful runs available.
    with tempfile.TemporaryDirectory(prefix=".spark-preparation-", dir=output_run.parent) as temporary:
        staging = Path(temporary)
        started = time.perf_counter()
        os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
        spark = (
            SparkSession.builder.master("local[2]").appName("hybrid-search-corpus-preparation")
            .config("spark.ui.enabled", "false")
            .config("spark.driver.bindAddress", "127.0.0.1")
            .config("spark.sql.shuffle.partitions", "2")
            .getOrCreate()
        )
        spark.sparkContext.setLogLevel("ERROR")
        spark_version = spark.version
        try:
            counts = prepare_corpus(spark, input_path, staging / "corpus.parquet")
        finally:
            spark.stop()
        preparation_seconds = time.perf_counter() - started

        # Reuse the project's real MiniLM/BM25 index builder. Fully offline runs
        # require the embedding model to have already been cached on this Mac.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        sys.path.insert(0, str(ROOT / "src"))
        indexing_started = time.perf_counter()
        from utils import HybridSearchEngine, MODEL_NAME
        engine = HybridSearchEngine(
            str(staging / "corpus.parquet"), index_dir=str(staging / "index"),
        )
        if len(engine.df) != counts["output_count"]:
            raise ValueError("The index document count does not match the cleaned corpus.")
        indexing_seconds = time.perf_counter() - indexing_started
        search_started = time.perf_counter()
        results = engine.search(query, top_k=top_k)
        if results.empty:
            raise ValueError("Search returned no results from the prepared index.")
        search_seconds = time.perf_counter() - search_started
        report = {
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "execution": "local PySpark ingestion pipeline",
            "spark_version": spark_version,
            "spark_master": "local[2]",
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "input": str(input_path.relative_to(ROOT)) if input_path.is_relative_to(ROOT) else str(input_path),
            "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
            "output_run": str(output_run.relative_to(ROOT)) if output_run.is_relative_to(ROOT) else str(output_run),
            "parquet": "corpus.parquet",
            "index": "index",
            "deduplication": "Exact title + text equality, retaining the smallest document ID.",
            **counts,
            "preparation_seconds": round(preparation_seconds, 3),
            "index_build_seconds": round(indexing_seconds, 3),
            "search_seconds": round(search_seconds, 3),
            "total_seconds": round(time.perf_counter() - started, 3),
            "runtime_scope": "Includes Spark startup/shutdown, Parquet preparation, model loading, fresh index build and search. Excludes dependency installation.",
            "embedding_model": MODEL_NAME,
            "indexed_document_count": len(engine.df),
            "parquet_bytes": sum(path.stat().st_size for path in (staging / "corpus.parquet").rglob("*") if path.is_file()),
            "index_bytes": sum(path.stat().st_size for path in (staging / "index").rglob("*") if path.is_file()),
            "peak_python_rss_mib": round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2 if sys.platform == "darwin" else 1024), 1
            ),
            "memory_scope": "Peak Python process resident memory. Excludes the separate Spark JVM and device-managed allocations.",
            "query": query,
            "search_results": results[["doc_id", "title", "hybrid_score"]].to_dict("records"),
        }
        (staging / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        staging.rename(output_run)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/scientific/corpus.csv.gz")
    run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    parser.add_argument("--output-run", type=Path, default=ROOT / "data/prepared" / run_name)
    parser.add_argument("--query", default="Exercise improves memory")
    parser.add_argument("--top-k", type=int, default=5)
    arguments = parser.parse_args()
    try:
        report = run_pipeline(arguments.input, arguments.output_run, arguments.query, arguments.top_k)
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
