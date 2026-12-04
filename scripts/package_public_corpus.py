"""Package one completed PySpark run for the website's prepared-collection search."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prepared_search import PUBLIC_CORPUS, file_digest


def package_run(run_directory, destination=PUBLIC_CORPUS):
    run_directory, destination = Path(run_directory).resolve(), Path(destination).resolve()
    if destination.exists():
        raise ValueError("The public package already exists. Move it aside before packaging a different run.")
    report_path = run_directory / "report.json"
    if not report_path.is_file():
        raise ValueError("Choose a completed pipeline run containing report.json.")
    report = json.loads(report_path.read_text())
    if report.get("execution") != "local PySpark ingestion pipeline":
        raise ValueError("The selected report is not a completed PySpark pipeline run.")
    parquet_files = sorted((run_directory / "corpus.parquet").glob("*.parquet"))
    if not parquet_files:
        raise ValueError("The completed run has no Parquet files.")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    from utils import HybridSearchEngine
    engine = HybridSearchEngine(
        str(run_directory / "corpus.parquet"),
        index_dir=str(run_directory / "index"),
        require_prebuilt_index=True,
    )
    if len(engine.df) != report.get("output_count"):
        raise ValueError("The prepared corpus does not match the pipeline report.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".public-corpus-", dir=destination.parent) as temporary:
        staging = Path(temporary)
        (staging / "corpus.parquet").mkdir()
        (staging / "index").mkdir()
        for source in parquet_files:
            shutil.copyfile(source, staging / "corpus.parquet" / source.name)
        for filename in ("embeddings.npy", "manifest.json"):
            shutil.copyfile(run_directory / "index" / filename, staging / "index" / filename)
        shutil.copyfile(report_path, staging / "preparation.json")
        files = {
            str(path.relative_to(staging)): file_digest(path)
            for path in sorted(staging.rglob("*")) if path.is_file()
        }
        manifest = {
            "version": 1, "document_count": len(engine.df),
            "prepared_with": "PySpark", "input_count": report["input_count"],
            "removed_count": report["removed_count"],
            "prepared_at": report["completed_at"], "files": files,
        }
        (staging / "collection.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staging.rename(destination)
    return {
        "document_count": manifest["document_count"],
        "package_directory": str(destination),
        "artifact_bytes": sum((destination / relative).stat().st_size for relative in files),
        "index_verified": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    arguments = parser.parse_args()
    try:
        summary = package_run(arguments.run_dir)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
