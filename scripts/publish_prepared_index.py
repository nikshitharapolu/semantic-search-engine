"""Gate a completed prepared index on its smoke search, then atomically publish it."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from uuid import uuid4


def report_hash(run):
    return hashlib.sha256((run / "report.json").read_bytes()).hexdigest()


def check(run: Path, expected_top_id: str) -> None:
    (run / "smoke-passed.json").unlink(missing_ok=True)
    report = json.loads((run / "report.json").read_text())
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from utils import HybridSearchEngine

    engine = HybridSearchEngine(
        str(run / "corpus.parquet"), index_dir=str(run / "index"),
        require_prebuilt_index=True,
    )
    results = engine.search(report["query"], top_k=5)
    if results.empty or str(results.iloc[0]["doc_id"]) != expected_top_id:
        raise ValueError(f"Smoke search failed: expected top document {expected_top_id}")
    if report["indexed_document_count"] != report["output_count"]:
        raise ValueError("Index and prepared corpus counts differ")
    marker = run / "smoke-passed.json"
    temporary = run / f".smoke-{uuid4().hex}.json"
    try:
        temporary.write_text(json.dumps({"report_sha256": report_hash(run)}))
        os.replace(temporary, marker)
    finally:
        temporary.unlink(missing_ok=True)


def publish(run: Path, current: Path) -> None:
    run = run.resolve(strict=True)
    marker = json.loads((run / "smoke-passed.json").read_text())
    if marker["report_sha256"] != report_hash(run):
        raise ValueError("Candidate report changed after validation")
    if not (run / "corpus.parquet").is_dir() or not (run / "index").is_dir():
        raise ValueError("Candidate is missing its corpus or index")
    current.parent.mkdir(parents=True, exist_ok=True)
    temporary = current.parent / f".current-{uuid4().hex}"
    try:
        temporary.symlink_to(run, target_is_directory=True)
        os.replace(temporary, current)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "publish"])
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--expected-top-id")
    parser.add_argument("--current", type=Path)
    args = parser.parse_args()
    if args.action == "check":
        if not args.expected_top_id:
            parser.error("--expected-top-id is required for check")
        check(args.run, args.expected_top_id)
    else:
        if not args.current:
            parser.error("--current is required for publish")
        publish(args.run, args.current)
