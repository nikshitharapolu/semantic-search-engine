"""Local DAG. Heavy Spark/model work runs in the project's own interpreter."""
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import subprocess

from airflow.sdk import DAG, task, get_current_context

ROOT = Path(__file__).resolve().parents[1]


def settings():
    context = get_current_context()
    config = context["dag_run"].conf or {}
    name = hashlib.sha256(context["run_id"].encode()).hexdigest()[:16]
    return {
        "candidate": ROOT / "data/prepared" / f"airflow-{name}",
        "input": config.get("input", str(ROOT / "data/scientific/corpus.csv.gz")),
        "query": config.get("query", "Exercise improves memory"),
        "expected": str(config.get("expected_top_id", "57574395")),
    }


@task
def prepare_and_build():
    config = settings()
    candidate = config["candidate"]
    # Each retry gets an empty staging area. Completed candidates are immutable.
    if (candidate / "report.json").exists():
        return str(candidate)
    interpreter = os.getenv("RAG_PIPELINE_PYTHON", str(ROOT / ".venv/bin/python"))
    subprocess.run([
        interpreter, str(ROOT / "scripts/prepare_corpus_spark.py"),
        "--input", config["input"], "--output-run", str(candidate),
        "--query", config["query"],
    ], cwd=ROOT, check=True)
    return str(candidate)


@task
def smoke_search(candidate):
    interpreter = os.getenv("RAG_PIPELINE_PYTHON", str(ROOT / ".venv/bin/python"))
    subprocess.run([
        interpreter, str(ROOT / "scripts/publish_prepared_index.py"), "check",
        "--run", candidate, "--expected-top-id", settings()["expected"],
    ], cwd=ROOT, check=True)
    return candidate


@task
def publish(candidate):
    interpreter = os.getenv("RAG_PIPELINE_PYTHON", str(ROOT / ".venv/bin/python"))
    subprocess.run([
        interpreter, str(ROOT / "scripts/publish_prepared_index.py"), "publish",
        "--run", candidate, "--current", str(ROOT / "data/prepared/current"),
    ], cwd=ROOT, check=True)


with DAG(
    dag_id="scientific_index", start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    schedule=None, catchup=False, max_active_runs=1,
    default_args={"retries": 0}, tags=["local", "scientific-search"],
) as dag:
    publish(smoke_search(prepare_and_build()))
