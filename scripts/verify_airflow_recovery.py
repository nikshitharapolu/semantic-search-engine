"""Run a successful DAG and a deliberately failed DAG, then search the previous index.

Install requirements-airflow.txt in a separate Airflow environment, set its DAG
folder to this repository's dags/, and configure Java 17 before running.
"""
import importlib.util
import json
import os
from pathlib import Path

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("scientific_index", root / "dags/scientific_index.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
current = root / "data/prepared/current"
run = module.dag.test()
print("SUCCESS RUN", run.state, flush=True)
assert str(run.state) == "success", run.state
old = current.resolve(strict=True)
original = (old / "index/embeddings.npy").read_bytes()
run = module.dag.test(run_conf={"expected_top_id": "deliberately-missing-document"})
print("FAILURE RUN", run.state, flush=True)
assert str(run.state) == "failed"
assert current.resolve(strict=True) == old
assert (old / "index/embeddings.npy").read_bytes() == original
# Query the previous published index using the same serving loader after the failure.
import subprocess
subprocess.run([
    str(root / ".venv/bin/python"), str(root / "scripts/publish_prepared_index.py"),
    "check", "--run", str(old), "--expected-top-id", "57574395",
], cwd=root, check=True)
print("Previous published index remains searchable", flush=True)
