# Semantic Search Engine

Search documents using BM25 keyword retrieval and MiniLM semantic embeddings, then generate cited answers with a local Ollama model.

**[Live Demo](https://semantic-search-engine-nr.streamlit.app/)**

> The website discovers papers through OpenAlex and reranks up to 40 live candidates. An optional Spark-prepared embedding cache reuses exact matching document vectors. Papers outside the cached collection are encoded normally. Both Hybrid Search and Guided Evidence use this broad discovery path.

## Features

- **Hybrid search:** adjustable fusion of keyword and semantic relevance.
- **Document uploads:** PDF, TXT, and Markdown ingestion with persistent embedding caches.
- **Local PySpark ingestion:** corpus cleaning to Parquet, followed by the existing index builder and a verification search.
- **Guided RAG:** LangGraph evidence checks, one bounded query rewrite, explicit abstention, and visible execution traces.
- **Local generation:** LangChain–Ollama integration with an extractive fallback.
- **Deployment:** Streamlit interface, FastAPI endpoints, Docker, and Kubernetes configurations.

## Results

Evaluated on **BEIR SciFact**, containing **5,183 documents** and **300 test queries**. Hybrid weight was selected using **809 separate training queries**.

| Retrieval setup | Recall@10 | NDCG@10 |
|---|---:|---:|
| BM25 | 0.7757 | 0.6523 |
| Semantic | 0.7833 | 0.6451 |
| Hybrid — alpha 0.5 | 0.8242 | 0.7107 |
| Tuned hybrid — alpha 0.4 | **0.8366** | **0.7157** |

Compared with this project's BM25 baseline, tuned hybrid improved:

- **Recall@10 by 6.09 percentage points.**
- **NDCG@10 by 9.7% relative.**

Paired bootstrap analysis with 10,000 resamples produced 95% intervals of **[0.0317, 0.0911]** for the Recall@10 gain and **[0.0411, 0.0865]** for the NDCG@10 gain.

These results measure retrieval on SciFact, not generated-answer correctness or performance across other datasets. The application's default alpha remains 0.5. RRF and cross-encoder reranking were tested on training data but did not outperform weighted hybrid.

[Benchmark report](reports/scifact-benchmark.json) · [Per-query results](reports/scifact-benchmark-per-query.csv) · [Bootstrap results](reports/scifact-bootstrap.json)

## Quick Start

Requires **Python 3.10+**. The first run downloads the embedding model.

```bash
git clone https://github.com/nikshitharapolu/semantic-search-engine.git
cd semantic-search-engine

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

streamlit run src/app.py
```

For generated answers, install Ollama and run:

```bash
ollama pull llama3.2:3b
ollama serve
```

Without Ollama, the application falls back to retrieved evidence.

## API

```bash
uvicorn api:app --app-dir src --reload --port 8000
```

Open the API documentation at `http://localhost:8000/docs`.

Endpoints include `/health`, `/search`, `/ask`, `/ask/guided`, and `/documents`.

## Local Airflow index workflow

[Verified success and failure runs](docs/evidence/airflow-recovery.json) on December 4, 2026 used 5,183 documents. The failed smoke check blocked publication, and the previous index remained byte-for-byte unchanged and searchable.


The `scientific_index` DAG runs three dependent tasks. The first invokes the
existing PySpark preparation and MiniLM/BM25 index pipeline in the project's
Python environment. The second reloads the candidate's prebuilt index and checks
that the smoke search returns the expected top document. The third atomically
switches `data/prepared/current` to the validated run.

Each DAG run has its own candidate directory. A failed smoke search skips
publication and leaves the previous pointer and index available. Earlier runs
remain on disk. The DAG permits one active run at a time.

Install Airflow in a separate environment from the search application. The
commands below use Python 3.13 and Java 17.

```bash
python3 -m venv .airflow-venv
.airflow-venv/bin/pip install -r requirements-airflow.txt \
  --constraint https://raw.githubusercontent.com/apache/airflow/constraints-3.1.3/constraints-3.13.txt
export AIRFLOW_HOME="$PWD/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export RAG_PIPELINE_PYTHON="$PWD/.venv/bin/python"
export JAVA_HOME="$(/usr/libexec/java_home -v 17)"
export SPARK_LOCAL_IP=127.0.0.1
.airflow-venv/bin/airflow db migrate
.airflow-venv/bin/airflow dags test scientific_index
```

The defaults use the bundled scientific corpus and `Exercise improves memory`
with expected top document `57574395`. To demonstrate a failed smoke search,
run the same DAG with an intentionally invalid expected document.

```bash
.airflow-venv/bin/airflow dags test scientific_index \
  --conf '{"expected_top_id":"deliberately-missing-document"}'
readlink data/prepared/current
```

For an automated success/failure sequence that also compares the previous
embedding file byte-for-byte and searches it after failure, run
`.airflow-venv/bin/python scripts/verify_airflow_recovery.py` with the same
environment settings.

To see the local DAG UI, run `.airflow-venv/bin/airflow standalone` and use the
address and credentials printed in its terminal. To serve a published run,
start or restart the API with the existing prepared-corpus configuration.

```bash
RAG_CORPUS_PATH=data/prepared/current/corpus.parquet \
RAG_STATE_DATA_DIR=data/prepared/current \
.venv/bin/uvicorn api:app --app-dir src --port 8000
```

A running API keeps its loaded index until restarted. This local demonstration
covers safe publication and continued availability of the previous index after
a failed candidate.

## Local PySpark ingestion

The offline preparation job reads the existing bundled SciFact corpus, removes
empty document bodies and exact title/body duplicates, and writes Parquet.
It then passes that Parquet directory directly into `HybridSearchEngine`, builds
the BM25/MiniLM index, and runs a search. Document IDs and quoted or multiline
text are preserved. Duplicate content retains the smallest document ID.
Conflicting IDs fail explicitly before indexing.

From the repository root, with the base Python dependencies installed, use
Java 17 and install the optional ingestion dependencies:

```bash
.venv/bin/python -m pip install -r requirements-spark.txt
export JAVA_HOME="$(/usr/libexec/java_home -v 17)"
export SPARK_LOCAL_IP=127.0.0.1
.venv/bin/python scripts/prepare_corpus_spark.py \
  --input data/scientific/corpus.csv.gz \
  --output-run data/prepared/scifact-run
```

The job uses a locally cached MiniLM model. Download it once while online if
you have not already run the search engine:

```bash
.venv/bin/python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
```

Choose a new output directory for each run. A completed run contains
`corpus.parquet/`, `index/`, and `report.json`, with counts, stage runtimes,
input checksum, environment details, and search results. The run becomes
available only after preparation, index construction, and search succeed.
Generated datasets and indexes are ignored by Git. To prepare the original
12-document local sample instead, pass `--input data/corpus.csv` and a query
such as `--query "hybrid retrieval"`.

To serve the prepared corpus through the existing local FastAPI `/search`
endpoint, set the corpus and state directory to the completed run:

```bash
RAG_CORPUS_PATH=data/prepared/scifact-run/corpus.parquet \
RAG_STATE_DATA_DIR=data/prepared/scifact-run \
.venv/bin/uvicorn api:app --app-dir src --port 8000
```

Measured on this Apple Silicon Mac with PySpark 4.0.1, Java 17, Python 3.13.2,
and `local[2]`: **5,183 input documents, 0 removed, 5,183 output documents**.
Preparation took **5.410 s**, the fresh index build took **45.002 s**, and the
verification search took **0.073 s**, for **50.520 s total**. The source was
already clean under these rules. A six-row regression fixture separately
verified removal of two empty bodies and one duplicate while preserving
multiline text and meaningful whitespace differences.

The query `Exercise improves memory` returned the exercise/irisin Alzheimer's
models paper first. FastAPI also reopened the saved index and returned the same
first document without recomputing corpus embeddings.
[Measured run and API verification](docs/evidence/pyspark-ingestion.json).

This is a **local PySpark ingestion pipeline**. The index builder still loads
the prepared corpus into pandas and computes embeddings on one machine.
These measurements cover pipeline execution with cached model weights and
exclude dependency installation. A completed run can be packaged for the website
using the steps below.

### Expand the local collection

The resumable collector keeps all 5,183 SciFact seed documents and adds enough
OpenAlex documents to reach a target of 20,000 input rows. New documents are
allocated approximately evenly across Computer Science, Engineering, Medicine,
and Social Sciences using OpenAlex's primary field classification.

```bash
.venv/bin/python scripts/collect_research_corpus.py \
  --output-dir data/collections/research-20k --target 20000

.venv/bin/python scripts/prepare_corpus_spark.py \
  --input data/collections/research-20k/corpus.csv.gz \
  --output-run data/prepared/research-20k \
  --query "self attention transformer"
```

Use the Java 17 setup above before running the Spark command. Collection needs
internet access. Preparation and indexing use the downloaded corpus and cached
embedding model locally. The prepared run can be served with the same
`RAG_CORPUS_PATH` and `RAG_STATE_DATA_DIR` configuration shown above.

Selection uses citation-ranked English works published in 2015–2025 with
available abstracts and excludes records marked retracted. Publication types
include articles, conference papers, reviews, preprints and other research works.
This is a convenience collection for ingestion and search, rather than a
representative literature sample or a labeled retrieval benchmark.

The collector uses keyless OpenAlex list/filter requests, 100 records per page,
and at least one second between successive page requests. Each subject stays
within the documented 10,000-result basic-paging depth. HTTP failures retain
completed page checkpoints. Repeat the identical collection command to resume.
A changed target or seed requires a new collection directory.

`plan.json` records the seed checksum, quotas and filters. `pages/*.json` records
request URLs, retrieval times and normalized metadata. `collection.json` records
counts and the final corpus checksum. Titles, abstracts, author names, dates,
venues and source links are retained where supplied. Author lists are serialized
as JSON strings in the CSV/Parquet representation. Metadata comes from OpenAlex,
and abstracts retain their upstream rights. Original seed attribution is in
`data/scientific/README.md`. Downloaded corpora and checkpoints are ignored by Git.

Spark reports the actual cleaned output count, which may be below the raw target
after content deduplication. It also reports Parquet/index file sizes and peak
Python resident memory, with the separate Spark JVM and device allocations
excluded from that memory measurement.

The measured expansion collected **20,000 raw documents**, including the
5,183-document seed and 14,817 OpenAlex additions. Spark removed **22 exact
duplicates**, leaving **19,978 indexed documents**. Preparation took **6.180 s**,
index construction **138.880 s**, and the first search **1.494 s**, totaling
**146.693 s** after collection. Collection itself took **303.451 s**.
Parquet files totaled **20,197,562 bytes**, and the saved index totaled
**30,686,524 bytes**. Peak Python resident memory was **1,257.1 MiB** with
the separate Spark JVM and device allocations excluded.
[Expanded collection and API checks](docs/evidence/expanded-corpus.json).

### Use Spark embeddings with broad website search

Optionally package your verified expanded run from the repository root. If the
package already exists, reuse it:

```bash
.venv/bin/python scripts/package_public_corpus.py \
  --run-dir data/prepared/20261204T005224Z-fd2afa4b
npm --prefix frontend test
npm --prefix frontend run build:streamlit
.venv/bin/python -m unittest discover -s tests
.venv/bin/streamlit run src/app.py
```

Use the Java 17 environment settings above for the Spark regression checks.
The packaging command verifies that the saved embeddings match the Parquet
corpus and copies the prepared files into `data/public-corpus/`. It also records
the input count, removal count, preparation date, and per-file checksums.
This package is approximately 51 MB for the verified 19,978-document run.

To enable the optional cache on Streamlit, include `data/public-corpus/` with
the source and rebuilt `frontend/streamlit_build/` assets.
The raw downloads and local run directories remain under the existing ignored
paths. For a subsequent package, move the previous `data/public-corpus/` aside
before running the packaging command with a new completed run.

Uncached questions first query OpenAlex with the selected subject. For each live
candidate, the cache checks the exact title-plus-abstract embedding input.
Matching documents reuse saved MiniLM vectors. New or changed documents receive
fresh vectors and remain eligible for ranking. Metadata and links come from
the live catalog. Missing or invalid cache artifacts leave live discovery
available through ordinary candidate encoding.

The cache uses memory-mapped vectors and a compact content-hash lookup. It
avoids constructing a full local BM25 index for website requests. Streamlit
shares the discovery engine across sessions and reloads it when the package
manifest changes. Each response's `collection` object includes `candidate_count`
and `embedding_cache_hits` for the most recent catalog lookup. These counts
describe encoding reuse, rather than a measured speed improvement.

The 2015–2025 publication window belongs only to the optional cached snapshot.
Website searches retain OpenAlex's broader subject and publication coverage.

Before publication, check both modes, subject filters, paper links, and copied
references in the local preview. Hosting memory use still needs verification
on Community Cloud. After pushing the package and rebuilt frontend, reboot the
Streamlit app so its process loads broad discovery and the optional cache.

## AWS deployment demonstration

The FastAPI backend has been deployed and verified on **AWS ECS Fargate** using
Terraform, with an S3-backed index snapshot, CloudWatch request logs and alarms,
and SNS email notifications. Compute is stopped after testing; this is an
on-demand demonstration, separate from the Streamlit demo.

[Deployment evidence](docs/evidence/aws-deployment.md) · [Runbook](infra/aws-demo/README.md)

## React + TypeScript interface

The evidence explorer provides typed search requests, ranked passage cards,
retrieval controls and a guided RAG workflow trace. The public Streamlit app
hosts it through a Python component bridge; standalone local development uses
FastAPI. Both interfaces use OpenAlex discovery with an optional Spark embedding
cache through the same research handler. The original sample/upload routes remain
available locally.

### Research workflow

1. Enter a research question in **Hybrid search**; optionally select a subject.
2. Inspect ranked titles, available publication metadata, and full abstracts.
3. Open the DOI/publisher link (or catalog record when a source link is missing).
   **Copy reference** copies available metadata and a source link; verify the
   original publication before using the reference in an assignment.
4. Optionally use **Guided evidence** for heuristic relevance checks and a
   selected abstract. This is not claim verification or generated scientific advice.
5. Insufficient-evidence responses retain closest matches for exploration.
   Title-only records cannot serve as guided evidence.

Search terms are sent to OpenAlex. Subject filters apply to the catalog query.
Hybrid ranking covers the live candidate pool of up to 40 works. Available
Spark-prepared vectors can be reused for exact content matches within that pool.
The cached collection does not limit which papers the catalog can return.
Publication details should be verified at the original source.

The standalone research routes are `/research/search` and `/research/ask/guided`.
They accept `subject`: `all`, `computer-science`, `engineering`, `life-sciences`,
`health-sciences`, `social-sciences`, or `physical-sciences`. The public component
uses `/search` and `/ask/guided` internally with the same handler.

**Evaluation scope:** SciFact remains the reproducible retrieval benchmark.
The expanded collection has operational search checks recorded separately.
The original 18-question sample-corpus evaluation covers development behavior.
[Packaged SciFact attribution](data/scientific/README.md) ·
[Expanded collection checks](docs/evidence/expanded-corpus.json) ·
[OpenAlex API documentation](https://help.openalex.org/api/)

## Evaluation

Download and extract SciFact once:

```bash
mkdir -p evaluation/datasets

curl -L --fail \
  https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip \
  -o evaluation/datasets/scifact.zip

unzip -q evaluation/datasets/scifact.zip -d evaluation/datasets
```

Run the retrieval benchmark and bootstrap analysis:

```bash
python evaluation/benchmark_scifact.py
python evaluation/bootstrap_scifact.py
```

The benchmark saves aggregate and per-query results under `reports/`. Downloaded datasets and embedding caches are excluded from Git.

Compare original and guided RAG on the separate 18-question demo set, with Ollama running:

```bash
python evaluation/compare_rag_paths.py
```

## Optional LangSmith tracing

Opt-in traces cover the original and guided RAG paths and hybrid retrieval.
A versioned 18-question dataset runner compares the paths using code-based
citation, source-hit and abstention checks. Live tracing and both 18-question experiments were verified in LangSmith using
extractive answers and code-based evaluators; model-generated answer evaluation remains separate.

[LangSmith setup and evaluation](docs/langsmith.md)

## Tests

```bash
python -m unittest discover -s tests -v
```

## Stack

Python · BM25 · Sentence Transformers · LangChain · LangGraph · Ollama · Streamlit · FastAPI · Docker · Kubernetes

## Author

**Nikshitha Rapolu**

[GitHub](https://github.com/nikshitharapolu) · [LinkedIn](https://www.linkedin.com/in/nikshitha-rapolu-18960321a/) . [Portfolio] (https://nikshitharapolu.github.io)
