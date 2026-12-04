# Semantic Search Engine

A scientific evidence finder that discovers papers through OpenAlex and ranks them using BM25 keyword relevance and MiniLM semantic embeddings.

**[Live demo](https://semantic-search-engine-nr.streamlit.app/)** · [Detailed project guide](docs/project-guide.md)

## What it does

- Searches up to 40 live OpenAlex candidates per question, with subject filters and publisher links.
- Provides hybrid retrieval controls, paper metadata, abstracts, and copyable references through a React + TypeScript interface hosted in Streamlit.
- Uses LangGraph for guided evidence checks, a bounded query rewrite, abstention, and visible execution traces.
- Supports local document uploads and Ollama answer generation through FastAPI.
- Prepares corpora with PySpark and optionally reuses matching Spark-prepared embeddings during live discovery.
- Runs index preparation, smoke search, and validated publication through an Airflow DAG.
- Includes Docker, Kubernetes, an AWS deployment demonstration, and opt-in LangSmith tracing.

## Measured results

**Retrieval benchmark.** On BEIR SciFact's 5,183 documents and 300 test queries, hybrid retrieval with alpha 0.4 achieved **Recall@10 of 0.8366** and **NDCG@10 of 0.7157**. Alpha was selected using 809 separate training queries. Recall@10 improved by **6.09 percentage points** over this project's BM25 baseline. The app's default alpha is 0.5. [Benchmark report](reports/scifact-benchmark.json)

**Larger corpus.** Collected 20,000 documents, including the SciFact seed and OpenAlex additions. PySpark removed 22 exact duplicates, leaving **19,978 indexed documents**. Preparation, indexing, and the first search took **146.7 seconds**, excluding collection and dependency installation. [Measured run](docs/evidence/expanded-corpus.json)

**Recovery check.** Airflow successfully prepared and published a 5,183-document index. A deliberately failed smoke search blocked publication, leaving the previous index unchanged and searchable. [Verification record](docs/evidence/airflow-recovery.json)

The retrieval benchmark measures ranked-document relevance. The larger corpus and Airflow results are operational checks. Guided evidence uses heuristic relevance checks and cited abstracts.

## Run locally

Requires Python 3.10+. The first run downloads the embedding model.

```bash
git clone https://github.com/nikshitharapolu/semantic-search-engine.git
cd semantic-search-engine
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run src/app.py
```

For local generated answers, install Ollama and run these commands. The application can also return retrieved evidence through its extractive fallback.

```bash
ollama pull llama3.2:3b
ollama serve
```

Start the FastAPI interface separately.

```bash
uvicorn api:app --app-dir src --reload --port 8000
```

API documentation is available at `http://localhost:8000/docs`. Research routes include `/research/search` and `/research/ask/guided`.

## Architecture and deployment

The public website uses OpenAlex discovery and an optional cache of Spark-prepared embeddings. Exact content matches reuse stored vectors, while new or changed papers are encoded normally. Search terms are sent to OpenAlex.

The local Airflow workflow builds a separate candidate index, validates its smoke search, and atomically updates the published-index pointer. A running local API retains its loaded index until restarted.

The AWS demonstration uses Terraform, ECS Fargate, S3, CloudWatch, and SNS. Its compute was stopped after verification. [AWS evidence](docs/evidence/aws-deployment.md)

## Setup and evaluation guides

- [Airflow setup and recovery test](docs/project-guide.md#local-airflow-index-workflow)
- [PySpark ingestion, corpus expansion, and embedding cache](docs/project-guide.md#local-pyspark-ingestion)
- [Research interface and evidence workflow](docs/project-guide.md#react--typescript-interface)
- [Benchmark reproduction](docs/project-guide.md#evaluation)
- [LangSmith tracing and evaluation](docs/langsmith.md)
- [AWS deployment runbook](infra/aws-demo/README.md)
- [Test commands](docs/project-guide.md#tests)

## Stack

Python · BM25 · MiniLM / Sentence Transformers · PySpark · Apache Airflow · LangChain · LangGraph · Ollama · LangSmith · React · TypeScript · Streamlit · FastAPI · Docker · Kubernetes · Terraform · AWS

## Author

**Nikshitha Rapolu**

[GitHub](https://github.com/nikshitharapolu) · [LinkedIn](https://www.linkedin.com/in/nikshitha-rapolu-18960321a/) · [Portfolio](https://nikshitharapolu.github.io)
