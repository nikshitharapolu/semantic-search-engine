"""Grow the bundled corpus with a bounded, resumable keyless OpenAlex collection."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from openalex_search import normalize_work

FIELDS = {"Computer Science": 17, "Engineering": 22, "Medicine": 27, "Social Sciences": 33}
COLUMNS = [
    "doc_id", "title", "text", "category", "source", "authors", "publication_year",
    "venue", "doi", "source_url", "catalog_url", "publication_type",
]
PER_PAGE = 100
MAX_PAGES = 100  # Stay within OpenAlex's documented basic-paging depth.
MAX_RESPONSE_BYTES = 12_000_000
BASE_FILTER = (
    "has_abstract:true,is_retracted:false,language:en,"
    "from_publication_date:2015-01-01,to_publication_date:2025-12-31"
)
SELECT = "id,display_name,doi,publication_year,authorships,primary_location,abstract_inverted_index,primary_topic,type"


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def request_page(field, page):
    params = {
        "filter": f"{BASE_FILTER},primary_topic.field.id:{field}",
        "per_page": PER_PAGE, "page": page, "sort": "cited_by_count:desc", "select": SELECT,
    }
    # No credentials or account credit are used by this collector.
    url = "https://api.openalex.org/works?" + urlencode(params)
    request = Request(url, headers={"User-Agent": "HybridSearchResearch/1.0"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=30) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ValueError("OpenAlex page exceeded the response-size limit.")
            payload = json.loads(raw)
            if not isinstance(payload.get("results"), list):
                raise ValueError("OpenAlex returned an invalid result list.")
            return payload["results"], url
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise RuntimeError(f"OpenAlex returned HTTP {error.code}. Saved pages can be resumed later.") from None
            delay = error.headers.get("Retry-After", str(5 * (attempt + 1)))
            if not delay.isdigit() or int(delay) > 30:
                raise RuntimeError("OpenAlex requested a longer pause. Resume the saved collection later.") from None
            time.sleep(int(delay))
        except (URLError, TimeoutError) as error:
            if attempt == 2:
                raise RuntimeError("OpenAlex could not be reached. Resume the saved collection later.") from error
            time.sleep(5 * (attempt + 1))


def collect(seed, destination, target=20000, fetcher=request_page, interval=1.0):
    seed, destination = seed.resolve(), destination.resolve()
    if not 1 <= target <= 40000:
        raise ValueError("Choose a target between 1 and 40,000 documents.")
    with gzip.open(seed, "rt", encoding="utf-8", newline="") as handle:
        seed_rows = list(csv.DictReader(handle))
    if target < len(seed_rows):
        raise ValueError("Target must include every document in the seed corpus.")
    seed_digest = hashlib.sha256(seed.read_bytes()).hexdigest()
    additional = target - len(seed_rows)
    quotas = {
        label: additional // len(FIELDS) + (index < additional % len(FIELDS))
        for index, label in enumerate(FIELDS)
    }
    plan = {
        "version": 1, "target_input_count": target, "seed_sha256": seed_digest,
        "field_quotas": quotas, "filter": BASE_FILTER, "sort": "cited_by_count:desc",
        "per_page": PER_PAGE, "select": SELECT,
    }
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / ".collection.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another collector is already using this output directory.") from None
        plan_path = destination / "plan.json"
        if plan_path.exists():
            if json.loads(plan_path.read_text()) != plan:
                raise ValueError("The saved collection has a different plan. Choose a new output directory.")
        else:
            write_json(plan_path, plan)
        corpus_path = destination / "corpus.csv.gz"
        report_path = destination / "collection.json"
        if corpus_path.exists() and report_path.exists():
            report = json.loads(report_path.read_text())
            if hashlib.sha256(corpus_path.read_bytes()).hexdigest() != report["corpus_sha256"]:
                raise ValueError("Completed corpus checksum mismatch.")
            return report

        started = time.perf_counter()
        rows = [{**row, "source": "SciFact / S2ORC"} for row in seed_rows]
        seen = {row["doc_id"] for row in rows}
        pages = destination / "pages"
        pages.mkdir(exist_ok=True)
        requests = saved_pages = 0
        for label, field in FIELDS.items():
            selected = 0
            for page in range(1, MAX_PAGES + 1):
                if selected == quotas[label]:
                    break
                page_path = pages / f"{field}-{page:03d}.json"
                if page_path.exists():
                    checkpoint = json.loads(page_path.read_text())
                else:
                    if requests:
                        time.sleep(interval)
                    works, url = fetcher(field, page)
                    requests += 1
                    normalized = []
                    for work in works:
                        record = normalize_work(work)
                        if record and record["text"].strip():
                            record["authors"] = json.dumps(record["authors"], ensure_ascii=False)
                            record["publication_type"] = work.get("type", "")
                            normalized.append(record)
                    checkpoint = {
                        "fetched_at": timestamp(), "request_url": url,
                        "upstream_count": len(works), "records": normalized,
                    }
                    write_json(page_path, checkpoint)
                saved_pages += 1
                for record in checkpoint["records"]:
                    if record["doc_id"] in seen:
                        continue
                    rows.append(record)
                    seen.add(record["doc_id"])
                    selected += 1
                    if selected == quotas[label]:
                        break
                if page % 5 == 0 or selected == quotas[label]:
                    print(f"{label}: {selected:,}/{quotas[label]:,} documents; page {page}", flush=True)
                if checkpoint["upstream_count"] == 0:
                    break
            if selected != quotas[label]:
                raise RuntimeError(f"Could only collect {selected} documents for {label}. Saved pages remain resumable.")
        if len(rows) != target:
            raise ValueError("Collected count does not match the target.")

        temporary = corpus_path.with_suffix(".tmp")
        with temporary.open("wb") as raw:
            with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
                with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=COLUMNS, extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(rows)
        temporary.replace(corpus_path)
        report = {
            "completed_at": timestamp(), "seed_document_count": len(seed_rows),
            "added_document_count": additional, "input_count": len(rows),
            "added_by_primary_field": quotas, "cached_pages_used": saved_pages,
            "requests_this_attempt": requests,
            "collection_seconds_this_attempt": round(time.perf_counter() - started, 3),
            "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
            "seed_sha256": seed_digest, "access": "Keyless OpenAlex list/filter requests",
            "sampling": "Citation-ranked English works with available abstracts, published 2015–2025, excluding known retractions.",
            "scope": "Convenience collection for local ingestion and search. Not a representative sample or a labeled retrieval benchmark.",
            "provenance": "Original seed attribution remains in data/scientific/README.md. New metadata comes from OpenAlex; abstracts retain their upstream rights.",
            "page_provenance": "pages/*.json contains request URLs, retrieval times and normalized records.",
        }
        write_json(report_path, report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, default=ROOT / "data/scientific/corpus.csv.gz")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target", type=int, default=20000)
    args = parser.parse_args()
    try:
        report = collect(args.seed, args.output_dir, args.target)
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
