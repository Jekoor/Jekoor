import json
import requests
import io
import tempfile
from typing import Iterator

def _text_from_obj(obj: dict) -> str:
    for k in ("text", "content", "body"):
        v = obj.get(k)
        if isinstance(v, str) and len(v) > 20:
            return v
    return ""

def _parquet_files(repo: str, prefix: str) -> list[str]:
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(repo, repo_type="dataset")
    return sorted(f for f in files if f.startswith(prefix) and f.endswith(".parquet"))


def _iter_parquet(repo: str, prefix: str, columns: list[str], limit: int | None = None,
                  filter_fn=None) -> Iterator[str]:
    """Read parquet shards one at a time (avoids datasets streaming/GIL shutdown abort).

    Downloads into a temporary directory and deletes it immediately. Reusing the
    HF cache would accumulate one ~0.4GB parquet blob per source shard and fill
    the Kaggle disk before the common-corpus quota is reached.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    n = 0
    for rel in _parquet_files(repo, prefix):
        try:
            with tempfile.TemporaryDirectory(prefix="jekoor_parquet_") as tmp:
                path = hf_hub_download(repo, rel, repo_type="dataset", local_dir=tmp)
                pf = pq.ParquetFile(path)
                cols = [c for c in columns if c in pf.schema_arrow.names]
                if "text" not in cols:
                    continue
                for batch in pf.iter_batches(batch_size=200, columns=cols):
                    for row in batch.to_pylist():
                        if filter_fn is not None and not filter_fn(row):
                            continue
                        t = row.get("text") or ""
                        if t:
                            yield t
                            n += 1
                            if limit and n >= limit:
                                return
        except Exception as e:
            print(f"parquet {rel} failed: {e}", flush=True)


def iter_fineweb2_hq(limit: int | None = None, config: str = "ind_Latn") -> Iterator[str]:
    return _iter_parquet("epfml/FineWeb2-HQ", f"{config}/", ["text"], limit)


def iter_common_corpus(limit: int | None = None, allowed_licenses: set[str] | None = None) -> Iterator[str]:
    allowed = allowed_licenses or {"cc0-1.0", "apache-2.0", "mit", "cc-by-4.0", "odc-by", "odc-by-1.0", "public-domain"}
    def ok(row):
        lic = str(row.get("license") or "").lower()
        lang = str(row.get("language") or "").lower()
        return lic in allowed and lang in ("id", "ind", "indonesian", "")
    return _iter_parquet("PleIAs/common_corpus", "common_corpus_", ["text", "license", "language"], limit, ok)

def _download_map(url: str) -> list[str]:
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return [ln.strip() for ln in r.text.splitlines() if ln.strip().startswith("http")]

def iter_hplt(limit: int | None = None, max_shards: int = 20) -> Iterator[str]:
    """Download a few top WDS shards for ind_Latn and stream their JSONL.ZST."""
    import zstandard as zstd
    map_url = "https://data.hplt-project.org/three/sorted/ind_Latn.map"
    urls = _download_map(map_url)[:max_shards]
    yielded = 0
    for url in urls:
        try:
            # Stream the shard: whole HPLT WDS blobs are 0.5-2GB compressed and
            # requests.get() without stream=True materializes them in RAM ->
            # SIGKILL/OOM (observed at t+12384s on the next source after
            # common_corpus). Decompress incrementally, never hold the blob.
            dobj = zstd.ZstdDecompressor().decompressobj()
            buf = bytearray()
            done = False
            with requests.get(url, timeout=120, stream=True) as r:
                r.raise_for_status()
                for chunk in r.iter_content(chunk_size=1 << 20):
                    out = dobj.decompress(chunk)
                    if out:
                        buf += out
                    while True:
                        nl = buf.find(b"\n")
                        if nl < 0:
                            break
                        raw = bytes(buf[:nl])
                        del buf[:nl + 1]
                        try:
                            obj = json.loads(raw)
                            t = _text_from_obj(obj)
                            if t:
                                yield t
                                yielded += 1
                        except Exception:
                            continue
                        if limit and yielded >= limit:
                            done = True
                            break
                    if done:
                        break
                if not done:
                    tail = dobj.flush()
                    if tail:
                        buf += tail
                    if buf:
                        try:
                            obj = json.loads(bytes(buf))
                            t = _text_from_obj(obj)
                            if t:
                                yield t
                                yielded += 1
                        except Exception:
                            pass
        except Exception as e:
            print("HPLT shard failed:", url, e)
        if limit and yielded >= limit:
            return

def _wikidata_parts(row: dict) -> list[str]:
    """Build an Indonesian verbalization, preferring localized labels."""
    def value(prop: str) -> str:
        return row.get(prop + "Label", {}).get("value") or row.get(prop, {}).get("value", "")

    label = row.get("label", {}).get("value", "")
    parts = [f"{label} adalah"]
    if row.get("p31"):
        parts.append("berjenis " + value("p31"))
    if row.get("p17"):
        parts.append("di negara " + value("p17"))
    elif row.get("p131"):
        parts.append("di wilayah " + value("p131"))
    if row.get("p569"):
        # Dates are not usefully labeled; keep the literal value.
        parts.append("lahir " + row["p569"]["value"])
    if row.get("p577"):
        parts.append("dirilis " + row["p577"]["value"])
    return parts


def iter_wikidata(limit: int | None = None, max_entities: int = 50000) -> Iterator[str]:
    """Verbalize Wikidata entities with Indonesian labels and a small property set."""
    import time
    endpoint = "https://query.wikidata.org/sparql"
    q = """
    SELECT ?item ?label ?p31 ?p31Label ?p17 ?p17Label ?p131 ?p131Label
           ?p569 ?p569Label ?p577 ?p577Label WHERE {
      ?item rdfs:label ?label .
      FILTER(LANG(?label) = "id")
      ?item wdt:P31 ?p31 .
      { ?item wdt:P17 ?p17 } UNION { ?item wdt:P131 ?p131 } UNION { ?item wdt:P569 ?p569 } UNION { ?item wdt:P577 ?p577 }
      SERVICE wikibase:label { bd:serviceParam wikibase:language "id". }
    } LIMIT 2000
    """
    headers = {"Accept": "application/sparql-results+json", "User-Agent": "Jekoor/1.0"}
    n = 0
    offset = 0
    while n < (limit or 1000):
        # simple pagination via LIMIT/OFFSET; keep queries small
        q2 = q.replace("LIMIT 2000", f"LIMIT 500 OFFSET {offset}")
        rows = None
        last_exc = None
        # Wikidata Query Service occasionally returns 500/429 under load. Retry
        # briefly before treating this page as exhausted; spillover handles the
        # resulting quota shortfall.
        for attempt in range(3):
            try:
                r = requests.get(endpoint, params={"query": q2, "format": "json"}, headers=headers, timeout=60)
                r.raise_for_status()
                rows = r.json().get("results", {}).get("bindings", [])
                last_exc = None
                break
            except Exception as e:
                last_exc = e
                time.sleep(2 ** attempt)
        if rows is None:
            print("Wikidata query failed after retries:", last_exc, flush=True)
            break
        if not rows:
            break
        for row in rows:
            parts = _wikidata_parts(row)
            if len(parts) > 1:
                yield " ".join(parts) + "."
                n += 1
                if limit and n >= limit:
                    return
        offset += 500
        time.sleep(0.2)
