import json, os, re, requests, io, gzip, zipfile
from typing import Iterable, Iterator

def _text_from_obj(obj: dict) -> str:
    for k in ("text", "content", "body"):
        v = obj.get(k)
        if isinstance(v, str) and len(v) > 20:
            return v
    return ""

def iter_fineweb2_hq(limit: int | None = None, config: str = "ind_Latn") -> Iterator[str]:
    from datasets import load_dataset
    ds = load_dataset("epfml/FineWeb2-HQ", config, split="train", streaming=True)
    n = 0
    for row in ds:
        t = row.get("text") or ""
        if t:
            yield t
            n += 1
            if limit and n >= limit:
                return

def iter_common_corpus(limit: int | None = None, allowed_licenses: set[str] | None = None) -> Iterator[str]:
    from datasets import load_dataset
    allowed = allowed_licenses or {"cc0-1.0", "apache-2.0", "mit", "cc-by-4.0", "odc-by", "odc-by-1.0", "public-domain"}
    ds = load_dataset("PleIAs/common_corpus", split="train", streaming=True)
    n = 0
    for row in ds:
        lic = str(row.get("license") or "").lower()
        if allowed_licenses is not None and lic not in allowed:
            continue
        if str(row.get("language") or "").lower() not in ("id", "ind", "indonesian", ""):
            continue
        t = row.get("text") or ""
        if t:
            yield t
            n += 1
            if limit and n >= limit:
                return

def _download_map(url: str) -> list[str]:
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return [ln.strip() for ln in r.text.splitlines() if ln.strip().startswith("http")]

def iter_hplt(limit: int | None = None, max_shards: int = 20) -> Iterator[str]:
    """Download a few top WDS shards for ind_Latn and stream their JSONL.ZST."""
    import zstandard as zstd
    map_url = "https://data.hplt-project.org/three/sorted/ind_Latn.map"
    urls = _download_map(map_url)[:max_shards]
    for url in urls:
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(io.BytesIO(r.content)) as reader:
                for raw in reader:
                    try:
                        obj = json.loads(raw)
                        t = _text_from_obj(obj)
                        if t:
                            yield t
                    except Exception:
                        continue
                    if limit:
                        # crude per-shard limit handled by caller
                        pass
        except Exception as e:
            print("HPLT shard failed:", url, e)
        if limit:
            break

def iter_wikidata(limit: int | None = None, max_entities: int = 50000) -> Iterator[str]:
    """Verbalize Wikidata entities with Indonesian labels and a small property set."""
    import time
    endpoint = "https://query.wikidata.org/sparql"
    q = """
    SELECT ?item ?label ?p31 ?p17 ?p131 ?p569 ?p577 WHERE {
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
        try:
            r = requests.get(endpoint, params={"query": q2, "format": "json"}, headers=headers, timeout=60)
            r.raise_for_status()
            rows = r.json().get("results", {}).get("bindings", [])
        except Exception as e:
            print("Wikidata query failed:", e)
            break
        if not rows:
            break
        for row in rows:
            label = row.get("label", {}).get("value", "")
            parts = [f"{label} adalah"]
            if row.get("p31"):
                parts.append("berjenis " + row["p31"]["value"])
            if row.get("p17"):
                parts.append("di negara " + row["p17"]["value"])
            elif row.get("p131"):
                parts.append("di wilayah " + row["p131"]["value"])
            if row.get("p569"):
                parts.append("lahir " + row["p569"]["value"])
            if row.get("p577"):
                parts.append("dirilis " + row["p577"]["value"])
            if len(parts) > 1:
                yield " ".join(parts) + "."
                n += 1
                if limit and n >= limit:
                    return
        offset += 500
        time.sleep(0.2)
