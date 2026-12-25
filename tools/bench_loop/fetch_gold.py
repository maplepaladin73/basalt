#!/usr/bin/env python3
"""Fetch gold answers / tests for the benchmark sets into benchmarks/gold/*.jsonl."""
import json, urllib.request, urllib.error, time
from pathlib import Path
OUT = Path("/home/robert/loop-glimmer/benchmarks/gold"); OUT.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "looped-glimmer-bench-gold/1.0"}

def get(url, timeout=120):
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = int(e.headers.get("Retry-After") or 0) or (5 * (attempt + 1))
                print("  429 waiting", wait, flush=True); time.sleep(wait); continue
            raise
    raise RuntimeError("still 429 " + url)

def rows(dataset, config, split, page=100, max_rows=None):
    out, off = [], 0
    while True:
        j = get(f"https://datasets-server.huggingface.co/rows?dataset={dataset}&config={config}&split={split}&offset={off}&length={page}")
        rs = j.get("rows", [])
        if not rs: break
        out.extend(r["row"] for r in rs)
        off += len(rs)
        if len(rs) == page:
            print("  ", dataset, off, flush=True); time.sleep(1.2)
        if max_rows and off >= max_rows: break
        if len(rs) < page: break
    return out

def write(name, records):
    p = OUT / f"{name}.jsonl"
    with p.open("w") as f:
        for r in records: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(records), "->", p, flush=True)

if __name__ == "__main__":
    write("aime_2024", rows("Maxwell-Jia/AIME_2024", "default", "train"))
    write("aime_2025", rows("yentinglin/aime_2025", "default", "train"))
    write("gpqa_diamond", rows("hendrydong/gpqa_diamond", "default", "test", page=50))
    write("humanevalplus", rows("evalplus/humanevalplus", "default", "test", page=50))
    write("mbppplus", rows("evalplus/mbppplus", "default", "test", page=50))
    write("mmlu_pro", rows("TIGER-Lab/MMLU-Pro", "default", "test", page=100))
