#!/usr/bin/env python3
"""Fetch benchmark PROMPT sets (no solutions) for the looped-Glimmer dedup gate.

Writes one JSONL per set into OUT: {"prompt": ...} rows (plus the original fields,
renamed so that dedup.load_benchmark_dir indexes exactly one string per row).
Sources: HF datasets-server /rows API (public); LiveCodeBench test6.jsonl direct file.
"""
import json, sys, time, urllib.request, urllib.error
from pathlib import Path

OUT = Path("/home/robert/loop-glimmer/benchmarks")
OUT.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "looped-glimmer-benchmark-prompts/1.0"}

def get(url, timeout=60):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def fetch_rows(dataset, config, split, prompt_fn, page=100, max_rows=None):
    rows, off = [], 0
    while True:
        url = (f"https://datasets-server.huggingface.co/rows?dataset={dataset}"
               f"&config={config}&split={split}&offset={off}&length={page}")
        try:
            j = get(url)
        except urllib.error.HTTPError as e:
            print("  HTTPError", e, url); break
        rs = j.get("rows", [])
        if not rs: break
        for r in rs:
            t = prompt_fn(r.get("row", {}))
            if t and t.strip(): rows.append(t.strip())
        off += len(rs)
        if max_rows and off >= max_rows: break
        if len(rs) < page: break
    return rows

def write(name, prompts):
    p = OUT / f"{name}.jsonl"
    with p.open("w") as f:
        for t in prompts:
            f.write(json.dumps({"prompt": t}, ensure_ascii=False) + "\n")
    print(f"{name}: {len(prompts)} rows -> {p}")

# 1-2 AIME
write("aime_2024", fetch_rows("Maxwell-Jia/AIME_2024", "default", "train", lambda r: r.get("Problem")))
write("aime_2025", fetch_rows("yentinglin/aime_2025", "default", "train", lambda r: r.get("problem")))

# 3 GPQA Diamond (public mirror hendrydong/gpqa_diamond; Idavidrein/gpqa is gated)
write("gpqa_diamond", fetch_rows("hendrydong/gpqa_diamond", "default", "test", lambda r: r.get("problem")))

# 4 MMLU-Pro: question + options
def mmlu_pro(r):
    q = r.get("question") or ""
    opts = r.get("options") or []
    if opts:
        q = q + "\n" + "\n".join(f"{chr(65+i)}. {o}" for i, o in enumerate(opts))
    return q
write("mmlu_pro", fetch_rows("TIGER-Lab/MMLU-Pro", "default", "test", mmlu_pro, page=100))

# 5 LiveCodeBench v6: test6.jsonl (direct file; large, stream-extract question_content)
def lcb():
    url = "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test6.jsonl"
    out = []
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=300) as r:
        for line in r:
            line = line.strip()
            if not line: continue
            try: row = json.loads(line)
            except Exception: continue
            q = (row.get("question_content") or "").strip()
            title = (row.get("question_title") or "").strip()
            if title: q = title + "\n" + q
            if q: out.append(q)
    return out
write("livecodebench_v6", lcb())

# 6-7 HumanEval+ / MBPP+
write("humanevalplus", fetch_rows("evalplus/humanevalplus", "default", "test", lambda r: r.get("prompt")))
write("mbppplus", fetch_rows("evalplus/mbppplus", "default", "test", lambda r: r.get("prompt")))

print("done")
