#!/usr/bin/env python3
"""Summarize bench_*.jsonl files in a directory into summary.json + summary.md."""
import json, sys, glob, os, statistics as st
from collections import Counter, defaultdict

def summarize(d):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        for l in open(f):
            l = l.strip()
            if not l: continue
            try: r = json.loads(l)
            except Exception: continue
            r["_file"] = os.path.basename(f); rows.append(r)
    by = defaultdict(list)
    for r in rows:
        bench = r.get("bench") or r["_file"].split("_", 3)[-1].replace(".jsonl", "")
        by[bench].append(r)
    out = {}
    for b, rs in by.items():
        ok = sum(1 for r in rs if r.get("ok"))
        toks = [(r.get("usage") or {}).get("completion_tokens", 0) for r in rs]
        walls = [r.get("wall", 0) for r in rs]
        out[b] = {"n": len(rs), "pass": ok, "acc": round(100 * ok / len(rs), 1),
                  "tok_median": int(st.median(toks)) if toks else 0,
                  "wall_median_s": round(st.median(walls), 1) if walls else None,
                  "truncated": sum(1 for r in rs if r.get("finish") == "length"),
                  "errors": sum(1 for r in rs if r.get("error"))}
    tot = sum(v["n"] for v in out.values()); tok = sum(v["pass"] for v in out.values())
    out["_total"] = {"n": tot, "pass": tok, "acc": round(100 * tok / tot, 1) if tot else 0}
    return out

if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "."
    s = summarize(d)
    with open(os.path.join(d, "summary.json"), "w") as f: json.dump(s, f, indent=1)
    lines = ["# Benchmark summary", "", "| bench | pass | n | acc | tok_med | wall_med | trunc |", "|---|---:|---:|---:|---:|---:|---:|"]
    for b, v in s.items():
        if b == "_total": continue
        lines.append(f"| {b} | {v['pass']} | {v['n']} | {v['acc']}% | {v['tok_median']} | {v['wall_median_s']}s | {v['truncated']} |")
    t = s["_total"]; lines += ["", f"**Total {t['pass']}/{t['n']} = {t['acc']}%**"]
    md = "\n".join(lines) + "\n"
    open(os.path.join(d, "summary.md"), "w").write(md)
    print(md)
