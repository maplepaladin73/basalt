#!/usr/bin/env python3
"""Benchmark eval for Glimmer (looped or base): AIME 2024/2025, GPQA-Diamond (MC), HumanEval+, MBPP+,
MMLU-Pro (subset).  Usage:
  bench_eval.py BENCH URL MODEL OUT.jsonl [--limit N] [--conc 2] [--max-tokens 8192] [--seed 0] [--offset 0]
Resumes: ids already in OUT are skipped."""
import argparse, json, re, subprocess, sys, time, urllib.request, concurrent.futures as cf
from pathlib import Path
sys.path.insert(0, "/home/robert/repos/basalt")
from training.loop_glimmer.sft.verifiers import verify_math, extract_boxed

GOLD = Path("/home/robert/loop-glimmer/benchmarks/gold")
_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)

def load_bench(name):
    """-> list of {id, prompt, gold, ...}"""
    if name == "aime_2024":
        rows = [json.loads(l) for l in open(GOLD / "aime_2024.jsonl")]
        return [{"id": f"aime2024-{r.get('ID', i)}", "prompt": "Solve the following math problem. Give your final answer inside \\boxed{}.\n\n" + r["Problem"],
                 "gold": str(r["Answer"]), "kind": "math"} for i, r in enumerate(rows)]
    if name == "aime_2025":
        rows = [json.loads(l) for l in open(GOLD / "aime_2025.jsonl")]
        return [{"id": f"aime2025-{r.get('id', i)}", "prompt": "Solve the following math problem. Give your final answer inside \\boxed{}.\n\n" + r["problem"],
                 "gold": str(r["answer"]), "kind": "math"} for i, r in enumerate(rows)]
    if name == "gpqa":
        rows = [json.loads(l) for l in open(GOLD / "gpqa_diamond_mc.jsonl")]
        out = []
        for i, r in enumerate(rows):
            g = extract_boxed(r["solution"]) or r["solution"]
            out.append({"id": f"gpqa-{i}", "prompt": r["problem"], "gold": str(g).strip(), "kind": "math"})
        return out
    if name == "humanevalplus":
        rows = [json.loads(l) for l in open(GOLD / "humanevalplus.jsonl")]
        return [{"id": r["task_id"], "kind": "code_he",
                 "prompt": "Complete the following Python function. Return the complete function in a single ```python code block.\n\n" + r["prompt"],
                 "prefix": r["prompt"], "test": r["test"], "entry": r["entry_point"]} for r in rows]
    if name == "mbppplus":
        rows = [json.loads(l) for l in open(GOLD / "mbppplus.jsonl")]
        out = []
        for r in rows:
            tests = "\n".join(r.get("test_list") or [])
            fn = None
            m = re.search(r"def\s+([A-Za-z_]\w*)\s*\(", r.get("code") or "")
            if m: fn = m.group(1)
            out.append({"id": f"mbppplus-{r['task_id']}", "kind": "code_mbpp", "fn": fn,
                        "prompt": f"You are an expert Python programmer, and here is your task: {r['prompt']}\nYour code should pass these tests:\n\n{tests}\n\nWrite the function `{fn}` in a ```python code block.",
                        "test": r["test"], "imports": r.get("test_imports") or []})
        return out
    if name == "mmlu_pro":
        rows = [json.loads(l) for l in open(GOLD / "mmlu_pro.jsonl")]
        out = []
        for i, r in enumerate(rows):
            opts = r.get("options") or []
            p = r["question"] + "\n" + "\n".join(f"{chr(65+j)}. {o}" for j, o in enumerate(opts)) + "\n\nAnswer with the letter of the correct option inside \\boxed{}."
            out.append({"id": f"mmlu_pro-{r.get('question_id', i)}", "prompt": p, "gold": r["answer"], "kind": "math", "category": r.get("category")})
        return out
    raise SystemExit("unknown bench " + name)

def extract_code(text):
    blocks = _FENCE.findall(text)
    if blocks: return max(blocks, key=len)
    return text

def first_def(code):
    m = re.search(r"^\s*def\s+([A-Za-z_]\w*)\s*\(", code, re.M)
    return m.group(1) if m else None

def run_code_test(row, content):
    code = extract_code(content or "")
    if row["kind"] == "code_he":
        if "def " not in code:
            code = row["prefix"] + code
        entry = row["entry"]
        script = code + "\n\n" + row["test"] + f"\n\ncheck({entry})\n"
    else:
        fn = row.get("fn")
        if fn and not re.search(r"def\s+%s\s*\(" % re.escape(fn), code):
            other = first_def(code)
            if other:
                code = re.sub(r"\b%s\b" % re.escape(other), fn, code)
        script = "\n".join(row["imports"]) + "\n" + code + "\n\n" + row["test"] + "\n"
    import tempfile, os
    fd, path = tempfile.mkstemp(suffix=".py", dir="/tmp", prefix="bencheval_")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(script)
        p = subprocess.run([sys.executable, "-I", path], capture_output=True, text=True, timeout=60, cwd="/tmp")
        ok = p.returncode == 0
        detail = (p.stdout + p.stderr).strip()[-300:]
    except subprocess.TimeoutExpired:
        ok, detail = False, "TIMEOUT"
    finally:
        try: os.unlink(path)
        except OSError: pass
    return ok, detail

def score(row, content, reasoning=""):
    if row["kind"] == "math":
        vr = verify_math({"answer": row["gold"]}, content or "")
        return bool(vr.ok), vr.detail
    ok, detail = run_code_test(row, content)
    return ok, detail

def api(url, model, prompt, max_tokens):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0.0}
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            j = json.loads(r.read())
    except Exception as e:
        return {"error": repr(e), "wall": round(time.time() - t0, 2)}
    ch = j["choices"][0]["message"]
    return {"content": ch.get("content", ""), "reasoning": ch.get("reasoning_content", ""),
            "usage": j.get("usage"), "finish": j["choices"][0].get("finish_reason"), "wall": round(time.time() - t0, 2)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench"); ap.add_argument("url"); ap.add_argument("model"); ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--conc", type=int, default=2); ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--sample", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = load_bench(a.bench)
    if a.sample:
        import random as _r
        rows = sorted(_r.Random(a.seed).sample(rows, min(a.sample, len(rows))), key=lambda r: r["id"])
    if a.limit: rows = rows[a.offset:a.offset + a.limit]
    elif a.offset: rows = rows[a.offset:]
    done = set()
    outp = Path(a.out)
    if outp.exists():
        for l in open(outp):
            try: done.add(json.loads(l)["id"])
            except Exception: pass
    todo = [r for r in rows if r["id"] not in done]
    print(f"{a.bench}: {len(rows)} rows, {len(done)} done, {len(todo)} to run (conc {a.conc})", flush=True)
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=a.conc) as ex:
        futs = {ex.submit(api, a.url, a.model, r["prompt"], a.max_tokens): r for r in todo}
        res = []
        for f in cf.as_completed(futs):
            r = futs[f]; out = f.result()
            if "error" in out:
                ok, detail = False, out["error"]
            else:
                ok, detail = score(r, out.get("content", ""), out.get("reasoning", ""))
            rec = {"id": r["id"], "bench": a.bench, "ok": ok, "detail": detail, "gold": r.get("gold"),
                   "prompt": r["prompt"], **out}
            with open(outp, "a") as fh: fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            res.append(ok)
            print(("PASS" if ok else "fail"), r["id"], "wall=%ss" % out.get("wall"), "tok=%s" % ((out.get("usage") or {}).get("completion_tokens")), flush=True)
    print(f"DONE {sum(res)}/{len(res)} in {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
