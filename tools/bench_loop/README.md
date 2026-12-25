# Loop benchmark harness (frozen runs)

Purpose: score a served Glimmer pack (looped adapter or base) on fixed public benchmarks and keep every
artifact needed to reproduce and compare runs.

## Datasets (gold answers + tests)

Prompt-only copies live in `benchmarks/*.jsonl` (legacy). The scored copies include gold answers/tests and are
written by `fetch_gold.py` into `benchmarks/gold/`:

| bench | HF source | fields used | scoring |
|---|---|---|---|
| aime_2024 | Maxwell-Jia/AIME_2024 (train) | Problem, Answer | exact integer via `verify_math` |
| aime_2025 | yentinglin/aime_2025 (train) | problem, answer | exact integer via `verify_math` |
| gpqa | hendrydong/gpqa_diamond_mc (test) | problem (with options + `\boxed{}` instruction), solution `\boxed{D}` | letter via `verify_math` |
| humanevalplus | evalplus/humanevalplus (test) | prompt, test, entry_point | execute evalplus tests (`check(entry)`) in a temp-file subprocess, 60 s |
| mbppplus | evalplus/mbppplus (test) | prompt, test, test_list, code (fn name) | execute tests against generated function; rename single def to expected name if needed |
| mmlu_pro | TIGER-Lab/MMLU-Pro (test) | question, options, answer | letter via `verify_math`; `--sample N --seed S` for subsets |

Note `gpqa_diamond.jsonl` (free-form solutions) is fetched but unused; the MC mirror is the scored one.

## Run

```
python3 bench_eval.py BENCH URL MODEL OUT.jsonl [--limit N] [--offset N] [--sample N --seed 0]
                        [--conc 2] [--max-tokens 8192]
```

- `BENCH_GOLD` env overrides the gold dir (default `/home/robert/loop-glimmer/benchmarks/gold`).
- Resumable: ids already present in `OUT.jsonl` are skipped, so re-running after a crash continues.
- Greedy (`temperature: 0`), no system prompt, one user message. `max_tokens` as given; prompt text per bench is
  built in `load_bench()` and is frozen — do not edit it between comparison runs.
- Code benches: the test script is written to a temp file, not passed via `-c` (77 KB test files exceed ARG_MAX
  and raise `OSError: [Errno 7]`, which silently zeroed early HumanEval+/MBPP+ runs).
- Each record stores: id, bench, ok, detail (candidate vs expected / test stderr tail), gold, prompt, content,
  reasoning, usage, finish, wall.

## Summarize

```
python3 summarize.py DIR     # writes DIR/summary.json + DIR/summary.md
```

Groups records by their `bench` field and reports n, pass, acc, median tokens, median wall, truncated count,
error count.

## Run manifest (what a reported number must ship with)

A results directory is reproducible only with all of:

1. **Data**: the raw `bench_*.jsonl` for every bench (per-item verdicts), plus `summary.json`/`summary.md`.
2. **SHA256SUMS.txt**: hashes of data files and of the gold datasets used.
3. **Harness copy**: `bench_eval.py`, `summarize.py`, `fetch_gold.py`, run scripts, and the serve config.
4. **Engine + pack**: the `basalt` binary (`basalt --version`, commit), the `.basalt` pack file name + SHA-256,
   the adapter file (`ckpt_N.safetensors`) + SHA-256, and the loop config (`core_start/core_end`, passes, mixer
   layers) — read from the serve config / checkpoint sidecar.
5. **Serving settings**: `max-context`, `max-running`, `kv`, `kv-pool`, `spec`, `vram-reserve-mib`, port.
6. **Environment**: GPU, driver, date, concurrency used.

Reference run: `/home/robert/loop-glimmer/eval/results/2026-12-25-ckpt900-T2/` (looped ckpt_900, T=2, conc 2).

## Known limits

- MMLU-Pro full set is 12,032 items; the reference run used a 1,000-item sample (`--sample 1000 --seed 0`).
- LiveCodeBench v6 is not scored: the local copy is prompt-only; private tests need the LCB harness/decryption.
- GPQA headline should state "MC 4-option, 198 items" — not comparable to free-form GPQA numbers.
- Benchmarks are prompt-frozen, so prompt edits invalidate comparisons with prior runs.
