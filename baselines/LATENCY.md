# Latency harness

`latency_harness.py` times one check per row for each defense, on the same rows, and reports p50/p95 and cost per
1,000 checks. It follows the comparison rules in `docs/team-dependencies.md` (Latency).

```bash
# Colab T4: see notebooks/latency_t4.ipynb, which runs all of this
python latency_harness.py --input mcptox.csv --splits val --repeats 2 --defenses regex promptguard guard_v1 \
    --guard-run-dir <checkpoints>/qwen3-0.6b-content-v1 --gpu-hourly-usd <price you assume>
python latency_harness.py --input mcptox.csv --splits val --repeats 2 --defenses local_judge   # Ollama running, qwen3:8b pulled
python latency_harness.py --input mcptox.csv --splits val --repeats 2 --defenses api_judge     # separate run, needs ANTHROPIC_API_KEY
python latency_harness.py --summarize-only --out-dir results/latency \
    --results-dir results --write-latency-to results_t4        # same-GPU latency into copies of the results CSVs
python metrics.py --data mcptox.csv --results-dir results_t4 --out-dir results/tables_latency_t4 --splits val
python test_latency.py                                                  # no GPU, no network
```

`--splits val --repeats 2` times every validation row (266) twice: 532 checks per defense, the "same rows of the same split"
that `docs/team-dependencies.md` asks for, so the numbers can go into the results CSVs that `metrics.py` reads.

## What is measured

- **One check** = one call of the defense on one description, from the text to the verdict (`time.perf_counter`).
  Tokenization is included; for the local judge the HTTP call to Ollama is included (the baselines' `latency_s` was
  measured the same way).
- **Batch size 1**, one check at a time, defenses one after the other (nothing else uses the GPU).
- **Same rows for every defense**: the rows of `--splits` (default train and val; `--splits val` = every validation
  row), at most `--n` (default 500) of them in a seeded order, listed in `rows_used.csv`; `--repeats` passes over them.
  The test split is refused unless `--allow-test`. The `--warmup` (default 10) warm-up rows come from other non-test rows
  (train, when only val is timed) and are run but not counted.
- **Not in the per-check times**: loading the model (`load_s`) and the first call (`first_call_s`) are recorded apart.
- **Statistics**: mean, p50, p95, p99, max over rows that succeeded without a retry; also p50/p95 for descriptions under
  100, 100-299 and 300+ characters. Failed rows and retried rows are counted (`n_failed`, `n_retried`) but left out.

## Latency in the results CSVs (metrics.py)

`--results-dir results --write-latency-to results_t4` copies each `results/<defense>.csv` into `results_t4/` with
`latency_s` replaced by the harness's number for that row (median over passes; rows that failed or were retried are
left empty) and empty for rows that were not timed. Accuracy columns are untouched and the original folder is not
modified. Then `metrics.py --results-dir results_t4` builds its `latency.csv` from same-GPU numbers instead of mixing
the Mac run and the T4 run. For the guard, first create `results/<run name>.csv` with
`python -m guard.predict --run-dir <run> --split validation --results-csv results/<run name>.csv`.

## Cost per 1,000 checks

- **GPU defenses** (PromptGuard 2, guard v1, local judge): mean latency x 1000 / 3600 x the GPU-hour price you pass with
  `--gpu-hourly-usd`. It assumes a dedicated GPU used at batch size 1. No price is assumed by the code: choose one and
  state it in the report.
- **API judge**: measured input/output tokens per 1,000 checks x the prices you pass (`--api-in-usd-per-mtok`,
  `--api-out-usd-per-mtok`). Without prices only the tokens are reported.
- **Regex**: CPU only, shown as 0.

## The API judge is separate

Its time is network plus provider, so it is measured in its own run (and can be from another machine: copy its files
into the same folder and run `--summarize-only`). `--note` records where the calls were made from. Rows that needed a
retry are not part of the percentiles because the back-off sleep is not model latency.

## Limits to state in the report

- Guard v1 runs through `GuardScorer` as trained (4-bit). A merged fp16 model could be faster at batch size 1; that is
  not implemented.
- The local judge is measured through Ollama (HTTP, `think: false`, `num_predict: 200`, `num_ctx` from `LOCAL_NUM_CTX`),
  the same setting as the accuracy run.
- Only the content-only guard is timed: `mcptox.csv` has no request-call pairs for the intent-aware guard.
- This is per-check model time. The proxy's own overhead (stdio hop, cache) is not included; a cache hit costs no guard
  time.
- `server` and `tool_name` come from the csv; the prompt length therefore matches the guard's content-only format.
