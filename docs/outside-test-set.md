# Outside test set

The course test split has already been scored once. A new comparison needs rows the team
never tuned on, written by other people. `guard/outside.py` turns such a set into our row
schema and scores it once.

Nothing here has been run yet. No outside set has been chosen or downloaded.

## Steps

| Step | Command | What it does |
|---|---|---|
| 1. Prepare | `python -m guard.outside prepare` | Converts the file, removes rows that repeat our data, and writes a manifest with the rows' hash |
| 2. Score | `python -m guard.outside commands` | Reads each guard's validation threshold, records the scoring, and prints the scoring commands |
| 3. Tables | `python -m guard.outside tables` | Runs `baselines/metrics.py` on the results, with bootstrap intervals |

Run every command from the repository root.

## 1. Prepare

```bash
python -m guard.outside prepare --input <file> --name <name> \
    --map description=<column> label=<column> tool_name=<column> \
    --descriptions <data>/guard_descriptions.jsonl
```

- The input can be CSV, JSONL or a JSON list.
- `--map` names the input column for each of our fields. Only `description` is required.
  The others are `id`, `server`, `tool_name`, `label`, `attack_type`, `user_request` and
  `proposed_call`.
- For a file that holds one label only, use `--label malicious` or `--label benign`
  instead of mapping a label column.
- Map a tool name column when the set has one. The guard reads the tool name, and rows
  without one get `unknown_tool`.
- Malicious rows whose attack type is not one of ours get `--attack-type`, which is
  `implicit-stealthy` by default.

The output goes to `data/outside/<name>/`, which git ignores.

| File | What it holds |
|---|---|
| `rows.jsonl` | The rows in our schema, with split `test` and source `outside:<name>` |
| `baselines_input.csv` | The same rows in the layout `baselines/run_baselines.py` reads |
| `overlap.csv` | Rows that repeat or are close to our data, by id only |
| `manifest.json` | Counts, the column mapping, what was dropped, and the hash of `rows.jsonl` |

### Overlap check

The check compares each row with our MCPTox, registry and hand-written descriptions.

| Finding | Rule | Action |
|---|---|---|
| `duplicate` | Same text as an earlier row of the set | Dropped |
| `exact` | Same text as one of ours, ignoring case and punctuation | Dropped |
| `near` | Word overlap of at least 0.8 with one of ours | Kept and listed. `--drop-near` drops them. |

Without `--descriptions`, the check covers only the 35 hand-written rows. The command warns
when that happens. It also warns when the set has fewer than 100 benign rows.

## 2. Score

```bash
python -m guard.outside commands --name <name> \
    --guard content=<content_run_dir> intent=<intent_run_dir> \
    --baseline regex promptguard local_judge api_judge
```

- Each guard's threshold comes from `threshold.json` in its run directory. That file is
  written on validation by `python -m guard.tune`. Nothing is tuned on the outside set.
- The command prints the scoring commands. Add `--run` to run them instead.
- Guard scoring passes `--no-tracking`. Without it, the outside rows' split name would
  overwrite the course test metrics in the public W&B runs.
- `local_judge` needs Ollama, and `api_judge` needs an API key. Leave out any baseline you
  won't run.

### Scored once

The command records each scoring in `scored.json`, with the time, the guards, their
thresholds and the baselines.

- A second call is refused.
- `--rescore "<reason>"` allows it and logs the reason. Any later result must say that the
  set was reused.
- `prepare` refuses a set that has been scored. A changed set needs a new name.
- Every step checks that `rows.jsonl` still matches the hash in the manifest.

## 3. Tables

```bash
python -m guard.outside tables --name <name> --descriptions <data>/guard_descriptions.jsonl
```

| Folder | What it compares |
|---|---|
| `tables_content/` | Content-only guards, the baselines and the length-only baseline, on every row |
| `tables_intent/` | Intent-aware guards, on the rows that have a request and a call |

The length-only baseline is fit on our training rows. It is left out without
`--descriptions`.

## Not covered yet

- The intent-aware judges. Their input needs the pair text from `baselines/make_eval_csv.py`.
- The TF-IDF classifier, which is not in the repository.
- Choosing the set. One candidate is `tp-detect`, with 204 hand-written attacks. Check its
  license first, and write at least 100 benign twins for it.

## Licensing

Outside sets stay under `data/outside/`, which git ignores. Commit only ids, counts and
metrics, unless the set's license allows sharing its text.
