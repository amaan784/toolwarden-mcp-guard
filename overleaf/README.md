# overleaf/: the final report in LaTeX

`main.tex` is the whole report in one file, in the IEEE conference template
(`IEEEtran`, two columns). It has its own bibliography and draws its figures with TikZ and
pgfplots, so it needs no other file.

## Build it

- **Overleaf**: upload `main.tex` to a project and press Recompile. The default
  pdfLaTeX compiler works.
- **Locally**: `latexmk -pdf main.tex` with TeX Live or MiKTeX.

## Where the numbers come from

`tables/` holds the full result tables, generated from the run outputs. The tables in
`main.tex` are shorter versions of these, so check them against `tables/` after a change.
To rebuild:

```bash
mkdir modal-outputs
python -m modal volume get toolwarden-outputs results ./modal-outputs
python -m data.build_guard_data --processed-dir data/processed --out-dir <data> \
    --extra data/eval/stealthy_eval.jsonl --extra-pairs data/eval/stealthy_eval.jsonl
python scripts/report_tables.py --results modal-outputs/results --out overleaf/tables \
    --descriptions <data>/guard_descriptions.jsonl --pairs <data>/guard_pairs.jsonl
```

Latency numbers are in [`baselines/results/latency/`](../baselines/results/latency/), and
the demo counts in [`proxy/demo/results_example/`](../proxy/demo/results_example/).
