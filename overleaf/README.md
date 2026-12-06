# overleaf/: the final report in LaTeX

`main.tex` puts together one file per section from `sections/`. Text still to be written
shows up in red as `[To write: ...]`, and the comment at the top of each section file says
who writes it (see [report/README.md](../report/README.md)).

| Section | File | Status |
|---|---|---|
| Method | `sections/method.tex` | drafted |
| Results (accuracy) | `sections/results.tex` | drafted; latency subsection to write |
| Ablations | `sections/ablations.tex` | drafted |
| Discussion (hypothesis, limitations) | `sections/discussion.tex` | to write; notes in comments |
| Introduction, related work, dataset, evaluation setup, error analysis, proxy, conclusion | `sections/*.tex` | to write |

## Open it in Overleaf

Zip this folder, then in Overleaf choose **New Project → Upload Project** and pick the zip.
The project compiles with pdfLaTeX and BibTeX (Overleaf's defaults).

## Tables

Everything in `tables/` is generated from the run outputs by `scripts/report_tables.py`, so
please don't edit those files by hand. Each file is a bare `tabular`. Captions and labels
live in the section files, so you can edit them freely. To rebuild the tables:

```bash
mkdir modal-outputs
python -m modal volume get toolwarden-outputs results ./modal-outputs
python -m data.build_guard_data --processed-dir data/processed --out-dir <data> \
    --extra data/eval/stealthy_eval.jsonl --extra-pairs data/eval/stealthy_eval.jsonl
python scripts/report_tables.py --results modal-outputs/results --out overleaf/tables \
    --descriptions <data>/guard_descriptions.jsonl --pairs <data>/guard_pairs.jsonl
```

Then upload the changed files in `tables/` to Overleaf.

| Table | Used in |
|---|---|
| `settings`, `splits` | Method |
| `test_content`, `test_mcnemar`, `test_attack_type`, `test_stealthy`, `test_intent` | Results |
| `val_seeds`, `ablation_threshold`, `ablation_length` | Ablations |
| `test_length_bins` | Appendix |
