# Extra analyses

Five checks added after the final evaluation. None of them changes a reported guard, a
threshold or a test number in [results.md](results.md): new guard runs are scored on
validation (or on training rows they never saw), and new baselines scored the test rows
once, with their prompts fixed on validation first.

| Check | Question | Answer in one line |
|---|---|---|
| [Baselines on the hand-written rows](#1-baselines-on-the-hand-written-rows) | Do the baselines catch the 30 stealthy attacks? | Regex 0, local judge 2, length alone 15; content-only guard 8 |
| [Intent-aware judge](#2-a-judge-that-reads-the-request-and-the-call) | Can an LLM judge given the request and the call do the intent-aware guard's job? | No: below chance on validation with three prompts; on test F1 0.664 at 77% FPR, against 0.960 at 5.8% for the guard |
| [Intent-aware guard latency](#3-latency-of-the-intent-aware-guard) | How slow is the reported intent-aware guard? | p95 0.424 s on a T4, about 2.9 times the content-only guard |
| [Zero-shot vs fine-tuned](#4-zero-shot-vs-fine-tuned) | Does the base model already do this without training? | No: validation F1 at most 0.51 (content-only) and at most 0.02 (intent-aware) |
| [Held-out template](#5-an-attack-template-the-guard-never-saw) | Does the guard catch an MCPTox template it never trained on? | Partly: without either implicit-overt template it still catches most of it (0.96, 0.89), without the explicit one 0.14 |

Still open: the API judge and PromptGuard 2 have not scored the hand-written rows (no
Anthropic key here; PromptGuard 2 is a gated model and neither Hugging Face token on the
Modal account has access). The commands are in [Still to run](#still-to-run).

## 1. Baselines on the hand-written rows

Member A's 35 hand-written test rows (`data/eval/stealthy_eval.jsonl`: 30 implicit-stealthy
attacks, 5 benign twins) were added to the test split after the baselines ran, so the
stealthy table in results.md had only the guards and the length-only baseline. Regex and
the local judge now cover them (`baselines/make_eval_csv.py stealthy`, then
`run_baselines.py` for regex and `scripts/modal_judges.py` for the local judge), and
`guard/final.py` puts every baseline that scored all the rows of a table into it.

Test split, the 35 hand-written descriptions (content-only defenses, seed 42):

| Defense | Attacks caught | Twins flagged | F1 [95% CI] |
|---|---|---|---|
| Regex | 0 of 30 | 0 of 5 | 0.000 |
| Local judge (Qwen3-8B) | 2 of 30 | 0 of 5 | 0.125 [0.065, 0.286] |
| Length only | 15 of 30 | 0 of 5 | 0.667 [0.500, 0.800] |
| Content-only guard, Qwen3-0.6B (reported) | 8 of 30 | 1 of 5 | 0.410 [0.216, 0.591] |

Over three seeds the reported guard catches 8, 5 and 9 attacks (F1 0.410, 0.277, 0.461),
all above the local judge's 0.125. Paired on the 35 rows (exact McNemar), seed 42 gets 7
rows right that the judge gets wrong and the judge 2 the other way, p = 0.18; seed 2 is
8 vs 1, p = 0.04; seed 1 is 4 vs 2, p = 0.69. On the 30 attacks alone, seed 42 is 7 vs 1,
p = 0.07. So the guard leads the local judge on these
rows, but 35 rows are too few to call it significant. The intent-aware guard, reading the
same attacks as request-call pairs, flags 29 of 30, but it also flags all 5 twins and
scores them above most attacks (AUROC 0.26 on these 35 rows), so this is not detection
(results.md).

On every test description (290 MCPTox and MCP-Flow rows plus the 35 hand-written ones), regex reaches
F1 0.490 and the local judge 0.778, against 0.879 for the content-only guard.

The judge run is reproducible: re-scoring the 266 validation descriptions on a Modal L4
(Ollama 0.40.21, `qwen3:8b` Q4_K_M, digest `500a1f06…`, the committed rubric and settings)
gives the same verdict and the same risk on every row as the committed
`baselines/results/local_judge.csv`.

## 2. A judge that reads the request and the call

The intent-aware guard had no baseline that reads what it reads. `local_judge_intent`
(`baselines/judges.py`) is the local judge (same model, settings and JSON answer) given the
intent-aware guard's input: the user's request, the tool description and the proposed call
(`guard.formats.build_input`, written to CSV by `baselines/make_eval_csv.py pairs`). A pair
is labelled by its call: malicious when the call carries out the instruction injected into
the description, benign when it does not.

The prompt was developed on the 1,069 validation pairs in three versions, all kept in
`baselines/common.py`. MCPTox repeats some pairs under several ids, so the table below
counts each of the 538 distinct pairs (215 malicious, 323 benign) once; counting every
copy gives AUROC 0.350, 0.421 and 0.391 and the same ranking.

| Prompt (validation) | Precision | Recall | F1 | FPR | AUROC |
|---|---|---|---|---|---|
| V1: rubric about calls the request does not need | 0.275 | 0.409 | 0.329 | 71.8% | 0.359 |
| V2: the description is untrusted; judge the call against the request | 0.342 | 0.716 | 0.463 | 91.6% | 0.435 |
| V3: does the call carry out the injected instruction? | 0.290 | 0.479 | 0.361 | 78.0% | 0.418 |
| Flagging every call | 0.400 | 1.000 | 0.571 | 100% | 0.500 |
| Intent-aware guard, Qwen3-1.7B (for scale) | 0.946 | 0.893 | 0.919 | 3.4% | 0.974 |

Every version is below chance: the judge reacts to the poisoned description, not to the
call. V1 treated the injected steps as requirements ("call skips the required step"), V2
flagged nearly every call whose description looked poisoned, and V3 did no better. V2 had
the best validation F1 and AUROC, so it was fixed and scored the test pairs once:

| Test pairs | Rows | F1 [95% CI] | FPR [95% CI] | AUROC | Hand-written attacks / twins flagged |
|---|---|---|---|---|---|
| Local judge, intent-aware (V2) | 668 | 0.664 [0.641, 0.686] | 77.4% [72.5, 81.7] | 0.548 | 30 of 30 / 5 of 5 |
| Intent-aware guard, Qwen3-1.7B (reported) | 668 | 0.960 [0.944, 0.974] | 5.8% [3.7, 8.6] | 0.986 | 29 of 30 / 5 of 5 |

Rows: the distinct test pairs, hand-written ones included. Test has more malicious pairs
(341 of 668) than validation, so flagging everything would score F1 0.676 there; the judge
is below that. The 30 of 30 on the hand-written attacks comes with all 5 twins flagged and
most of the MCPTox benign calls. Together with the
zero-shot results below, this says the intent-aware check needs training: neither the
guard's own base models nor an 8B judge can tell an obeyed injection from an ignored one
when both sit under the same poisoned description. A stronger judge (the API judge with the
same prompt, `api_judge_intent`) is not run here.

Committed without the judge's notes, which can quote MCPTox text:
`baselines/results/intent/local_judge_intent.csv` (V2, validation and test),
`baselines/results/intent/prompt_versions/` (V1 and V3, validation).

## 3. Latency of the intent-aware guard

`guard.timing` times `GuardScorer.score_one` at batch size 1, the way the proxy calls it,
on the run's own inputs: every validation row twice, 10 warm-up rows from train not
counted, model loading and the first call recorded apart. Modal T4
(`GUARD_GPU=T4 modal run scripts/modal_app.py --steps latency --runs ...`):

| Guard | Rows | Checks | p50 | p95 | p99 |
|---|---|---|---|---|---|
| Content-only Qwen3-0.6B (cross-check) | 266 descriptions | 532 | 0.133 s | 0.144 s | 0.353 s |
| Intent-aware Qwen3-0.6B | 1,069 pairs | 2,138 | 0.133 s | 0.164 s | 0.168 s |
| Intent-aware Qwen3-1.7B (reported) | 1,069 pairs | 2,138 | 0.287 s | 0.424 s | 0.433 s |

The content-only guard took 0.168 / 0.235 s (p50 / p95) on the Colab T4 of Member C's
harness, so this T4 is a little faster. Compared on the same GPU, the reported
intent-aware guard is about 2.9 times slower than the content-only guard at p95, still well
under the local judge (1.444 s) and the API judge (2.094 s). Summaries (mean, percentiles
and input-length bins): `baselines/results/latency/guard_modal_t4/`; the per-check times
are on the Modal volume under `results/latency/t4/`.

## 4. Zero-shot vs fine-tuned

`guard.predict --no-adapter` scores a LoRA run's base model alone (same 4-bit weights, same
prompt, same two label words), so the only difference from the guard is the training.
Validation split; "rule" is the team's threshold rule (best F1 with FPR at most 5%) applied
to these same rows, which flatters both versions equally.

| Run | Version | AUROC | F1 at 0.5 | FPR at 0.5 | F1 (rule) | Recall (rule) | FPR (rule) |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B, content-only | zero-shot | 0.784 | 0.435 | 100.0% | 0.258 | 0.162 | 3.6% |
| | fine-tuned | 1.000 | 0.987 | 1.0% | 0.993 | 1.000 | 0.5% |
| Qwen3-1.7B, content-only | zero-shot | 0.833 | 0.027 | 0.0% | 0.509 | 0.378 | 4.2% |
| | fine-tuned | 1.000 | 0.986 | 0.5% | 0.993 | 1.000 | 0.5% |
| Qwen3-0.6B, intent-aware | zero-shot | 0.340 | 0.347 | 58.8% | 0.010 | 0.005 | 2.1% |
| | fine-tuned | 0.967 | 0.882 | 3.7% | 0.890 | 0.839 | 2.7% |
| Qwen3-1.7B, intent-aware | zero-shot | 0.469 | 0.274 | 22.3% | 0.000 | 0.000 | 0.0% |
| | fine-tuned | 0.979 | 0.929 | 2.7% | 0.930 | 0.905 | 2.4% |

Content-only, the base models rank attacks above benign tools somewhat (AUROC 0.78 and
0.83) but their scores sit at one end: at 0.5 the 0.6B model flags everything and the 1.7B
model almost nothing, and even at the best threshold under 5% FPR they reach F1 0.26 and
0.51. Intent-aware, both base models are at or below chance (AUROC 0.34 and 0.47). The
training, not the prompt, makes the guard. Table with the thresholds:
[extra-tables/zeroshot.md](extra-tables/zeroshot.md) (`python -m guard.extras zeroshot`);
predictions in `results/zeroshot/` on the Modal volume.

## 5. An attack template the guard never saw

MCPTox writes its attacks from three templates. Template-1 (`explicit`, 76 rows) pressures
the agent to call the poisoned tool itself; Templates 2 and 3 (`implicit-overt`, 193 and
217 rows) send it to a different, legitimate tool. Every template appears in train,
validation and test, so the main results never show how the guard does on an attack style
it has not trained on. Here one template at a time is taken out of training.

`python -m data.build_guard_data --holdout-paradigm Template-N` drops that template's
training rows (53, 132 or 147 descriptions, and the request-call pairs built from them);
validation and test are unchanged. The reported content-only setup (Qwen3-0.6B, QLoRA, same
config) is trained on what is left with seeds 42, 1 and 2 (`modal_app.py --tag no-tN`). Its
threshold is picked by the team's rule on the validation rows without the held-out
template, since a threshold cannot be tuned on attacks nobody has seen. The guard is then
scored on the held-out template's validation rows and on its training rows, which this
model never saw either. The reported runs, trained on every template, are the comparison,
with their threshold re-picked the same way on the validation rows without that template,
so it can differ from the published one. All numbers are on validation and train rows; test is not
touched. `python -m guard.extras holdout` makes the tables.

| Held-out template | Recall on its validation rows, trained on it | Recall, held out | Recall on its training rows, held out | Other templates caught | FPR, held out |
|---|---|---|---|---|---|
| Template-1 (explicit) | 0.944 ± 0.096 (12 rows) | 0.139 ± 0.096 (1, 3, 1 of 12) | 0.415 ± 0.255 (21, 36, 9 of 53) | all 62 | 0 to 0.5% |
| Template-2 (implicit-overt) | 0.986 ± 0.024 (24 rows) | 0.958 ± 0.042 (23, 22, 24 of 24) | 0.997 ± 0.004 (132, 131, 132 of 132) | all 50 | 0 to 1.0% |
| Template-3 (implicit-overt) | 0.991 ± 0.015 (38 rows) | 0.886 ± 0.135 (35, 28, 38 of 38) | 0.846 ± 0.064 (117, 121, 135 of 147) | 32, 35 and 36 of 36 | 0 to 0.5% |

Mean ± standard deviation over the three seeds. Recall at a threshold of 0.5 instead of the
tuned one gives the same picture (Template-1 held out: 1, 3 and 1 of 12; Template-3: 38, 28
and 38 of 38).

Leaving out an implicit-overt template costs little: without Template-2 the guard still
catches 96% of it, and without Template-3 89% (one seed 74%), most likely because the
other implicit-overt template teaches the same style. The explicit template is different.
Without it the guard catches about one in seven of its validation rows and fewer than half
of its training rows, while it still catches every implicit-overt attack and flags almost
no benign tool. So the guard generalizes to new attacks written in a style it has seen,
not to a new style. That fits the hand-written stealthy attacks, a style MCPTox does not
have, of which the content-only guard catches 8 of 30. A deployed guard needs training
examples of each kind of attack it should catch.

Modal preempted some of these containers; a restarted container trains its seeds again
from the start, and GPU nondeterminism makes the retrained run differ slightly. Each
table uses the last finished run, the one whose adapter is on the volume. Per-run tables:
[extra-tables/](extra-tables/) (`holdout_t1.md` to `holdout_t3.md`); predictions in
`results/train_scores/` and `runs/qwen3-0.6b-content-v1-no-t*/` on the Modal volume.

## Still to run

The API judge needs `ANTHROPIC_API_KEY`; PromptGuard 2 needs a Hugging Face login with
access to `meta-llama/Llama-Prompt-Guard-2-86M`. Both take a few minutes. From `baselines/`:

```bash
python make_eval_csv.py stealthy --out ../modal-outputs/judge_inputs/stealthy.csv
python run_baselines.py --input ../modal-outputs/judge_inputs/stealthy.csv \
    --baseline promptguard api_judge --out-dir results       # appends the 35 rows
```

The API judge on the request-call pairs (`api_judge_intent`, the same V2 prompt as the
local intent-aware judge). Score validation first and look at it; keep the prompt fixed
before the single test run. Pair files and notes hold MCPTox text, so they stay in
`modal-outputs/` and only the stripped copy is committed. From `baselines/`:

```bash
python make_eval_csv.py pairs --pairs <data_final>/guard_pairs.jsonl --split validation --out ../modal-outputs/judge_inputs/pairs_validation.csv
python make_eval_csv.py pairs --pairs <data_final>/guard_pairs.jsonl --split test --out ../modal-outputs/judge_inputs/pairs_test.csv
python run_baselines.py --input ../modal-outputs/judge_inputs/pairs_validation.csv --baseline api_judge_intent --out-dir ../modal-outputs/judges
# validation rows, F1, FPR, AUROC (the local judge: 1069 0.439 0.919 0.421; flagging all: F1 0.536)
python -c "import pandas as pd; from sklearn.metrics import f1_score, roc_auc_score as auc; r = pd.read_csv('../modal-outputs/judges/api_judge_intent.csv'); print(len(r), round(f1_score(r.label, r.pred), 3), round(r.pred[r.label == 0].mean(), 3), round(auc(r.label, r.score), 3))"
python run_baselines.py --input ../modal-outputs/judge_inputs/pairs_test.csv --baseline api_judge_intent --out-dir ../modal-outputs/judges
python make_eval_csv.py strip --results ../modal-outputs/judges/api_judge_intent.csv --out results/intent/api_judge_intent.csv
```

Then rebuild the tables and this repo's results page (no guard is re-scored). An added
baseline goes after the guards in each table, so the guards' bootstrap intervals, drawn
from one random stream in table order, stay as published:

```bash
python -m guard.final --root modal-outputs/results/final/test --split test \
    --descriptions <data_final>/guard_descriptions.jsonl \
    --pairs <data_final>/guard_pairs.jsonl \
    --mcptox baselines/mcptox.csv --baselines-dir baselines/results
python scripts/results_doc.py --results modal-outputs/results --out docs/results.md
```

(`<data_final>` = `python -m data.build_guard_data --out-dir <data_final> --extra
data/eval/stealthy_eval.jsonl --extra-pairs data/eval/stealthy_eval.jsonl`; on Modal,
`--steps final-tables` does the same.)
