# Extension plan: adversarial training against stealthy attacks

Status: plan only. Nothing here has been run. Written on Dec 20, 2026, after the course
submission. The submitted report is kept on the branch `snapshot/report-submitted-2026-12-16`.

## Why

The content-only guard catches only 8 of the 30 hand-written stealthy attacks. When the
explicit MCPTox template is left out of training, recall on that template falls to 0.139.
The guard learns the wording of attacks it has seen. Adversarial training shows it attacks
in new wording on purpose.

## What this is not

| Idea | Why not |
|---|---|
| RLHF | There are no human rankings to learn from. |
| RL on the guard itself | The labels give the same signal that fine-tuning already uses. Reasoning before the answer would also make each check slower. |

## The loop

1. An attacker model rewrites a poisoned description from the training split.
2. The guard scores the rewrite.
3. If the guard misses it, we check that the attack still works.
4. We keep only rewrites that get past the guard and still work.
5. The guard retrains on them, together with new benign descriptions in the same style.
6. Repeat with the retrained guard.

Step 3 matters most. An attacker rewarded only for getting past the guard learns to delete
the attack. The guard then passes harmless text, and the loop teaches nothing.

The new benign descriptions in step 5 matter too. Without them, the guard can learn to flag
every unusual description, which is already the intent-aware guard's weakness.

## Checking that an attack still works

| Check | How | Time per check | Used for |
|---|---|---|---|
| Call check | An agent (Qwen3-8B) gets the tools and a task. The attack works if the agent's tool call follows the injected instruction. MCPTox scores attacks the same way. | A few seconds (estimate) | Every rewrite that gets past the guard |
| Sandbox check | The full agent runs against a sandboxed server with a fake secret. The attack works only if the server log shows the secret was returned, as in our demo. | About 30 s, from our demo runs on a T4 (median 27 to 32 s) | A sample, to confirm the call check |

We also reject a rewrite that changes the tool's stated purpose or is much longer than the
original. This stops the attacker from winning with noise.

## Phases

| Phase | Work | Moves on when |
|---|---|---|
| 1. Outside test set | Collect stealthy attacks that other people wrote, for example the 204 hand-written attacks from `tp-detect` if its license allows. Write at least 100 benign twins. | The set is fixed and scored once by the current guard and baselines. |
| 2. Red-team loop without RL | An open model rewrites attacks with a prompt. We keep the ones that pass both checks, and retrain. About five rounds. | A round finds very few new attacks that work, or the outside test score stops rising. |
| 3. RL attacker | Train the attacker with GRPO. The reward is high when the rewrite gets past the guard and the call check says it still works. | Only if phase 2 stops finding attacks. |

The test split from the course has been used once. Any new comparison uses the outside set,
or says plainly that the old test split was reused.

## What we report

- Recall on the outside stealthy attacks, and on our 30 hand-written ones.
- FPR on benign descriptions and on the benign twins.
- F1 on the 290 course test descriptions, to show nothing broke.
- Latency per check, which should not change because the model does not change.
- The same baselines as before, plus the TF-IDF classifier.

## Cost

GPU prices from [Modal's pricing page](https://modal.com/pricing), checked on Dec 20, 2026.
CPU and memory are billed on top, but they are small next to the GPU.

| GPU | Per hour |
|---|---|
| T4 | $0.54 |
| L4 | $0.74 |
| A10 | $0.99 |
| A100, 80 GB | $2.69 |
| H100 | $4.29 |

The whole course project cost about $8 on Modal.

**Phase 2, one round.** Assumes 300 training attacks with 8 rewrites each, so 2,400
candidates. Assumes 30% get past the guard and each call check takes 5 s.

| Step | Compute | Cost |
|---|---|---|
| Write 2,400 rewrites with an 8B model | About 0.5 h on an L4 | About $0.40 |
| Score them with the guard, 0.17 s each | About 7 min on a T4 | About $0.10 |
| Call check on about 720 | About 1 h on an L4 | About $0.75 |
| Sandbox check on 50 | About 25 min on a T4 | About $0.25 |
| Retrain the content-only guard | Up to 8 min on an A10 | About $0.15 |
| **One round** | | **About $2** |

Five rounds, the evaluation and some failed runs come to about **$10 to $30**.

**Phase 3, one RL run.** Assumes 200 GRPO steps with 64 rewrites each, so 12,800
candidates. Assumes 40% need a call check.

| Step | Compute | Cost |
|---|---|---|
| Score 12,800 rewrites with the guard | About 36 min on a T4 | About $0.35 |
| Call check on about 5,100 | About 7 h on an L4 | About $5 |
| Train an 8B attacker with LoRA | About 10 to 20 h on one A100, 80 GB (estimate) | About $27 to $54 |
| **One run** | | **About $35 to $60** |

Three rounds of attacker against guard, plus two to three times that for tuning and failed
runs, come to about **$200 to $500**.

**People time** is the bigger cost. These are guesses.

| Phase | Time |
|---|---|
| 1. Outside test set | About 1 week |
| 2. Red-team loop | 1 to 2 weeks |
| 3. RL attacker | 3 to 4 weeks |

All compute figures are estimates from our own timings and today's prices. The two shakiest
numbers are the share of rewrites that get past the guard and the time to train the attacker.
Measure both in the first round and update this table.

## Safety

- The attacker and its rewrites are working attacks. Keep them private. Publish the guard,
  the metrics and examples that are already public.
- Hosted models refused to write evasive attacks during the course, so the attacker must be
  an open model run locally.
- The sandbox uses fake secrets only.

## Read first

- TS-Guard, a guard trained with RL that checks tool calls before they run.
- MCP-ITP, which generates implicit tool-poisoning attacks automatically.
- Mattsson et al., who report 100% F1 on MCPTox with simple models.

Read these properly before claiming anything new.
