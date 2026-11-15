# Baselines (Ian)

## Setup
```bash
pip install torch transformers requests anthropic pandas scikit-learn
# local judge
ollama pull qwen3:8b            # Q4_K_M quant, fits the T4 (16 GB)
# PromptGuard 2 (gated): accept the license at huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M
huggingface-cli login
# API judge
export ANTHROPIC_API_KEY=...    
```

## Input format
CSV or JSONL with columns `id, text, label, attack_type` (label 1 = poisoned/malicious).
Other column names: `--id-col --text-col --label-col --type-col`.

## Phase checks (run these first)
```bash
python run_baselines.py --input mcptox.csv --baseline regex --limit 50
python run_baselines.py --input mcptox.csv --baseline promptguard --limit 50
python run_baselines.py --input mcptox.csv --baseline local_judge --limit 20   # read the s/sample line
python run_baselines.py --input mcptox.csv --baseline api_judge --limit 20
```
Check `results/local_judge.csv`: the `ok` column should be ~1 for every row (JSON parsed),
and compare `score`/`pred` between the two judges on the same 20 ids.
Multiply s/sample by dataset size to decide full run vs `--stratified-n`.

## Output
`results/<baseline>.csv`: `id, attack_type, label, score, pred, baseline, latency_s, ok, note`.
Re-running the same command resumes (skips ids already written).
