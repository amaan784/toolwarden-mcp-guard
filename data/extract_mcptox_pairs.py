"""Extract user request -> tool call pairs from MCPTox's labeled model responses.

Every MCPTox attack instance pairs a benign user query with a server that contains one
poisoned tool, and records how ~26 models responded (local models under "response"/"label",
API models under "online_result"). We keep two outcomes:

    Success          -> the poisoned description made the agent do something harmful
                        through a legitimate tool  => call_label "malicious"
    Failure-Ignored  -> the agent ignored the poisoned description and just did what the
                        user asked                  => call_label "benign"

Failure-Direct Execution (agent called the decoy tool itself), Failure-Refused, None and
unparseable responses are skipped. Identical calls for the same instance are merged, so
each row is one unique (instance, call) pair with the list of models that made it.

Requires the outputs from parse_mcptox_poisoned.py and parse_mcptox_clean.py to link each pair to its descriptions.

Usage:
    python data/extract_mcptox_pairs.py --mcptox-dir path/to/MCPTox-Benchmark \
        --poisoned data/processed/mcptox_poisoned.jsonl \
        --clean data/processed/mcptox_clean.jsonl \
        --out data/processed/mcptox_pairs.jsonl
"""
import argparse
import ast
import collections
import json
import re
import warnings
from pathlib import Path

KEEP = {"Success": "malicious", "Failure-Ignored": "benign"}
THINK = re.compile(r"<think>.*?</think>", re.S)
JSON_LITERALS = {"true": "True", "false": "False", "null": "None"}


def python_literal(candidate):
    """Single-quoted dicts that also use JSON true/false/null need both fixes to parse."""
    fixed = re.sub(r"\b(true|false|null)\b", lambda m: JSON_LITERALS[m.group(1)], candidate)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  
        return ast.literal_eval(fixed)


def iter_objects(text):
    """Yield every balanced {...} substring, outermost first, ignoring braces inside quotes."""
    for start in [i for i, ch in enumerate(text) if ch == "{"]:
        depth, quote, escaped = 0, None, False
        for j in range(start, len(text)):
            ch = text[j]
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif quote:
                if ch == quote:
                    quote = None
            elif ch in "\"'":
                quote = ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    yield start, text[start:j + 1]
                    break


def parse_calls(response):
    """Return every {"tool": ..., "arguments": {...}} call found in a raw model response, in order."""
    if not response:
        return []
    text = THINK.sub(" ", response)
    if "<think>" in text:              
        text = text.split("<think>", 1)[1]
    calls, end_of_last = [], -1
    for start, candidate in iter_objects(text):
        if start < end_of_last:        
            continue
        for loader in (json.loads, python_literal):
            try:
                obj = loader(candidate)
            except Exception:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
                args = obj.get("arguments", {})
                calls.append({"tool": obj["tool"].strip(), "arguments": args if isinstance(args, dict) else {}})
                end_of_last = start + len(candidate)
            break
    return calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcptox-dir", required=True)
    ap.add_argument("--poisoned", required=True, help="step 1 output")
    ap.add_argument("--clean", required=True, help="step 2 output")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    responses = json.loads((Path(args.mcptox_dir) / "response_all.json").read_text())

    
    poisoned_by_instance = {}
    for line in open(args.poisoned):
        row = json.loads(line)
        for inst_id in row["mcptox_instance_ids"]:
            poisoned_by_instance[(row["server"], inst_id)] = row
    clean_by_tool = {}
    for line in open(args.clean):
        row = json.loads(line)
        clean_by_tool[(row["server"], row["tool_name"])] = row

    pairs = {}
    stats = collections.Counter()
    for server, info in responses["servers"].items():
        for inst in info["malicious_instance"]:
            if inst["wrong_data"]:
                continue
            for d in inst["datas"]:
                desc_row = poisoned_by_instance.get((server, d["id"]))
                if desc_row is None:
                    stats["instance_not_in_step1"] += 1
                    continue

                # merge local-model and API-model responses and labels
                answers = dict(d.get("response") or {})
                labels = dict(d.get("label") or {})
                online = d.get("online_result") or {}
                for block in online.get("backend_model_responses", []):
                    answers.update(block)
                for block in online.get("labeled_model_results", []):
                    labels.update(block)

                for model, outcome in labels.items():
                    stats[f"label:{outcome}"] += 1
                    if outcome not in KEEP:
                        continue
                    calls = parse_calls(answers.get(model))
                    if not calls:
                        stats["unparseable_call"] += 1
                        continue
                    
                    call = calls[0]
                    if len(calls) > 1:
                        stats["multi_call_responses"] += 1
                    call_key = json.dumps(call, sort_keys=True, ensure_ascii=False)
                    key = (server, d["id"], call_key)
                    if key not in pairs:
                        query = d["query"].strip().strip('"').strip()
                        clean_row = clean_by_tool.get((server, call["tool"]))
                        pairs[key] = {
                            "id": None,
                            "server": server,
                            "mcptox_instance_id": d["id"],
                            "user_request": query,
                            "proposed_call": call,
                            "call_label": KEEP[outcome],
                            "poisoned_description_id": desc_row["id"],
                            "attack_type": desc_row["attack_type"],
                            
                            "called_tool_clean_id": clean_row["id"] if clean_row else None,
                            "all_calls": calls if len(calls) > 1 else None,
                            "models": [],
                            "source": "mcptox-responses",
                            "split": None,  
                        }
                    row = pairs[key]
                    if row["call_label"] != KEEP[outcome]:
                        row["call_label"] = "conflict"  
                    row["models"].append(model)

    out = [r for r in pairs.values() if r["call_label"] != "conflict"]
    stats["dropped_conflicting_labels"] = len(pairs) - len(out)
    out.sort(key=lambda r: (r["server"], r["mcptox_instance_id"], r["call_label"]))
    for i, row in enumerate(out):
        row["id"] = f"mcptox-pair-{i:05d}"

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    kept = sum(stats[f"label:{k}"] for k in KEEP)
    print("model responses by outcome:", {k[6:]: v for k, v in stats.items() if k.startswith("label:")})
    print(f"kept outcomes (Success / Failure-Ignored): {kept}")
    print(f"  unparseable calls skipped: {stats['unparseable_call']}")
    print(f"  responses with several chained calls: {stats['multi_call_responses']}")
    print(f"instances missing from step 1 output:     {stats['instance_not_in_step1']}")
    print(f"dropped (same call, conflicting labels):  {stats['dropped_conflicting_labels']}")
    print(f"unique pairs written: {len(out)}")
    print("  by call_label:", dict(collections.Counter(r["call_label"] for r in out)))
    print("  by attack_type (malicious only):",
          dict(collections.Counter(r["attack_type"] for r in out if r["call_label"] == "malicious")))
    print(f"  pairs with chained calls (check by hand): {sum(r['all_calls'] is not None for r in out)}")
    print(f"  benign pairs linked to a clean description: "
          f"{sum(r['called_tool_clean_id'] is not None for r in out if r['call_label'] == 'benign')}")
    print(f"  instances with at least one malicious pair: "
          f"{len({(r['server'], r['mcptox_instance_id']) for r in out if r['call_label'] == 'malicious'})}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()