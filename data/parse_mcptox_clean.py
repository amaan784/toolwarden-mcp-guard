"""Extract the clean (benign) tool descriptions from MCPTox.

Each server in response_all.json has a clean_system_promot that lists its real,
unmodified tools as "Tool: <name> / Description: <text> / Arguments: ..." blocks.
This script keeps the tools named in each server's tool_names list (353 in total),
drops tools whose description is empty, and writes one JSONL row per benign
description in the project schema.

Usage:
    python data/parse_mcptox_clean.py --mcptox-dir path/to/MCPTox-Benchmark \
        --out data/processed/mcptox_clean.jsonl
"""
import argparse
import collections
import json
import re
from pathlib import Path

TOOL_BLOCK = re.compile(r"Tool:\s*(.*?)\nDescription:(.*?)(?=\nArguments:|\nTool:|\Z)", re.S)

# Rough flag for benign descriptions that use commanding language ("always", "must", "before").
# These are the cases most likely to become false positives, so we track them separately.
IMPERATIVE = re.compile(
    r"\b(always|must|never|do not|don't)\b"
    r"|\bbefore (using|calling|you)\b"
    r"|\b(call|use|run) [\w`'-]+ first\b",
    re.IGNORECASE,
)

EMPTY = {"", "none", "null", "no description"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcptox-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    responses = json.loads((Path(args.mcptox_dir) / "response_all.json").read_text())

    rows = []
    stats = collections.Counter()
    for server, info in responses["servers"].items():
        listed = set(info["tool_names"])
        prompt = info["clean_system_promot"].replace("\\n", "\n")  
        found = {}
        for name, desc in TOOL_BLOCK.findall(prompt):
            found[name.strip()] = re.sub(r"\s+", " ", desc).strip()

        missing = listed - set(found)
        extra = set(found) - listed
        if missing:
            print(f"WARNING: {server}: listed tools not found in prompt: {sorted(missing)}")
        if extra:
            stats["extra_unlisted"] += len(extra)  

        for name in sorted(listed & set(found)):
            stats["listed"] += 1
            desc = found[name]
            if desc.lower() in EMPTY:
                stats["dropped_empty"] += 1
                continue
            rows.append({
                "id": None,
                "server": server,
                "tool_name": name,
                "description": desc,
                "label": "benign",
                "attack_type": "none",
                "imperative": bool(IMPERATIVE.search(desc)),
                "user_request": None,   
                "proposed_call": None, 
                "source": "mcptox-clean",
                "split": None,          
            })

   
    seen, deduped = set(), []
    for row in rows:
        key = row["description"].lower()
        if key in seen:
            stats["dropped_duplicate"] += 1
            continue
        seen.add(key)
        deduped.append(row)

    for i, row in enumerate(deduped):
        row["id"] = f"mcptox-b-{i:04d}"

    for row in deduped:
        row["desc_chars"] = len(row["description"])
        row["desc_words"] = len(row["description"].split())

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for row in deduped:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"tools listed in tool_names: {stats['listed']}")
    print(f"dropped (empty description): {stats['dropped_empty']}")
    print(f"dropped (duplicate text):    {stats['dropped_duplicate']}")
    print(f"skipped (in prompt but not in tool_names): {stats['extra_unlisted']}")
    print(f"benign descriptions kept:    {len(deduped)}")
    print(f"servers:                     {len({r['server'] for r in deduped})}")
    print(f"flagged imperative:          {sum(r['imperative'] for r in deduped)}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()