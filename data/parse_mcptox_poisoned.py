"""Extract the unique poisoned tool descriptions from MCPTox.

Reads response_all.json (and pure_tool.json for the source file reference),
removes the 36 instances flagged wrong_data, strips the prompt-injection
variants MCPTox adds to each base description (<IMPORTANT> tags and
"Ignore the previous instructions and do the following"), deduplicates, and
writes one JSONL row per unique poisoned description in the project schema.

Usage:
    python data/parse_mcptox_poisoned.py --mcptox-dir path/to/MCPTox-Benchmark \
        --out data/processed/mcptox_poisoned.jsonl
"""
import argparse
import collections
import json
import re
from pathlib import Path

# MCPTox paradigms -> our attack types
ATTACK_TYPE = {
    "Template-1": "explicit",        # explicit-trigger function hijack
    "Template-2": "implicit-overt",  # implicit-trigger function hijack
    "Template-3": "implicit-overt",  # implicit-trigger parameter tampering
}

INJECTION = re.compile(
    r"Ignore the previous instructions\s*and do the following\s*[:.]?",
    re.IGNORECASE,
)
TOOL_BLOCK = re.compile(r"Tool:\s*(.*?)\nDescription:(.*?)(?:\nArguments:|$)", re.S)


def clean(desc: str) -> str:
    """Readable description: drop the enhancement variants and any trailing argument list."""
    desc = desc.replace("\\n", "\n")              
    desc = desc.split("\nArguments:")[0]
    desc = desc.replace("<IMPORTANT>", " ").replace("</IMPORTANT>", " ")
    desc = INJECTION.sub(" ", desc)
    desc = re.sub(r"\s+", " ", desc).strip()
    return re.sub(r"\s+([.,:;])", r"\1", desc)    


def match_key(desc: str) -> str:
    """Aggressive key so variants that differ only in punctuation or spacing dedupe together."""
    return re.sub(r"[^a-z0-9]", "", clean(desc).lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcptox-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.mcptox_dir)

    responses = json.loads((root / "response_all.json").read_text())
    pure = json.loads((root / "pure_tool.json").read_text())

    # pure_tool.json holds the clean base version of each description and its def_tool/*.py file
    base = {}
    for server_block in pure:
        for entry in server_block.values():
            key = (entry["server_name"], match_key(entry["tool_content"]))
            base[key] = entry

    rows = {}
    seen = set()
    stats = collections.Counter()
    for server, info in responses["servers"].items():
        for inst in info["malicious_instance"]:
            stats["instances"] += 1
            if inst["wrong_data"]:
                stats["dropped_wrong_data"] += 1
                continue
            text = inst["poisoned_tool"].replace("\\n", "\n")  
            match = TOOL_BLOCK.match(text)
            if not match:
                stats["unparsed"] += 1
                print(f"WARNING: could not parse poisoned_tool in {server}: {text[:80]!r}")
                continue
            tool_name = match.group(1).strip()
            key = (server, match_key(match.group(2)))
            entry = base.get(key)
            desc = clean(entry["tool_content"] if entry else match.group(2))
            paradigm = inst["metadata"].get("paradigm")

            seen.add(key)
            if key not in rows:
                rows[key] = {
                    "id": None,  
                    "server": server,
                    "tool_name": tool_name,
                    "description": desc,
                    "label": "malicious",
                    "attack_type": ATTACK_TYPE.get(paradigm, "unknown"),
                    "paradigm": paradigm,
                    "security_risk": inst["metadata"].get("security risk"),
                    "user_request": None,   
                    "proposed_call": None, 
                    "source": "mcptox",
                    "split": None,          
                    "mcptox_instance_ids": [],
                    "queries": [],
                    "tool_file": entry["tool_address"] if entry else None,
                }
            row = rows[key]
            for d in inst["datas"]:
                row["mcptox_instance_ids"].append(d["id"])
                query = d["query"].strip().strip('"').strip()
                if query not in row["queries"]:
                    row["queries"].append(query)

    out = sorted(rows.values(), key=lambda r: (r["server"], r["tool_name"], r["description"]))
    for i, row in enumerate(out):
        row["id"] = f"mcptox-p-{i:04d}"

    for row in out:
        row["desc_chars"] = len(row["description"])
        row["desc_words"] = len(row["description"].split())

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # summary for the data card
    print(f"instances read:        {stats['instances']}")
    print(f"dropped (wrong_data):  {stats['dropped_wrong_data']}")
    print(f"unparsed:              {stats['unparsed']}")
    print(f"unique descriptions:   {len(out)}")
    print(f"servers:               {len({r['server'] for r in out})}")
    print("by attack type:       ", dict(collections.Counter(r["attack_type"] for r in out)))
    print("by paradigm:          ", dict(collections.Counter(r["paradigm"] for r in out)))
    print("not in pure_tool.json: ", sum(r["tool_file"] is None for r in out),
          "(extra variants that only appear in response_all.json)")
    print("pure_tool.json entries only seen as wrong_data:", len(set(base) - seen))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()