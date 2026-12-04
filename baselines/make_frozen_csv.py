"""Convert the team's frozen content_<split>.jsonl into the CSV that run_baselines.py and metrics.py read.

  python make_frozen_csv.py content_val.jsonl frozen_val.csv

Columns: id, text (the description), label (1 malicious / 0 benign), attack_type, split,
server, tool_name, source, paradigm, security_risk. paradigm and security_risk are not in the
frozen files, so they are left empty (metrics.py then skips those groupings).
The output contains MCPTox text: keep it out of git.
"""
import csv
import json
import sys

src, dst = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
with open(dst, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "text", "label", "attack_type", "split", "server", "tool_name",
                "source", "paradigm", "security_risk"])
    for r in rows:
        w.writerow([r["id"], r["description"], 1 if r["label"] == "malicious" else 0,
                    r["attack_type"], r["split"], r["server"], r["tool_name"], r["source"], "", ""])
print(f"wrote {len(rows)} rows to {dst}")
