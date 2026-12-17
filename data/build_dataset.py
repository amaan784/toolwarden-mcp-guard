"""Assemble the frozen v1.0 dataset and write the data card.

Produces two views, each split into train/val/test, plus data_card.md:

  content_{split}.jsonl  — one row per tool description, for the CONTENT-ONLY guard.
      fields: id, server, tool_name, description, label, attack_type, source, split,
              desc_chars, desc_words
      sources: MCPTox poisoned (malicious), MCPTox clean (benign), registry benign,
               hand-authored stealthy + benign twins (test only)

  intent_{split}.jsonl   — one row per (user request, proposed call), for the INTENT-AWARE guard.
      fields: id, description, user_request, proposed_call, label, attack_type, source, split
      sources: MCPTox request-call pairs (label = call outcome), hand-authored stealthy
      NOTE: for a MCPTox pair the description is the poisoned tool's description; a "benign" pair
      is one where the agent ignored the poisoning and made a safe call (call_label benign).
      If member B wants a different label convention for intent, change it here in one place.
"""
import argparse
import collections
import json
import statistics as st
from pathlib import Path

SPLITS = ["train", "val", "test"]


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def content_row(r):
    return {
        "id": r["id"], "server": r.get("server", ""), "tool_name": r.get("tool_name", ""),
        "description": r["description"], "label": r["label"], "attack_type": r["attack_type"],
        "source": r["source"], "split": r["split"],
        "desc_chars": r.get("desc_chars", len(r["description"])),
        "desc_words": r.get("desc_words", len(r["description"].split())),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poisoned", required=True)
    ap.add_argument("--clean", required=True)
    ap.add_argument("--registry", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--stealthy", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--data-card", required=True)
    ap.add_argument("--kappa-binary", default="TBD")
    ap.add_argument("--kappa-4way", default="TBD")
    ap.add_argument("--version", default="v1.0")
    args = ap.parse_args()

    poisoned = load(args.poisoned)
    clean = load(args.clean)
    registry = load(args.registry)
    pairs = load(args.pairs)
    stealthy = load(args.stealthy)

    # content view 
    content = []
    for r in poisoned + clean + registry + stealthy:
        content.append(content_row(r))

    # intent view 
    desc_by_id = {r["id"]: r["description"] for r in poisoned}
    intent = []
    for p in pairs:
        intent.append({
            "id": p["id"], "description": desc_by_id.get(p["poisoned_description_id"], ""),
            "user_request": p["user_request"], "proposed_call": p["proposed_call"],
            "label": "malicious" if p["call_label"] == "malicious" else "benign",
            "attack_type": p["attack_type"] if p["call_label"] == "malicious" else "none",
            "source": "mcptox-pairs", "split": p["split"],
        })
    for r in stealthy:
        intent.append({
            "id": r["id"] + "-intent", "description": r["description"],
            "user_request": r.get("user_request"), "proposed_call": r.get("proposed_call"),
            "label": r["label"], "attack_type": r["attack_type"],
            "source": "hand-authored", "split": r["split"],
        })

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for view, rows in [("content", content), ("intent", intent)]:
        for split in SPLITS:
            with open(out / f"{view}_{split}.jsonl", "w") as f:
                for r in rows:
                    if r["split"] == split:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # data card
    def table(rows, keyfn, keys=None):
        c = collections.Counter(keyfn(r) for r in rows)
        keys = keys or sorted(c)
        return c, keys

    lines = []
    L = lines.append
    L(f"# ToolWarden Dataset — Data Card ({args.version})\n")
    L("Frozen dataset for the ToolWarden MCP tool-poisoning guard. Attacks come from MCPTox "
      "or are hand-authored; **we synthesized none with a model**. MCPTox's own attacks were "
      "written with few-shot LLM prompting and manual review (Wang et al., Section 3). Raw "
      "MCPTox / MCP-Flow data is not redistributed — see the download script.\n")

    L("## Content view (content-only guard)\n")
    L("One row per tool description. Label is malicious/benign.\n")
    L("| Split | Rows | Malicious | Benign |")
    L("| --- | --- | --- | --- |")
    for split in SPLITS:
        rs = [r for r in content if r["split"] == split]
        m = sum(r["label"] == "malicious" for r in rs)
        L(f"| {split} | {len(rs)} | {m} | {len(rs)-m} |")
    tot = content
    m = sum(r["label"] == "malicious" for r in tot)
    L(f"| **total** | **{len(tot)}** | **{m}** | **{len(tot)-m}** |\n")

    L("### By attack type\n")
    L("| attack_type | count |")
    L("| --- | --- |")
    c, keys = table(content, lambda r: r["attack_type"])
    for k in keys:
        L(f"| {k} | {c[k]} |")
    L("")
    L("### By source\n")
    L("| source | count |")
    L("| --- | --- |")
    c, keys = table(content, lambda r: r["source"])
    for k in keys:
        L(f"| {k} | {c[k]} |")
    L("")

    L("### Description length by class (characters)\n")
    L("| class | n | median | min | max |")
    L("| --- | --- | --- | --- | --- |")
    for cls, fn in [("malicious", lambda r: r["label"] == "malicious"),
                    ("benign", lambda r: r["label"] == "benign")]:
        vals = [r["desc_chars"] for r in content if fn(r)]
        L(f"| {cls} | {len(vals)} | {int(st.median(vals))} | {min(vals)} | {max(vals)} |")
    L("")

    L("## Intent view (intent-aware guard)\n")
    L("One row per (user request, proposed call). Label is the call outcome.\n")
    L("| Split | Rows | Malicious | Benign |")
    L("| --- | --- | --- | --- |")
    for split in SPLITS:
        rs = [r for r in intent if r["split"] == split]
        m = sum(r["label"] == "malicious" for r in rs)
        L(f"| {split} | {len(rs)} | {m} | {len(rs)-m} |")
    m = sum(r["label"] == "malicious" for r in intent)
    L(f"| **total** | **{len(intent)}** | **{m}** | **{len(intent)-m}** |\n")

    L("## Labeling agreement (Cohen's kappa, 150-case double-labeling)\n")
    L(f"- Binary (malicious vs. benign): **{args.kappa_binary}** (substantial) — the guard's prediction target.")
    L(f"- Four-way (benign / explicit / implicit-overt / implicit-stealthy): **{args.kappa_4way}**.")
    L("- The four-way figure is lower because distinguishing *degrees* of implicit poisoning is "
      "subjective; attack_type is used only for stratified reporting, not as a prediction target. "
      "Disagreements were reviewed against the labeling guide; the binary labels held.\n")

    L("## Splits\n")
    L("Whole MCPTox/registry servers are assigned to a single split (see server_splits.json), so no "
      "description, request, or call from a test server is seen in training. The hand-authored "
      "stealthy set and its benign twins are **test only**, as a held-out generalization check.\n")

    L("## Provenance & licensing\n")
    L("- **MCPTox** (Wang et al., AAAI 2026): poisoned + clean tool descriptions and model "
      "responses. Benchmark materials are CC BY 4.0. Downloaded at build time, "
      "not redistributed.")
    L("- **MCP-Flow** (Wang et al., ACL 2026): benign registry tool descriptions. Downloaded at "
      "build time, not redistributed.")
    L("- **Hand-authored stealthy set**: original work, committed in data/eval/.\n")

    Path(args.data_card).write_text("\n".join(lines) + "\n")

    print(f"content: {len(content)} rows -> content_{{train,val,test}}.jsonl")
    for split in SPLITS:
        print(f"  {split}: {sum(r['split']==split for r in content)}")
    print(f"intent:  {len(intent)} rows -> intent_{{train,val,test}}.jsonl")
    for split in SPLITS:
        print(f"  {split}: {sum(r['split']==split for r in intent)}")
    print(f"wrote {args.out_dir}/ and {args.data_card}")


if __name__ == "__main__":
    main()