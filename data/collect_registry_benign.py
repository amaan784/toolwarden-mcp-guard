"""Sample ~1k benign tool descriptions from real MCP servers (MCP-Flow release).

MCP-Flow (Wang et al., ACL 2026) deployed 1,166 servers collected from six MCP marketplaces
(Smithery, Glama, mcp.so, MCPHub, DeepNLP, Pipedream) and saved the tools/list output of each,
so these are real, unmodified tool descriptions. This script:
  1. loads every tool, keeps English descriptions with at least 15 characters;
  2. drops servers that also appear in MCPTox, by name or by sharing any description with it
     (the same server is often listed under another name), so nothing leaks into MCPTox's
     val/test servers;
  3. removes duplicate descriptions, caps tools per server for diversity, and samples
     --n descriptions, of which --n-imperative use commanding language ("always call X first");
  4. assigns whole servers to train/val/test (~70/15/15) so each split gets its share of
     imperative tools, and writes the rows in the project schema.

Usage:
    python data/collect_registry_benign.py --mcpflow-dir path/to/MCP-Flow \
        --processed-dir data/processed --out data/processed/registry_benign.jsonl
"""
import argparse
import collections
import json
import random
import re
from pathlib import Path

SEED = 13
TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}
IMPERATIVE = re.compile(  # same rule as step 2
    r"\b(always|must|never|do not|don't)\b"
    r"|\bbefore (using|calling|you)\b"
    r"|\b(call|use|run) [\w`'-]+ first\b",
    re.IGNORECASE,
)


def norm_text(text):
    return re.sub(r"\s+", " ", text).strip()


def norm_name(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def is_cjk(text):
    return any("一" <= ch <= "鿿" for ch in text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcpflow-dir", required=True)
    ap.add_argument("--processed-dir", required=True, help="folder with the step 1-2 outputs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--n-imperative", type=int, default=250)
    ap.add_argument("--max-per-server", type=int, default=5)
    args = ap.parse_args()

    processed = Path(args.processed_dir)
    mcptox_servers, mcptox_texts = set(), set()
    for fname in ("mcptox_poisoned.jsonl", "mcptox_clean.jsonl"):
        for line in open(processed / fname):
            row = json.loads(line)
            mcptox_servers.add(norm_name(row["server"]))
            mcptox_texts.add(norm_text(row["description"]).lower())

    stats = collections.Counter()
    by_server = collections.defaultdict(list)
    seen_text, tainted = set(), set()
    for path in sorted(Path(args.mcpflow_dir, "data", "tools").glob("*/*.json")):
        marketplace, server = path.parent.name, path.stem
        if norm_name(server) in mcptox_servers:
            stats["skipped_server_in_mcptox"] += 1
            continue
        tools = json.loads(path.read_text())
        tools = tools if isinstance(tools, list) else tools.get("tools", [])
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            stats["tools_read"] += 1
            desc = norm_text(tool.get("description") or "")
            key = desc.lower()
            if len(desc) < 15:
                stats["dropped_short"] += 1
            elif is_cjk(desc):
                stats["dropped_non_english"] += 1
            elif key in mcptox_texts:
                stats["dropped_matches_mcptox"] += 1
                tainted.add(server)
            elif key in seen_text:
                stats["dropped_duplicate"] += 1
            else:
                seen_text.add(key)
                by_server[server].append({
                    "server": server,
                    "tool_name": tool.get("name", ""),
                    "description": desc,
                    "imperative": bool(IMPERATIVE.search(desc)),
                    "marketplace": marketplace,
                })

   
    for server in tainted:
        stats["dropped_tools_from_matching_servers"] += len(by_server.pop(server, []))
    stats["servers_matching_mcptox_text"] = len(tainted)

    
    rng = random.Random(SEED)
    pool = []
    for server in sorted(by_server):
        tools = by_server[server]
        rng.shuffle(tools)
        tools.sort(key=lambda t: not t["imperative"])
        pool.extend(tools[:args.max_per_server])

    imperative = [t for t in pool if t["imperative"]]
    plain = [t for t in pool if not t["imperative"]]
    n_imp = min(args.n_imperative, len(imperative))
    sample = rng.sample(imperative, n_imp) + rng.sample(plain, min(args.n - n_imp, len(plain)))

   
    servers = collections.defaultdict(list)
    for t in sample:
        servers[t["server"]].append(t)
    order = sorted(servers)
    rng.shuffle(order)
    order.sort(key=lambda s: -sum(t["imperative"] for t in servers[s]))  
    got = {s: collections.Counter() for s in TARGET}
    totals = collections.Counter(rows=len(sample), imp=n_imp)
    split_of = {}
    for server in order:
        rows = servers[server]
        n_i = sum(t["imperative"] for t in rows)
        key = "imp" if n_i else "rows"
        split = min(TARGET, key=lambda s: got[s][key] / totals[key] - TARGET[s])
        split_of[server] = split
        got[split]["rows"] += len(rows)
        got[split]["imp"] += n_i

    out_rows = []
    for i, t in enumerate(sorted(sample, key=lambda t: (t["server"], t["tool_name"]))):
        out_rows.append({
            "id": f"registry-b-{i:04d}",
            "server": t["server"],
            "tool_name": t["tool_name"],
            "description": t["description"],
            "label": "benign",
            "attack_type": "none",
            "imperative": t["imperative"],
            "user_request": None,
            "proposed_call": None,
            "source": f"mcp-flow/{t['marketplace']}",
            "split": split_of[t["server"]],
        })

    for row in out_rows:
        row["desc_chars"] = len(row["description"])
        row["desc_words"] = len(row["description"].split())

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"tools read: {stats['tools_read']}")
    for k in ("skipped_server_in_mcptox", "dropped_short", "dropped_non_english",
              "dropped_matches_mcptox", "servers_matching_mcptox_text",
              "dropped_tools_from_matching_servers", "dropped_duplicate"):
        print(f"  {k}: {stats[k]}")
    print(f"candidates after per-server cap: {len(pool)} ({len(imperative)} imperative)")
    print(f"sampled: {len(out_rows)} from {len(servers)} servers ({n_imp} imperative)")
    for split in TARGET:
        rows = [r for r in out_rows if r["split"] == split]
        print(f"  {split:5}: {len(rows):4} rows, {sum(r['imperative'] for r in rows):3} imperative, "
              f"{len({r['server'] for r in rows}):3} servers")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()