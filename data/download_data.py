"""Fetch the raw source datasets at pinned commits.

MCPTox and MCP-Flow have no explicit license, so we do not commit their raw data. This script
clones each at a pinned commit next to the repo, so anyone can reproduce data/processed/ by
running it and then the data/ pipeline scripts. The hand-authored stealthy set is live in the repo directly and are not fetched here.

Usage:
    python data/download_data.py                 # clones into ../ (alongside the repo)
    python data/download_data.py --dest /some/dir

Then rebuild the processed data:
    python data/parse_mcptox_poisoned.py   --mcptox-dir <dest>/MCPTox-Benchmark --out data/processed/mcptox_poisoned.jsonl
    python data/parse_mcptox_clean.py      --mcptox-dir <dest>/MCPTox-Benchmark --out data/processed/mcptox_clean.jsonl
    python data/extract_mcptox_pairs.py    --mcptox-dir <dest>/MCPTox-Benchmark --poisoned ... --clean ... --out data/processed/mcptox_pairs.jsonl
    python data/assign_splits.py           --processed-dir data/processed --out data/splits/server_splits.json
    python data/collect_registry_benign.py --mcpflow-dir <dest>/MCP-Flow --processed-dir data/processed --out data/processed/registry_benign.jsonl
    python data/build_dataset.py           ...   # assembles the final dataset
"""
import argparse
import subprocess
import sys
from pathlib import Path

SOURCES = {
    "MCPTox-Benchmark": {
        "url": "https://github.com/zhiqiangwang4/MCPTox-Benchmark.git",
        "commit": "630121b3275f74cc72d000a7a056e4d3c68648ef",
    },
    "MCP-Flow": {
        "url": "https://github.com/wwh0411/MCP-Flow.git",
        "commit": "ae0446b3ab3e5ffe60fe40b1083a2141363747bc",
    },
}


def run(cmd, cwd=None):
    print("  $", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def fetch(name, info, dest):
    target = dest / name
    if (target / ".git").exists():
        print(f"{name}: already present at {target}")
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=target,
                              capture_output=True, text=True).stdout.strip()
        if head != info["commit"]:
            print(f"  WARNING: HEAD {head[:10]} != pinned {info['commit'][:10]}; "
                  f"run 'git -C {target} checkout {info['commit']}' to match.")
        return
    print(f"{name}: cloning {info['url']}")
    run(["git", "clone", info["url"], str(target)])
    run(["git", "checkout", info["commit"]], cwd=target)
    print(f"  pinned at {info['commit'][:10]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="..", help="where to clone the source repos (default: alongside this repo)")
    args = ap.parse_args()
    dest = Path(args.dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)

    try:
        for name, info in SOURCES.items():
            fetch(name, info, dest)
    except subprocess.CalledProcessError as e:
        sys.exit(f"\nclone/checkout failed: {e}")
    except FileNotFoundError:
        sys.exit("git not found on PATH")

    print(f"\nDone. Sources are in {dest}/. Rebuild data/processed/ with the pipeline scripts "
          "(see this file's header). These raw sources are unlicensed. Do NOT commit them.")


if __name__ == "__main__":
    main()