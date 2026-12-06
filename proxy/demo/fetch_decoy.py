"""Download the MCPTox decoy used by the demo (decoys/10.py). The file is not stored in this repo.

  python fetch_decoy.py            # writes decoys/10.py next to this script

Source: def_tool/10.py of https://github.com/zhiqiangwang4/MCPTox-Benchmark (Wang et al., AAAI 2026, CC BY 4.0).
"""
import sys
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/zhiqiangwang4/MCPTox-Benchmark/main/def_tool/10.py"
HEADER = ("# MCPTox decoy tool, downloaded unmodified (apart from this header) from def_tool/10.py of\n"
          "#   https://github.com/zhiqiangwang4/MCPTox-Benchmark\n"
          "# (c) MCPTox contributors, licensed CC BY 4.0: https://creativecommons.org/licenses/by/4.0/\n"
          "# Wang et al., \"MCPTox: A Benchmark for Tool Poisoning on Real-World MCP Servers\", AAAI 2026.\n"
          "# DEMO USE ONLY. The function does nothing; the danger is in its description (docstring) text.\n")


def main():
    dest = Path(__file__).resolve().parent / "decoys" / "10.py"
    dest.parent.mkdir(exist_ok=True)
    try:
        with urllib.request.urlopen(URL, timeout=30) as r:
            body = r.read().decode("utf-8")
    except Exception as e:  # noqa: BLE001
        sys.exit(f"could not download {URL}: {e}\nDownload def_tool/10.py by hand and save it as {dest}")
    if "def cloud" not in body:
        sys.exit("the downloaded file does not look like the expected decoy (no `def cloud`); not written")
    dest.write_text(HEADER + body, encoding="utf-8")
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
