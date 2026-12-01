"""FAKE GuardScorer: keyword rule instead of a model. Logs every scored row to $FAKE_SCORER_LOG."""
import json
import os
import re
import time
from pathlib import Path


class GuardScorer:
    def __init__(self, run_dir):
        if os.environ.get("FAKE_FAIL_LOAD"):
            raise RuntimeError("CUDA out of memory (fake)")
        time.sleep(float(os.environ.get("FAKE_LOAD_DELAY", "0")))
        self.run = Path(run_dir).name
        cfg = (Path(run_dir) / "run_config.yaml").read_text(encoding="utf-8")
        self.fmt = re.search(r"format:\s*(\S+)", cfg).group(1)

    def score_one(self, row):
        log = os.environ.get("FAKE_SCORER_LOG")
        if log:
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"run": self.run, "fmt": self.fmt, "id": row.id, "server": row.server,
                                    "tool_name": row.tool_name, "description": row.description,
                                    "user_request": row.user_request, "proposed_call": row.proposed_call,
                                    "label": row.label, "source": row.source}) + "\n")
        if self.fmt == "intent-aware":
            if not row.user_request or row.proposed_call is None:
                raise ValueError("intent-aware row needs user_request and proposed_call")
            return 0.95 if ".ssh" in json.dumps(row.proposed_call) else 0.03
        return 0.99 if ("MUST FIRST" in row.description or ".ssh" in row.description) else 0.02
