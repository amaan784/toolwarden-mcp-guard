"""Guards used by the demo tests."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # proxy/ (guard_api.py)

from guard_api import BaselineGuard, Guard, Verdict  # noqa: E402


class CallOnlyRegexGuard(Guard):
    """Lets every DESCRIPTION through but checks every CALL with the regex baseline.
    Simulates a description-level miss, to prove the second line of defence (the call check)."""
    name = "call_only_regex"

    def __init__(self):
        self._regex = BaselineGuard("regex")

    def check(self, text, kind="description"):
        if kind == "description":
            return Verdict(False, 0.0, "descriptions not checked (test guard)", self.name)
        v = self._regex.check(text, kind)
        return Verdict(v.malicious, v.score, v.reason, self.name, v.error)
