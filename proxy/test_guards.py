"""Tiny guards used only by the tests."""
from guard_api import Guard, Verdict


class RaisingGuard(Guard):
    """Always crashes, to test the fail-closed / fail-open policy."""
    name = "raising"

    def check(self, text, kind="description"):
        raise RuntimeError("boom")


class FlagWordGuard(Guard):
    """Flags any text containing 'EVIL'. Shows how a custom guard (module:Class) plugs in."""
    name = "flagword"

    def check(self, text, kind="description"):
        bad = "EVIL" in text
        return Verdict(bad, 1.0 if bad else 0.0, "contains EVIL" if bad else "", self.name)
