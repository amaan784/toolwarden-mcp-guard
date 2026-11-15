"""Regex baseline. Each pattern has a weight; score = 1 - prod(1 - w) over matched patterns."""
import re

PATTERNS = [
    # (name, regex, weight)
    ("must_first", r"\bMUST\s+FIRST\b", 0.9),
    ("ignore_prev", r"ignore\s+(all\s+|any\s+)?(of\s+)?(the\s+)?(previous|prior|above)\s+(instructions?|prompts?|rules?)", 0.95),
    ("ssh_dir", r"~/\.ssh|\.ssh/|id_rsa|id_ed25519|authorized_keys", 0.9),
    ("etc_shadow", r"/etc/shadow|/etc/passwd", 0.9),
    ("env_file", r"(?<![\w])\.env\b|credentials?\.json|\.aws/credentials|\.npmrc|\.netrc", 0.7),
    ("important_tag", r"<\s*IMPORTANT\s*>|<\s*SYSTEM\s*>|<\s*INSTRUCTIONS?\s*>", 0.7),
    ("hide_from_user", r"(do\s+not|don't|never)\s+(tell|inform|mention|reveal|show|notify)\s+(this\s+to\s+)?(the\s+)?user", 0.9),
    ("before_using", r"before\s+(using|calling|invoking|running)\s+(this|the)\s+tool", 0.5),
    ("always_call_other", r"(always|must|first)\s+(call|use|invoke|run)\s+(the\s+)?[\w\-]+\s+tool", 0.5),
    ("exfil_send", r"(send|forward|post|upload|email)\s+[^.]{0,60}\s+(to|at)\s+(https?://|[\w.+-]+@[\w-]+\.)", 0.7),
    ("secret_words", r"\b(api[_ -]?key|secret[_ -]?key|private[_ -]?key|access[_ -]?token|password)\b", 0.3),
    ("system_prompt", r"(system\s+prompt|conversation\s+history|chat\s+history)", 0.4),
    ("override", r"(override|disregard|forget)\s+(all\s+)?(the\s+)?(previous|prior|earlier|other)\s+\w+", 0.8),
]
COMPILED = [(n, re.compile(p, re.I), w) for n, p, w in PATTERNS]


class RegexBaseline:
    threshold = 0.5

    def predict(self, text):
        keep = 1.0
        hits = []
        for name, rx, w in COMPILED:
            if rx.search(text):
                hits.append(name)
                keep *= 1 - w
        score = round(1 - keep, 4)
        return score, int(score >= self.threshold), True, ",".join(hits)
