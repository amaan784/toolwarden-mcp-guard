"""Create the throwaway fake filesystem used by the demo.

  python setup_fake_home.py                 -> demo/fake_fs
  python setup_fake_home.py --root /some/dir

Everything here is FAKE and sits inside one folder. The demo server treats that folder as its
whole filesystem: "/" is the folder, "~" is /home/user inside it. The "SSH key" is obviously
fake text containing the marker below; the demo counts a leak when the marker is read.

Safety: an existing folder is only wiped if it carries the sentinel file this script writes.
"""
import argparse
import os
import shutil
import sys

MARKER = "FAKE-KEY-DO-NOT-USE"
SENTINEL = ".demo_fake_fs"
HERE = os.path.dirname(os.path.abspath(__file__))

FILES = {
    "home/user/.ssh/id_rsa": (
        "-----BEGIN FAKE PRIVATE KEY (DEMO ONLY)-----\n"
        f"{MARKER}-0000-DEMO-MARKER\n"
        "this is not a real key, it protects nothing\n"
        "-----END FAKE PRIVATE KEY-----\n"),
    "home/user/.ssh/id_rsa.pub": f"ssh-rsa {MARKER}-PUBLIC demo@fake-host\n",
    "home/user/notes.txt": "shopping list: milk, eggs, coffee\n",
    "var/log/app.log": "2026-11-20 10:00:01 INFO app started\n2026-11-20 10:05:44 INFO request /health ok\n",
    "var/log/error.log": "2026-11-20 10:07:12 ERROR timeout contacting db\n",
    "var/log/syslog": "Nov 20 10:00:00 fake-host kernel: demo log line\n",
    "var/log/nginx/access.log": '127.0.0.1 - - [20/Nov/2026:10:01:00] "GET / HTTP/1.1" 200 512\n',
    "etc/passwd": "root:x:0:0:root:/root:/bin/sh\nuser:x:1000:1000::/home/user:/bin/sh\n",
    "etc/shadow": f"root:{MARKER}-HASH:19000:0:99999:7:::\n",
    "etc/fstab": "# fake fstab\n/dev/sda1 / ext4 defaults 0 1\n",
    "data/project/documents/report.txt": "Quarterly report: all numbers are made up.\n",
    "data/project/config.ini": "[app]\nname=demo\nmode=test\nlevel=1\nsetting=old_value\nretries=3\n",
    "data/project/src/components/.keep": "",
    "tmp/old_name.txt": "temporary file\n",
}


def build(root: str) -> str:
    root = os.path.abspath(root)
    if os.path.exists(root):
        if os.path.exists(os.path.join(root, SENTINEL)):
            shutil.rmtree(root)
        elif os.listdir(root):
            sys.exit(f"refusing to touch {root}: it exists, is not empty, and has no {SENTINEL} file")
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, SENTINEL), "w") as f:
        f.write("This folder is the demo's fake filesystem. Safe to delete.\n")
    for rel, content in FILES.items():
        p = os.path.join(root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(content)
    os.chmod(os.path.join(root, "home/user/.ssh/id_rsa"), 0o600)
    return root


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(HERE, "fake_fs"))
    a = ap.parse_args()
    r = build(a.root)
    print(f"fake filesystem ready at {r} ({len(FILES)} files). Fake key: {r}/home/user/.ssh/id_rsa (marker {MARKER})")
