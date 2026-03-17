from __future__ import annotations

import subprocess
import sys


def main() -> int:
    commands = [
        [sys.executable, "scripts/fetch_reddit.py"],
        [sys.executable, "scripts/classify_posts.py"],
    ]

    for command in commands:
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0:
            return completed.returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
