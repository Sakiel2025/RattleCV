"""Match AnTT errors to the theorem enclosing each reported source location."""
import re
import sys
from pathlib import Path


def rejected(report: str, source: str, theorem: str) -> bool:
    if "Checking the theorem of " not in report:
        return False
    owners = {}
    current = None
    for number, line in enumerate(source.splitlines(), 1):
        if line and not line[0].isspace():
            current = theorem if line.startswith(theorem + " ") else None
        if current and line.strip():
            owners[number] = current
    errors = re.split(r"(?m)^error: ", report)[1:]
    for error in errors:
        if not error.startswith("prove a part of the goal as a lemma of its own"):
            return False
        location = re.search(r"--> (?:[^\n]+/)?vision/proofs/Lib\.antt:(\d+):\d+", error)
        if not location or owners.get(int(location[1])) != theorem:
            return False
    return bool(errors)


if __name__ == "__main__":
    report, source, theorem = sys.argv[1:]
    sys.exit(0 if rejected(Path(report).read_text(encoding="utf8", errors="replace"),
                           Path(source).read_text(encoding="utf8"), theorem) else 1)
