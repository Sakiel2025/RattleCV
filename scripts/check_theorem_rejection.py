"""Match AnTT errors to the theorem enclosing each reported source location.

A control counts only when every reported error is a goal that a tactic inside the named
theorem left unproved: either a search that stopped at its budget, or one that found no proof.
Type errors, unknown names, parse failures and timeouts are not accepted.
"""
import re
import sys
from pathlib import Path

UNPROVED_GOAL = (
    "prove a part of the goal as a lemma of its own",
    "list a lemma about the terms that it did not look into",
    "check the values shown by hand",
)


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
        first_line = error.splitlines()[0] if error else ""
        if not (error.startswith(UNPROVED_GOAL) or "— `grind` found no proof." in first_line):
            return False
        location = re.search(r"--> (?:[^\n]+/)?vision/proofs/Lib\.antt:(\d+):\d+", error)
        if not location or owners.get(int(location[1])) != theorem:
            return False
    return bool(errors)


if __name__ == "__main__":
    report, source, theorem = sys.argv[1:]
    sys.exit(0 if rejected(Path(report).read_text(encoding="utf8", errors="replace"),
                           Path(source).read_text(encoding="utf8"), theorem) else 1)
