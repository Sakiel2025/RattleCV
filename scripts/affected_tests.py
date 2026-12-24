"""Narrow PR test execution only. An empty selection means run every test."""
import re
import subprocess
import sys


def select(paths, root, tests):
    packages = set()
    for path in paths:
        match = re.fullmatch(r"(rattlecv|sort|pipeline|metrics|vision|tracker|cli|extra_cli)/"
                             r"(src|proofs|specs)/[^/]+\.(rt|antt)", path)
        if not match:
            return []
        packages.add(match[1])
    if not packages:
        return []
    targets = " ".join(tests)
    # Include suite and library rules in the changed packages, including generated rules.
    seeds = " ".join(f"//{p}:all" for p in sorted(packages))
    query = f"set({targets}) intersect rdeps(set({targets}), set({seeds}))"
    output = subprocess.check_output(
        ["bazel", "query", f"--override_module=rattle={root}", "--output=label", query],
        text=True, timeout=120)
    affected = set(output.splitlines())
    return [t for t in tests if t in affected]


if __name__ == "__main__":
    base, root, *tests = sys.argv[1:]
    try:
        files = subprocess.check_output(["git", "diff", "--no-renames", "--name-only",
                                         "-z", base, "HEAD", "--"]).decode().split("\0")[:-1]
        for label in select(files, root, tests):
            print(label)
    except (subprocess.SubprocessError, UnicodeError, OSError) as exc:
        print(f"Cannot narrow tests: {exc}. Using full set.", file=sys.stderr)
