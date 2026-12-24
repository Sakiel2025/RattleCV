"""Check the explicit test commands and direct Rattle targets on every run."""
from pathlib import Path
import os
import re

from ci_plan import git, versions


def check_inventory():
    workflow = Path(".github/workflows/verify.yml").read_text(encoding="utf-8")
    verify = Path("scripts/verify.sh").read_text()
    files = git("ls-files", "-z").decode().split("\0")
    tests = {p for p in files if re.fullmatch(r"python/(?:.*/)?(?:test_.*|.*_test)\.py", p)}
    registered = set(re.findall(
        r"(?m)^\s*(?:PYTHONPATH=python )?python3? (python/\S+\.py)(?=\s|$)", workflow))
    if tests != registered:
        raise ValueError(f"Update Python CI commands: {sorted(tests ^ registered)}")

    # Direct rules only. Macro-generated targets need an explicit integration check.
    for path in files:
        if Path(path).name not in {"BUILD", "BUILD.bazel"}:
            continue
        package = path.rpartition("/")[0]
        contents = Path(path).read_text()
        for name in re.findall(r'rattle_(?:library|test|binary)\(\s*name\s*=\s*"([^"]+)"', contents):
            label = f"//{package}:{name}"
            if label not in verify.split():
                raise ValueError(f"Register {label} in scripts/verify.sh")


if __name__ == "__main__":
    tag = os.getenv("GITHUB_REF_NAME", "") if os.getenv("GITHUB_REF_TYPE") == "tag" else ""
    versions("HEAD", tag)
    check_inventory()
