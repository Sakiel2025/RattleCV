"""Prepare an identical candidate on each runner, or archive an existing tag."""
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from ci_plan import INIT, MODULE, TOML, bazel_version, git, versions


def key(value):
    number = r"(0|[1-9][0-9]*)"
    match = re.fullmatch(r"\.".join([number] * 3) + rf"(?:(a|b|rc){number})?", value)
    if not match:
        raise ValueError("Expected X.Y.Z with optional aN, bN or rcN")
    major, minor, patch, stage, serial = match.groups()
    return (int(major), int(minor), int(patch), ("a", "b", "rc", None).index(stage),
            int(serial or 0))


def prepare(version):
    order = key(version)
    old, module = versions("HEAD", require_module=True)
    if order < key(old):
        raise ValueError(f"Cannot downgrade {old} to {version}")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Release preparation requires a clean tracked tree")
    if old != version:
        edits = {
            TOML: (f'version = "{old}"', f'version = "{version}"'),
            INIT: (f'__version__ = "{old}"', f'__version__ = "{version}"'),
            MODULE: (f'module(name = "rattlecv", version = "{module}")',
                     f'module(name = "rattlecv", version = "{bazel_version(version)}")'),
        }
        pending = {}
        for name, (before, after) in edits.items():
            text = Path(name).read_bytes()
            if text.splitlines().count(before.encode()) != 1 or text.count(before.encode()) != 1:
                raise ValueError(f"Ambiguous declaration in {name}")
            pending[name] = text.replace(before.encode(), after.encode())
        for name, data in pending.items():
            Path(name).write_bytes(data)
        git("add", "--", *pending)
        # Identical parent, tree, identity, date and message produce the same Git object.
        date = f"@{int(git('show', '-s', '--format=%ct', 'HEAD')) + 1} +0000"
        env = os.environ.copy()
        for role in ("AUTHOR", "COMMITTER"):
            env[f"GIT_{role}_NAME"] = "github-actions[bot]"
            env[f"GIT_{role}_EMAIL"] = "41898282+github-actions[bot]@users.noreply.github.com"
            env[f"GIT_{role}_DATE"] = date
        sha = subprocess.check_output(
            ["git", "commit-tree", git("write-tree").decode().strip(), "-p", "HEAD",
             "-m", f"chore(release): v{version}"], env=env).decode().strip()
        git("checkout", "--detach", "-q", sha)
    versions("HEAD", f"v{version}", require_module=True)
    return git("rev-parse", "HEAD").decode().strip()


def archive(version, directory, tag=None):
    key(version)
    versions("HEAD", f"v{version}", require_module=True)
    directory.mkdir(parents=True, exist_ok=True)
    prefix = f"rattlecv-{bazel_version(version)}"
    path = directory / f"{prefix}.tar.gz"
    git("archive", "--format=tar.gz", f"--prefix={prefix}/", f"--output={path}", "HEAD")
    sha = hashlib.sha256(path.read_bytes())
    digest = sha.hexdigest()
    (directory / f"{path.name}.sha256").write_text(f"{digest}  {path.name}\n", encoding="ascii")
    print(f"{path.name} SHA-256 {digest}")
    repo = os.environ.get("GITHUB_REPOSITORY", "Sakiel2025/RattleCV")
    tag = tag or f"v{version}"
    if tag not in {version, f"v{version}"}:
        raise ValueError("Tag does not match archive version")
    entry = {
        "integrity": "sha256-" + base64.b64encode(sha.digest()).decode(),
        "url": f"https://github.com/{repo}/releases/download/{tag}/{path.name}",
        "strip_prefix": prefix,
    }
    (directory / "source.json").write_text(json.dumps(entry, indent=4) + "\n", encoding="ascii")


if __name__ == "__main__":
    command, version = sys.argv[1:]
    if command == "prepare":
        print(prepare(version))
    elif command == "archive":
        tag = os.getenv("GITHUB_REF_NAME") if os.getenv("GITHUB_EVENT_NAME") == "release" else None
        archive(version, Path("release-assets"), tag)
    else:
        raise SystemExit("Expected prepare or archive")
