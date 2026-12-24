"""Plan checks from Git objects. Requires Python 3.11+, no project imports."""
import ast
import json
import os
import posixpath
from pathlib import Path
import re
import subprocess
import tomllib
from urllib.parse import unquote

MODULE = "MODULE.bazel"
INIT = "python/rattlecv/__init__.py"
TOML = "pyproject.toml"
VERSION_FILES = {MODULE, INIT, TOML}
VERSION = r"[0-9]+\.[0-9]+\.[0-9]+(?:(?:a|b|rc)[0-9]+)?"
ROOT = re.compile(r'module\(name = "rattlecv"(?:, version = "([0-9a-z.-]+)")?\)')
NOTE = ("# The version in pyproject.toml, written the way Bazel sorts before "
        "0.6.0. It would sort 0.6.0a2 after 0.6.0.\n")
MODES = ("light", "runtime", "full")


def git(*args):
    return subprocess.check_output(["git", *args])


def read(ref, path):
    return git("show", f"{ref}:{path}").decode()


def bazel_version(version):
    if not re.fullmatch(VERSION, version):
        raise ValueError(f"Unsupported Python version: {version}")
    return re.sub(r"(a|b|rc)([0-9]+)$",
                  lambda m: "-" + {"a": "alpha", "b": "beta", "rc": "rc"}[m[1]] + "." + m[2],
                  version)


def versions(ref, tag="", require_module=False):
    version = tomllib.loads(read(ref, TOML))["project"]["version"]
    expected = bazel_version(version)
    tree = ast.parse(read(ref, INIT))
    values = [ast.literal_eval(node.value) for node in tree.body
              if isinstance(node, ast.Assign) and any(
                  isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets)]
    root = read(ref, MODULE)
    entries = re.findall(r"(?m)^module\(.*$", root)
    match = ROOT.fullmatch(entries[0]) if len(entries) == 1 else None
    if not match or values != [version] or ((match[1] or require_module) and match[1] != expected):
        raise ValueError(f"Version mismatch: project={version}, Python={values}, Bazel={entries}")
    if tag and tag.removeprefix("v") != version:
        raise ValueError(f"Tag {tag} does not match {version}")
    print(f"Python {version}, Bazel {match[1] or 'not yet declared'}")
    return version, match[1]


def version_only(path, old, new, before, after):
    if path == MODULE:
        def declaration(v):
            suffix = f', version = "{v}"' if v else ""
            return f'module(name = "rattlecv"{suffix})\n'

        if not before[1] and new.startswith(NOTE):
            new = new[len(NOTE):]
        return (bool(after[1]) and old.startswith(declaration(before[1]))
                and new == declaration(after[1]) + old[len(declaration(before[1])):])
    key = "version" if path == TOML else "__version__"
    line = f'{key} = "{before[0]}"\n'
    return (before[0] != after[0] and old.splitlines(keepends=True).count(line) == 1
            and new == old.replace(line, f'{key} = "{after[0]}"\n', 1))


def check_doc(ref, path, text):
    if not text.strip():
        raise ValueError(f"Empty document: {path}")
    # Only check local inline destinations, never fetch URLs from a PR.
    paths = set(git("ls-tree", "-rzt", "--name-only", ref).decode().split("\0"))
    for dest in re.findall(r"\]\(([^()\s]+)\)", re.sub(r"(?s)\x60{3}.*?\x60{3}", "", text)):
        dest = unquote(dest.split("#")[0].split("?")[0])
        if not dest or re.match(r"^[a-zA-Z]+:|^/", dest):
            continue
        target = posixpath.normpath(posixpath.join(posixpath.dirname(path), dest))
        if target != "." and target not in paths:
            raise ValueError(f"{path}: missing link {dest}")


def classify(base, tip):
    raw = git("diff", "--raw", "-z", "--no-renames", base, tip, "--").split(b"\0")
    if raw == [b""]:
        return "full"
    mode = "light"
    old_versions = None
    for header, name in zip(raw[:-1:2], raw[1::2], strict=True):
        src, dst, _, _, status = header.decode().split()
        path = name.decode()
        selected = "full"
        if dst == "100644" and (src, status) in {(":100644", "M"), (":000000", "A")}:
            if path in VERSION_FILES:
                if old_versions is None:
                    old_versions = versions(base)
                current = versions(tip, require_module=bool(old_versions[1]))
                if version_only(path, read(base, path), read(tip, path), old_versions, current):
                    selected = "light"
                elif path == INIT:
                    selected = "runtime"
            elif path in {"README.md", "README.zh-CN.md"} or (
                    path.startswith("docs/") and path.endswith(".md")):
                check_doc(tip, path, read(tip, path))
                selected = "light"
            elif re.fullmatch(r"docs/assets/[^/]+\.(png|gif)", path):
                data = git("show", f"{tip}:{path}")
                if not data.startswith((b"\x89PNG\r\n\x1a\n", b"GIF87a", b"GIF89a")):
                    raise ValueError(f"Invalid image: {path}")
                selected = "light"
            elif re.fullmatch(r"benchmarks/results/[^/]+\.json", path):
                if not isinstance(json.loads(read(tip, path)), (dict, list)):
                    raise ValueError(f"Invalid benchmark report: {path}")
                selected = "light"
            elif status == "M" and (re.fullmatch(r"python/(?:rattlecv/)?[a-zA-Z0-9_]+\.py", path)
                                    or path == "native/bridge.c"):
                selected = "runtime"
        print(f"{selected}: {ascii(path)}")
        mode = max(mode, selected, key=MODES.index)
    return mode


def plan(env):
    event = env["GITHUB_EVENT_NAME"]
    if (env.get("FORCE_FULL") == "1" or env.get("GITHUB_REF_TYPE") == "tag"
            or event not in {"push", "pull_request"}):
        return "full"
    payload = json.loads(Path(env["GITHUB_EVENT_PATH"]).read_text())
    tip = env["GITHUB_SHA"]
    try:
        if event == "push":
            base = payload["before"]
            if payload.get("forced") or not base.strip("0"):
                return "full"
            git("merge-base", "--is-ancestor", base, tip)
            return classify(base, tip)
        pr = payload["pull_request"]
        base, head = pr["base"]["sha"], pr["head"]["sha"]
        common = git("merge-base", base, head).decode().strip()
        if git("show", "-s", "--format=%P", tip).decode().split() != [base, head]:
            return "full"
        proposed = classify(common, head)
        merged = classify(base, tip)
        return merged if proposed == merged else "full"
    except subprocess.CalledProcessError:
        print("Incomplete Git history, requesting full verification")
        return "full"


if __name__ == "__main__":
    mode = plan(os.environ)
    print(f"Selected: {mode}")
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        print(f"mode={mode}", file=out)
