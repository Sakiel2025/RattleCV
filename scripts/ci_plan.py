"""Plan checks from Git objects. Requires Python 3.11+, no project imports."""
import ast
import html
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
MODES = ("light", "automation", "runtime", "full")
WORKFLOW = re.compile(r"\.github/workflows/[^/]+\.ya?ml")
DISPLAY = re.compile(
    r"name|run-name|jobs/[^/]+/steps/[0-9]+/name|"
    r"on/workflow_(?:dispatch|call)/inputs/[^/]+/description"
)


def workflow_display_only(old, new, *, allow_settings=False):
    """Compare YAML nodes, retaining executable scalars, including shell comments."""
    try:
        import yaml
    except ImportError:
        return False

    def normalize(node, path=()):
        if isinstance(node, yaml.MappingNode):
            items = {}
            for key, value in node.value:
                if (not isinstance(key, yaml.ScalarNode) or key.value in items
                        or "/" in key.value or key.value == "<<"):
                    raise ValueError("Ambiguous YAML key")
                field = (*path, key.value)
                location = "/".join(field)
                if (allow_settings and isinstance(value, yaml.ScalarNode)
                        and value.style is None and (
                            (location == "on/workflow_dispatch/inputs/dry_run/default"
                             and value.value in {"true", "false"})
                            or (re.fullmatch(r"jobs/[^/]+/timeout-minutes", location)
                                and re.fullmatch(r"[1-9][0-9]{0,2}", value.value)
                                and int(value.value) <= 360)
                            or (re.fullmatch(r"jobs/[^/]+/steps/[0-9]+/with/retention-days", location)
                                and re.fullmatch(r"[1-9]|[1-8][0-9]|90", value.value)))):
                    items[key.value] = ("setting",)
                elif (DISPLAY.fullmatch(location) and isinstance(value, yaml.ScalarNode)
                        and value.tag == "tag:yaml.org,2002:str" and value.value.strip()
                        and "\n" not in value.value and "${{" not in value.value):
                    items[key.value] = ("display",)
                else:
                    items[key.value] = normalize(value, field)
            return ("mapping", tuple(items.items()))
        if isinstance(node, yaml.SequenceNode):
            return ("sequence", tuple(normalize(v, (*path, str(i)))
                                      for i, v in enumerate(node.value)))
        return ("scalar", node.tag, node.style, node.value)

    def parse(text):
        # No aliases, tags or directives. Never expand a reference into a display field.
        if any(isinstance(t, (yaml.tokens.AnchorToken, yaml.tokens.AliasToken,
                              yaml.tokens.TagToken, yaml.tokens.DirectiveToken))
               for t in yaml.scan(text)):
            raise ValueError("Unsupported YAML feature")
        root = yaml.compose(text, Loader=yaml.SafeLoader)
        if not isinstance(root, yaml.MappingNode):
            raise ValueError("Expected a workflow mapping")
        return normalize(root)

    try:
        return parse(old) == parse(new)
    except (yaml.YAMLError, ValueError, RecursionError):
        return False


def python_format_only(old, new, *, test_file=False):
    """Compare compiled sources after masking only existing documentation and test labels."""
    def normalized(text):
        tree = ast.parse(text, type_comments=True)
        # Docstrings may contain executable examples or be read by the module.
        docs = not re.search(r"__doc__|\b(?:doctest|getdoc)\b|>>>", text)
        labels = test_file and not any(
            (isinstance(n, ast.Name) and n.id == "print" and not isinstance(n.ctx, ast.Load))
            or (isinstance(n, ast.arg) and n.arg == "print")
            or getattr(n, "name", None) in {"print", "*"} or getattr(n, "asname", None) == "print"
            for n in ast.walk(tree)
        )
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if docs and ast.get_docstring(node, clean=False) is not None:
                node.body[0].value.value = "<docstring>"
            if (labels and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.name.startswith("test_") and isinstance(node.body[-1], ast.Expr)):
                call = node.body[-1].value
                if (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                        and call.func.id == "print" and not call.keywords and len(call.args) == 1
                        and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str)
                        and re.fullmatch(r"[ \t]*\[PASS\] [^\r\n]+", call.args[0].value)):
                    call.args[0].value = "[PASS] <label>"
        return ast.dump(tree)

    for text in (old, new):
        if text.startswith("#!") or re.search(r"coding[:=]", "\n".join(text.splitlines()[:2])):
            return False
        compile(text, "<ci>", "exec")
    return normalized(old) == normalized(new)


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


def classify(base, tip, report=None):
    raw = git("diff", "--raw", "-z", "--no-renames", base, tip, "--").split(b"\0")
    if raw == [b""]:
        return "full"
    mode = "light"
    old_versions = None
    for header, name in zip(raw[:-1:2], raw[1::2], strict=True):
        src, dst, _, _, status = header.decode().split()
        path = name.decode()
        selected = "full"
        reason = "Unclassified change or non-regular file operation"
        if dst == "100644" and (src, status) in {(":100644", "M"), (":000000", "A")}:
            if status == "M" and WORKFLOW.fullmatch(path):
                old, new = read(base, path), read(tip, path)
                if workflow_display_only(old, new):
                    selected = "light"
                    reason = "Workflow labels, comments or formatting only"
                elif (path in {".github/workflows/publish.yml", ".github/workflows/verify.yml"}
                      and workflow_display_only(old, new, allow_settings=True)):
                    selected = "automation"
                    reason = "Release default, job timeout or artifact retention"
                else:
                    reason = "Workflow logic or unsupported YAML change"
            elif status == "M" and path == "scripts/release.py":
                selected = "automation"
                reason = "Release candidate and registry archive tooling"
            elif path in VERSION_FILES:
                reason = "Build or dependency settings"
                if old_versions is None:
                    old_versions = versions(base)
                current = versions(tip, require_module=bool(old_versions[1]))
                if version_only(path, read(base, path), read(tip, path), old_versions, current):
                    selected = "light"
                    reason = "Version declaration only"
                elif path == INIT:
                    selected = ("light" if python_format_only(read(base, path), read(tip, path))
                                else "runtime")
                    reason = "Python documentation or formatting" if selected == "light" else "Python package entry point"
                elif path == TOML:
                    before, after = (tomllib.loads(read(ref, path)) for ref in (base, tip))
                    if repr(before) == repr(after):
                        selected = "light"
                        reason = "TOML comments or formatting only"
                    else:
                        for project in (before["project"], after["project"]):
                            for key in ("description", "keywords", "urls", "classifiers", "version"):
                                project.pop(key, None)
                        if repr(before) == repr(after):
                            selected = "runtime"  # Rebuild and inspect the published metadata.
                            reason = "Package metadata needs wheel validation"
            elif path in {"README.md", "README.zh-CN.md"} or (
                    path.startswith(("docs/", "benchmarks/")) and path.endswith(".md")):
                check_doc(tip, path, read(tip, path))
                selected = "light"
                reason = "Documentation links"
            elif re.fullmatch(r"docs/assets/[^/]+\.(png|gif)", path):
                data = git("show", f"{tip}:{path}")
                if not data.startswith((b"\x89PNG\r\n\x1a\n", b"GIF87a", b"GIF89a")):
                    raise ValueError(f"Invalid image: {path}")
                selected = "light"
                reason = "Documentation image"
            elif re.fullmatch(r"benchmarks/results/[^/]+\.json", path):
                if not isinstance(json.loads(read(tip, path)), (dict, list)):
                    raise ValueError(f"Invalid benchmark report: {path}")
                selected = "light"
                reason = "Benchmark report"
            elif status == "M" and re.fullmatch(r"python/(?:rattlecv/)?[a-zA-Z0-9_]+\.py", path):
                wording = python_format_only(read(base, path), read(tip, path),
                                             test_file=path.startswith("python/test_"))
                selected = "light" if wording else "runtime"
                reason = "Python docs, test labels or formatting" if wording else "Python code"
            elif status == "M" and path == "native/bridge.c":
                selected = "runtime"
                reason = "Native bridge"
            elif path.endswith((".rt", ".antt")):
                reason = "Rattle implementation or proof"
            elif path.startswith("scripts/"):
                reason = "Build, verification or automation script"
        print(f"{selected}: {ascii(path)} ({reason})")
        if report is not None:
            report.add((selected, path, reason))
        mode = max(mode, selected, key=MODES.index)
    return mode


def plan(env, report=None):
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
            return classify(base, tip, report)
        pr = payload["pull_request"]
        base, head = pr["base"]["sha"], pr["head"]["sha"]
        common = git("merge-base", base, head).decode().strip()
        if git("show", "-s", "--format=%P", tip).decode().split() != [base, head]:
            return "full"
        proposed = classify(common, head, report)
        merged = classify(base, tip, report)
        return merged if proposed == merged else "full"
    except subprocess.CalledProcessError:
        print("Incomplete Git history, requesting full verification")
        return "full"


if __name__ == "__main__":
    report = set()
    mode = plan(os.environ, report)
    if report and os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            print("### Changed files and required checks\n<pre>", file=summary)
            for level, path, reason in sorted(report, key=lambda r: -MODES.index(r[0]))[:50]:
                print(f"{level:10} {html.escape(ascii(path[:240]))} — {reason}", file=summary)
            if len(report) > 50:
                print("More changes in the plan log.", file=summary)
            print("</pre>", file=summary)
    print(f"Selected: {mode}")
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        print(f"mode={mode}", file=out)
        if any(level == "automation" or (level == "full" and WORKFLOW.fullmatch(name))
               for level, name, _ in report):
            print("check_automation=true", file=out)
