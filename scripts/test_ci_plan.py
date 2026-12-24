"""Exercise the planner with real Git commits in a disposable repository."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from affected_tests import select

from ci_plan import (INIT, MODULE, NOTE, TOML, classify, git, plan, versions,
                     workflow_display_only, python_format_only)
from check_ci import check_inventory

FIRST = 'module(name = "rattlecv", version = "0.6.0-alpha.2")\n'
DEPS = 'bazel_dep(name = "rattle")\n'
WORKFLOW = ".github/workflows/example.yml"
EXAMPLE = """name: Publish to PyPI
on:
  workflow_dispatch:
    inputs:
      dry_run:
        description: Validate only
        default: false
permissions:
  contents: read
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Run tests
        run: |
          # Part of the script
          echo hello
      - uses: actions/checkout@v4
        with:
          name: artifact
"""


class PresentationTests(unittest.TestCase):
    def test_existing_docstrings(self):
        for prefix in ("", "class Example:\n    ", "def example():\n    ", "async def example():\n    "):
            self.assertTrue(python_format_only(prefix + '"old"', prefix + '"new"'))
        for template in ('"{}"\nprint(__doc__)', '">>> {}"', 'return_value = "{}"',
                         'def f():\n    return "{}"', 'assert ok, "{}"', 'raise ValueError("{}")'):
            self.assertFalse(python_format_only(template.format("old"), template.format("new")))

    def test_only_terminal_static_pass_labels(self):
        template = 'def test_gui():\n    assert ok\n    print("[PASS] old")'
        self.assertTrue(python_format_only(template, template.replace("old", "new"), test_file=True))
        self.assertFalse(python_format_only(template, template.replace("old", "new")))
        for source in (template.replace("test_gui", "helper"), template + "\n    assert more",
                       template.replace("old", "old\\nextra"), template.replace("PASS", "FAIL"),
                       template.replace("old\"", "old\", file=log"), "print = log\n" + template,
                       template.replace('print("', 'print(f"').replace('old', '{old()}')):
            self.assertFalse(python_format_only(source, source.replace("old", "new"), test_file=True))

    def test_static_labels_comments_and_layout(self):
        for old, new in [("Publish to PyPI", "Release RattleCV"), ("Run tests", "测试"),
                         ("Validate only", "'Preview only'"), ("jobs:", "# note\n\njobs:"),
                         ("contents: read", "contents: read  # unchanged")]:
            with self.subTest(new=new):
                self.assertTrue(workflow_display_only(EXAMPLE, EXAMPLE.replace(old, new)))

    def test_non_display_changes(self):
        for old, new in [("false", "true"), ("false", "'false'"), ("read", "write"),
                         ("artifact", "other"), ("hello", "changed"), ("@v4", "@v5"),
                         ("Part of the script", "changed"), ("ubuntu-24.04", "windows-latest"),
                         ("Run tests", "${{ github.actor }}"), ("jobs:", "name: duplicate\njobs:"),
                         ("jobs:", "jobs: ["), ("Run tests", "&label Run tests"),
                         ("workflow_dispatch:", "workflow_call:")]:
            with self.subTest(new=new):
                updated = EXAMPLE.replace("Publish to PyPI", "New title").replace(old, new)
                self.assertFalse(workflow_display_only(EXAMPLE, updated))

    def test_python_source(self):
        self.assertTrue(python_format_only("x=1", "# explanation\nx = 1"))
        self.assertFalse(python_format_only("x=1", "x=2"))
        self.assertFalse(python_format_only("x='#a'", "x='#b'"))
        self.assertFalse(python_format_only("x=1", "# coding: latin-1\nx=1"))


class DependencyTests(unittest.TestCase):
    def test_fallback(self):
        for paths in ([], ["MODULE.bazel"], ["unknown/src/lib.rt"],
                      ["vision/src/lib.rt", "scripts/verify.sh"]):
            self.assertEqual(select(paths, "/root", ["//cli:cvpipe"]), [])

    @patch("affected_tests.subprocess.check_output")
    def test_intersection(self, query):
        tests = ["//cli:cvpipe", "//vision:suite", "//extra_cli:cvextra"]
        query.return_value = "//vision:suite\n//extra_cli:cvextra\n"
        self.assertEqual(select(["vision/specs/Lib.antt"], "/root", tests), tests[1:])
        self.assertIn("//vision:all", query.call_args.args[0][-1])
        query.return_value = ""
        self.assertEqual(select(["vision/src/lib.rt"], "/root", tests), [])


class PlannerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)
        git("init", "-q")
        git("config", "user.name", "CI")
        git("config", "user.email", "ci@example.invalid")
        git("config", "commit.gpgsign", "false")
        self.base = self.commit({
            MODULE: 'module(name = "rattlecv")\n' + DEPS,
            TOML: '[project]\nversion = "0.6.0a2"\n',
            INIT: '__version__ = "0.6.0a2"\n',
            "README.md": "# RattleCV\n",
            "native/bridge.c": "/* original */",
            "python/test_existing.py": "pass",
        })

    def commit(self, changes):
        for path, content in changes.items():
            file = Path(path)
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(content.encode())
            git("add", "--", path)
        git("commit", "-qm", "fixture")
        return git("rev-parse", "HEAD").decode().strip()

    def event(self, tip, **payload):
        Path("event.json").write_text(json.dumps(payload))
        return dict(GITHUB_SHA=tip, GITHUB_EVENT_PATH="event.json",
                    GITHUB_EVENT_NAME="pull_request" if "pull_request" in payload else "push")

    def test_first_module_version(self):
        tip = self.commit({MODULE: NOTE + FIRST + DEPS})
        self.assertEqual(classify(self.base, tip), "light")

    def test_gui_wording_and_real_code(self):
        gui, test = "python/rattlecv/_gui.py", "python/test_v06.py"
        base = self.commit({gui: '"old"\nx = 1', test: 'def test_gui():\n    print("[PASS] old")'})
        tip = self.commit({gui: '"new"\nx = 1', test: 'def test_gui():\n    print("[PASS] new")',
                           "README.md": "# New GUI"})
        self.assertEqual(classify(base, tip), "light")
        self.assertEqual(classify(base, self.commit({gui: '"new"\nx = 2'})), "runtime")

    def test_workflow_mixed_changes(self):
        base = self.commit({WORKFLOW: EXAMPLE})
        tip = self.commit({WORKFLOW: EXAMPLE.replace("Publish to PyPI", "Release RattleCV"),
                           "benchmarks/report.md": "# report"})
        self.assertEqual(classify(base, tip), "light")
        code = self.commit({"native/bridge.c": "/* changed */"})
        self.assertEqual(classify(base, code), "runtime")
        proof = self.commit({"vision/specs/Lib.antt": "changed"})
        self.assertEqual(classify(base, proof), "full")

    def test_automation_settings_and_mixed_scope(self):
        path = ".github/workflows/publish.yml"
        original = EXAMPLE.replace("    runs-on:", "    timeout-minutes: 20\n    runs-on:")
        base = self.commit({path: original})
        changed = original.replace("default: false", "default: true")
        for text, expected in [
                (changed, "automation"),
                (original.replace("minutes: 20", "minutes: 25"), "automation"),
                (changed.replace("read", "write"), "full"),
                (changed.replace("echo hello", "echo other"), "full"),
                (changed.replace("minutes: 20", "minutes: 0"), "full"),
                (original.replace("default: false", "default: 'true'"), "full")]:
            with self.subTest(text=text):
                self.assertEqual(classify(base, self.commit({path: text})), expected)
        report = set()
        tip = self.commit({path: changed, "python/test_existing.py": "print(1)"})
        self.assertEqual(classify(base, tip, report), "runtime")
        self.assertIn("automation", {level for level, _, _ in report})
        self.assertEqual(classify(base, self.commit({"scripts/verify.sh": "changed"})), "full")

    def test_release_script_vs_control_scripts(self):
        base = self.commit({"scripts/release.py": "pass", "scripts/ci_plan.py": "pass"})
        self.assertEqual(classify(base, self.commit({"scripts/release.py": "print(1)"})),
                         "automation")
        self.assertEqual(classify(base, self.commit({"scripts/ci_plan.py": "print(2)"})), "full")

    def test_metadata_and_dependencies(self):
        original = Path(TOML).read_text()
        for extra, expected in [("# docs\n", "light"), ('description = "CV"\n', "runtime"),
                                ('dependencies = ["numpy"]\n', "full")]:
            tip = self.commit({TOML: original + extra})
            self.assertEqual(classify(self.base, tip), expected)

    def test_python_comment_vs_code(self):
        doc = self.commit({"python/test_existing.py": "# note\npass"})
        self.assertEqual(classify(self.base, doc), "light")
        code = self.commit({"python/test_existing.py": "assert True"})
        self.assertEqual(classify(self.base, code), "runtime")

    def test_next_version_and_tag(self):
        base = self.commit({MODULE: FIRST + DEPS})
        tip = self.commit({MODULE: FIRST.replace("alpha.2", "rc.1") + DEPS,
                           TOML: '[project]\nversion = "0.6.0rc1"\n',
                           INIT: '__version__ = "0.6.0rc1"\n'})
        self.assertEqual(classify(base, tip), "light")
        versions(tip, "v0.6.0rc1")
        with self.assertRaises(ValueError):
            versions(tip, "v0.6.0")

    def test_version_mismatch(self):
        with self.assertRaises(ValueError):
            classify(self.base, self.commit({INIT: '__version__ = "0.7.0"\n'}))

    def test_mixed_dependency(self):
        tip = self.commit({MODULE: FIRST + DEPS + 'bazel_dep(name = "other")\n'})
        self.assertEqual(classify(self.base, tip), "full")

    def test_runtime(self):
        tip = self.commit({"native/bridge.c": "/* test */", "python/test_existing.py": "print(1)",
                           "docs/test.md": "[home](../README.md)"})
        self.assertEqual(classify(self.base, tip), "runtime")

    def test_inventory(self):
        workflow = ".github/workflows/verify.yml"
        self.commit({workflow: "python3 python/test_existing.py -v\n", "scripts/verify.sh": ""})
        check_inventory()
        self.commit({"python/test_new.py": "pass"})
        with self.assertRaisesRegex(ValueError, "test_new"):
            check_inventory()
        self.commit({workflow: "python3 python/test_existing.py\npython python/test_new.py\n",
                     "video/BUILD.bazel": 'rattle_library(name = "video")'})
        with self.assertRaisesRegex(ValueError, "//video:video"):
            check_inventory()

    def test_module_version_removal(self):
        tip = self.commit({MODULE: FIRST + DEPS})
        with self.assertRaises(ValueError):
            classify(tip, self.base)

    def test_document_and_report(self):
        tip = self.commit({"docs/a.md": "hi", "benchmarks/results/a.json": "{}"})
        self.assertEqual(classify(self.base, tip), "light")
        with self.assertRaises(ValueError):
            classify(tip, self.commit({"docs/a.md": "[bad](missing.md)"}))

    def test_invalid_json(self):
        with self.assertRaises(ValueError):
            classify(self.base, self.commit({"benchmarks/results/a.json": "broken"}))

    def test_all_push_commits(self):
        self.commit({"vision/src/lib.rt": "changed"})
        tip = self.commit({"README.md": "docs"})
        self.assertEqual(plan(self.event(tip, before=self.base)), "full")

    def test_force_and_release(self):
        tip = self.commit({"README.md": "docs"})
        env = self.event(tip, before=self.base)
        self.assertEqual(plan(env), "light")
        for override in (dict(FORCE_FULL="1"), dict(GITHUB_REF_TYPE="tag"),
                         dict(GITHUB_EVENT_NAME="workflow_dispatch")):
            self.assertEqual(plan(env | override), "full")
        self.assertEqual(plan(self.event(tip, before="0"*40)), "full")
        self.assertEqual(plan(self.event(tip, before=self.base, forced=True)), "full")

    def test_unknown_and_rename(self):
        tip = self.commit({"new_backend/lib.rs": "unknown"})
        self.assertEqual(classify(self.base, tip), "full")
        git("mv", "README.md", "README.zh-CN.md")
        self.assertEqual(classify(tip, self.commit({})), "full")

    def test_merge_result(self):
        head = self.commit({MODULE: FIRST + DEPS})
        git("checkout", "--detach", self.base)
        git("merge", "--no-ff", "-qm", "PR", head)
        tip = git("rev-parse", "HEAD").decode().strip()
        pr = {"base": {"sha": self.base}, "head": {"sha": head}}
        self.assertEqual(plan(self.event(tip, pull_request=pr)), "light")
        self.assertEqual(plan(self.event(head, pull_request=pr)), "full")


if __name__ == "__main__":
    unittest.main()
