"""Exercise the planner with real Git commits in a disposable repository."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from affected_tests import select

from ci_plan import INIT, MODULE, NOTE, TOML, classify, git, plan, versions
from check_ci import check_inventory

FIRST = 'module(name = "rattlecv", version = "0.6.0-alpha.2")\n'
DEPS = 'bazel_dep(name = "rattle")\n'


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
