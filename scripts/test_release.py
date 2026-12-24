"""Offline release tests. Only temporary Git repositories are modified."""
import base64
import hashlib
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest

from ci_plan import INIT, MODULE, TOML, git, versions
from release import archive, key, prepare


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)
        git("init", "-q")
        git("config", "user.name", "CI")
        git("config", "user.email", "ci@example.invalid")
        git("config", "commit.gpgsign", "false")
        Path(INIT).parent.mkdir(parents=True)
        Path(TOML).write_text('[project]\nversion = "0.6.0a2"\n')
        Path(INIT).write_text('__version__ = "0.6.0a2"\n')
        Path(MODULE).write_text('module(name = "rattlecv", version = "0.6.0-alpha.2")\n')
        git("add", ".")
        git("commit", "-qm", "base")
        self.base = git("rev-parse", "HEAD").decode().strip()

    def test_repeatable_candidate(self):
        sha = prepare("0.7.0a1")
        self.assertEqual(set(git("diff", "--name-only", self.base, sha).decode().splitlines()),
                         {MODULE, TOML, INIT})
        self.assertEqual(versions("HEAD"), ("0.7.0a1", "0.7.0-alpha.1"))
        git("checkout", "-q", "--detach", self.base)
        self.assertEqual(prepare("0.7.0a1"), sha)
        self.assertEqual(prepare("0.7.0a1"), sha)

    def test_archive(self):
        prepare("0.6.0")
        archive("0.6.0", Path("assets"))
        file = Path("assets/rattlecv-0.6.0.tar.gz")
        entry = json.loads(Path("assets/source.json").read_text())
        self.assertEqual(base64.b64decode(entry["integrity"][7:]), hashlib.sha256(file.read_bytes()).digest())
        self.assertTrue(entry["url"].endswith("/v0.6.0/rattlecv-0.6.0.tar.gz"))
        self.assertEqual(entry["strip_prefix"], "rattlecv-0.6.0")
        self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(),
                         Path(str(file) + ".sha256").read_text().split()[0])
        with tarfile.open(file) as tar:
            self.assertIn(b'version = "0.6.0"', tar.extractfile("rattlecv-0.6.0/MODULE.bazel").read())
        with self.assertRaises(ValueError):
            archive("0.6.1", Path("assets"))

    def test_invalid_and_downgrade(self):
        for value in ("0.6.0a1", "0.5.0", "0.6.0-alpha.2", "v0.7.0", "0.7.0a01",
                      "0.7.0\nx", "0.7.0;echo", "-1.0.0", ""):
            with self.assertRaises(ValueError):
                prepare(value)
        self.assertEqual(git("status", "--porcelain"), b"")

    def test_order(self):
        values = ["0.6.0a2", "0.6.0a10", "0.6.0b1", "0.6.0rc1", "0.6.0", "0.6.1a1"]
        self.assertEqual(sorted(reversed(values), key=key), values)

    def test_dirty_checkout(self):
        Path(INIT).write_text("changed")
        with self.assertRaises(ValueError):
            prepare("0.7.0")


if __name__ == "__main__":
    unittest.main()
