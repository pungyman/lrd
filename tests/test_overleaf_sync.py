"""Offline Git integration tests; never contact Overleaf or run model experiments."""
import contextlib
import importlib.util
import io
import subprocess
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "overleaf_sync", Path(__file__).resolve().parents[1] / "scripts/overleaf_sync.py")
sync = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sync)


def git(directory, *args):
    return subprocess.check_output(["git", "-C", str(directory), *args],
                                   stderr=subprocess.PIPE).decode().strip()


class MergeTests(unittest.TestCase):
    def test_overlength_override_is_narrow(self):
        self.assertTrue(sync.only_page_limit_failure(
            "13 ok, 4 warn, 1 fail\nFAIL main body ends on page 9; the limit is 8\n"
        ))
        self.assertFalse(sync.only_page_limit_failure(
            "FAIL main body ends on page 9; the limit is 8\nFAIL undefined references\n"
        ))
        self.assertFalse(sync.only_page_limit_failure("FAIL undefined references\n"))

    def test_disjoint_text_edits_merge(self):
        base = "".join(f"line {i}\n" for i in range(20)).encode()
        local = base.replace(b"line 1\n", b"local line\n")
        remote = base.replace(b"line 18\n", b"remote line\n")
        merged = sync.merge_content("sections/a.tex", base, local, remote)
        self.assertIn(b"local line", merged)
        self.assertIn(b"remote line", merged)

    def test_conflicts_and_deletions(self):
        with self.assertRaises(sync.SyncError):
            sync.merge_content("a.tex", b"old\n", b"mine\n", b"theirs\n")
        with self.assertRaises(sync.SyncError):
            sync.merge_content("a.tex", b"old\n", None, b"theirs\n")
        with self.assertRaises(sync.SyncError):
            sync.merge_content("figures/a.pdf", b"old", b"mine", b"theirs")
        self.assertIsNone(sync.merge_content("a.tex", b"old", None, b"old"))
        self.assertEqual(sync.merge_content("a.tex", None, None, b"new"), b"new")

    def test_bibliography_mapping(self):
        data = b"\\bibliography{../references}\n"
        self.assertEqual(sync.native("main.tex", sync.portable("main.tex", data)), data)
        self.assertEqual(sync.portable("sections/a.tex", data), data)

    def test_unsafe_paths(self):
        for name in ("../outside.tex", "/outside.tex", ".git/config", "sections/../../x"):
            with self.assertRaises(sync.SyncError):
                sync.safe_name(name)


class GitBridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="overleaf-test-")
        self.base = Path(self.temp.name).resolve()
        self.root = self.base / "local"
        self.root.mkdir()
        self.remote = self.base / "remote.git"
        subprocess.run(["git", "init", "--bare", "--initial-branch=main", str(self.remote)],
                       check=True, capture_output=True)
        self.writer = self.base / "writer"
        subprocess.run(["git", "clone", str(self.remote), str(self.writer)],
                       check=True, capture_output=True)
        git(self.writer, "config", "user.name", "Sync Test")
        git(self.writer, "config", "user.email", "sync-test@example.invalid")
        self.original = "".join(f"line {i}\n" for i in range(20)).encode()
        files = {
            "main.tex": b"\\input{sections/abstract}\n\\bibliography{references}\n",
            "macros.tex": b"% macros\n", "references.bib": b"% bibliography\n",
            "acl.sty": b"% style\n", "acl_natbib.bst": b"% bib style\n",
            "sections/abstract.tex": self.original, "README.md": b"Overleaf-only notes\n",
        }
        for name, data in files.items():
            path = self.writer / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            if sync.managed(name):
                local = (self.root / "paper/references.bib" if name == "references.bib"
                         else self.root / "paper/workshop" / name)
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(sync.native(name, data))
        self.publish_writer("initial")
        self.bridge = sync.Bridge(self.root)
        self.bridge.home.mkdir()
        subprocess.run(["git", "clone", str(self.remote), str(self.bridge.checkout)],
                       check=True, capture_output=True)
        git(self.bridge.checkout, "config", "user.name", "Sync Test")
        git(self.bridge.checkout, "config", "user.email", "sync-test@example.invalid")
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.bridge.initialize(fetch=False)
        self.bridge.validate = lambda stage: (stage / "main.pdf").write_bytes(b"test PDF")
        self.start = git(self.writer, "rev-parse", "HEAD")

    def tearDown(self):
        self.output.__exit__(None, None, None)
        self.temp.cleanup()

    def publish_writer(self, message):
        git(self.writer, "add", ".")
        git(self.writer, "commit", "-m", message)
        git(self.writer, "push", "origin", "HEAD:main")

    def set_local(self, data):
        self.bridge.local_path("sections/abstract.tex").write_bytes(data)

    def set_remote(self, data):
        (self.writer / "sections/abstract.tex").write_bytes(data)
        self.publish_writer("colleague changes")

    def head(self):
        return git(self.remote, "rev-parse", "main")

    def test_two_way_merge_and_publish(self):
        self.set_local(self.original.replace(b"line 1\n", b"local line\n"))
        self.set_remote(self.original.replace(b"line 18\n", b"remote line\n"))
        self.bridge.synchronize()
        merged = self.bridge.local_read("sections/abstract.tex")
        self.assertIn(b"local line", merged)
        self.assertIn(b"remote line", merged)
        self.assertEqual(git(self.remote, "show", "main:sections/abstract.tex"), merged.decode().strip())
        self.assertEqual(git(self.bridge.checkout, "rev-parse", "HEAD"), self.head())
        self.assertEqual(git(self.bridge.checkout, "status", "--porcelain"), "")
        self.assertEqual(self.bridge.local_path("main.tex").read_bytes(),
                         b"\\input{sections/abstract}\n\\bibliography{../references}\n")

    def test_overlap_leaves_both_originals_unchanged(self):
        local = self.original.replace(b"line 1\n", b"local line\n")
        self.set_local(local)
        self.set_remote(self.original.replace(b"line 1\n", b"remote line\n"))
        before = self.head()
        with self.assertRaises(sync.SyncError):
            self.bridge.synchronize()
        self.assertEqual(self.bridge.local_read("sections/abstract.tex"), local)
        self.assertEqual(self.head(), before)
        self.assertEqual(git(self.bridge.checkout, "rev-parse", "HEAD"), self.start)
        self.assertTrue(list(self.bridge.home.glob("conflicts-*")))

    def test_failed_validation_does_not_publish_or_import(self):
        self.set_remote(self.original.replace(b"line 18\n", b"remote line\n"))
        before = self.head()
        def fail(stage):
            raise sync.SyncError("test validation failure")
        self.bridge.validate = fail
        with self.assertRaises(sync.SyncError):
            self.bridge.synchronize()
        self.assertEqual(self.bridge.local_read("sections/abstract.tex"), self.original)
        self.assertEqual(self.head(), before)
        self.assertEqual(git(self.bridge.checkout, "rev-parse", "HEAD"), self.start)

    def test_push_race_is_rejected_and_retry_preserves_both_sides(self):
        local = self.original.replace(b"line 1\n", b"local line\n")
        self.set_local(local)
        def race(stage):
            (stage / "main.pdf").write_bytes(b"test PDF")
            self.set_remote(self.original.replace(b"line 18\n", b"racing colleague\n"))
        self.bridge.validate = race
        with self.assertRaises(sync.SyncError):
            self.bridge.synchronize()
        self.assertEqual(self.bridge.local_read("sections/abstract.tex"), local)
        self.assertEqual(git(self.bridge.checkout, "rev-parse", "HEAD"), self.start)
        self.assertNotIn("local line", git(self.remote, "show", "main:sections/abstract.tex"))
        self.bridge.validate = lambda stage: (stage / "main.pdf").write_bytes(b"test PDF")
        self.bridge.synchronize()
        merged = self.bridge.local_read("sections/abstract.tex")
        self.assertIn(b"local line", merged)
        self.assertIn(b"racing colleague", merged)

    def test_local_edit_during_validation_is_preserved(self):
        new = self.original + b"typed during validation\n"
        def race(stage):
            (stage / "main.pdf").write_bytes(b"test PDF")
            self.set_local(new)
        self.bridge.validate = race
        with self.assertRaises(sync.SyncError):
            self.bridge.synchronize()
        self.assertEqual(self.bridge.local_read("sections/abstract.tex"), new)
        self.assertEqual(self.head(), self.start)

    def test_remote_addition_imports_and_local_deletion_publishes(self):
        asset = self.writer / "figures/new.pdf"
        asset.parent.mkdir()
        asset.write_bytes(b"test asset")
        self.publish_writer("new figure")
        self.bridge.synchronize()
        self.assertEqual(self.bridge.local_read("figures/new.pdf"), b"test asset")
        self.bridge.local_path("figures/new.pdf").unlink()
        self.bridge.synchronize()
        self.assertNotIn("figures/new.pdf", git(self.remote, "ls-tree", "-r", "--name-only", "main"))

    def test_dry_run_does_not_mutate_sources_or_remote(self):
        self.set_remote(self.original + b"remote change\n")
        before = self.head()
        self.bridge.synchronize(dry_run=True)
        self.assertEqual(self.bridge.local_read("sections/abstract.tex"), self.original)
        self.assertEqual(git(self.bridge.checkout, "rev-parse", "HEAD"), self.start)
        self.assertEqual(self.head(), before)

    def test_new_checkout_baseline_requires_identical_sources(self):
        self.bridge.state_path.unlink()
        self.set_local(self.original + b"not shared\n")
        with self.assertRaises(sync.SyncError):
            self.bridge.initialize(fetch=False)
        self.assertFalse(self.bridge.state_path.exists())


if __name__ == "__main__":
    unittest.main()
