#!/usr/bin/env python3
"""Reconcile the local manuscript with its paper-only Overleaf Git project.

init establishes an identical shared baseline; status fetches and previews changes;
sync merges, validates in isolation, then publishes without force-pushing. Overlapping
edits are written to a review directory without changing either source copy.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath


class SyncError(RuntimeError):
    pass


def only_page_limit_failure(output):
    """Return true when the ACL checker failed solely on the eight-page body limit."""
    failures = [line.strip() for line in output.splitlines() if line.strip().startswith("FAIL ")]
    return len(failures) == 1 and re.fullmatch(
        r"FAIL main body ends on page \d+; the limit is 8", failures[0]
    ) is not None


def run(args, *, cwd=None, data=None, env=None):
    settings = {**os.environ, "GIT_TERMINAL_PROMPT": "0", **(env or {})}
    result = subprocess.run(args, cwd=cwd, input=data, capture_output=True, env=settings)
    if result.returncode:
        # No remote URLs or credentials are supplied as command arguments here.
        raise SyncError(result.stderr.decode(errors="replace").strip()
                        or result.stdout.decode(errors="replace").strip())
    return result.stdout


def safe_name(name):
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or ".." in path.parts or ".git" in path.parts
            or "\\" in name or str(path) != name):
        raise SyncError(f"Unsafe project path: {name!r}")
    return name


def managed(name):
    safe_name(name)
    return (name in {"main.tex", "macros.tex", "references.bib", "acl.sty", "acl_natbib.bst"}
            or (name.startswith("sections/") and name.endswith(".tex"))
            or (name.startswith("figures/") and PurePosixPath(name).suffix.lower()
                in {".tex", ".pdf", ".png", ".jpg", ".jpeg", ".eps"}))


def portable(name, data):
    if name == "main.tex" and data is not None:
        return data.replace(b"\\bibliography{../references}", b"\\bibliography{references}")
    return data


def native(name, data):
    if name == "main.tex" and data is not None:
        return data.replace(b"\\bibliography{references}", b"\\bibliography{../references}")
    return data


def merge_content(name, base, local, remote):
    """Three-way merge including additions/deletions. None denotes an absent file."""
    if local == remote:
        return local
    if local == base:
        return remote
    if remote == base:
        return local
    if base is None or local is None or remote is None:
        raise SyncError(f"Concurrent add/delete/change: {name}")
    if PurePosixPath(name).suffix not in {".tex", ".bib", ".sty", ".bst"}:
        raise SyncError(f"Both copies changed a binary asset: {name}")
    try:
        for content in (base, local, remote):
            content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SyncError(f"Both copies changed non-UTF-8 content: {name}") from exc
    with tempfile.TemporaryDirectory(prefix="lrd-merge-") as directory:
        paths = [Path(directory) / part for part in ("local", "base", "remote")]
        for path, content in zip(paths, (local, base, remote)):
            path.write_bytes(content)
        result = subprocess.run(
            ["git", "merge-file", "-p", "-L", "Local", "-L", "Last shared version",
             "-L", "Overleaf", *map(str, paths)], capture_output=True,
        )
        if result.returncode:
            raise SyncError(f"Overlapping edits: {name}")
        return result.stdout


class Bridge:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.home = self.root / ".overleaf-sync"
        self.checkout = self.home / "project"
        self.state_path = self.home / "state.json"
        self.paper = self.root / "paper/workshop"

    def git(self, *args, data=None, env=None):
        return run(["git", *args], cwd=self.checkout, data=data, env=env)

    def local_path(self, name):
        safe_name(name)
        if not managed(name):
            raise SyncError(f"Path is outside the paper sync scope: {name}")
        path = self.root / "paper/references.bib" if name == "references.bib" else self.paper / name
        # Reject symlink components, including a missing leaf beneath a symlinked parent.
        if path.resolve() != path.absolute():
            raise SyncError(f"Refusing to follow a local symlink: {name}")
        return path

    def local_read(self, name):
        path = self.local_path(name)
        return portable(name, path.read_bytes() if path.exists() else None)

    def active_files(self):
        """Existing manifest files stay managed; discover new inputs and figure dependencies."""
        names = {"main.tex", "macros.tex", "references.bib", "acl.sty", "acl_natbib.bst"}
        queue = ["main.tex"]
        visited = set()
        while queue:
            name = queue.pop()
            if name in visited:
                continue
            visited.add(name)
            data = self.local_read(name)
            if data is None:
                continue  # Missing required inputs are rejected by the isolated build.
            text = re.sub(r"(?m)^\s*%.*$", "", data.decode())
            for child in re.findall(r"\\input\{([^}]+)\}", text):
                child = child if child.endswith(".tex") else child + ".tex"
                if not managed(child):
                    raise SyncError(f"New input needs a paper-scope mapping: {child}")
                names.add(child)
                queue.append(child)
            for figure in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
                safe_name(figure)
                extensions = [""] if Path(figure).suffix else [".pdf", ".png", ".jpg", ".jpeg", ".eps"]
                candidates = []
                for prefix in ("", "figures/", "figures/E3/", "figures/E8/", "figures/E10/"):
                    for suffix in extensions:
                        candidate = prefix + figure + suffix
                        if managed(candidate) and self.local_path(candidate).is_file():
                            candidates.append(candidate)
                if not candidates:
                    raise SyncError(f"Cannot locate figure for synchronization: {figure}")
                names.add(candidates[0])
        return names

    def tree(self, commit):
        files = {}
        for record in self.git("ls-tree", "-rz", "--full-tree", commit).split(b"\0"):
            if not record:
                continue
            metadata, raw_name = record.split(b"\t", 1)
            mode, kind, oid = metadata.decode().split()
            name = safe_name(raw_name.decode())
            if mode not in {"100644", "100755"} or kind != "blob":
                raise SyncError(f"Symlinks/submodules are not supported: {name}")
            files[name] = self.git("cat-file", "blob", oid)
        return files

    def remote(self, fetch=True):
        if not (self.checkout / ".git").is_dir():
            raise SyncError("Run bash scripts/overleaf_connect.sh first.")
        if self.git("status", "--porcelain").strip():
            raise SyncError("The bridge checkout has manual changes; preserve and resolve them first.")
        branch = self.git("symbolic-ref", "--short", "refs/remotes/origin/HEAD").decode().strip()
        if not branch.startswith("origin/"):
            raise SyncError("Cannot identify the Overleaf default branch.")
        if fetch:
            self.git("fetch", "origin")
        return branch[7:], self.git("rev-parse", branch).decode().strip()

    def save_state(self, branch, commit, names):
        temp = self.state_path.with_suffix(".tmp")
        temp.write_text(json.dumps({"version": 1, "branch": branch, "commit": commit,
                                    "files": sorted(names)}, indent=2) + "\n")
        temp.replace(self.state_path)

    def initialize(self, fetch=True):
        if self.state_path.exists():
            raise SyncError("A baseline already exists; use status or sync.")
        branch, commit = self.remote(fetch)
        remote = self.tree(commit)
        names = self.active_files() | {name for name in remote if managed(name)}
        differences = [name for name in sorted(names) if self.local_read(name) != remote.get(name)]
        if differences:
            raise SyncError("Cannot initialize from unequal copies; reconcile first: "
                            + ", ".join(differences))
        self.git("merge", "--ff-only", commit)
        self.save_state(branch, commit, names)
        print(f"Shared baseline established at {commit[:10]} ({len(names)} paper files).")

    def plan(self, fetch=True):
        if not self.state_path.exists():
            raise SyncError("Run init to establish the first shared baseline.")
        state = json.loads(self.state_path.read_text())
        branch, commit = self.remote(fetch)
        if branch != state["branch"]:
            raise SyncError("The Overleaf default branch changed; review the connection.")
        self.git("merge-base", "--is-ancestor", state["commit"], commit)
        self.git("merge-base", "--is-ancestor",
                 self.git("rev-parse", "HEAD").decode().strip(), commit)
        base = self.tree(state["commit"])
        remote = self.tree(commit)
        names = set(state["files"]) | self.active_files() | {n for n in remote if managed(n)}
        local = {name: self.local_read(name) for name in names}
        merged, conflicts = {}, []
        for name in sorted(names):
            old, here, there = base.get(name), local[name], remote.get(name)
            if here != old or there != old:
                sides = "/".join(side for side, value in (("local", here), ("Overleaf", there))
                                 if value != old)
                print(f"{sides}: {name}")
            try:
                merged[name] = merge_content(name, old, here, there)
            except SyncError as exc:
                conflicts.append((name, str(exc)))
        if conflicts:
            review = Path(tempfile.mkdtemp(prefix="conflicts-", dir=self.home))
            for name, reason in conflicts:
                for side, content in (("base", base.get(name)), ("local", local[name]),
                                      ("overleaf", remote.get(name))):
                    if content is not None:
                        path = review / side / name
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(content)
                print(reason)
            raise SyncError(f"No sources changed or published. Conflict copies: {review}")
        return branch, commit, remote, local, merged

    def validate(self, stage, *, allow_overlength=False, allow_acl_violations=False):
        result = subprocess.run(
            ["latexmk", "-norc", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
             "-pdflatex=pdflatex -no-shell-escape %O %S", "main.tex"],
            cwd=stage, capture_output=True,
        )
        (stage.parent / "build.log").write_bytes(result.stdout + result.stderr)
        if result.returncode or not (stage / "main.pdf").is_file():
            raise SyncError(f"Build failed; no sources changed or published. See {stage.parent / 'build.log'}")
        # The repository checker expects references.bib above its --root.
        (stage.parent / "references.bib").write_bytes((stage / "references.bib").read_bytes())
        checker = self.root / ".claude/skills/acl-paper/scripts/check_acl.py"
        result = subprocess.run([sys.executable, str(checker), "--root", str(stage)],
                                cwd=self.root, capture_output=True)
        (stage.parent / "checks.log").write_bytes(result.stdout + result.stderr)
        checker_output = (result.stdout + result.stderr).decode(errors="replace")
        allowed_failure = (allow_acl_violations
                           or (allow_overlength and only_page_limit_failure(checker_output)))
        if result.returncode and not allowed_failure:
            raise SyncError(f"ACL checks failed; no sources changed or published. See {stage.parent / 'checks.log'}")
        if result.returncode:
            if allow_acl_violations:
                print("Working-draft override: publishing despite ACL-policy check failures.")
            else:
                print("Working-draft override: publishing despite the main-body page-limit failure.")
        print(result.stdout.decode().strip())

    def synchronize(self, *, dry_run=False, fetch=True, allow_overlength=False,
                    allow_acl_violations=False):
        branch, remote_commit, remote, local, merged = self.plan(fetch)
        run_dir = Path(tempfile.mkdtemp(prefix="sync-", dir=self.home))
        stage = run_dir / "paper"
        stage.mkdir()
        candidate = {**remote, **merged}
        for name, content in candidate.items():
            if content is not None:
                path = stage / safe_name(name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
        if allow_acl_violations:
            self.validate(stage, allow_acl_violations=True)
        elif allow_overlength:
            self.validate(stage, allow_overlength=True)
        else:
            self.validate(stage)
        if dry_run:
            print(f"Dry run validated. Neither source copy changed; nothing pushed. Preview: {stage / 'main.pdf'}")
            return
        if any(self.local_read(name) != value for name, value in local.items()):
            raise SyncError("Local sources changed during validation. Nothing published; rerun sync.")
        # Build a commit with a temporary index. Keep the bridge worktree untouched on rejection.
        index_env = {"GIT_INDEX_FILE": str(run_dir / "index")}
        self.git("read-tree", remote_commit, env=index_env)
        changes = []
        for name, content in merged.items():
            if content == remote.get(name):
                continue
            changes.append(name)
            if content is None:
                self.git("update-index", "--force-remove", "--", name, env=index_env)
            else:
                oid = self.git("hash-object", "-w", "--stdin", data=content).decode().strip()
                self.git("update-index", "--add", "--cacheinfo", f"100644,{oid},{name}", env=index_env)
        commit = remote_commit
        if changes:
            tree = self.git("write-tree", env=index_env).decode().strip()
            commit = self.git("commit-tree", tree, "-p", remote_commit, "-m",
                              "sync: reconcile manuscript with local revision").decode().strip()
            self.git("update-ref", "refs/overleaf-sync/pending", commit)
        # Normal push rejects concurrent remote commits. Never use force or force-with-lease.
        try:
            self.git("push", "origin", f"{commit}:refs/heads/{branch}")
        except SyncError as exc:
            raise SyncError(f"Push did not complete. Local sources and bridge worktree are unchanged. "
                            f"Rerun sync to fetch and reconcile again. Validated preview: {stage / 'main.pdf'}\n{exc}") from exc
        if any(self.local_read(name) != value for name, value in local.items()):
            raise SyncError("The validated snapshot was published, but local files changed during the push. "
                            "They were preserved; rerun sync before continuing.")
        # Keep a native-path backup of every local source that is about to change.
        for name, content in merged.items():
            if content == local[name]:
                continue
            path = self.local_path(name)
            if path.exists():
                backup = run_dir / "local-before" / path.relative_to(self.root)
                backup.parent.mkdir(parents=True, exist_ok=True)
                backup.write_bytes(path.read_bytes())
            if content is None:
                path.unlink(missing_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                    stream.write(native(name, content))
                    temp = Path(stream.name)
                temp.replace(path)
        self.git("merge", "--ff-only", commit)
        self.save_state(branch, commit, {n for n, data in merged.items() if data is not None})
        # Deliver the validated PDF locally without re-running an identical build.
        (self.paper / "main.pdf").write_bytes((stage / "main.pdf").read_bytes())
        print(f"In sync at {commit[:10]}; {len(changes)} file(s) published. Validation: {run_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["init", "status", "sync"])
    parser.add_argument("--dry-run", action="store_true", help="build a sync preview without applying or pushing")
    parser.add_argument(
        "--allow-overlength",
        action="store_true",
        help="for sync only, allow the ACL checker to fail solely on the eight-page body limit",
    )
    parser.add_argument(
        "--allow-acl-violations",
        action="store_true",
        help="for sync only, publish a compiling working draft despite ACL-policy check failures",
    )
    args = parser.parse_args()
    if (args.allow_overlength or args.allow_acl_violations) and args.command != "sync":
        parser.error("ACL validation overrides are valid only with sync")
    bridge = Bridge(Path(__file__).resolve().parents[1])
    bridge.home.mkdir(parents=True, exist_ok=True)
    with (bridge.home / "lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.command == "init":
                bridge.initialize()
            elif args.command == "status":
                _, commit, remote, local, merged = bridge.plan()
                incoming = sum(merged[n] != local[n] for n in merged)
                outgoing = sum(merged[n] != remote.get(n) for n in merged)
                print(f"Remote {commit[:10]}: {incoming} incoming, {outgoing} outgoing file change(s).")
            else:
                bridge.synchronize(
                    dry_run=args.dry_run,
                    allow_overlength=args.allow_overlength,
                    allow_acl_violations=args.allow_acl_violations,
                )
        except BlockingIOError:
            print("Another sync process is running.", file=sys.stderr)
            return 1
        except (SyncError, OSError) as exc:
            print(f"Sync stopped: {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
