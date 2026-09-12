# Overleaf connection and sync

Project: https://www.overleaf.com/project/6aa3b5de4ba96d4bf490a957

The paper-only checkout lives in .overleaf-sync/project, which is excluded from the parent
repository. Connect from a local terminal with:

    bash scripts/overleaf_connect.sh

Generate an Overleaf Git authentication token from the project's Git integration dialog or
Overleaf Account Settings. Paste it only at Git's password prompt. The helper uses macOS
Keychain; it does not put the token in a URL, source file, or shell command. It downloads the
remote project without copying manuscript files or publishing changes.

Authentication and two-way synchronization were verified on 2026-09-11. The initial shared
baseline is 9d3ad00481 on main, covering 22 manuscript files. A live sync rebuilt the paper,
passed the ACL checks, and verified push access; the copies already matched.

From the repository root, run this before starting edits and again when ready to share:

    python3 scripts/overleaf_sync.py sync

This fetches colleagues' changes, merges them with local edits against the last shared
revision, builds and checks the merged paper, and pushes using ordinary Git (never force).
It then imports the merged sources and validated PDF locally. Colleagues can continue
editing in Overleaf. Synchronization is explicit; there is no background watcher.

To inspect changes without applying them:

    python3 scripts/overleaf_sync.py status

To build a preview without changing either source copy or pushing:

    python3 scripts/overleaf_sync.py sync --dry-run

Overlapping edits stop synchronization and leave originals unchanged. Review the base,
local, and Overleaf copies in the reported .overleaf-sync/conflicts-* directory, reconcile
the affected local files, and rerun sync. Build failures also stop before publication.
If a colleague pushes during synchronization, Git rejects the outdated push; rerun sync
to reconcile the newer revision. Local files changed by an import are backed up under
the reported sync directory's local-before/ folder. Keep .overleaf-sync/state.json: it
records the last shared revision. Do not manually edit the bridge checkout.

The standalone export uses main.tex at the project root, sections/ and figures/ beneath it,
and references.bib beside main.tex. These correspond to paper/workshop/main.tex,
paper/workshop/sections/, paper/workshop/figures/, and paper/references.bib in this repository.
The exported main.tex changes the bibliography path from ../references to references.
The ZIP in output/overleaf/lrd-overleaf.zip provides the original export snapshot; it is
not refreshed by sync. Figure-generation scripts and experiment data stay in this repository;
the sync includes manuscript sources, bibliography, styles, and figure assets. The Overleaf
README remains remote-only.

The sync implementation has 12 isolated tests covering bidirectional merging, conflicts,
failed validation, concurrent edits, additions/deletions, and preview behavior:

    python3 -m unittest discover -s tests -p test_overleaf_sync.py -v
