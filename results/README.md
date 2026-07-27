# results/ layout

Artifacts are filed as **`results/<experiment>/<model_tag>/<filename>`**:

```
results/
  E3/ E4/ E5/ E6/ E7/     per-experiment buckets, each split by model tag
    Qwen2.5-3B-Instruct/
    Qwen2.5-7B-Instruct/  ...
  shared/                 cross-experiment per-model inputs (trough_<tag>.json)
  archive_pilot_n100_6lang/       frozen run bundles — superseded, left flat on
  partial_l40s-2026-07-16-e7-tier1/  purpose; they hold stale copies under the
  scaleout_logs/                     same basenames as live files
  DIGEST.md  README.md
```

**Filenames are unchanged** — only placement is new (2026-07-27). A doc that cites
`results/E7_fixedhth_table_<tag>.csv` still names the right file; it now lives one
level down, under `E7/<tag>/`.

## Routing

Two rules, both applied by `config.results_path()`:

- **experiment** — the highest `E<n>` in the filename. `E5_E7_fixedhth_*` is written by
  the E5 benchmark harness but is E7 work, so it files under `E7/`.
- **model tag** — passed explicitly by the caller, which always knows it; inferred from
  the filename only as a fallback.

A name with no `E<n>` goes to `shared/`; one that matches neither rule stays at the root.

## Writing

Route every write through `results_path(name, model_tag)` and every read-back through
`results_glob(pattern)` — a bare `RESULTS_DIR / name` lands at the root, where only
`DIGEST.md` and this file belong. `results_glob` deliberately skips the frozen bundles
above, so a live read cannot silently pick up a superseded copy.

`src/` and `scripts/` already do this. The notebooks still build paths themselves and
drop outputs at the root; after a notebook session, file them with:

```bash
python scripts/tidy_results.py           # dry run
python scripts/tidy_results.py --apply   # git mv when tracked, plain rename otherwise
```
