# Repository instructions

## Overleaf synchronization

- After making changes in this repository, run `python3 scripts/overleaf_sync.py sync` before
  reporting the work complete. This fetches concurrent Overleaf edits, validates the paper, and
  publishes manuscript changes to the connected Overleaf project.
- If synchronization fails or reports a conflict, preserve both sides, report the problem, and do
  not claim that the change has reached Overleaf.
