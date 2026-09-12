You are working on Prajna in the LRD repository. Pull the latest origin/shaanil changes, preserve
any local changes, and carry out the campaign in docs/experiments/glm_prajna_campaign.md. Read
CLAUDE.md, .claude/skills/lrd-launch/SKILL.md and the campaign ledger, then run scripts/status.sh
and check existing jobs, caches and worktrees before doing new work.

I authorize the GLM-Z1 campaign described there: environment preparation and prefetch; smoke
validation; MATH and MGSM extraction; rho versus layer/rank on both corpora; frozen/retrained
language probes with the existing controls; English/Chinese prompt controls including the explicit
target-language instruction; one additional sampling seed for the main contrasts; and the small
paired thinking-prefix boundary diagnostic. I also authorize recovery of Qwen3 thinking and
no-thinking response records, and clearly labeled fresh prompt reruns only if those records cannot
be recovered. This authorization includes submitting these jobs and necessary resumptions after
walltime or repaired infrastructure failures. Show the concrete commands and estimated budgets
before submission, then proceed without asking me to reauthorize this same scope. Do not cancel
unrelated jobs, duplicate live/completed work, or launch an intervention grid or other expansion.

Use the new positional-interpreter GLM wrapper; never assume exported variables survive sbatch.
Validate the environment and actual generated outputs before full runs. Use afterok dependencies,
record every job ID immediately, and keep the ledger current. Do not bypass failed gates. Retain
full response text, traces, IDs, correctness, language labels, truncation and engine/seed provenance.
Preserve the manifest-checked shards for resumption. Treat the boundary check as a descriptive
sensitivity diagnostic, not evidence of a shared causal mechanism.

For Qwen3, search all known worktrees and the private HF result store before generating anything.
Use scripts/recover_prompt_joint.py to validate recovered responses against both historical
marginal scores. Investigate mismatches instead of relaxing the checks. Never mix original results
with fresh reruns or combine thinking modes/seeds.

Bank large raw outputs, activation caches and logs in the private HF dataset from the login node;
verify the uploads. Commit small validated summaries, code fixes, provenance and the updated
ledger to Git. Run appropriate checks and python3 scripts/overleaf_sync.py sync, preserve both
sides of any conflict, and push to origin/shaanil without force. Summarize what completed, what
failed or remains queued, GPU-hours, artifact locations, recovered Qwen3 joint scores, and the GLM
findings and uncertainties. Do not change manuscript claims merely because a run completed.
