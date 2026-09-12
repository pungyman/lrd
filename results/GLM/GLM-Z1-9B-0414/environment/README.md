# GLM Prajna environment

Model and tokenizer are pinned to zai-org/GLM-Z1-9B-0414 revision
`b221b06fefb23ca320922cf6e68ab5f2fb82de81`. Prefetch completed on the login
node on 2026-09-12 using the existing Qwen3 interpreter. Compute uses a separate
`.venv-glm` clone with torch 2.6.0+cu124 and transformers 4.51.3. Import, template,
architecture, pinned-revision and offline-cache checks passed. Missing analysis
dependencies and bitsandbytes 0.45.5 were installed only in the clone. GPU loading
and generated-output validation are still gated on the smoke job.

The registry's sampling policy is temperature 0.6, top-p 0.95 and no explicit
top-k override, with a 16,384-token ceiling. HF inherits top-k=50. The actual generation defaults
are saved into each prompt checkpoint manifest. The wrapper reads the revision
from model_revision.txt and fails before loading if it is missing or malformed.

Environment locks, setup logs, and model metadata are banked in the private HF
dataset at their repository-relative paths. No production environment is upgraded.
