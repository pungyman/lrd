"""One-off check: is the Alg1<->DiffPCA geometric divergence at 1.5B driven by the
angular (unit_rows) DiffPCA fit, or intrinsic to the within-problem-residual PCA?

Compares projector_distance(alg1, diffpca) for the shipped ANGULAR fit (unit_rows(R))
vs a RAW variance-PCA fit on the same residuals R, at the intervention layer.
Reuses cached activations; no generation.
"""
import sys, pathlib
_root = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "src" / "config.py").exists())
sys.path.insert(0, str(_root / "src"))
import numpy as np, torch

from config import Config, set_seeds, get_device
from extract import load_or_extract_acts
from candidates import build_candidate_subspaces, diffpca_subspace
from geometry import split_problems, principal_angles, projector_distance, subspace_overlap

set_seeds(0)
cfg = Config(n_samples=512)
device = get_device()
SEED = 0
MODEL_TAG = cfg.model_name.split("/")[-1]

acts = load_or_extract_acts(cfg, device=device)
LANGS = list(cfg.langs)
n_layers = acts[LANGS[0]].shape[1]
mid = cfg.intervene_layer if cfg.intervene_layer is not None else n_layers // 2
train_idx, _ = split_problems(cfg.n_samples, frac=0.5, seed=SEED)
train_t = torch.as_tensor(train_idx)

Atr = {l: acts[l][:, mid, :].float()[train_t] for l in LANGS}
subs, _ = build_candidate_subspaces(Atr, cfg.rank, seed=SEED)   # diffpca_angular=True by default
alg1 = subs["alg1"]
dp_ang = subs["diffpca"]                                         # shipped angular fit
dp_raw = diffpca_subspace(Atr, cfg.rank, angular=False)[0]       # raw norm-weighted variance fit
max_dist = np.sqrt(2 * cfg.rank)

print(f"model {MODEL_TAG} | layer {mid} | rank {cfg.rank} | sqrt(2r)={max_dist:.3f}\n")


def row(name, Ma, Mb):
    d = projector_distance(Ma, Mb)
    ov = subspace_overlap(Ma, Mb)
    ang = np.degrees(principal_angles(Ma, Mb).cpu().numpy())
    print(f"{name:28s} dist={d:.3f}  dist/sqrt(2r)={d/max_dist:.3f}  overlap={ov:.3f}  "
          f"angles[min,med,max]=[{ang.min():.1f},{np.median(ang):.1f},{ang.max():.1f}]")


row("alg1 vs diffpca(angular)", alg1, dp_ang)
row("alg1 vs diffpca(raw)",     alg1, dp_raw)
row("diffpca angular vs raw",   dp_ang, dp_raw)
