"""E4 Phase-0 geometry, standalone (cache-only, CPU, no model, no generation).

The nb05 decision gate — is DiffPCA a genuinely different subspace than Algorithm 1? — extracted
from the notebook so the H100 driver can run it at n=7500 without nb05's probe/behavioral phases
(hours of redundant work; E5/E6 cover behavior). Per layer, alg1 and diffpca are built on the
train problem half and compared with the basis-invariant tools from `src/geometry.py`.

Artifacts (RUN_TAG = <tag>[_n<n>], the nb04/nb05 stamping rule):
    results/E4_phase0_angles_by_layer_<RUN_TAG>.csv   per-layer overlap/distance/angle spectrum
    results/E4_phase0_decision_gate_<RUN_TAG>.csv     nb05 gate metrics at mid layer + rho trough

Usage:
    python scripts/e4_phase0_geometry.py --model Qwen/Qwen2.5-7B-Instruct --n 7500
"""
import argparse
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import torch

_root = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents]
             if (p / "src" / "config.py").exists())
sys.path.insert(0, str(_root / "src"))

from candidates import build_candidate_subspaces  # noqa: E402
from config import Config, set_seeds  # noqa: E402
from extract import load_or_extract_acts  # noqa: E402
from geometry import (principal_angles, projector_distance, split_problems,  # noqa: E402
                      subspace_overlap)
from tuning import trough_layer  # noqa: E402

RESULTS = _root / "results"
SEED = 0


def gate_rows(subs_at, angles_deg_at, rank: int, at: str) -> list[dict]:
    """The nb05 decision-gate metrics for one layer's {alg1, diffpca} subspaces."""
    overlap = subspace_overlap(subs_at["alg1"], subs_at["diffpca"])
    dist = projector_distance(subs_at["alg1"], subs_at["diffpca"])
    max_dist = float(np.sqrt(2 * rank))
    return [
        dict(at=at, metric="subspace_overlap (1=same span)", value=round(overlap, 4)),
        dict(at=at, metric="projector_distance", value=round(dist, 4)),
        dict(at=at, metric="distance / sqrt(2*rank)", value=round(dist / max_dist, 4)),
        dict(at=at, metric="max principal angle (deg)", value=round(float(angles_deg_at.max()), 2)),
        dict(at=at, metric="min principal angle (deg)", value=round(float(angles_deg_at.min()), 2)),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description="E4 phase-0 alg1-vs-diffpca geometry from the cache.")
    ap.add_argument("--model", default=os.environ.get("E5_MODEL", Config().model_name))
    ap.add_argument("--n", type=int, default=int(os.environ.get("E5_N_SAMPLES", "512")))
    args = ap.parse_args()

    set_seeds(SEED)
    cfg = Config(model_name=args.model, n_samples=args.n)
    tag = cfg.model_name.split("/")[-1]
    run_tag = tag if cfg.n_samples == 512 else f"{tag}_n{cfg.n_samples}"

    acts = load_or_extract_acts(cfg)                 # cache hit expected (driver runs post-extract)
    langs = list(cfg.langs)
    n_layers = acts[langs[0]].shape[1]
    train_idx, _ = split_problems(cfg.n_samples, frac=0.5, seed=SEED)
    train_t = torch.as_tensor(train_idx)

    subs_by_layer, rows = [], []
    for k in range(n_layers):
        Atr = {l: acts[l][:, k, :].float()[train_t] for l in langs}
        subs, _ = build_candidate_subspaces(Atr, cfg.rank, seed=SEED,
                                            include=("alg1", "diffpca"))
        subs_by_layer.append(subs)
        angles = np.degrees(principal_angles(subs["alg1"], subs["diffpca"]).cpu().numpy())
        dist = projector_distance(subs["alg1"], subs["diffpca"])
        rows.append(dict(
            layer=k,
            subspace_overlap=round(subspace_overlap(subs["alg1"], subs["diffpca"]), 4),
            projector_distance=round(dist, 4),
            dist_over_sqrt2r=round(dist / float(np.sqrt(2 * cfg.rank)), 4),
            min_angle_deg=round(float(angles.min()), 2),
            max_angle_deg=round(float(angles.max()), 2),
        ))
        if k % 5 == 0 or k == n_layers - 1:
            print(f"  layer {k:2d}/{n_layers - 1} done", flush=True)

    by_layer = pd.DataFrame(rows)
    p_layer = RESULTS / f"E4_phase0_angles_by_layer_{run_tag}.csv"
    by_layer.to_csv(p_layer, index=False)

    def angles_at(k):
        return np.degrees(principal_angles(subs_by_layer[k]["alg1"],
                                            subs_by_layer[k]["diffpca"]).cpu().numpy())

    mid = n_layers // 2
    gate = gate_rows(subs_by_layer[mid], angles_at(mid), cfg.rank, at=f"mid={mid}")
    trough = trough_layer(tag, n_layers)             # honors E5_TROUGH/E5_TROUGH_JSON when set
    if trough != mid:
        gate += gate_rows(subs_by_layer[trough], angles_at(trough), cfg.rank, at=f"trough={trough}")
    gate_df = pd.DataFrame(gate)
    p_gate = RESULTS / f"E4_phase0_decision_gate_{run_tag}.csv"
    gate_df.to_csv(p_gate, index=False)

    print(gate_df.to_string(index=False))
    print(f"[e4_phase0] wrote {p_layer.name}, {p_gate.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
