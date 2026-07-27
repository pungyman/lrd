"""Subspace geometry of the fixed head-to-head: how similar are the Alg1 and DiffPCA (angular, r=10)
spans, layer by layer. Read-only — no activation cache, no model. Uses the SAVED intervention bases
(built on all 7500), which match e4_phase0's train-half measurement to 3 decimals.

Metrics (src/geometry.py): subspace_overlap = mean cos²θ (1=identical span; random rank-r in d-dim
≈ r/d), projector_distance = ‖P_a−P_b‖_F (max √(2r)), principal_angles. Component-level: whether each
span's top PC lives inside the other's span, and per-component angle-to-span (where the divergence sits).

Outputs (results/):
  E7_fixedhth_geometry_savedbases_<tag>.csv   per-layer overlap / distance / angle spectrum
  E7_fixedhth_geometry_components_<tag>.csv    PC0-vs-PC0, PC0→span (both dirs), per-component→span
  E7_fixedhth_geometry_<tag>.png               2-panel figure (overlap + PC0→span asymmetry) — needs matplotlib
"""
import sys, pathlib
_root = pathlib.Path("/Users/shaanilpunglia/Projects/LRD"); sys.path.insert(0, str(_root / "src"))
import numpy as np, torch, pandas as pd
from geometry import principal_angles, projector_distance, subspace_overlap
from tuning import trough_layer
from config import results_path

TAG = "Qwen2.5-3B-Instruct"
blob = torch.load(results_path(f"E7_fixedhth_subs_{TAG}_r10_n7500.pt", TAG))
A, D, nL = blob["alg1"], blob["diffpca"], blob["n_layers"]
rank = A[0].shape[1]; maxd = float(np.sqrt(2 * rank))

def ang(c):  # |cos| -> degrees
    return float(np.degrees(np.arccos(np.clip(abs(float(c)), 0.0, 1.0))))

geo, comp = [], []
for k in range(nL):
    a, d = A[k].float(), D[k].float()                       # (d, r), columns strongest-first
    deg = np.degrees(principal_angles(a, d).cpu().numpy())
    geo.append(dict(layer=k, overlap=round(subspace_overlap(a, d), 4),
                    proj_dist=round(projector_distance(a, d), 4),
                    dist_over_sqrt2r=round(projector_distance(a, d) / maxd, 4),
                    min_angle_deg=round(float(deg.min()), 2), mean_angle_deg=round(float(deg.mean()), 2),
                    max_angle_deg=round(float(deg.max()), 2)))
    row = dict(layer=k,
               pc0_vs_pc0_deg=round(ang((a[:, 0] @ d[:, 0]).item()), 2),
               alg1_pc0_to_diffpca_span_deg=round(ang(torch.linalg.norm(d.T @ a[:, 0]).item()), 2),
               diffpca_pc0_to_alg1_span_deg=round(ang(torch.linalg.norm(a.T @ d[:, 0]).item()), 2))
    for i in range(rank):
        row[f"alg1_comp{i}_to_diffpca_span_deg"] = round(ang(torch.linalg.norm(d.T @ a[:, i]).item()), 2)
        row[f"diffpca_comp{i}_to_alg1_span_deg"] = round(ang(torch.linalg.norm(a.T @ d[:, i]).item()), 2)
    comp.append(row)

geo_df, comp_df = pd.DataFrame(geo), pd.DataFrame(comp)
p_geo = results_path(f"E7_fixedhth_geometry_savedbases_{TAG}.csv", TAG)
p_comp = results_path(f"E7_fixedhth_geometry_components_{TAG}.csv", TAG)
geo_df.to_csv(p_geo, index=False); comp_df.to_csv(p_comp, index=False)
print("wrote", p_geo.name, "and", p_comp.name)
print(f"overlap mean {geo_df.overlap.mean():.3f} (min {geo_df.overlap.min():.3f} @ layer "
      f"{int(geo_df.overlap.idxmin())}); trough_layer={trough_layer(TAG, nL)}")

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
except ImportError:
    print("(matplotlib unavailable — CSVs written, figure skipped)"); sys.exit(0)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
for ax in (ax1, ax2):
    ax.axvspan(13, 25, color="#c44e52", alpha=0.10); ax.axvspan(26, 35, color="#4c72b0", alpha=0.10)
    ax.axvline(25, color="#666", ls="--", lw=1)
ax1.plot(geo_df.layer, geo_df.overlap, "-o", color="#222", ms=3.5, lw=1.6)
ax1.axhline(rank / A[0].shape[0], color="green", ls=":", lw=1.2)
ax1.text(0.4, 0.04, f"random baseline ≈ {rank/A[0].shape[0]:.3f}", fontsize=8, color="green")
ax1.set_ylim(0, 1.03); ax1.set_ylabel("subspace overlap\n(mean cos²θ)")
ax1.set_title("A. Alg1 vs DiffPCA subspace overlap  (ablate 13–25 red · re-inject 26–35 blue · trough 25)", fontsize=10, loc="left")
ax2.plot(comp_df.layer, comp_df.diffpca_pc0_to_alg1_span_deg, "-o", color="#4c72b0", ms=3.5, label="DiffPCA PC0 → Alg1 span")
ax2.plot(comp_df.layer, comp_df.alg1_pc0_to_diffpca_span_deg, "-o", color="#c44e52", ms=3.5, label="Alg1 PC0 → DiffPCA span")
ax2.set_ylabel("angle of top PC\nto other span (°)"); ax2.set_xlabel("layer"); ax2.legend(fontsize=8, loc="upper center")
ax2.set_title("B. Each span's dominant direction vs the other's span  (low = contained)", fontsize=10, loc="left")
fig.suptitle(f"Alg1 vs DiffPCA (angular, r=10) subspace geometry · {TAG} · n=7500", fontsize=11, y=0.995)
fig.tight_layout()
out = results_path(f"E7_fixedhth_geometry_{TAG}.png", TAG)
fig.savefig(out, dpi=150, bbox_inches="tight"); print("wrote", out.name)
