from __future__ import annotations
import random
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]   # repo root (.../LRD)
DATA_DIR = REPO / "data" / "parallel_multilingual_math"
ACTS_DIR = REPO / "data" / "activations"
RESULTS_DIR = REPO / "results"
FIGS_DIR = REPO / "figs"

LANGS = ["bn", "de", "en", "es", "fr", "ja", "ru", "sw", "te", "th", "zh"]  # alphabetical, matches notebook 01

@dataclass(frozen=True)
class Config:
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    data_repo: str = "MO-AI-Research/LRD-Dataset"
    data_revision: str = "main"
    acts_repo: str = "MO-AI-Research/LRD-Activations"
    acts_revision: str = "main"
    langs: tuple[str, ...] = tuple(LANGS)
    n_samples: int = 32
    prompt_key: str = "translated_prompt"
    seed: int = 0
    sample: str = "stratified"                # "stratified" (proportional level x type) or "first" (legacy data[:n])
    strata_keys: tuple[str, ...] = ("level", "type")  # record fields defining strata for stratified sampling
    intervene_layer: int | None = None      # None -> resolved to n_layers//2 at runtime
    dtype: torch.dtype = torch.bfloat16

    @property
    def n_langs(self) -> int:
        return len(self.langs)

    @property
    def rank(self) -> int:
        return self.n_langs - 1

def set_seeds(seed: int = 0) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

LINALG_DEVICE = torch.device("cpu")   # SVD on MPS is unreliable
