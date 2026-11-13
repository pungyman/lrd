"""Base weights plus an append-only log of additive weight deltas.

Every edit the agent commits is a file, so any edit state is reproducible from the untouched base
checkpoint and the log, independently of whichever engine served the forward passes. An edit is a
list of *parts*, each an additive delta on one named tensor (HF parameter names and HF shapes,
`[out, in]` for linear layers):

    {"tensor": name, "kind": "lowrank", "U": [out, r], "V": [in, r]}        delta = U @ V.T
    {"tensor": name, "kind": "columns", "cols": [k], "values": [out, k]}    delta[:, cols] = values
    {"tensor": name, "kind": "rows",    "rows": [k], "values": [k, in]}     delta[rows, :] = values
    {"tensor": name, "kind": "sparse",  "index": [[i...], [j...]], "values": [n]}

Deltas are additive, so "subtract direction d from columns C" is a `columns` part with
`values = -(d d^T) W[:, C]`, and reverting an edit is dropping it from the active set. The model is
served in bf16, so a delta smaller than bf16 resolution of the weight it lands on is a silent no-op;
`describe` reports how many entries actually change after the cast, not just the nominal count.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

KINDS = ("lowrank", "columns", "rows", "sparse")


class BaseWeights:
    """Lazy, read-only view of a HF safetensors checkpoint, returned as float32 numpy arrays."""

    def __init__(self, model_dir: str | Path):
        from safetensors import safe_open
        self.model_dir = Path(model_dir)
        self._where: dict[str, Path] = {}
        for f in sorted(self.model_dir.glob("*.safetensors")):
            with safe_open(str(f), framework="pt") as h:
                for k in h.keys():
                    self._where[k] = f
        if not self._where:
            raise FileNotFoundError(f"no *.safetensors under {self.model_dir}")
        self._cache: dict[str, np.ndarray] = {}

    def names(self) -> list[str]:
        return sorted(self._where)

    def shape(self, name: str) -> tuple[int, ...]:
        from safetensors import safe_open
        with safe_open(str(self._where[name]), framework="pt") as h:
            return tuple(h.get_slice(name).get_shape())

    def __contains__(self, name: str) -> bool:
        return name in self._where

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self._cache:
            from safetensors import safe_open
            with safe_open(str(self._where[name]), framework="pt") as h:
                t = h.get_tensor(name).float().numpy()
            t.setflags(write=False)
            # Keep only a handful resident: 3B fp32 in full is 12 GB, more than the Mac can spare.
            if len(self._cache) >= 16:
                self._cache.pop(next(iter(self._cache)))
            self._cache[name] = t
        return self._cache[name]


def _as2d(x) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    return a[:, None] if a.ndim == 1 else a


def part_delta(part: dict, shape: tuple[int, ...]) -> np.ndarray:
    """Dense float32 delta for one part, validated against the target tensor's shape."""
    kind = part.get("kind")
    if kind not in KINDS:
        raise ValueError(f"part kind must be one of {KINDS}, got {kind!r}")
    d = np.zeros(shape, dtype=np.float32)
    if kind == "lowrank":
        U, V = _as2d(part["U"]), _as2d(part["V"])
        if len(shape) != 2 or U.shape[0] != shape[0] or V.shape[0] != shape[1] or U.shape[1] != V.shape[1]:
            raise ValueError(f"lowrank U{U.shape} V{V.shape} does not fit tensor {shape} (need U [out,r], V [in,r])")
        d += U @ V.T
    elif kind == "columns":
        cols = np.asarray(part["cols"], dtype=np.int64)
        vals = _as2d(part["values"])
        if len(shape) != 2 or vals.shape != (shape[0], len(cols)):
            raise ValueError(f"columns values {vals.shape} must be [out={shape[0]}, k={len(cols)}]")
        d[:, cols] += vals
    elif kind == "rows":
        rows = np.asarray(part["rows"], dtype=np.int64)
        vals = np.asarray(part["values"], dtype=np.float32)
        if vals.ndim == 1:
            vals = vals[None, :]
        want = (len(rows),) + tuple(shape[1:])
        if vals.shape != want:
            raise ValueError(f"rows values {vals.shape} must be {want}")
        d[rows] += vals
    else:  # sparse
        idx = tuple(np.asarray(i, dtype=np.int64) for i in part["index"])
        if len(idx) != len(shape):
            raise ValueError(f"sparse index needs {len(shape)} coordinate arrays")
        np.add.at(d, idx, np.asarray(part["values"], dtype=np.float32))
    if not np.isfinite(d).all():
        raise ValueError("delta contains NaN or inf")
    return d


def _bf16(x: np.ndarray) -> np.ndarray:
    import torch
    return torch.from_numpy(np.array(x, dtype=np.float32, copy=True)).to(torch.bfloat16).float().numpy()


@dataclass
class Edit:
    id: str
    note: str
    parts: list[dict]
    created: float = field(default_factory=time.time)


class EditStore:
    """The run's edit log on disk plus the active set. `current(name)` = base + active deltas."""

    def __init__(self, base: BaseWeights, run_dir: str | Path):
        self.base = base
        self.dir = Path(run_dir) / "edits"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.edits: dict[str, Edit] = {}
        self.active: list[str] = []
        for meta in sorted(self.dir.glob("*.json")):
            self._load(meta)

    # --- persistence ---------------------------------------------------------------------
    def _load(self, meta_path: Path) -> None:
        meta = json.loads(meta_path.read_text())
        arrs = np.load(meta_path.with_suffix(".npz"))
        parts = []
        for i, p in enumerate(meta["parts"]):
            p = dict(p)
            for key in p.pop("_arrays"):
                p[key] = arrs[f"{i}.{key}"]
            parts.append(p)
        self.edits[meta["id"]] = Edit(meta["id"], meta["note"], parts, meta["created"])

    def _save(self, e: Edit) -> None:
        arrays, metas = {}, []
        for i, p in enumerate(e.parts):
            m = {"_arrays": []}
            for k, v in p.items():
                if isinstance(v, (np.ndarray, list, tuple)) and k != "tensor":
                    arrays[f"{i}.{k}"] = np.asarray(v)
                    m["_arrays"].append(k)
                else:
                    m[k] = v
            metas.append(m)
        np.savez_compressed(self.dir / f"{e.id}.npz", **arrays)
        (self.dir / f"{e.id}.json").write_text(json.dumps(
            {"id": e.id, "note": e.note, "created": e.created, "parts": metas}, indent=1))

    # --- edits ---------------------------------------------------------------------------
    def validate(self, parts: list[dict]) -> list[dict]:
        if isinstance(parts, dict):
            parts = [parts]
        if not parts:
            raise ValueError("an edit needs at least one part")
        clean = []
        for p in parts:
            name = p.get("tensor")
            if name not in self.base:
                raise KeyError(f"unknown tensor {name!r}; list names with weights.names()")
            part_delta(p, self.base.shape(name))  # raises on a malformed part
            clean.append({k: (np.asarray(v, dtype=np.float32) if k in ("U", "V", "values") else
                              np.asarray(v, dtype=np.int64) if k in ("cols", "rows", "index") else v)
                          for k, v in p.items()})
        return clean

    def commit(self, parts: list[dict], note: str = "") -> Edit:
        parts = self.validate(parts)
        eid = f"e{len(self.edits) + 1:03d}"
        e = Edit(eid, note, parts)
        self._save(e)
        self.edits[eid] = e
        self.active.append(eid)
        return e

    def revert(self, eid: str) -> None:
        if eid not in self.active:
            raise KeyError(f"{eid} is not active (active: {self.active})")
        self.active.remove(eid)

    def touched(self, ids: list[str] | None = None) -> set[str]:
        ids = self.active if ids is None else ids
        return {p["tensor"] for i in ids for p in self.edits[i].parts}

    def delta(self, name: str, ids: list[str] | None = None) -> np.ndarray | None:
        ids = self.active if ids is None else ids
        d = None
        for i in ids:
            for p in self.edits[i].parts:
                if p["tensor"] == name:
                    pd = part_delta(p, self.base.shape(name))
                    d = pd if d is None else d + pd
        return d

    def current(self, name: str, ids: list[str] | None = None) -> np.ndarray:
        d = self.delta(name, ids)
        return self.base[name] if d is None else self.base[name] + d

    # --- reporting -----------------------------------------------------------------------
    def describe(self, ids: list[str] | None = None) -> dict:
        """Size of an edit state, in the blog's measure and in LoRA-comparable ones."""
        ids = self.active if ids is None else ids
        out = {"edits": list(ids), "tensors": {}, "entries_changed": 0,
               "entries_changed_bf16": 0, "params_to_describe": 0}
        for name in sorted(self.touched(ids)):
            d = self.delta(name, ids)
            W = self.base[name]
            changed = int(np.count_nonzero(d))
            changed_bf16 = int(np.count_nonzero(_bf16(W + d) != _bf16(W)))
            rank = int(np.linalg.matrix_rank(d)) if d.ndim == 2 and changed else 0
            out["tensors"][name] = {"entries_changed": changed, "entries_changed_bf16": changed_bf16,
                                    "rank": rank,
                                    "rel_frobenius": float(np.linalg.norm(d) / (np.linalg.norm(W) + 1e-12))}
            out["entries_changed"] += changed
            out["entries_changed_bf16"] += changed_bf16
        for i in ids:
            for p in self.edits[i].parts:
                out["params_to_describe"] += sum(int(np.asarray(v).size) for k, v in p.items()
                                                 if k in ("U", "V", "values", "cols", "rows", "index"))
        return out
