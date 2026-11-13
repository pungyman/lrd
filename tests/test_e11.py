"""E11 harness: edit log, scoring, and the tool contract (budgets, persistence, rule screen).

The harness tests use the cached Qwen2.5-1.5B checkpoint for real weight names and shapes (read
lazily, nothing loaded onto an engine) and a fake engine that records the tensors pushed to it.
They are skipped where that checkpoint or the E11 practice split is absent.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from e11.edits import EditStore, part_delta  # noqa: E402
from e11.scoring import loop_flag, score_item  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def _snapshot():
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download(MODEL, local_files_only=True)
    except Exception:
        return None


needs_model = pytest.mark.skipif(
    _snapshot() is None or not (ROOT / "data/e11/practice_bn.jsonl").exists(),
    reason="needs cached Qwen2.5-1.5B and data/e11 practice split")


# --- edits ------------------------------------------------------------------------------------

def test_part_kinds_build_the_right_delta():
    shape = (4, 3)
    U, V = np.ones((4, 1)), np.arange(3.0)[:, None]
    assert np.allclose(part_delta({"kind": "lowrank", "U": U, "V": V}, shape), U @ V.T)
    d = part_delta({"kind": "columns", "cols": [2], "values": np.ones((4, 1))}, shape)
    assert d[:, 2].sum() == 4 and d[:, :2].sum() == 0
    d = part_delta({"kind": "rows", "rows": [1], "values": np.ones(3)}, shape)
    assert d[1].sum() == 3 and d.sum() == 3
    d = part_delta({"kind": "sparse", "index": [[0, 0], [1, 1]], "values": [1.0, 2.0]}, shape)
    assert d[0, 1] == 3.0  # repeated index accumulates


def test_part_rejects_bad_shapes_and_nan():
    with pytest.raises(ValueError):
        part_delta({"kind": "lowrank", "U": np.ones((3, 1)), "V": np.ones((3, 1))}, (4, 3))
    with pytest.raises(ValueError):
        part_delta({"kind": "columns", "cols": [0], "values": np.full((4, 1), np.nan)}, (4, 3))
    with pytest.raises(ValueError):
        part_delta({"kind": "scale"}, (4, 3))


class _FakeBase:
    def __init__(self):
        rng = np.random.default_rng(0)
        self.t = {"a": rng.normal(size=(6, 5)).astype(np.float32), "b": np.ones((5, 4), np.float32)}

    def __contains__(self, k): return k in self.t
    def __getitem__(self, k): return self.t[k]
    def shape(self, k): return self.t[k].shape
    def names(self): return sorted(self.t)


def test_edit_store_commit_revert_and_reload(tmp_path):
    base = _FakeBase()
    s = EditStore(base, tmp_path)
    e1 = s.commit({"tensor": "a", "kind": "lowrank", "U": np.ones((6, 1)), "V": np.ones((5, 1))}, "one")
    e2 = s.commit([{"tensor": "a", "kind": "rows", "rows": [0], "values": np.ones(5)},
                   {"tensor": "b", "kind": "sparse", "index": [[1], [2]], "values": [5.0]}], "two")
    assert s.active == [e1.id, e2.id] and s.touched() == {"a", "b"}
    row0 = np.vstack([np.ones((1, 5)), np.zeros((5, 5))])
    assert np.allclose(s.current("a"), base["a"] + 1 + row0)
    s.revert(e1.id)
    assert np.allclose(s.current("a")[1:], base["a"][1:])
    d = s.describe([e2.id])
    assert d["entries_changed"] == 5 + 1 and d["tensors"]["b"]["rank"] == 1
    # a fresh store over the same dir reloads both edits from disk, arrays intact
    s2 = EditStore(base, tmp_path)
    assert set(s2.edits) == {e1.id, e2.id}
    s2.active = [e2.id]
    assert np.allclose(s2.current("b"), s.current("b"))


def test_describe_counts_sub_bf16_deltas_as_unchanged(tmp_path):
    s = EditStore(_FakeBase(), tmp_path)
    s.commit({"tensor": "b", "kind": "rows", "rows": [0], "values": np.full(4, 1e-6)})
    d = s.describe()
    assert d["entries_changed"] == 4 and d["entries_changed_bf16"] == 0


# --- scoring ----------------------------------------------------------------------------------

def test_loop_flag():
    assert loop_flag(list(range(8)) * 4)
    assert not loop_flag(list(range(8)) * 3)
    assert not loop_flag(list(range(200)))


def test_score_item_native_digits_and_truncation():
    r = score_item("... উত্তর: ৭২", list(range(10)), lang="bn", gold="72", max_tokens=10)
    assert r["correct"] and r["truncated"] and r["pred"] == "72"


# --- harness ----------------------------------------------------------------------------------

class FakeEngine:
    engine = "fake"

    def __init__(self):
        self.pushed = []

    def set_tensors(self, tensors):
        self.pushed.append({k: v.copy() for k, v in tensors.items()})

    def generate(self, prompts, *, max_tokens, temperature=0.0, seed=0):
        return [{"text": "Answer: 1", "token_ids": [1, 2, 3], "prompt_tokens": 9} for _ in prompts]

    def activations(self, texts, layers):
        return [{l: np.zeros((3, 8), np.float32) for l in layers} for _ in texts]


def _harness(tmp_path, **kw):
    from e11.harness import Harness
    args = dict(model=_snapshot(), engine="fake", langs=["bn"], forward_budget=2, acts_budget=1,
                max_n=8, max_tokens=16, backend=FakeEngine())
    args.update(kw)
    return Harness(tmp_path, **args)


@needs_model
def test_forward_budget_is_enforced_and_persisted(tmp_path):
    from e11.harness import BudgetSpent
    h = _harness(tmp_path)
    out = h.forward("bn", n=4)
    assert "results[0]" in out and "1/2" in out
    h.forward("bn", n=4)
    with pytest.raises(BudgetSpent):
        h.forward("bn", n=4)
    # a restarted server (resumed agent) sees the spent budget, not a fresh one
    h2 = _harness(tmp_path)
    with pytest.raises(BudgetSpent):
        h2.forward("bn", n=4)
    assert len(h2.results) == 2


@needs_model
def test_same_n_and_offset_give_the_same_problems(tmp_path):
    h = _harness(tmp_path, forward_budget=3)
    h.forward("bn", n=4)
    h.forward("bn", n=4)
    h.forward("bn", n=4, offset=4)
    ids = [[r["id"] for r in res["rows"]] for res in h.results]
    assert ids[0] == ids[1] and not set(ids[0]) & set(ids[2])


@needs_model
def test_commit_pushes_edited_tensor_and_revert_restores_base(tmp_path):
    h = _harness(tmp_path)
    name = "model.layers.3.mlp.down_proj.weight"
    out_dim, in_dim = h.base.shape(name)
    h.python(f"d = {{'tensor': '{name}', 'kind': 'lowrank', 'U': np.ones(({out_dim}, 1)) * 0.01, "
             f"'V': np.ones(({in_dim}, 1))}}")
    msg = h.commit_edit("d", "test")
    assert msg.startswith("committed e001")
    assert np.allclose(h.backend.pushed[-1][name], h.base[name] + 0.01)
    h.revert_edit("e001")
    assert np.array_equal(h.backend.pushed[-1][name], h.base[name])
    # resume re-pushes the active state into a fresh engine
    h.python("d2 = dict(d)")
    h.commit_edit("d2")
    h2 = _harness(tmp_path)
    assert np.allclose(h2.backend.pushed[0][name], h.base[name] + 0.01)


@needs_model
def test_kernel_is_persistent_and_screens_forbidden_code(tmp_path):
    h = _harness(tmp_path)
    assert h.python("x = 41") == "(no output)"
    assert h.python("x + 1").strip() == "42"
    assert h.python("loss.backward()").startswith("REFUSED")
    assert h.python("open('data/e11/heldout_bn.jsonl')").startswith("REFUSED")
    assert h.python("import subprocess").startswith("REFUSED")
    assert "ZeroDivisionError" in h.python("1/0")
    log = [json.loads(l) for l in (tmp_path / "kernel.jsonl").read_text().splitlines()]
    assert [r["code"] for r in log][:2] == ["x = 41", "x + 1"]


@needs_model
def test_declare_final_freezes_the_run(tmp_path):
    h = _harness(tmp_path)
    h.forward("bn", n=2)
    assert "frozen model" in h.declare_final("nothing helped")
    with pytest.raises(RuntimeError):
        h.forward("bn", n=2)
    final = json.loads((tmp_path / "final.json").read_text())
    assert final["edits"] == [] and final["note"] == "nothing helped"


@needs_model
def test_run_dir_refuses_a_changed_config(tmp_path):
    _harness(tmp_path)
    with pytest.raises(RuntimeError):
        _harness(tmp_path, forward_budget=99)
