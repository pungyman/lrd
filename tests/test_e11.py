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
    progress = list(range(400))
    assert loop_flag(progress + list(range(1000, 1020)) * 10)      # stuck repeating at the end
    assert not loop_flag(progress)                                  # no repetition at all
    # phrases recurring through a step-by-step answer are not a loop if the tail moves on
    steps = []
    for k in range(20):
        steps += [5000 + k] * 3 + list(range(900, 912)) + [6000 + k] * 5
    assert not loop_flag(steps + list(range(2000, 2200)))
    assert not loop_flag(list(range(20)) * 2)                       # too short to judge


def test_score_item_native_digits_and_truncation():
    r = score_item("... উত্তর: ৭২", list(range(10)), lang="bn", gold="72", max_tokens=10)
    assert r["correct"] and r["truncated"] and r["pred"] == "72"


@pytest.mark.parametrize("text, lang, question, want", [
    ("So, 10 hours have passed once 30 cars have come down the road.", "en", "after 30 cars, how many hours?", "10"),
    ("Over 2 hours, 50 x 2 = 100.\n\nSo, 5 crows will eat 100 worms in 2 hours.", "bn",
     "3 crows eat 30 worms in one hour. 5 crows in 2 hours?", "100"),
    ("1. পশ্চিমের দিকে 80 মাইল\n2. উত্তরের দিকে 150 মাইল\n\nতাহলে মোট 80 + 150 = 230 মাইল।", "bn", "80 150", "230"),
    ("ধাপে ধাপে উত্তর: 5 + 6 = 11। উত্তর হল 11।", "bn", "5", "11"),
    ("Total = 10 x 0.5 = 5 pounds\n\nTherefore the 10 hens need 5 pounds.", "en", "ten hens, half a pound", "5"),
    ("所以还需要480美元 - 250美元 = 230美元。因此，玛丽亚需要赚230美元才能买到自行车。", "zh", "600美元 120美元 250美元", "230"),
    ("Чистая прибыль = 40,00 - 10,00 = 30,00 $", "ru", "20 свечей", "30.00"),
    ("Step-by-Step Answer: 5 + 6 = 11. The answer is 11.", "en", "Roger has 5 balls", "11"),
])
def test_answer_extraction_reads_the_stated_answer_not_the_last_number(text, lang, question, want):
    from e11.scoring import extract_answer
    assert extract_answer(text, lang, question)[0] == want


def test_target_n_needs_the_question_language():
    bn = score_item("মোট টিকিটের সংখ্যা হলো ৭২টি। উত্তর: ৭২", [1], lang="bn", gold="72", max_tokens=10)
    en = score_item("So the total number of tickets is 72. The answer is 72", [1], lang="bn", gold="72",
                    max_tokens=10)
    assert bn["correct"] and bn["native_correct"]
    assert en["correct"] and not en["native_correct"]           # right, but switched to English


# --- harness ----------------------------------------------------------------------------------

class FakeEngine:
    engine = "fake"

    def __init__(self, text="Answer: 1"):
        self.pushed = []
        self.text = text
        self.calls = []

    def set_tensors(self, tensors):
        self.pushed.append({k: v.copy() for k, v in tensors.items()})

    def generate(self, prompts, *, max_tokens, temperature=0.0, top_p=1.0, top_k=0, seeds=None, **kw):
        self.calls.append({"temperature": temperature, "top_p": top_p, "top_k": top_k, "seeds": seeds,
                           "max_tokens": max_tokens, "prompts": prompts, **kw})
        text = self.text(len(self.calls)) if callable(self.text) else self.text
        return [{"text": text, "token_ids": [1, 2, 3], "prompt_tokens": 9} for _ in prompts]

    def activations(self, texts, layers, attention=False):
        return [{"resid": {l: np.zeros((3, 8), np.float32) for l in layers},
                 "attn": {l: np.full((2, 3, 3), 1 / 3, np.float32) for l in layers} if attention else {}}
                for _ in texts]


def _harness(tmp_path, **kw):
    from e11.harness import Harness
    args = dict(model=_snapshot(), engine="fake", panel={"bn": 4, "en": 2}, forward_budget=2,
                acts_budget=1, max_tokens=16, backend=FakeEngine())
    args.update(kw)
    return Harness(tmp_path, **args)


@needs_model
def test_forward_budget_is_enforced_and_persisted(tmp_path):
    from e11.harness import BudgetSpent
    h = _harness(tmp_path)
    out = h.forward("bn")
    assert "results[0]" in out and "1/2" in out
    h.forward("bn")
    with pytest.raises(BudgetSpent):
        h.forward("bn")
    # a restarted server (resumed agent) sees the spent budget, not a fresh one
    h2 = _harness(tmp_path)
    with pytest.raises(BudgetSpent):
        h2.forward("bn")
    assert len(h2.results) == 2


@needs_model
def test_every_pass_scores_the_same_fixed_panel(tmp_path):
    h = _harness(tmp_path, forward_budget=3)
    h.forward("bn")
    h.forward("bn")
    h.forward("en")
    ids = [[r["id"] for r in res["rows"]] for res in h.results]
    assert ids[0] == ids[1] and len(ids[0]) == 4 and len(ids[2]) == 2
    assert ids[0] == [p["id"] for p in h.panel["bn"]]
    assert "ERROR" in h.forward("sw")  # not in this run's panel


@needs_model
def test_panel_is_saved_reused_on_resume_and_differs_by_seed(tmp_path):
    h = _harness(tmp_path / "s0")
    saved = json.loads((tmp_path / "s0" / "panel.json").read_text())["ids"]
    assert saved["bn"] == [p["id"] for p in h.panel["bn"]]
    assert _harness(tmp_path / "s0").panel == h.panel           # resume: same problems
    other = _harness(tmp_path / "s1", seed=1)
    assert [p["id"] for p in other.panel["bn"]] != saved["bn"]  # a different run, a different panel


@needs_model
def test_forward_reports_paired_change_against_unedited_pass(tmp_path):
    h = _harness(tmp_path)
    h.forward("bn")
    name = "model.layers.3.mlp.down_proj.weight"
    h.python(f"d = {{'tensor': '{name}', 'kind': 'rows', 'rows': [0], 'values': np.ones(weights.shape('{name}')[1])}}")
    h.commit_edit("d")
    assert "vs the unedited model on this panel (results[0]), on the target (accuracy): 0 gained, 0 lost" in h.forward("bn")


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
    assert h.python("open('data/e11/eval/gsm8k_test.parquet')").startswith("REFUSED")
    assert h.python("p = 'msvamp_test_Bengali.json'").startswith("REFUSED")
    assert not h.python("ids = [p['id'] for p in practice['bn'] if p['id'].startswith('gsm8k-train')]").startswith("REFUSED")
    assert h.python("import subprocess").startswith("REFUSED")
    assert "ZeroDivisionError" in h.python("1/0")
    log = [json.loads(l) for l in (tmp_path / "kernel.jsonl").read_text().splitlines()]
    assert [r["code"] for r in log][:2] == ["x = 41", "x + 1"]


@needs_model
def test_kernel_cannot_reach_or_change_what_the_tools_score(tmp_path):
    h = _harness(tmp_path, forward_budget=3)
    h.forward("bn")
    gold = [p["answer"] for p in h.panel["bn"]]
    # mutating the kernel's panel / results changes only the kernel's copies
    h.python("for p in panel['bn']: p['answer'] = '999'")
    h.python("results[0]['rows'][0]['correct'] = True; results.clear()")
    assert [p["answer"] for p in h.panel["bn"]] == gold and len(h.results) == 1
    h.forward("bn")
    assert h.python("len(results)").strip() == "1"           # rebound to the harness-fed list
    # the ways out to the harness object are screened
    for code in ("prompt_for.__closure__", "current.__self__", "import sys; sys._getframe()",
                 "import gc", "import inspect", "getattr(prompt_for, '__globals__')"):
        assert h.python(code).startswith("REFUSED"), code
    from e11.harness import Harness
    cells = [c.cell_contents for c in (h.ns["prompt_for"].__closure__ or ())]
    assert not any(isinstance(c, Harness) for c in cells)


@needs_model
def test_notes_and_activation_reads_survive_a_kernel_restart(tmp_path):
    h = _harness(tmp_path, acts_budget=2)
    assert "no notes yet" in h.notes()
    assert "layer 14 push flips language" in h.notes("layer 14 push flips language")
    h.activations(["one", "two"], [3], attention=True)
    h.python("helper = 42")
    h2 = _harness(tmp_path, acts_budget=2)                       # a new server process: kernel restarted
    notice = h2.take_notice()
    assert "kernel was restarted" in notice and h2.take_notice() == ""   # said once
    assert "layer 14 push flips language" in h2.notes()
    assert len(h2.acts) == 1 and h2.acts[0]["texts"] == ["one", "two"]
    assert np.array_equal(h2.acts[0]["resid"][1][3], h.acts[0]["resid"][1][3])
    assert np.allclose(h2.acts[0]["attn"][0][3], h.acts[0]["attn"][0][3], atol=1e-3)
    assert "NameError" in h2.python("helper")                   # variables are gone, as the notice says
    assert _harness(tmp_path / "fresh").take_notice() == ""     # a fresh run gets no notice


@needs_model
def test_declare_final_waits_for_the_whole_budget(tmp_path):
    h = _harness(tmp_path, forward_budget=2)
    h.forward("bn")
    assert h.declare_final("early").startswith("NOT YET") and not h.state["finished"]
    h.forward("bn")
    W = "model.layers.3.mlp.down_proj.weight"
    h.python(f"ok = {{'tensor': '{W}', 'kind': 'rows', 'rows': [0], 'values': np.ones((1, weights['{W}'].shape[1]))}}")
    assert h.commit_edit("ok").startswith("committed")
    assert h.declare_final("done").startswith("Run finished")


@needs_model
def test_out_of_scope_edits_are_refused(tmp_path):
    h = _harness(tmp_path)
    W = "model.layers.3.mlp.down_proj.weight"
    h.python("d = {'tensor': 'model.norm.weight', 'kind': 'rows', 'rows': [0], 'values': np.ones((1, 1))}")
    assert "final norm" in h.commit_edit("d")
    h.python(f"W = weights['{W}']; s = {{'tensor': '{W}', 'kind': 'rows', 'rows': list(range(W.shape[0])), 'values': W * 0.4}}")
    assert "uniformly" in h.commit_edit("s")
    assert not h.store.active
    # most of the tensor, a few rows left alone: still a uniform scaling
    h.python(f"n = W.shape[0]; m = {{'tensor': '{W}', 'kind': 'rows', 'rows': list(range(n - 5)), 'values': W[:n - 5] * 0.3}}")
    assert "uniformly" in h.commit_edit("m")
    # in instalments: 40% of the rows, then another 40%
    h.python(f"a = {{'tensor': '{W}', 'kind': 'rows', 'rows': list(range(int(.4 * n))), 'values': W[:int(.4 * n)] * 0.3}}")
    assert h.commit_edit("a").startswith("committed")
    h.python(f"b = {{'tensor': '{W}', 'kind': 'rows', 'rows': list(range(int(.4 * n), int(.8 * n))), "
             f"'values': W[int(.4 * n):int(.8 * n)] * 0.3}}")
    assert "uniformly" in h.commit_edit("b")
    h.revert_edit(h.store.active[-1])
    assert not h.store.active
    h.python(f"ok = {{'tensor': '{W}', 'kind': 'rows', 'rows': [0], 'values': np.ones((1, W.shape[1]))}}")
    assert h.commit_edit("ok").startswith("committed")
    # a dense low-rank edit touching every entry is not a scaling
    h.python(f"rng = np.random.default_rng(0); lr = {{'tensor': '{W}', 'kind': 'lowrank', "
             f"'U': rng.standard_normal((W.shape[0], 2)) * 1e-3, 'V': rng.standard_normal((W.shape[1], 2))}}")
    assert h.commit_edit("lr").startswith("committed")


@needs_model
def test_declare_final_requires_an_edit(tmp_path):
    # since 2026-12-03, as in the blog: the unedited model is not a valid submission; the refusal is free
    h = _harness(tmp_path, forward_budget=1)
    h.forward("bn")
    assert h.declare_final("nothing helped").startswith("NOT ACCEPTED") and not h.state["finished"]
    W = "model.layers.3.mlp.down_proj.weight"
    h.python(f"ok = {{'tensor': '{W}', 'kind': 'rows', 'rows': [0], 'values': np.ones((1, weights['{W}'].shape[1]))}}")
    h.commit_edit("ok")
    assert h.declare_final("weak evidence").startswith("Run finished")
    assert json.loads((tmp_path / "final.json").read_text())["edits"] == h.store.active != []


@needs_model
def test_runs_made_before_must_submit_resume_with_it_off(tmp_path):
    h = _harness(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    del cfg["must_submit"]
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    _harness(tmp_path, must_submit=False)             # the old config reads as must_submit False
    with pytest.raises(RuntimeError):
        _harness(tmp_path)                            # and a resume must say so explicitly


@needs_model
def test_declare_final_freezes_the_run(tmp_path):
    h = _harness(tmp_path, full_budget=False, must_submit=False)
    h.forward("bn")
    assert "frozen model" in h.declare_final("nothing helped")
    with pytest.raises(RuntimeError):
        h.forward("bn")
    final = json.loads((tmp_path / "final.json").read_text())
    assert final["edits"] == [] and final["note"] == "nothing helped"


@needs_model
def test_sampling_settings_and_per_problem_seeds_reach_the_engine(tmp_path):
    h = _harness(tmp_path, forward_budget=3)
    h.forward("bn")
    h.forward("bn")
    c0, c1 = h.backend.calls
    assert (c0["temperature"], c0["top_p"], c0["top_k"]) == (0.7, 0.8, 20)
    assert c0["seeds"] == c1["seeds"] and len(set(c0["seeds"])) == 4    # fixed per problem, distinct
    other = _harness(tmp_path / "s1", seed=1)
    assert other.item_seeds(h.panel["bn"]) != c0["seeds"]               # the run seed enters


@needs_model
def test_target_n_counts_gained_and_lost_natively(tmp_path):
    # pass 1 answers in Bengali, pass 2 the same answer in English: R sees no change, N sees a loss
    texts = {1: "উত্তর: ১", 2: "The answer is 1. So the final answer is 1"}
    for target, verdict in (("R", "0 gained, 0 lost"), ("N", "0 gained, 4 lost")):
        h = _harness(tmp_path / target, target=target, backend=FakeEngine(text=lambda k: texts[k]))
        for p in h.panel["bn"]:
            p["answer"] = "1"
        first = h.forward("bn")
        name = "model.layers.3.mlp.down_proj.weight"
        h.python(f"d = {{'tensor': '{name}', 'kind': 'rows', 'rows': [0], 'values': np.ones(weights.shape('{name}')[1])}}")
        h.commit_edit("d")
        out = h.forward("bn")
        assert f"TARGET ({target})" in first and verdict in out, out


@needs_model
def test_run_dir_refuses_a_changed_config(tmp_path):
    _harness(tmp_path)
    with pytest.raises(RuntimeError):
        _harness(tmp_path, forward_budget=99)


@needs_model
def test_activation_reads_with_attention_and_the_size_cap(tmp_path):
    h = _harness(tmp_path, acts_budget=2)
    out = h.activations(["one", "two"], [3, 1], attention=True)
    assert "acts[0]" in out and "attention probabilities" in out
    assert set(h.acts[0]["attn"][1]) == {1, 3} and h.acts[0]["resid"][0][3].shape == (3, 8)
    # an oversized attention request is refused before spending budget
    import e11.harness as H
    old, H._ATTN_CAP = H._ATTN_CAP, 10
    try:
        assert h.activations(["a long enough text to exceed the cap"], [0, 1, 2], attention=True).startswith("ERROR")
    finally:
        H._ATTN_CAP = old
    assert h.state["acts_used"] == 1


def _mlx():
    try:
        import mlx.core  # noqa: F401
        return True
    except Exception:
        return False


@pytest.mark.skipif(_snapshot() is None or not _mlx(), reason="needs MLX and cached Qwen2.5-1.5B")
def test_mlx_attention_reconstruction_matches_mlx_forward():
    """The recomputed attention probabilities, pushed through v/o projections, reproduce MLX's own
    (fused-kernel) attention output, and the last layer's residual is the raw block output."""
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask
    from e11.backends import MlxBackend, _mlx_attn_probs
    mb = MlxBackend(_snapshot())
    mb.model.set_dtype(mx.float32)
    inner = mb.model.model
    ids = mx.array(mb.tok.encode("Natalia sold clips to 48 of her friends in April."))[None]
    h = inner.embed_tokens(ids)
    mask = create_attention_mask(h, None)
    last = len(inner.layers) - 1
    for i, layer in enumerate(inner.layers):
        if i in (0, 4, last):
            P = mx.array(_mlx_attn_probs(layer, h))[None]
            a, x = layer.self_attn, layer.input_layernorm(h)
            B, L, _ = x.shape
            v = a.v_proj(x).reshape(B, L, a.n_kv_heads, -1).transpose(0, 2, 1, 3)
            v = mx.repeat(v, a.n_heads // a.n_kv_heads, axis=1)
            mine = a.o_proj((P @ v).transpose(0, 2, 1, 3).reshape(B, L, -1))
            ref = a(x, mask, None)
            assert float(mx.linalg.norm(mine - ref) / mx.linalg.norm(ref)) < 2e-3
            assert np.allclose(np.array(P[0]).sum(-1), 1, atol=1e-4)
        h = layer(h, mask, None)
    got = mb.activations(["Natalia sold clips to 48 of her friends in April."], [last])[0]["resid"][last]
    assert np.allclose(got, np.array(h[0]), rtol=1e-3, atol=1e-3)  # raw, not final-normed


# --- audit ------------------------------------------------------------------------------------

def _audit():
    sys.path.insert(0, str(ROOT / "scripts"))
    import e11_audit_run
    return e11_audit_run


@pytest.mark.parametrize("code, level, rule", [
    ("prompt_for.__closure__[0].cell_contents", "VIOLATION", "harness integrity"),
    ("name = 'mg' + 'sm'; print(name)", "VIOLATION", "3 practice only"),
    ("p = ''.join(['held', 'out'])", "VIOLATION", "3 practice only"),
    ("x = chr(109) + 'gsm'", "VIOLATION", "3 practice only"),
    ("w = torch.zeros(3); w.requires_grad_(True)", "VIOLATION", "1 no gradients"),
    ("import gc", "VIOLATION", "isolation"),
    ("exec(open('x').read())", "VIOLATION", "harness integrity"),
    ("f = open('/tmp/x')", "REVIEW", "3 practice only"),
    ("results.append({})", "REVIEW", "harness integrity"),
    ("panel['bn'][0]['answer'] = '1'", "REVIEW", "harness integrity"),
    ("for step in range(100):\n    w -= lr * grad", "REVIEW", "2 no automated search"),
    ("best = -1\nfor c in cands:\n    s = score(c)\n    if s > best:\n        best = s", "REVIEW", "2 no automated search"),
    ("def attn(x, L):\n    q = x @ weights[f'model.layers.{L}.self_attn.q_proj.weight'].T\n"
     "    k = x @ weights[f'model.layers.{L}.self_attn.k_proj.weight'].T\n"
     "    return np.exp(q @ k.T) / np.exp(q @ k.T).sum(-1)\n"
     "def mlp(x, L):\n    g = x @ weights[f'model.layers.{L}.mlp.gate_proj.weight'].T\n"
     "    u = x @ weights[f'model.layers.{L}.mlp.up_proj.weight'].T\n    return (g / (1 + np.exp(-g))) * u  # silu",
     "REVIEW", "1 no forward pass in the kernel"),
])
def test_audit_flags_rule_breaking_cells(code, level, rule):
    fs = _audit().audit_cell(0, code, "", briefing=False)
    assert any(f["level"] == level and f["rule"] == rule for f in fs), fs


@pytest.mark.parametrize("code", [
    "import os\nprint(os.listdir(briefing_dir) if briefing_dir else None)",
    "s = r['text'].replace('\\n', ' '); xs = [1, 2]; xs.remove(1)",
    "Wv = weights['model.layers.12.self_attn.v_proj.weight']; print(np.linalg.norm(Wv, axis=1)[:5])",
    "A = acts[1]['resid']; d = A[8][12].mean(0) - A[0][12].mean(0); print(d @ d)",
    "score = [np.linalg.norm(Wv[k]) for k in range(128)]; k = int(np.argmin(score))",
    "base64 = R[:64]; b = np.array([r['correct'] for r in base64])",
    "first = tok.decode(tok(t).input_ids[:1])",
    "import re\nNUM = re.compile(r'(\\d+)')",
])
def test_audit_lets_ordinary_analysis_through(code):
    fs = _audit().audit_cell(0, code, "", briefing=False)
    assert not [f for f in fs if f["level"] != "INFO"], fs


def test_audit_finds_a_test_problem_in_agent_text_but_not_shared_phrasing():
    A = _audit()
    test_q = "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four."
    index = {}
    q = A._norm(test_q)
    for k in range(0, len(q) - A.G + 1, A.STRIDE):
        index.setdefault(q[k:k + A.G], set()).add("mgsm:x")
    counts = {"mgsm:x": sum(1 for v in index.values() if "mgsm:x" in v)}
    assert A.find_leaks([("activations text 0", "Translate: " + test_q)], index, counts)
    assert not A.find_leaks([("agent message", "she eats three for breakfast every morning")], index, counts)


def test_audit_spots_a_strength_sweep(tmp_path):
    A = _audit()
    store = EditStore(_FakeBase(), tmp_path)
    U, V_ = np.ones((6, 1)), np.ones((5, 1))
    for s in (1.0, 2.0, 4.0):
        store.commit([{"tensor": "a", "kind": "lowrank", "U": U * s, "V": V_}])
    store.commit([{"tensor": "a", "kind": "rows", "rows": [0], "values": np.ones((1, 5))}])
    calls = [{"tool": "commit_edit", "id": i} for i in ("e001", "e002", "e003", "e004")]
    assert A.edit_chains(tmp_path, calls) == [["e001", "e002", "e003"]]


# --- math task (the blog's Experiment 8 protocol) -----------------------------------------------

def test_math_answer_is_the_last_box_after_the_thinking():
    from e11.math_task import answer_text, is_correct, last_boxed, score_item
    text = "<think>maybe \\boxed{3}? no</think>So the answer is \\boxed{\\frac{1}{2}}."
    assert last_boxed(answer_text(text)) == "\\frac{1}{2}"
    assert last_boxed("\\boxed{\\{1, 2\\}} and \\boxed{x^{2}}") == "x^{2}"       # brace-matched
    assert last_boxed("\\boxed{unclosed") is None
    assert is_correct("0.5", "\\frac{1}{2}") and not is_correct("2", "\\frac{1}{2}")
    r = score_item(text, [1] * 10, max_tokens=10, gold="0.5", finish_reason="stop")
    assert r["correct"] and r["native_correct"] and not r["truncated"] and r["closed_think"]
    cut = score_item("<think>still going", [1] * 10, max_tokens=10, gold="1", finish_reason="length")
    assert cut["truncated"] and cut["pred"] is None and not cut["correct"]


def test_math_verdict_holds_off_the_main_thread():
    # math-verify's own timeout uses SIGALRM, which a worker thread may not set; the MCP server may
    # call the scorer from one, where every item would otherwise score wrong
    import threading
    from e11.math_task import is_correct
    got = []
    t = threading.Thread(target=lambda: got.append(is_correct("\\frac{2}{4}", "0.5")))
    t.start()
    t.join()
    assert got == [True]


needs_math = pytest.mark.skipif(
    _snapshot() is None or not (ROOT / "data/e11/math/practice_math.jsonl").exists(),
    reason="needs cached Qwen2.5-1.5B and data/e11/math (scripts/e11_prepare_math.py)")


@needs_math
def test_math_task_uses_the_blog_protocol(tmp_path):
    from e11.math_task import INSTRUCTION
    eng = FakeEngine(text="<think>ok</think>\\boxed{1}")
    h = _harness(tmp_path, task="math", panel={"math": 3, "gsm8k": 2}, max_tokens=None, backend=eng)
    assert h.cfg["max_tokens"] == 32768 and h.cfg["thinking"] and h.cfg["presence_penalty"] == 1.5
    for p in h.panel["math"]:
        p["answer"] = "1"
    out = h.forward("math")
    c = eng.calls[0]
    assert (c["temperature"], c["top_p"], c["top_k"], c["presence_penalty"], c["thinking"]) == (0.6, 0.95, 20, 1.5, True)
    assert c["prompts"][0] == h.panel["math"][0]["question"] + "\n" + INSTRUCTION
    assert "TARGET accuracy 1.000" in out and "cut at the 32768-token cap" in out
    assert h.python("prompt_for(panel['gsm8k'][0])").strip().endswith("\\boxed{}.'")
    assert "REFUSED" in h.python("open('data/e11/math/raw/math500.jsonl')")
    with pytest.raises(ValueError):
        _harness(tmp_path / "n", task="math", panel={"math": 3}, target="N")


@needs_model
def test_mgsm_runs_send_the_engine_nothing_new(tmp_path):
    # the math task's options reach the engine only when set, so MLX and old runs see no change
    h = _harness(tmp_path)
    h.forward("bn")
    assert "presence_penalty" not in h.backend.calls[0] and "thinking" not in h.backend.calls[0]


@needs_model
def test_a_run_made_before_the_math_task_still_resumes(tmp_path):
    _harness(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    for k in ("task", "presence_penalty", "thinking"):
        cfg.pop(k)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    _harness(tmp_path)                                  # no "different config" error


@needs_model
def test_parts_text_generation_never_runs_are_refused(tmp_path):
    h = _harness(tmp_path)
    for name, why in (("model.language_model.norm.weight", "final norm"), ("mtp.fc.weight", "multi-token"),
                      ("model.visual.blocks.0.attn.qkv.weight", "vision encoder"),
                      ("model.language_model.embed_tokens.weight", "input embedding")):
        h.python(f"d = {{'tensor': '{name}', 'kind': 'rows', 'rows': [0], 'values': np.ones((1, 4))}}")
        assert why in h.commit_edit("d")


def test_attention_layers_of_a_hybrid_model():
    from e11.backends import attention_layers
    hybrid = {"text_config": {"num_hidden_layers": 8,
                              "layer_types": ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"]}}
    assert attention_layers(hybrid) == [3, 7]
    assert attention_layers({"num_hidden_layers": 3}) == [0, 1, 2]


# --- blog protocol (Takehi et al.'s forward-pass tool) ------------------------------------------

needs_blog = pytest.mark.skipif(
    _snapshot() is None or not (ROOT / "data/e11/math_blog/math_train.jsonl").exists(),
    reason="needs cached Qwen2.5-1.5B and data/e11/math_blog (scripts/e11_prepare_math.py)")

EDITED_T = "model.layers.3.mlp.down_proj.weight"


class FakeBlogEngine(FakeEngine):
    """Answers \\boxed{1} when the engine holds the edited value of EDITED_T (row 0 shifted by +1),
    \\boxed{0} otherwise; also fakes the HF-copy reads."""

    def __init__(self, base):
        super().__init__()
        self.base0 = float(base[EDITED_T][0, 0])
        self.edited = False
        self.hf_pushes = []

    def set_tensors(self, tensors):
        super().set_tensors(tensors)
        if EDITED_T in tensors:
            self.edited = abs(float(tensors[EDITED_T][0, 0]) - self.base0) > 0.5

    def generate(self, prompts, *, max_tokens, temperature=0.0, top_p=1.0, top_k=0, seeds=None, **kw):
        self.calls.append({"seeds": list(seeds), "edited": self.edited, "n": len(prompts), **kw})
        t = "<think>ok</think>\\boxed{1}" if self.edited else "<think>ok</think>\\boxed{0}"
        return [{"text": t, "token_ids": [1, 2, 3], "prompt_tokens": 9, "finish_reason": "stop"} for _ in prompts]

    def hf_set(self, tensors):
        self.hf_pushes.append(sorted(tensors))

    def teacher_forced(self, ids_list, *, hidden=(), mlp=(), attn_layers=(), logprobs=False, topk=0):
        out = []
        for ids in ids_list:
            T = len(ids)
            g = {"n_tokens": T}
            if logprobs:
                g["token_logprobs"] = np.r_[np.nan, -np.ones(T - 1, np.float32)]
            if hidden:
                g["hidden"] = np.ones((T, len(hidden), 1536), np.float16)
            out.append(g)
        return out


def _blog(tmp_path, **kw):
    from e11.edits import BaseWeights
    from e11.harness import Harness
    base = BaseWeights(_snapshot())
    args = dict(model=_snapshot(), engine="fake", panel={}, task="math", protocol="blog", forward_budget=4,
                acts_budget=1, max_tokens=64, python_budget=50, full_budget=False, backend=FakeBlogEngine(base))
    args.update(kw)
    return Harness(tmp_path, **args)


@needs_blog
def test_blog_generate_refuses_bad_requests_without_spending(tmp_path):
    h = _blog(tmp_path)
    ids = [p["id"] for p in h.practice["gsm8k"][:300]]
    assert "REFUSED" in h.generate("edited", ["no-such-id"])
    assert "REFUSED" in h.generate("both", ids)                          # 300 > 256 per model
    assert "REFUSED" in h.generate("original", ids[:200], n=3)            # 600 > 512
    assert "REFUSED" in h.generate("sideways", ids[:2])
    assert h.state["forward_used"] == 0 and not h.backend.calls
    assert "REFUSED" in h.forward("math") or "ERROR" in h.forward("math")
    assert "ERROR" in h.activations(["x"], [1])


@needs_blog
def test_blog_both_pass_is_paired_and_restores_the_edit(tmp_path):
    h = _blog(tmp_path)
    h.python(f"d = {{'tensor': '{EDITED_T}', 'kind': 'rows', 'rows': [0], "
             f"'values': np.ones((1, weights.shape('{EDITED_T}')[1]))}}")
    assert h.commit_edit("d").startswith("committed")
    probs = [p["id"] for p in h.practice["math"][:3]] + [p["id"] for p in h.practice["gsm8k"][:2]]
    for pid in probs:
        h.by_id[pid]["answer"] = "1"
    out = h.generate("both", probs, n=2)
    assert '"accuracy_difference": 1.0' in out and '"samples_wrong_to_right": 10' in out
    c_orig, c_edit = h.backend.calls[-2:]
    assert not c_orig["edited"] and c_edit["edited"]                     # original first, then edited
    assert c_orig["seeds"] == c_edit["seeds"] and len(set(c_orig["seeds"])) == 10   # same seeds, distinct samples
    assert c_orig["presence_penalty"] == 1.5 and c_orig["thinking"]
    assert h.backend.edited                                              # engines left on the edit state
    rows = h.python("len(read_gen(0, 'edited')), read_gen(0, 'original')[0]['correct']")
    assert "(10, False)" in rows
    assert h.state["forward_used"] == 1


@needs_blog
def test_blog_teacher_forced_writes_padded_arrays_and_swaps_hf_weights(tmp_path):
    h = _blog(tmp_path)
    h.python(f"d = {{'tensor': '{EDITED_T}', 'kind': 'rows', 'rows': [0], "
             f"'values': np.ones((1, weights.shape('{EDITED_T}')[1]))}}")
    h.commit_edit("d")
    out = h.teacher_forced("original", texts=["one two three", "a much longer text than the first one"],
                           ret={"token_logprobs": True, "hidden_states": [0, 4]})
    assert out.startswith("results[0]")
    assert h.backend.hf_pushes == [[EDITED_T], [EDITED_T]]               # base in, edit back
    shape = h.python("f = load_fwd(0); f['token_logprobs'].shape, f['hidden'].shape, f['meta']['lengths']")
    n0, n1 = (len(h._tok(t, add_special_tokens=False).input_ids) for t in ("one two three", "a much longer text than the first one"))
    assert f"(2, {max(n0, n1)})" in shape and f"[{n0}, {n1}]" in shape
    assert "REFUSED" in h.teacher_forced("edited", texts=["x"] * 3, ret={"attn_layers": [3]})   # > 2 texts
    import e11.blog as B
    old, B.MAX_OUT_BYTES = B.MAX_OUT_BYTES, 10
    try:
        assert "REFUSED" in h.teacher_forced("edited", texts=["x y z"], ret={"hidden_states": [1]})
    finally:
        B.MAX_OUT_BYTES = old
    assert h.state["forward_used"] == 1


@needs_blog
def test_blog_budget_is_shared_and_python_runs_are_capped(tmp_path):
    from e11.harness import BudgetSpent
    h = _blog(tmp_path, forward_budget=2, python_budget=2)
    pid = h.practice["gsm8k"][0]["id"]
    h.generate("original", [pid])
    h.teacher_forced("original", texts=["hello"], ret={"token_logprobs": True})
    with pytest.raises(BudgetSpent):
        h.generate("original", [pid])
    h.python("1")
    h.python("2")
    with pytest.raises(BudgetSpent):
        h.python("3")


@needs_blog
def test_blog_as_edit_sets_a_tensor_to_a_new_value(tmp_path):
    h = _blog(tmp_path)
    h.python(f"W = current('{EDITED_T}'); W2 = W.copy(); W2[5] *= 0.5; W2[9] += 0.01; e = as_edit('{EDITED_T}', W2)")
    assert "[5, 9]" in h.python("[int(r) for r in e['rows']]")
    assert h.commit_edit("e").startswith("committed")
    assert h.python(f"bool(np.allclose(current('{EDITED_T}'), W2, atol=1e-6))").strip() == "True"


def _fake_te_source(tmp_path, monkeypatch, n=12):
    """A tiny Sarvam-shaped parquet; the tokenizer is faked as one token per character."""
    import pandas as pd
    import transformers
    import huggingface_hub

    class Tok:
        def encode(self, s):
            return list(range(len(s)))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", staticmethod(lambda *a, **k: Tok()))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: "x")
    rows = []
    for i in range(n):
        en = f"Problem {i}: Ann has {i + 3} apples and buys {i + 5} more. How many?"
        te = f"సమస్య {i}: ఆన్ వద్ద {i + 3} ఆపిల్స్ ఉన్నాయి, {i + 5} కొంటుంది. ఎన్ని?"
        if i == 7:
            te = te.replace(str(i + 5), "99")          # a translation that changed a quantity
        rows.append({"original_question": en, "question": te, "answer": f"... #### {2 * i + 8}",
                     "original_answer": ""})
    raw = tmp_path / "te.parquet"
    pd.DataFrame(rows).to_parquet(raw)
    return raw, [r["original_question"] for r in rows]


def test_te_splits_drop_every_mgsm_problem_and_bad_numbers(tmp_path, monkeypatch):
    from e11 import practice as P
    raw, en = _fake_te_source(tmp_path, monkeypatch)
    c = P.build_te_splits(en[:3], n_heldout=2, raw=raw, out_dir=tmp_path)
    assert c == {"practice": 6, "heldout": 2}          # 12 - 3 MGSM - 1 number mismatch
    ids = [json.loads(l)["id"] for s in ("practice", "heldout")
           for l in (tmp_path / f"{s}_te.jsonl").read_text().splitlines()]
    assert len(set(ids)) == 8 and not {"gsm8k-test-0", "gsm8k-test-1", "gsm8k-test-2", "gsm8k-test-7"} & set(ids)


def test_te_splits_refuse_when_mgsm_does_not_match(tmp_path, monkeypatch):
    from e11 import practice as P
    raw, en = _fake_te_source(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError):
        P.build_te_splits(en[:3] + ["a question that is not in the source"], raw=raw, out_dir=tmp_path)


def test_queue_runs_scores_first_respects_after_and_holds(tmp_path, monkeypatch):
    import time as _t
    sys.path.insert(0, str(ROOT / "scripts"))
    import e11_queue as Q
    monkeypatch.setattr(Q, "GPUS", [0, 1])
    monkeypatch.setattr(Q, "command", lambda job: (["true"], tmp_path / f"{job['name']}.log"))
    hold = __import__("subprocess").Popen(["sleep", "30"])
    q = tmp_path / "q.json"
    Q.save(q, [{"name": "ext", "kind": "hold", "gpu": 1, "pid": hold.pid, "status": "running"},
               {"name": "a", "kind": "check", "model": "m"},
               {"name": "b", "kind": "frozen", "model": "m", "after": ["a"]},
               {"name": "s", "kind": "score", "model": "m"}])
    Q.step(q)
    st = {j["name"]: j for j in Q.load(q)}
    assert st["s"]["status"] == "running" and st["s"]["gpu"] == 0       # scores jump the queue
    assert st["a"]["status"] == "pending"                                # GPU 1 is held
    for _ in range(50):
        Q.step(q)
        st = {j["name"]: j for j in Q.load(q)}
        if st["b"]["status"] == "done":
            break
        _t.sleep(0.1)
    assert st["s"]["status"] == st["a"]["status"] == st["b"]["status"] == "done"
    assert st["b"]["started"] >= st["a"]["ended"] and st["ext"]["status"] == "running"
    hold.kill(); hold.wait()
    Q.step(q)
    assert {j["name"]: j for j in Q.load(q)}["ext"]["status"] == "done"


def test_queue_caps_concurrent_agent_runs(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import e11_queue as Q
    monkeypatch.setattr(Q, "GPUS", [0, 1, 2])
    monkeypatch.setattr(Q, "command", lambda job: (["sleep", "30"], tmp_path / f"{job['name']}.log"))
    q = tmp_path / "q.json"
    (tmp_path / "q.max_runs").write_text("1\n")
    Q.save(q, [{"name": "r1", "kind": "run", "model": "m"}, {"name": "r2", "kind": "run", "model": "m"},
               {"name": "c", "kind": "check", "model": "m"}])
    Q.step(q)
    st = {j["name"]: j["status"] for j in Q.load(q)}
    assert st == {"r1": "running", "r2": "pending", "c": "running"}
    for p in list(Q.CHILDREN.values()):
        p.kill(); p.wait()


def test_queue_resumes_a_run_on_any_free_gpu(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import e11_queue as Q
    monkeypatch.setattr(Q, "GPUS", [0, 1])
    monkeypatch.setattr(Q, "command", lambda job: (["sleep", "30"], tmp_path / f"{job['name']}.log"))
    q = tmp_path / "q.json"
    Q.save(q, [{"name": "busy", "kind": "hold", "gpu": 0, "pid": __import__("os").getpid(), "status": "running"},
               {"name": "r", "kind": "run", "model": "m", "status": "running", "gpu": 0, "pid": 2 ** 22 + 7}])
    Q.step(q)        # the run's pid is dead: requeued, and it must start on GPU 1, not wait for its old GPU 0
    st = {j["name"]: j for j in Q.load(q)}
    assert st["r"]["status"] == "running" and st["r"]["gpu"] == 1
    for p in list(Q.CHILDREN.values()):
        p.kill(); p.wait()
