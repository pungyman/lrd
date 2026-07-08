"""Harness tests: log-likelihood scoring on a stubbed model, aggregation shape, real-model smoke."""
import types

import pandas as pd
import pytest
import torch

from benchmarks import BenchItem
from evaluate import (
    aggregate,
    low_resource_summary,
    paired_delta,
    run_eval,
    score_continuations,
)


class StubTokenizer:
    """Char-level tokenizer: token id = ord(char), so tests are fully deterministic."""

    pad_token_id = 0

    def __call__(self, text, add_special_tokens=True, **kw):
        return {"input_ids": [ord(c) for c in text]}


class StubModel:
    """Returns position-independent logits that strongly prefer a single target token id."""

    def __init__(self, target_id: int, vocab: int = 512):
        self.target_id = target_id
        self.vocab = vocab
        self.config = types.SimpleNamespace(_name_or_path="stub/StubModel")

    def __call__(self, input_ids):
        T = input_ids.shape[1]
        logits = torch.full((1, T, self.vocab), -10.0)
        logits[..., self.target_id] = 10.0
        return types.SimpleNamespace(logits=logits)


def test_score_continuations_argmax_picks_favored_token():
    tok = StubTokenizer()
    model = StubModel(target_id=ord("2"))
    scores = score_continuations(model, tok, "Q", ["1", "2"], device="cpu")
    assert scores[1] > scores[0]                      # the continuation containing '2' wins


def test_score_continuations_token_norm_changes_scale_not_favored_sign():
    tok = StubTokenizer()
    model = StubModel(target_id=ord("2"))
    raw = score_continuations(model, tok, "Q", ["22", "1"], device="cpu")
    normed = score_continuations(model, tok, "Q", ["22", "1"], device="cpu", token_norm=True)
    assert raw[0] > raw[1]                            # "22" has two favored tokens -> higher sum
    # token-normalized both are per-token; "22" per-token ~ favored, "1" per-token ~ unfavored
    assert normed[0] > normed[1]


def test_aggregate_shape_and_columns():
    df = pd.DataFrame([
        {"model": "M", "task": "mgsm", "lang": "en", "correct": True, "cond": "clean"},
        {"model": "M", "task": "mgsm", "lang": "en", "correct": False, "cond": "clean"},
        {"model": "M", "task": "mmlu", "lang": "de", "correct": True, "cond": "clean"},
    ])
    agg = aggregate(df, n_boot=50, seed=0)
    assert set(agg.columns) >= {"model", "task", "lang", "n", "acc", "acc_lo", "acc_hi", "cond"}
    assert len(agg) == 2                              # (mgsm,en) and (mmlu,de)
    row = agg[(agg["task"] == "mgsm") & (agg["lang"] == "en")].iloc[0]
    assert row["n"] == 2 and abs(row["acc"] - 0.5) < 1e-9


def _paired_frame():
    """Two conditions on identical items: 'sw' (low-resource) gains more than 'en' under cond_b."""
    rows = []
    # en (high-resource): cond_a correct [1, 0], cond_b [1, 1]  -> per-item delta (0, 1), mean 0.5
    for id_, (a, b) in {"e0": (1, 1), "e1": (0, 1)}.items():
        rows.append({"model": "M", "task": "mgsm", "lang": "en", "id": id_, "correct": bool(a), "cond": "alg1_tuned"})
        rows.append({"model": "M", "task": "mgsm", "lang": "en", "id": id_, "correct": bool(b), "cond": "diffpca_tuned"})
    # sw (low-resource): cond_a [0, 0], cond_b [1, 1] -> per-item delta (1, 1), mean 1.0
    for id_, (a, b) in {"s0": (0, 1), "s1": (0, 1)}.items():
        rows.append({"model": "M", "task": "mgsm", "lang": "sw", "id": id_, "correct": bool(a), "cond": "alg1_tuned"})
        rows.append({"model": "M", "task": "mgsm", "lang": "sw", "id": id_, "correct": bool(b), "cond": "diffpca_tuned"})
    return pd.DataFrame(rows)


def test_paired_delta_sign_magnitude_and_low_resource_flag():
    df = _paired_frame()
    pd_df = paired_delta(df, "diffpca_tuned", "alg1_tuned", n_boot=50, seed=0)
    assert set(pd_df.columns) >= {
        "model", "task", "lang", "n", "acc_a", "acc_b", "delta", "delta_lo", "delta_hi", "low_resource",
    }
    en = pd_df[pd_df["lang"] == "en"].iloc[0]
    sw = pd_df[pd_df["lang"] == "sw"].iloc[0]
    assert abs(en["delta"] - 0.5) < 1e-9 and abs(en["acc_a"] - 0.5) < 1e-9 and abs(en["acc_b"] - 1.0) < 1e-9
    assert abs(sw["delta"] - 1.0) < 1e-9
    assert not en["low_resource"] and sw["low_resource"]
    assert en["n"] == 2 and sw["n"] == 2


def test_paired_delta_enforces_id_alignment():
    df = _paired_frame()
    # drop one cond_b row so 'en' no longer pairs 1:1
    bad = df.drop(df[(df["lang"] == "en") & (df["id"] == "e1") & (df["cond"] == "diffpca_tuned")].index)
    with pytest.raises(ValueError):
        paired_delta(bad, "diffpca_tuned", "alg1_tuned", n_boot=10)


def test_low_resource_summary_groups_and_pools():
    df = _paired_frame()
    pd_df = paired_delta(df, "diffpca_tuned", "alg1_tuned", n_boot=50, seed=0)
    # fallback path (bootstrap over per-language deltas)
    summ = low_resource_summary(pd_df, n_boot=50, seed=0)
    assert set(summ.columns) >= {"low_resource", "n_langs", "delta", "delta_lo", "delta_hi"}
    assert len(summ) == 2
    lo_row = summ[summ["low_resource"]].iloc[0]
    hi_row = summ[~summ["low_resource"]].iloc[0]
    assert abs(lo_row["delta"] - 1.0) < 1e-9        # sw pools to +1.0
    assert lo_row["delta"] > hi_row["delta"]         # H3: low-resource edge is larger
    assert lo_row["n_langs"] == 1 and hi_row["n_langs"] == 1


def test_low_resource_summary_pooled_items_path():
    df = _paired_frame()
    pd_df = paired_delta(df, "diffpca_tuned", "alg1_tuned", n_boot=50, seed=0)
    # pooled-items path: pass the per-item frame + cond labels
    summ = low_resource_summary(
        pd_df, df, cond_b="diffpca_tuned", cond_a="alg1_tuned", n_boot=50, seed=0
    )
    lo_row = summ[summ["low_resource"]].iloc[0]
    assert abs(lo_row["delta"] - 1.0) < 1e-9          # pooled sw items still +1.0


def test_run_eval_rejects_unknown_task():
    it = BenchItem(task="bogus", lang="en", prompt="p", gold="1")
    with pytest.raises(ValueError):
        run_eval(StubModel(0), StubTokenizer(), [it], device="cpu")


@pytest.mark.slow
def test_run_eval_real_model_smoke():
    from config import Config, get_device
    from extract import load_model_and_tokenizer

    cfg = Config()
    device = get_device()
    model, tok = load_model_and_tokenizer(cfg, device)
    items = [
        BenchItem("mmlu", "en", "The capital of France is\nA. Berlin\nB. Paris\nC. Rome\nD. Madrid\nAnswer:",
                  gold="B", choices=("A", "B", "C", "D"), meta={"id": "smoke-mmlu-0"}),
        BenchItem("xwinograd", "en", "", gold="1",
                  choices=("The cat ran because the cat was scared.",
                           "The cat ran because the dog was scared."),
                  meta={"id": "smoke-xwino-0"}),
    ]
    df = run_eval(model, tok, items, device=device, model_name=cfg.model_name)
    assert len(df) == 2
    assert set(df.columns) >= {"model", "task", "lang", "pred", "gold", "correct", "cond"}
