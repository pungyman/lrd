"""E5 addendum — DiffPCA rank sweep BELOW 10, lambda RE-TUNED per rank.

Tests whether the DiffPCA subspace's MGSM accuracy peaks below Alg1's structural cap
(L-1 = cfg.rank = 10) on the low-resource languages. Unlike nb08's H5 sweep (which holds
lambda frozen at the r=10 value), here lambda is re-tuned per rank via coordinate_search on
dev only. Alg1 @ r=10 (also lambda-tuned) and the clean baseline are the reference lines.

Subspaces are language-agnostic (built from all 11 langs' parallel-MATH activations), so each
rank's subspace is built ONCE and reused across eval languages; only lambda is tuned per (lang,
rank) on that language's dev split. Test numbers are test-only. Mirrors nb08's _tuned_run.

Env (as elsewhere): E5_MODEL, E5_N_SAMPLES, E5_TROUGH_JSON, E5_EVAL_BATCH,
E5_EVAL_MAX_BATCH_TOKENS, E5_MAX_NEW_TOKENS.
Usage: python scripts/rank_below10.py [--langs sw,te,th,bn] [--ranks 1,2,3,5,8,10,15,20]
       [--n 250] [--n-dev 30]
"""
import os, sys, pathlib, argparse, time
_root = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents]
             if (p / "src" / "config.py").exists())
sys.path.insert(0, str(_root / "src"))
import numpy as np
import pandas as pd
from config import Config, set_seeds, get_device, RESULTS_DIR
from extract import load_model_and_tokenizer, load_or_extract_acts
from candidates import build_layer_subspaces
from benchmarks import load_benchmark, split_dev_test
from intervene import MaskHolder, build_layer_hooks
from tuning import coordinate_search
from evaluate import run_eval

SEED = 0


def dev_subsample(dev, n_dev, seed=SEED):
    """Seeded dev subsample for tuning (same protocol as nb08._dev_subsample)."""
    if n_dev and len(dev) > n_dev:
        rng = np.random.default_rng(seed)
        pick = np.sort(rng.choice(len(dev), size=n_dev, replace=False))
        return [dev[i] for i in pick]
    return dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default="sw,te,th,bn")
    ap.add_argument("--ranks", default="1,2,3,5,8,10,15,20")
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--n-dev", type=int, default=30)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    set_seeds(SEED)
    cfg = Config(model_name=os.environ.get("E5_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
                 n_samples=int(os.environ.get("E5_N_SAMPLES", "7500")))
    device = get_device()
    tag = cfg.model_name.split("/")[-1]
    langs = args.langs.split(",")
    ranks = [int(r) for r in args.ranks.split(",")]
    out = args.out or str(RESULTS_DIR / f"E5_rankbelow10_{tag}.csv")
    t0 = time.time()

    model, tok = load_model_and_tokenizer(cfg, device)
    acts = load_or_extract_acts(cfg)
    n_layers = int(next(iter(acts.values())).shape[1])
    common = dict(model_tag=tag, scope="prompt_only", device=device, model_name=cfg.model_name)
    print(f"[rank_below10] {tag} n_layers={n_layers} langs={langs} ranks={ranks} "
          f"(alg1 cap r={cfg.rank})", flush=True)

    # subspaces are language-agnostic -> build once, reuse across langs
    alg1_subs = build_layer_subspaces(acts, range(n_layers), name="alg1", rank=cfg.rank)
    diff_subs = {r: build_layer_subspaces(acts, range(n_layers), name="diffpca", rank=r,
                                          diffpca_angular=True) for r in ranks}
    print(f"[rank_below10] built alg1@{cfg.rank} + diffpca ranks {ranks} ({time.time()-t0:.0f}s)",
          flush=True)

    def tuned_acc(subs, dev_tune, test, cond):
        spec, _ = coordinate_search(model, tok, dev_tune, subs, n_layers, grids=None, **common)
        mh = MaskHolder(scope=spec.scope)
        df = run_eval(model, tok, test, hooks=build_layer_hooks(spec, mask_holder=mh),
                      mask_holder=mh, device=device, model_name=cfg.model_name, cond=cond)
        return float(df["correct"].astype(float).mean()), str(spec.lam)

    rows = []
    for lang in langs:
        items = load_benchmark("mgsm", lang, "test", cfg=cfg, n=args.n, seed=SEED, n_shot=8)
        dev, test = split_dev_test(items, dev_frac=0.5, seed=SEED)
        dev_tune = dev_subsample(dev, args.n_dev)
        clean = run_eval(model, tok, test, hooks=None, device=device,
                         model_name=cfg.model_name, cond="clean")
        rows.append(dict(lang=lang, method="clean", rank=0, lam="",
                         acc=float(clean["correct"].astype(float).mean()), n_test=len(test)))
        a_acc, a_lam = tuned_acc(alg1_subs, dev_tune, test, "alg1_tuned")
        rows.append(dict(lang=lang, method="alg1", rank=cfg.rank, lam=a_lam, acc=a_acc, n_test=len(test)))
        print(f"[{lang}] clean={rows[-2]['acc']:.3f} alg1@{cfg.rank}={a_acc:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        for r in ranks:
            d_acc, d_lam = tuned_acc(diff_subs[r], dev_tune, test, "diffpca_tuned")
            rows.append(dict(lang=lang, method="diffpca", rank=r, lam=d_lam, acc=d_acc, n_test=len(test)))
            print(f"[{lang}] diffpca r={r}: acc={d_acc:.3f} ({time.time()-t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)   # checkpoint after each lang
    print(f"[rank_below10] wrote {out} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
