"""Exp19: average each transformer over several fine-tuning seeds (notebook SEED = 1, 2, ... next to seed 42).

Fine-tuning a transformer varies with the random seed (classifier initialisation, batch order, dropout); every run
uses the shared folds, so the average of the runs is still out-of-fold. The extra runs are found automatically
(bert_oof_<tag>_s<seed>.npy in artifacts/transformers). Compared with the v9 recipe over 6 CV fold seeds:
  * v9 (seed 42 only)
  * v9 with every transformer averaged over all of its available seeds
  * v9 with one transformer averaged at a time (which models gain from it)
Run from the repository root.
"""
import re
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without `pip install -e .`

from ds102.config import LEVEL1_MODELS, LOGREG_SHARE, STACK_TRANSFORMERS, TRANSFORMER_DIR  # noqa: E402
from ds102.data import comment_counts, f1_macro, load_pool, stratified_folds  # noqa: E402
from ds102.features import level2_meta_matrix  # noqa: E402
from ds102.level1 import text_views  # noqa: E402
from ds102.neighbors import neighbor_blocks  # noqa: E402
from ds102.stacking import (decide, fit_level2, level1_blocks, load_transformer_probs, predict_level2,  # noqa: E402
                            transformer_blocks)

warnings.filterwarnings("ignore")
FOLD_SEEDS = [1, 2, 3, 4, 5, 6]


def available_seeds(tag):
    """Extra fine-tuning seeds with both OOF and test files for `tag`."""
    seeds = []
    for p in TRANSFORMER_DIR.glob(f"bert_oof_{tag}_s*.npy"):
        match = re.fullmatch(rf"bert_oof_{re.escape(tag)}_s(\d+)\.npy", p.name)
        if match and (TRANSFORMER_DIR / f"bert_test_{tag}_s{match[1]}.npy").exists():
            seeds.append(int(match[1]))
    return sorted(seeds)


def main():
    seeds = {tag: available_seeds(tag) for tag in STACK_TRANSFORMERS}
    seeds = {tag: s for tag, s in seeds.items() if s}
    if not seeds:
        sys.exit(f"no extra-seed files (bert_oof_<tag>_s<seed>.npy) in {TRANSFORMER_DIR}")

    pool, test = load_pool()
    y = pool.spam_label.values
    print("single transformers (OOF F1-macro, argmax):")
    for tag, extra in seeds.items():
        runs = [f1_macro(y, load_transformer_probs(tag, seeds=[])[0].argmax(1))]
        runs += [f1_macro(y, np.load(TRANSFORMER_DIR / f"bert_oof_{tag}_s{s}.npy").argmax(1)) for s in extra]
        mean = f1_macro(y, load_transformer_probs(tag, seeds=extra)[0].argmax(1))
        print(f"  {tag:<14} seeds {[42] + extra}: {np.round(runs, 4)} -> average of runs {mean:.4f}")

    pool_views, test_views = text_views(pool), text_views(test)
    l1, _ = level1_blocks(pool_views, y, test_views, LEVEL1_MODELS, log=lambda *a: None)
    knn, _ = neighbor_blocks(pool_views.text.tolist(), y, test_views.text.tolist())
    meta = level2_meta_matrix(pool, comment_counts(pool, test), sorted(pool.category.unique()))

    stacks = {"v9 (seed 42)": {}, "v9, all averaged": seeds}
    if len(seeds) > 1:
        stacks.update({f"v9, {tag} averaged": {tag: s} for tag, s in seeds.items()})
    scores = {}
    for name, stack_seeds in stacks.items():
        bert, _ = transformer_blocks(STACK_TRANSFORMERS, y, len(test), log=lambda *a: None, seeds=stack_seeds)
        X = np.hstack(l1 + bert + [knn, meta])
        s = []
        for seed in FOLD_SEEDS:
            oof = np.zeros((len(y), 4))
            for fit_idx, val_idx in stratified_folds(y, seed=seed):
                model = fit_level2(X[fit_idx], y[fit_idx], n_seeds=3, logreg_share=LOGREG_SHARE)
                oof[val_idx] = predict_level2(model, X[val_idx])
            s.append(f1_macro(y, decide(oof)))
        scores[name] = np.array(s)
        print(f"{name:<32} {np.round(s, 4)} mean {np.mean(s):.4f}", flush=True)
    for name, s in scores.items():
        gain = s - scores["v9 (seed 42)"]
        print(f"gain of {name:<32} {gain.mean():+.4f} ± {gain.std():.4f}  ({(gain > 0).sum()}/{len(gain)} seeds > 0)")


if __name__ == "__main__":
    main()
