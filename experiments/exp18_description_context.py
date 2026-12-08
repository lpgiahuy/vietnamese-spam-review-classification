"""Exp18: PhoBERT-base reading (comment, product description) pairs (notebook CONTEXT_FIELD = "description").

The ViSpamReviews v2 paper (arXiv 2405.13292) reports its best spam-type result with the product
description. Colab T4, 4 epochs, lr 2e-5, batch 32, max_len 256 (the description is truncated to fit).
Compared with the v8 recipe (k-NN block, 20% logistic blend, label-1 weight 2.0) over 6 CV fold seeds:
  * v8
  * v8 + phobert_desc
  * v8 with phobert_ctx replaced by phobert_desc
Run from the repository root.
"""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without `pip install -e .`

from ds102.config import LEVEL1_MODELS, LOGREG_SHARE  # noqa: E402
from ds102.data import comment_counts, f1_macro, load_pool, stratified_folds  # noqa: E402
from ds102.features import level2_meta_matrix  # noqa: E402
from ds102.level1 import text_views  # noqa: E402
from ds102.neighbors import neighbor_blocks  # noqa: E402
from ds102.stacking import decide, fit_level2, level1_blocks, predict_level2, transformer_blocks  # noqa: E402

warnings.filterwarnings("ignore")
FOLD_SEEDS = [1, 2, 3, 4, 5, 6]
V8 = ["phobert", "phobert_ctx", "visobert", "visobert_ctx"]
STACKS = {
    "v8": V8,
    "v8 + phobert_desc": V8 + ["phobert_desc"],
    "phobert_ctx -> phobert_desc": ["phobert", "phobert_desc", "visobert", "visobert_ctx"],
}


def main():
    pool, test = load_pool()
    y = pool.spam_label.values
    pool_views, test_views = text_views(pool), text_views(test)
    l1, _ = level1_blocks(pool_views, y, test_views, LEVEL1_MODELS, log=lambda *a: None)
    transformer_blocks(["phobert_ctx", "phobert_desc"], y, len(test))
    knn, _ = neighbor_blocks(pool_views.text.tolist(), y, test_views.text.tolist())
    meta = level2_meta_matrix(pool, comment_counts(pool, test), sorted(pool.category.unique()))

    scores = {}
    for name, tags in STACKS.items():
        bert, _ = transformer_blocks(tags, y, len(test), log=lambda *a: None)
        X = np.hstack(l1 + bert + [knn, meta])
        s = []
        for seed in FOLD_SEEDS:
            oof = np.zeros((len(y), 4))
            for fit_idx, val_idx in stratified_folds(y, seed=seed):
                model = fit_level2(X[fit_idx], y[fit_idx], n_seeds=3, logreg_share=LOGREG_SHARE)
                oof[val_idx] = predict_level2(model, X[val_idx])
            s.append(f1_macro(y, decide(oof)))
        scores[name] = np.array(s)
        print(f"{name:<28} {np.round(s, 4)} mean {np.mean(s):.4f}", flush=True)
    for name, s in scores.items():
        gain = s - scores["v8"]
        print(f"gain of {name:<28} {gain.mean():+.4f} ± {gain.std():.4f}  ({(gain > 0).sum()}/{len(gain)} seeds > 0)")


if __name__ == "__main__":
    main()
