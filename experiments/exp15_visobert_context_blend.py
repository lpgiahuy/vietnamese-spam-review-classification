"""Exp15: ViSoBERT reading (comment, product name) pairs, and a logistic-regression blend at level 2.

Stacks compared (all with the k-NN block and the label-1 weight 2.0 of v7), 6 CV fold seeds, 3 LightGBM seeds:
  * v7:                        phobert + phobert_ctx + visobert
  * v7 + visobert_ctx:         the new context model added
  * visobert -> visobert_ctx:  the new context model instead of comment-only ViSoBERT
Each is scored with LightGBM alone and with p = 0.8 * p_lgb + 0.2 * p_logreg (share and C fixed in advance).
Run from the repository root.
"""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without `pip install -e .`

from ds102.config import LEVEL1_MODELS  # noqa: E402
from ds102.data import comment_counts, f1_macro, load_pool, stratified_folds  # noqa: E402
from ds102.features import level2_meta_matrix  # noqa: E402
from ds102.level1 import text_views  # noqa: E402
from ds102.neighbors import neighbor_blocks  # noqa: E402
from ds102.stacking import decide, fit_level2, level1_blocks, transformer_blocks  # noqa: E402

warnings.filterwarnings("ignore")
FOLD_SEEDS = [1, 2, 3, 4, 5, 6]
SHARE = 0.2
STACKS = {
    "v7": ["phobert", "phobert_ctx", "visobert"],
    "v7 + visobert_ctx": ["phobert", "phobert_ctx", "visobert", "visobert_ctx"],
    "visobert -> visobert_ctx": ["phobert", "phobert_ctx", "visobert_ctx"],
}


def main():
    pool, test = load_pool()
    y = pool.spam_label.values
    pool_views, test_views = text_views(pool), text_views(test)
    l1, _ = level1_blocks(pool_views, y, test_views, LEVEL1_MODELS, log=lambda *a: None)
    bert, _ = transformer_blocks(["visobert_ctx"], y, len(test))
    knn, _ = neighbor_blocks(pool_views.text.tolist(), y, test_views.text.tolist())
    meta = level2_meta_matrix(pool, comment_counts(pool, test), sorted(pool.category.unique()))

    summary = {}
    for name, tags in STACKS.items():
        bert, _ = transformer_blocks(tags, y, len(test), log=lambda *a: None)
        X = np.hstack(l1 + bert + [knn, meta])
        lgb_scores, blend_scores = [], []
        for seed in FOLD_SEEDS:
            p_lgb, p_blend = np.zeros((len(y), 4)), np.zeros((len(y), 4))
            for fit_idx, val_idx in stratified_folds(y, seed=seed):
                model = fit_level2(X[fit_idx], y[fit_idx], n_seeds=3, logreg_share=SHARE)
                p_blend[val_idx] = model.predict(X[val_idx])
                p_lgb[val_idx] = np.mean([m.predict(X[val_idx]) for m in model.lgb_models], axis=0)
            lgb_scores.append(f1_macro(y, decide(p_lgb)))
            blend_scores.append(f1_macro(y, decide(p_blend)))
        summary[name] = np.array(lgb_scores), np.array(blend_scores)
        print(f"{name:<26} LightGBM {np.round(lgb_scores, 4)} mean {np.mean(lgb_scores):.4f}\n"
              f"{'':<26} + logreg {np.round(blend_scores, 4)} mean {np.mean(blend_scores):.4f}", flush=True)

    base = summary["v7"][0]
    print("\ngain over v7 (LightGBM alone), per fold seed:")
    for name, (lgb_s, blend_s) in summary.items():
        for label, s in (("LightGBM", lgb_s), ("+ logreg", blend_s)):
            gain = s - base
            print(f"  {name:<26} {label:<9} {gain.mean():+.4f}  ({(gain >= 0).sum()}/{len(gain)} seeds >= 0)")


if __name__ == "__main__":
    main()
