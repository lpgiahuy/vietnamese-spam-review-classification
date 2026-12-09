"""Exp19b: does the label-1 weight of D16 (2.0) still fit once the transformers are seed-averaged?

The v9 and v10 (seed-averaged, config.TRANSFORMER_SEEDS) stacks are compared over 7 CV fold seeds (42, the split
of train.py, and 1-6). The level-2 OOF probabilities are computed once per fold seed and scored with several
label-1 weights.
Run from the repository root.
"""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without `pip install -e .`

from ds102.config import LEVEL1_MODELS, LOGREG_SHARE, STACK_TRANSFORMERS, TRANSFORMER_SEEDS  # noqa: E402
from ds102.data import comment_counts, f1_macro, load_pool, stratified_folds  # noqa: E402
from ds102.features import level2_meta_matrix  # noqa: E402
from ds102.level1 import text_views  # noqa: E402
from ds102.neighbors import neighbor_blocks  # noqa: E402
from ds102.stacking import decide, fit_level2, level1_blocks, predict_level2, transformer_blocks  # noqa: E402

warnings.filterwarnings("ignore")
FOLD_SEEDS = [42, 1, 2, 3, 4, 5, 6]
WEIGHTS = [1.0, 1.5, 2.0, 2.5, 3.0]


def main():
    pool, test = load_pool()
    y = pool.spam_label.values
    pool_views, test_views = text_views(pool), text_views(test)
    l1, _ = level1_blocks(pool_views, y, test_views, LEVEL1_MODELS, log=lambda *a: None)
    knn, _ = neighbor_blocks(pool_views.text.tolist(), y, test_views.text.tolist())
    meta = level2_meta_matrix(pool, comment_counts(pool, test), sorted(pool.category.unique()))

    for name, seeds in [("v9", {}), ("v10", TRANSFORMER_SEEDS)]:
        bert, _ = transformer_blocks(STACK_TRANSFORMERS, y, len(test), log=lambda *a: None, seeds=seeds)
        X = np.hstack(l1 + bert + [knn, meta])
        table = []
        for fold_seed in FOLD_SEEDS:
            oof = np.zeros((len(y), 4))
            for fit_idx, val_idx in stratified_folds(y, seed=fold_seed):
                model = fit_level2(X[fit_idx], y[fit_idx], n_seeds=3, logreg_share=LOGREG_SHARE)
                oof[val_idx] = predict_level2(model, X[val_idx])
            table.append([f1_macro(y, decide(oof, w)) for w in WEIGHTS])
            print(f"{name} fold seed {fold_seed}: {np.round(table[-1], 4)} (weights {WEIGHTS})", flush=True)
        print(f"{name} mean over {len(FOLD_SEEDS)} fold seeds:",
              {w: round(float(s), 4) for w, s in zip(WEIGHTS, np.mean(table, axis=0))}, flush=True)


if __name__ == "__main__":
    main()
