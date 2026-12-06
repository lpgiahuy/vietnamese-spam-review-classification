"""Exp14: a single multiplier on the label-1 probability, on the v7 stack (v6 + k-NN features).

Exp10 tuned multipliers for labels 1-3 jointly and found no reliable gain (D13). The v6 error analysis shows a
narrower problem: label 1 is under-predicted (precision 0.73 > recall 0.58, 179 predicted vs 228 true), so
here only the label-1 probability is scaled. Evaluated on level-2 OOF probabilities for 6 CV fold seeds:
  * nested: the weight is tuned on 4/5 of the OOF rows and applied to the other 1/5 (3 outer splits),
  * fixed: weights 1.3 / 1.5 / 2.0 applied to all rows (1.5 was picked from v6 OOF curves, not these).
Run from the repository root.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without `pip install -e .`

from ds102.config import LEVEL1_MODELS, STACK_TRANSFORMERS  # noqa: E402
from ds102.data import comment_counts, f1_macro, load_pool, stratified_folds  # noqa: E402
from ds102.features import level2_meta_matrix  # noqa: E402
from ds102.level1 import text_views  # noqa: E402
from ds102.neighbors import neighbor_blocks  # noqa: E402
from ds102.stacking import decide, fit_level2, level1_blocks, predict_level2, transformer_blocks  # noqa: E402

warnings.filterwarnings("ignore")
FOLD_SEEDS = [1, 2, 3, 4, 5, 6]
GRID = np.round(np.arange(1.0, 3.01, 0.1), 2)
FIXED = [1.3, 1.5, 2.0]


def tune(probs, y):
    return max(GRID, key=lambda w: (f1_macro(y, decide(probs, w)), w == 1.0))


def main():
    pool, test = load_pool()
    y = pool.spam_label.values
    pool_views, test_views = text_views(pool), text_views(test)
    l1, _ = level1_blocks(pool_views, y, test_views, LEVEL1_MODELS, log=lambda *a: None)
    bert, _ = transformer_blocks(STACK_TRANSFORMERS, y, len(test), log=lambda *a: None)
    knn, _ = neighbor_blocks(pool_views.text.tolist(), y, test_views.text.tolist())
    meta = level2_meta_matrix(pool, comment_counts(pool, test), sorted(pool.category.unique()))
    X = np.hstack(l1 + bert + [knn, meta])

    rows = []
    for i, seed in enumerate(FOLD_SEEDS):
        oof = np.zeros((len(y), 4))
        for fit_idx, val_idx in stratified_folds(y, seed=seed):
            oof[val_idx] = predict_level2(fit_level2(X[fit_idx], y[fit_idx], n_seeds=3), X[val_idx])
        raw = f1_macro(y, oof.argmax(1))
        nested = []
        for rep in range(3):
            pred = np.zeros(len(y), int)
            for fit_idx, val_idx in stratified_folds(y, seed=300 + 10 * i + rep):
                pred[val_idx] = decide(oof[val_idx], tune(oof[fit_idx], y[fit_idx]))
            nested.append(f1_macro(y, pred) - raw)
        fixed = [f1_macro(y, decide(oof, w)) - raw for w in FIXED]
        rows.append([raw, np.mean(nested)] + fixed)
        print(f"fold seed {seed}: raw {raw:.4f}  nested {np.mean(nested):+.4f}  "
              + "  ".join(f"w={w}: {g:+.4f}" for w, g in zip(FIXED, fixed)) + f"  (tuned on all rows: {tune(oof, y)})",
              flush=True)
        if i == 0:
            for w in (1.0, 1.5):
                p, r, f, _ = precision_recall_fscore_support(y, decide(oof, w))
                print(f"    w={w}: precision {p.round(3)} recall {r.round(3)} F1 {f.round(3)} "
                      f"predicted counts {np.bincount(decide(oof, w), minlength=4)}")
    rows = np.array(rows)
    print(f"\nmean raw {rows[:, 0].mean():.4f}; mean gain: nested {rows[:, 1].mean():+.4f} "
          f"(positive {(rows[:, 1] > 0).sum()}/{len(rows)})  "
          + "  ".join(f"w={w}: {rows[:, 2 + j].mean():+.4f} (>= 0 in {(rows[:, 2 + j] >= 0).sum()}/{len(rows)})"
                      for j, w in enumerate(FIXED)))


if __name__ == "__main__":
    main()
