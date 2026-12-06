"""Exp12: PhoBERT reading (comment, product name) pairs (notebook CONTEXT = True) in the stack.

Robust comparison as in exp9: level-2 CV repeated with 3 fold seeds, 3 LightGBM seeds each, same features as
scripts/train.py. Run from the repository root.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without `pip install -e .`

from ds102.config import LEVEL1_MODELS  # noqa: E402
from ds102.data import comment_counts, f1_macro, load_pool, stratified_folds  # noqa: E402
from ds102.features import level2_meta_matrix  # noqa: E402
from ds102.level1 import text_views  # noqa: E402
from ds102.stacking import fit_level2, level1_blocks, predict_level2, transformer_blocks  # noqa: E402

warnings.filterwarnings("ignore")
pool, test = load_pool()
y = pool.spam_label.values
l1, _ = level1_blocks(text_views(pool), y, text_views(test), LEVEL1_MODELS, log=lambda *a: None)
meta = level2_meta_matrix(pool, comment_counts(pool, test), sorted(pool.category.unique()))

CONFIGS = [
    ("v4: phobert + visobert", ["phobert", "visobert"]),
    ("v4 + phobert_ctx", ["phobert", "phobert_ctx", "visobert"]),
    ("phobert_ctx instead of phobert", ["phobert_ctx", "visobert"]),
    ("all four transformers", ["phobert", "phobert_ctx", "phobertl", "visobert"]),
]
for name, tags in CONFIGS:
    bert, _ = transformer_blocks(tags, y, len(test), log=lambda *a: None)
    X = np.hstack(l1 + bert + [meta])
    scores, per_class = [], []
    for fold_seed in (1, 2, 3):
        oof = np.zeros((len(y), 4))
        for fit_idx, val_idx in stratified_folds(y, seed=fold_seed):
            oof[val_idx] = predict_level2(fit_level2(X[fit_idx], y[fit_idx], n_seeds=3), X[val_idx])
        scores.append(f1_macro(y, oof.argmax(1)))
        per_class.append(f1_score(y, oof.argmax(1), average=None))
    print(f"{name:<32} CV {np.mean(scores):.4f} ± {np.std(scores):.4f}  per class "
          f"{np.round(np.mean(per_class, 0), 3)}  runs {np.round(scores, 4)}", flush=True)
