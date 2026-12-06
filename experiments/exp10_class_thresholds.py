"""Exp10: per-class probability multipliers for F1-macro, evaluated with nested CV.

Usage: python experiments/exp10_class_thresholds.py [transformer tags...]   (default: v4 = phobert visobert)

Level-2 OOF probabilities are computed for 3 fold seeds. For each, the multipliers are tuned on 4/5 of
the OOF rows and applied to the remaining 1/5 (outer folds), so the gain is measured on rows the
multipliers never saw. Run from the repository root.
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
from ds102.stacking import fit_level2, level1_blocks, predict_level2, transformer_blocks  # noqa: E402

warnings.filterwarnings("ignore")
GRID = np.exp(np.linspace(np.log(0.3), np.log(4), 31))


def tune_multipliers(probs, y, sweeps=3):
    """Coordinate search of multipliers for classes 1..3 (class 0 fixed at 1)."""
    w = np.ones(4)
    for _ in range(sweeps):
        for c in (1, 2, 3):
            best_score, best_value = f1_macro(y, (probs * w).argmax(1)), w[c]
            for value in GRID:
                trial = w.copy()
                trial[c] = value
                score = f1_macro(y, (probs * trial).argmax(1))
                if score > best_score + 1e-9:
                    best_score, best_value = score, value
            w[c] = best_value
    return w


pool, test = load_pool()
y = pool.spam_label.values
l1, _ = level1_blocks(text_views(pool), y, text_views(test), LEVEL1_MODELS, log=lambda *a: None)
tags = sys.argv[1:] or ["phobert", "visobert"]
print("transformers:", tags)
bert, _ = transformer_blocks(tags, y, len(test), log=lambda *a: None)
X = np.hstack(l1 + bert + [level2_meta_matrix(pool, comment_counts(pool, test), sorted(pool.category.unique()))])

raw_scores, nested_scores, all_weights = [], [], []
for fold_seed in (1, 2, 3):
    oof = np.zeros((len(y), 4))
    for fit_idx, val_idx in stratified_folds(y, seed=fold_seed):
        oof[val_idx] = predict_level2(fit_level2(X[fit_idx], y[fit_idx]), X[val_idx])
    adjusted = np.zeros(len(y), dtype=int)
    for tune_idx, apply_idx in stratified_folds(y, seed=100 + fold_seed):
        w = tune_multipliers(oof[tune_idx], y[tune_idx])
        adjusted[apply_idx] = (oof[apply_idx] * w).argmax(1)
    all_weights.append(tune_multipliers(oof, y))
    raw_scores.append(f1_macro(y, oof.argmax(1)))
    nested_scores.append(f1_macro(y, adjusted))
    print(f"fold seed {fold_seed}: raw {raw_scores[-1]:.4f}  nested multipliers {nested_scores[-1]:.4f}  "
          f"(multipliers tuned on all OOF: {np.round(all_weights[-1], 2)})", flush=True)
print(f"mean: raw {np.mean(raw_scores):.4f} ± {np.std(raw_scores):.4f}  "
      f"nested {np.mean(nested_scores):.4f} ± {np.std(nested_scores):.4f}")
print("geometric-mean multipliers over fold seeds:", np.round(np.exp(np.mean(np.log(all_weights), 0)), 3).tolist())
