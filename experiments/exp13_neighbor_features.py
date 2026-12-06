"""Exp13: k-nearest-neighbour label features (ds102.neighbors) as an extra level-1 block.

Compared on top of the v6 stack with the robust protocol: level-2 OOF F1-macro for several CV fold seeds
(3 LightGBM seeds each). Also re-tests two related ideas on top of the char k-NN block:
  * the same features from pyvi word-token TF-IDF instead of char n-grams,
  * product target encoding (dropped in exp6, D7), now with stronger smoothing (alpha = 20).
Run from the repository root.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without `pip install -e .`

from ds102.config import LEVEL1_MODELS, STACK_TRANSFORMERS  # noqa: E402
from ds102.data import comment_counts, f1_macro, load_pool, stratified_folds  # noqa: E402
from ds102.features import _label_rates, level2_meta_matrix  # noqa: E402
from ds102.level1 import text_views  # noqa: E402
from ds102.neighbors import N_FEATURES, neighbor_blocks, neighbor_features  # noqa: E402
from ds102.stacking import fit_level2, level1_blocks, predict_level2, transformer_blocks  # noqa: E402

warnings.filterwarnings("ignore")
FOLD_SEEDS = [1, 2, 3, 4, 5, 6]


def robust_cv(X, y, fold_seeds):
    scores = []
    for seed in fold_seeds:
        oof = np.zeros((len(y), 4))
        for fit_idx, val_idx in stratified_folds(y, seed=seed):
            oof[val_idx] = predict_level2(fit_level2(X[fit_idx], y[fit_idx], n_seeds=3), X[val_idx])
        scores.append(f1_macro(y, oof.argmax(1)))
    return np.array(scores)


def word_neighbor_oof(tokens, y):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"\S+")
    X = vectorizer.fit_transform(tokens)
    oof = np.zeros((len(y), N_FEATURES))
    for fit_idx, val_idx in stratified_folds(y):
        oof[val_idx] = neighbor_features(X[val_idx], X[fit_idx], y[fit_idx])
    return oof


def product_encoding_oof(products, y):
    oof = np.zeros((len(y), 5))
    for fit_idx, val_idx in stratified_folds(y):
        oof[val_idx] = _label_rates(products.iloc[fit_idx], y[fit_idx], products.iloc[val_idx], alpha=20)
    return oof


def main():
    pool, test = load_pool()
    y = pool.spam_label.values
    pool_views, test_views = text_views(pool), text_views(test)
    l1, _ = level1_blocks(pool_views, y, test_views, LEVEL1_MODELS)
    bert, _ = transformer_blocks(STACK_TRANSFORMERS, y, len(test))
    meta = level2_meta_matrix(pool, comment_counts(pool, test), sorted(pool.category.unique()))
    X_v6 = np.hstack(l1 + bert + [meta])

    char_knn, _ = neighbor_blocks(pool_views.text.tolist(), y, test_views.text.tolist())
    for k, name in [(0, "5-NN"), (4, "20-NN")]:
        print(f"char {name} label rates alone: F1-macro {f1_macro(y, char_knn[:, k:k + 4].argmax(1)):.4f}")

    base = robust_cv(X_v6, y, FOLD_SEEDS)
    with_knn = robust_cv(np.hstack([X_v6, char_knn]), y, FOLD_SEEDS)
    print(f"\n{'stack':<28} " + " ".join(f"seed{s:<3}" for s in FOLD_SEEDS) + "  mean")
    for name, s in [("v6", base), ("v6 + char kNN", with_knn)]:
        print(f"{name:<28} " + " ".join(f"{v:.4f} " for v in s) + f" {s.mean():.4f}")
    gain = with_knn - base
    print(f"gain of char kNN: {gain.mean():+.4f} ± {gain.std():.4f}, positive in {(gain > 0).sum()}/{len(gain)} seeds\n")

    extras = [("+ word kNN", word_neighbor_oof(pool_views.tokens, y)),
              ("+ product TE (a=20)", product_encoding_oof(pool.product_name, y))]
    for name, block in extras:
        s = robust_cv(np.hstack([X_v6, char_knn, block]), y, FOLD_SEEDS[:3])
        g = s - with_knn[:3]
        print(f"v6 + char kNN {name:<22} {np.round(s, 4)}  gain {np.round(g, 4)}  mean {g.mean():+.4f}", flush=True)


if __name__ == "__main__":
    main()
