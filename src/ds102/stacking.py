"""Level-2 model: LightGBM over level-1 scores, transformer probabilities and hand-crafted features."""
import lightgbm as lgb
import numpy as np

from .config import CLASS_WEIGHT_POWER, LGB_PARAMS, LGB_ROUNDS, LGB_SEEDS, N_CLASSES, TRANSFORMER_DIR
from .data import stratified_folds


def class_weights(y, power=CLASS_WEIGHT_POWER):
    """Per-row weight (n_max / n_class) ** power; power=0.5 is the 'sqrt-balanced' choice (D3)."""
    counts = np.bincount(y)
    return ((counts.max() / counts) ** power)[y]


def fit_level2(X, y, n_seeds=LGB_SEEDS):
    weights = class_weights(y)
    return [lgb.train({**LGB_PARAMS, "seed": s}, lgb.Dataset(X, y, weight=weights), LGB_ROUNDS)
            for s in range(n_seeds)]


def predict_level2(models, X):
    """Average class probabilities over the seed models."""
    return np.mean([m.predict(X) for m in models], axis=0)


def cross_val_level2(X, y, n_seeds=LGB_SEEDS):
    """Out-of-fold level-2 probabilities with the shared 5-fold split."""
    oof = np.zeros((len(y), N_CLASSES))
    for fit_idx, val_idx in stratified_folds(y):
        oof[val_idx] = predict_level2(fit_level2(X[fit_idx], y[fit_idx], n_seeds), X[val_idx])
    return oof


def transformer_tags(directory=TRANSFORMER_DIR):
    """Tags of the transformers whose probabilities are available, in a fixed (sorted) order."""
    return sorted(p.name[len("bert_oof_"):-len(".npy")] for p in directory.glob("bert_oof_*.npy"))


def load_transformer_probs(tag, directory=TRANSFORMER_DIR):
    """(OOF probabilities on train+dev, probabilities on test) produced by the Kaggle notebook."""
    return np.load(directory / f"bert_oof_{tag}.npy"), np.load(directory / f"bert_test_{tag}.npy")
