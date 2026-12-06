"""Exp7: level-2 variants once ViSoBERT is available. Pooled CV (train+dev), shared folds,
3 LightGBM seeds.

Historical experiment: the body is kept as it was run; only imports and file paths were
updated to the ds102 package. Run from the repository root.
"""
import numpy as np, pandas as pd, lightgbm as lgb, warnings
warnings.filterwarnings("ignore")
from sklearn.metrics import f1_score
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without `pip install -e .`
from ds102.config import CACHE_DIR, SEED, TRANSFORMER_DIR  # noqa: E402
from ds102.data import f1_macro as f1m, load_splits as load, normalize_text as norm, stratified_folds as folds  # noqa: E402
from ds102.features import meta_features as meta  # noqa: E402
from ds102.features import padding_features  # noqa: E402


def pad_feats(df):
    return padding_features(df).values


from ds102.level1 import out_of_fold as run_l1  # noqa: E402

NB = ["wc_lr", "wc_svm", "ch16_svm", "vi_svm", "vi_nblr"]
tr, dv, te = load(); pool = pd.concat([tr, dv], ignore_index=True); y = pool.spam_label.values
allc = pd.concat([pool.comment, te.comment]).map(norm).value_counts()
M = np.hstack([meta(pool, allc, sorted(pool.category.unique())).values, pad_feats(pool)])
L1 = np.hstack([run_l1(n, None, y, None, "pool")[0] for n in NB])
B = np.load(TRANSFORMER_DIR / "bert_oof_visobert.npy")
cnt = np.bincount(y); F = folds(y)


def run(name, X, power=0.5, rounds=600, lr=0.03, leaves=15, seeds=3):
    w = ((cnt.max() / cnt) ** power)[y]
    oo = np.zeros((len(y), 4))
    for ti, vi in F:
        P = lambda s: dict(objective="multiclass", num_class=4, learning_rate=lr, num_leaves=leaves, min_child_samples=20,
                           feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=s)
        oo[vi] = np.mean([lgb.train(P(s), lgb.Dataset(X[ti], y[ti], weight=w[ti]), rounds).predict(X[vi]) for s in range(seeds)], 0)
    print(f"{name:40s} cv={f1m(y, oo.argmax(1)):.4f} per-class={np.round(f1_score(y, oo.argmax(1), average=None), 3)}", flush=True)
    return oo


base = run("L1 + BERT + meta (v3)", np.hstack([L1, B, M]))
run("L1 + BERT + meta, power=0.75", np.hstack([L1, B, M]), power=0.75)
run("L1 + BERT + meta, 1000 rounds lr .02", np.hstack([L1, B, M]), rounds=1000, lr=0.02)
run("L1 + BERT + meta, leaves=31", np.hstack([L1, B, M]), leaves=31)
run("BERT + meta (no TF-IDF)", np.hstack([B, M]))
for a in (0.2, 0.35, 0.5):
    p = (1 - a) * base + a * B
    print(f"blend v3 stack*(1-{a}) + BERT*{a}".ljust(40), f"cv={f1m(y, p.argmax(1)):.4f}")
