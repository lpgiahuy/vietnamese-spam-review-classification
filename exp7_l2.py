"""Exp7: biến thể tầng 2 khi đã có ViSoBERT. Pool CV (train+dev), cùng folds; LGB 3 seed."""
import numpy as np, pandas as pd, lightgbm as lgb, warnings
warnings.filterwarnings("ignore")
from sklearn.metrics import f1_score
from common import *
from feats import meta
from feats2 import pad_feats
from l1zoo import run_l1

NB = ["wc_lr", "wc_svm", "ch16_svm", "vi_svm", "vi_nblr"]
tr, dv, te = load(); pool = pd.concat([tr, dv], ignore_index=True); y = pool.spam_label.values
allc = pd.concat([pool.comment, te.comment]).map(norm).value_counts()
M = np.hstack([meta(pool, allc, sorted(pool.category.unique())).values, pad_feats(pool)])
L1 = np.hstack([run_l1(n, None, y, None, "pool")[0] for n in NB])
B = np.load("bert_oof_visobert.npy")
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
run("L1 + BERT + meta, 1000 vòng lr .02", np.hstack([L1, B, M]), rounds=1000, lr=0.02)
run("L1 + BERT + meta, leaves=31", np.hstack([L1, B, M]), leaves=31)
run("BERT + meta (bỏ TF-IDF)", np.hstack([B, M]))
for a in (0.2, 0.35, 0.5):
    p = (1 - a) * base + a * B
    print(f"blend v3 stack*(1-{a}) + BERT*{a}".ljust(40), f"cv={f1m(y, p.argmax(1)):.4f}")
