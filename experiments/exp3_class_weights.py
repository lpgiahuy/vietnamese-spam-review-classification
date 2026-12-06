"""Exp3: (a) sweep class-weight power and rounds for the level-2 LightGBM; (b) tune per-class
probability multipliers on the OOF predictions and apply them to dev. Multipliers are learned
on train OOF only, so the dev score stays honest.

Historical experiment: the body is kept as it was run; only imports and file paths were
updated to the ds102 package. Run from the repository root.
"""
import numpy as np, lightgbm as lgb, pickle, itertools
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without `pip install -e .`
from ds102.config import CACHE_DIR, SEED, TRANSFORMER_DIR  # noqa: E402
from ds102.data import f1_macro as f1m, load_splits as load, normalize_text as norm, stratified_folds as folds  # noqa: E402

S = pickle.load(open(CACHE_DIR / "l1_trainonly.pkl", "rb"))
tr, dv, te = load(); ytr, ydv = tr.spam_label.values, dv.spam_label.values
Xtr = np.hstack([S["oof"], S["Mtr"].values]); Xdv = np.hstack([S["pdv"], S["Mdv"].values])
cnt = np.bincount(ytr)


def tune_w(p, y, iters=3):
    """Coordinate search of multipliers for classes 1..3 (class 0 fixed at 1) maximising F1-macro."""
    w = np.ones(4); grid = np.exp(np.linspace(np.log(0.2), np.log(8), 41))
    for _ in range(iters):
        for c in (1, 2, 3):
            best = (f1m(y, (p * w).argmax(1)), w[c])
            for g in grid:
                w2 = w.copy(); w2[c] = g; s = f1m(y, (p * w2).argmax(1))
                if s > best[0] + 1e-9: best = (s, g)
            w[c] = best[1]
    return w


def lgb_run(power, rounds, lr=0.03, leaves=15):
    P = dict(objective="multiclass", num_class=4, learning_rate=lr, num_leaves=leaves, min_child_samples=20,
             feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED)
    cw = (cnt.max() / cnt) ** power; w = cw[ytr]
    oo = np.zeros((len(ytr), 4))
    for ti, vi in folds(ytr):
        oo[vi] = lgb.train(P, lgb.Dataset(Xtr[ti], ytr[ti], weight=w[ti]), rounds).predict(Xtr[vi])
    pd_ = lgb.train(P, lgb.Dataset(Xtr, ytr, weight=w), rounds).predict(Xdv)
    return oo, pd_


res = {}
for power, rounds in itertools.product([0, 0.5, 1.0], [600, 1200]):
    oo, pd_ = lgb_run(power, rounds)
    w = tune_w(oo, ytr)
    r = (f1m(ytr, oo.argmax(1)), f1m(ydv, pd_.argmax(1)), f1m(ytr, (oo * w).argmax(1)), f1m(ydv, (pd_ * w).argmax(1)))
    res[(power, rounds)] = (oo, pd_, w)
    print(f"LGB power={power} r={rounds}: raw cv={r[0]:.4f} dev={r[1]:.4f} | +tuned w cv={r[2]:.4f} dev={r[3]:.4f} w={np.round(w,2)}", flush=True)

# linear level 2 for comparison
sc = StandardScaler().fit(Xtr)
oo = np.zeros((len(ytr), 4))
for ti, vi in folds(ytr):
    oo[vi] = LogisticRegression(C=1, max_iter=5000).fit(sc.transform(Xtr[ti]), ytr[ti]).predict_proba(sc.transform(Xtr[vi]))
pd_ = LogisticRegression(C=1, max_iter=5000).fit(sc.transform(Xtr), ytr).predict_proba(sc.transform(Xdv))
w = tune_w(oo, ytr)
print(f"L2 LR: raw cv={f1m(ytr,oo.argmax(1)):.4f} dev={f1m(ydv,pd_.argmax(1)):.4f} | tuned cv={f1m(ytr,(oo*w).argmax(1)):.4f} dev={f1m(ydv,(pd_*w).argmax(1)):.4f}")
pickle.dump(res, open(CACHE_DIR / "exp3_res.pkl", "wb"))
