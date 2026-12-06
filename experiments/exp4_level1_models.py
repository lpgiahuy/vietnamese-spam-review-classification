"""Exp4: new level-1 models, each scored alone and inside the stack.

Protocol: train only (CV on train + dev holdout).

Historical experiment: the body is kept as it was run; only imports and file paths were
updated to the ds102 package. Run from the repository root.
"""
import numpy as np, pandas as pd, lightgbm as lgb, pickle, time, warnings
warnings.filterwarnings("ignore")
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without `pip install -e .`
from ds102.config import CACHE_DIR, SEED, TRANSFORMER_DIR  # noqa: E402
from ds102.data import f1_macro as f1m, load_splits as load, normalize_text as norm, stratified_folds as folds  # noqa: E402
from ds102.features import meta_features as meta  # noqa: E402
from ds102.level1 import MODELS as ZOO, out_of_fold as run_l1, text_views as texts  # noqa: E402

tr, dv, te = load(); ytr, ydv = tr.spam_label.values, dv.spam_label.values
t = time.time(); Ttr, Tdv, Tte = texts(tr), texts(dv), texts(te); print(f"tokenize {time.time()-t:.0f}s")
pickle.dump((Ttr, Tdv, Tte), open(CACHE_DIR / "texts.pkl", "wb"))

L = {}
for n in ZOO:
    t = time.time()
    oof, (pdv, pte) = run_l1(n, Ttr, ytr, [Tdv, Tte], "tr")
    L[n] = (oof, pdv, pte)
    print(f"L1 {n:10s} cv={f1m(ytr, oof.argmax(1)):.4f} dev={f1m(ydv, pdv.argmax(1)):.4f} ({time.time()-t:.0f}s)", flush=True)

S = pickle.load(open(CACHE_DIR / "l1_trainonly.pkl", "rb")); Mtr, Mdv = S["Mtr"].values, S["Mdv"].values
cnt = np.bincount(ytr); w = ((cnt.max() / cnt) ** 0.5)[ytr]
P = dict(objective="multiclass", num_class=4, learning_rate=0.03, num_leaves=15, min_child_samples=20,
         feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED)


def stack(names, rounds=600):
    Xtr = np.hstack([L[n][0] for n in names] + [Mtr]); Xdv = np.hstack([L[n][1] for n in names] + [Mdv])
    oo = np.zeros((len(ytr), 4))
    for ti, vi in folds(ytr):
        oo[vi] = lgb.train(P, lgb.Dataset(Xtr[ti], ytr[ti], weight=w[ti]), rounds).predict(Xtr[vi])
    pd_ = lgb.train(P, lgb.Dataset(Xtr, ytr, weight=w), rounds).predict(Xdv)
    print(f"STACK {'+'.join(names):55s} cv={f1m(ytr, oo.argmax(1)):.4f} dev={f1m(ydv, pd_.argmax(1)):.4f}", flush=True)


stack(["wc_lr", "wc_svm"])                     # = configuration chosen in exp3
for extra in ["ch16_svm", "vi_svm", "vi_nblr", "ctx_svm"]:
    stack(["wc_lr", "wc_svm", extra])
stack(["wc_lr", "wc_svm", "ch16_svm", "vi_svm", "vi_nblr"])
stack(list(ZOO))
