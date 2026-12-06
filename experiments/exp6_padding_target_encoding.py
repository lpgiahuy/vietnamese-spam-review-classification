"""Exp6: add product/category target encoding and padding-string features to stack B.

Screening protocol: train only, 1 fold seed, 3 LightGBM seeds.

Historical experiment: the body is kept as it was run; only imports and file paths were
updated to the ds102 package. Run from the repository root.
"""
import numpy as np, lightgbm as lgb, pickle, warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without `pip install -e .`
from ds102.config import CACHE_DIR, SEED, TRANSFORMER_DIR  # noqa: E402
from ds102.data import f1_macro as f1m, load_splits as load, normalize_text as norm, stratified_folds as folds  # noqa: E402
from ds102.level1 import out_of_fold as run_l1  # noqa: E402
from ds102.features import padding_features, target_encoding as te_feats  # noqa: E402


def pad_feats(df):
    return padding_features(df).values



tr, dv, te = load(); ytr, ydv = tr.spam_label.values, dv.spam_label.values
NB = ["wc_lr", "wc_svm", "ch16_svm", "vi_svm", "vi_nblr"]
L = {n: run_l1(n, None, ytr, None, "tr") for n in NB}
S = pickle.load(open(CACHE_DIR / "l1_trainonly.pkl", "rb")); Mtr, Mdv = S["Mtr"].values, S["Mdv"].values
TEtr, (TEdv, TEte) = te_feats(tr, ytr, [dv, te])
Ptr, Pdv = pad_feats(tr), pad_feats(dv)
pickle.dump(dict(TEtr=TEtr, TEdv=TEdv, TEte=TEte), open(CACHE_DIR / "te_tr.pkl", "wb"))
cnt = np.bincount(ytr); w = ((cnt.max() / cnt) ** 0.5)[ytr]


def P(seed, **kw):
    d = dict(objective="multiclass", num_class=4, learning_rate=0.03, num_leaves=15, min_child_samples=20,
             feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=seed)
    d.update(kw); return d


def evaluate(name, Xtr, Xdv, rounds=600, fseeds=(1,), nseed=3, **kw):
    cvs, pcs = [], []
    for fs in fseeds:
        oo = np.zeros((len(ytr), 4))
        for ti, vi in StratifiedKFold(5, shuffle=True, random_state=fs).split(Xtr, ytr):
            oo[vi] = np.mean([lgb.train(P(s, **kw), lgb.Dataset(Xtr[ti], ytr[ti], weight=w[ti]), rounds).predict(Xtr[vi]) for s in range(nseed)], 0)
        cvs.append(f1m(ytr, oo.argmax(1))); pcs.append(f1_score(ytr, oo.argmax(1), average=None))
    pd_ = np.mean([lgb.train(P(s, **kw), lgb.Dataset(Xtr, ytr, weight=w), rounds).predict(Xdv) for s in range(nseed)], 0)
    print(f"{name:34s} cv={np.mean(cvs):.4f}±{np.std(cvs):.4f} dev={f1m(ydv, pd_.argmax(1)):.4f} "
          f"cv/class={np.round(np.mean(pcs,0),3)}", flush=True)
    return oo, pd_


base_tr = np.hstack([L[n][0] for n in NB] + [Mtr]); base_dv = np.hstack([L[n][1][0] for n in NB] + [Mdv])
# B (exp5) = 0.7571 ± 0.0008, dev 0.7210 (3 fold-seed, 5 LGB seed)
evaluate("B (screen)", base_tr, base_dv)
evaluate("B + pad", np.hstack([base_tr, Ptr]), np.hstack([base_dv, Pdv]))
evaluate("B + TE(product,categories)", np.hstack([base_tr, TEtr]), np.hstack([base_dv, TEdv]))
evaluate("B + TE + pad", np.hstack([base_tr, TEtr, Ptr]), np.hstack([base_dv, TEdv, Pdv]))
