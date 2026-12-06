"""Exp2: stacking = out-of-fold level-1 scores (LR + SVM on TF-IDF) + meta features -> LightGBM.

Also tries meta features alone. Scored by 5-fold CV on train (OOF level-1) and by train -> dev.

Historical experiment: the body is kept as it was run; only imports and file paths were
updated to the ds102 package. Run from the repository root.
"""
import numpy as np, pandas as pd, lightgbm as lgb, pickle
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import classification_report
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without `pip install -e .`
from ds102.config import CACHE_DIR, SEED, TRANSFORMER_DIR  # noqa: E402
from ds102.data import f1_macro as f1m, load_splits as load, normalize_text as norm, stratified_folds as folds  # noqa: E402
from ds102.features import meta_features as meta  # noqa: E402

import scipy.sparse as sp  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402


def tfidf_fit(a):
    vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000)
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300000)
    Xa = sp.hstack([vw.fit_transform(a), vc.fit_transform(a)]).tocsr()
    return Xa, lambda b: sp.hstack([vw.transform(b), vc.transform(b)]).tocsr()


L1 = {
    "lr": lambda: LogisticRegression(C=10, max_iter=3000, class_weight="balanced"),
    "svm": lambda: LinearSVC(C=0.5, class_weight="balanced"),
}


def _score(m, X):
    return m.predict_proba(X) if hasattr(m, "predict_proba") else m.decision_function(X)


def l1_oof(text_tr, y, text_ap_list, names=("lr", "svm"), k=5):
    """Out-of-fold scores on train + full-fit scores on each apply set."""
    text_tr = pd.Series(list(text_tr))
    oof = {n: np.zeros((len(y), 4)) for n in names}
    for ti, vi in StratifiedKFold(k, shuffle=True, random_state=SEED).split(text_tr, y):
        Xa, tf = tfidf_fit(text_tr.iloc[ti]); Xb = tf(text_tr.iloc[vi])
        for n in names:
            oof[n][vi] = _score(L1[n]().fit(Xa, y[ti]), Xb)
    Xa, tf = tfidf_fit(text_tr)
    aps = [{} for _ in text_ap_list]
    Xbs = [tf(pd.Series(list(t))) for t in text_ap_list]
    for n in names:
        m = L1[n]().fit(Xa, y)
        for j, Xb in enumerate(Xbs):
            aps[j][n] = _score(m, Xb)
    stack = lambda d: np.hstack([d[n] for n in names])  # noqa: E731
    return stack(oof), [stack(a) for a in aps]


tr, dv, te = load()
ytr, ydv = tr.spam_label.values, dv.spam_label.values
allc = pd.concat([tr.comment, dv.comment, te.comment]).map(norm).value_counts()
cats = sorted(tr.category.unique())
Mtr, Mdv, Mte = meta(tr, allc, cats), meta(dv, allc, cats), meta(te, allc, cats)

oof, (pdv, pte) = l1_oof(tr.comment.map(norm), ytr, [dv.comment.map(norm), te.comment.map(norm)])
pickle.dump(dict(oof=oof, pdv=pdv, pte=pte, Mtr=Mtr, Mdv=Mdv, Mte=Mte), open(CACHE_DIR / "l1_trainonly.pkl", "wb"))

print("L1 lr  argmax: cv=%.4f dev=%.4f" % (f1m(ytr, oof[:, :4].argmax(1)), f1m(ydv, pdv[:, :4].argmax(1))))
print("L1 svm argmax: cv=%.4f dev=%.4f" % (f1m(ytr, oof[:, 4:].argmax(1)), f1m(ydv, pdv[:, 4:].argmax(1))))

P = dict(objective="multiclass", num_class=4, learning_rate=0.03, num_leaves=15, min_child_samples=20,
         feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED)


def run(name, Xtr, Xdv, bal=True, rounds=400):
    w = compute_sample_weight("balanced", ytr) if bal else None
    oo = np.zeros((len(ytr), 4))
    for ti, vi in folds(ytr):
        m = lgb.train(P, lgb.Dataset(Xtr[ti], ytr[ti], weight=None if w is None else w[ti]), rounds)
        oo[vi] = m.predict(Xtr[vi])
    m = lgb.train(P, lgb.Dataset(Xtr, ytr, weight=w), rounds)
    pd_ = m.predict(Xdv)
    print(f"{name:28s} cv={f1m(ytr, oo.argmax(1)):.4f} dev={f1m(ydv, pd_.argmax(1)):.4f}", flush=True)
    return oo, pd_


run("meta only (LGB bal)", Mtr.values, Mdv.values)
run("L1 only (LGB bal)", oof, pdv)
for r in (200, 400, 800):
    run(f"L1+meta LGB bal r={r}", np.hstack([oof, Mtr.values]), np.hstack([pdv, Mdv.values]), rounds=r)
oo, pd_ = run("L1+meta LGB unbal r=400", np.hstack([oof, Mtr.values]), np.hstack([pdv, Mdv.values]), bal=False)
oo, pd_ = run("L1+meta LGB bal r=400", np.hstack([oof, Mtr.values]), np.hstack([pdv, Mdv.values]))
print(classification_report(ydv, pd_.argmax(1), digits=3))
