"""Exp1: baselines chỉ dùng comment. Đánh giá: train->dev và 5-fold CV OOF trên train."""
import sys, time
import numpy as np, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from common import *

tr, dv, te = load()
Xtr_t = tr.comment.map(norm); Xdv_t = dv.comment.map(norm)
ytr, ydv = tr.spam_label.values, dv.spam_label.values


def vec(kind):
    if kind == "word":
        return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000)
    if kind == "char":
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300000)


def feats(kind, a, b):
    if kind in ("word", "char"):
        v = vec(kind); return v.fit_transform(a), v.transform(b)
    vw, vc = vec("word"), vec("char")
    return sp.hstack([vw.fit_transform(a), vc.fit_transform(a)]).tocsr(), sp.hstack([vw.transform(b), vc.transform(b)]).tocsr()


models = {
    "NB": lambda: ComplementNB(alpha=0.3),
    "LR": lambda: LogisticRegression(C=10, max_iter=3000),
    "LR_bal": lambda: LogisticRegression(C=10, max_iter=3000, class_weight="balanced"),
    "SVM": lambda: LinearSVC(C=0.5),
    "SVM_bal": lambda: LinearSVC(C=0.5, class_weight="balanced"),
}

F = folds(ytr)
for fk in ["word", "char", "word+char"]:
    for mn, mk in models.items():
        t = time.time()
        a, b = feats(fk, Xtr_t, Xdv_t)
        pdv = mk().fit(a, ytr).predict(b)
        oof = np.zeros(len(ytr), int)
        for i, (ti, vi) in enumerate(F):
            a, b = feats(fk, Xtr_t.iloc[ti], Xtr_t.iloc[vi])
            oof[vi] = mk().fit(a, ytr[ti]).predict(b)
        print(f"{fk:10s} {mn:8s} dev={f1m(ydv,pdv):.4f} cv={f1m(ytr,oof):.4f} ({time.time()-t:.0f}s)", flush=True)
