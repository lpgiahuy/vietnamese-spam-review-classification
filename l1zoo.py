"""Tập các mô hình văn bản tầng 1. Mỗi mô hình: hàm vectorize(text_fit, text_apply...) + bộ phân loại."""
import os, pickle, warnings
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold
from common import norm, SEED

warnings.filterwarnings("ignore")


class NBLR:
    """NB-SVM (Wang & Manning 2012) dạng one-vs-rest với LR."""
    def __init__(self, C=4): self.C = C
    def fit(self, X, y):
        X = (X > 0).astype(np.float32); self.r, self.m = [], []
        for c in range(4):
            p = np.asarray(X[y == c].sum(0) + 1).ravel(); q = np.asarray(X[y != c].sum(0) + 1).ravel()
            r = np.log((p / p.sum()) / (q / q.sum())); self.r.append(r)
            self.m.append(LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced").fit(X.multiply(r).tocsr(), (y == c).astype(int)))
        return self
    def predict_proba(self, X):
        X = (X > 0).astype(np.float32)
        P = np.column_stack([m.predict_proba(X.multiply(r).tocsr())[:, 1] for m, r in zip(self.m, self.r)])
        return P / P.sum(1, keepdims=True)


def V_wordchar():
    vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000)
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300000)
    return [vw, vc]


ZOO = {
    # tên: (cột văn bản, hàm tạo vectorizers, hàm tạo model)
    "wc_lr":   ("t", V_wordchar, lambda: LogisticRegression(C=10, max_iter=3000, class_weight="balanced")),
    "wc_svm":  ("t", V_wordchar, lambda: LinearSVC(C=0.5, class_weight="balanced")),
    "ch16_svm": ("t", lambda: [TfidfVectorizer(analyzer="char", ngram_range=(1, 6), min_df=3, sublinear_tf=True, max_features=500000)],
                 lambda: LinearSVC(C=0.3, class_weight="balanced")),
    "vi_svm":  ("tok", lambda: [TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True, token_pattern=r"\S+", max_features=300000)],
                lambda: LinearSVC(C=0.5, class_weight="balanced")),
    "vi_nblr": ("tok", lambda: [CountVectorizer(ngram_range=(1, 3), min_df=2, token_pattern=r"\S+", binary=True, max_features=300000)],
                lambda: NBLR(C=4)),
    # ngữ cảnh: comment + tên sản phẩm (giúp phân biệt bình luận lạc đề / chép mô tả)
    "ctx_svm": ("ctx", V_wordchar, lambda: LinearSVC(C=0.5, class_weight="balanced")),
}


def _score(m, X):
    return m.predict_proba(X) if hasattr(m, "predict_proba") else m.decision_function(X)


def _vec(vs, a, bs):
    Xa = sp.hstack([v.fit_transform(a) for v in vs]).tocsr()
    return Xa, [sp.hstack([v.transform(b) for v in vs]).tocsr() for b in bs]


def run_l1(name, Ttr, y, Taps, tag, k=5):
    """Ttr/Taps: DataFrame có cột t/tok/ctx. Cache theo tag (protocol)."""
    f = f"cache/{tag}_{name}.pkl"
    if os.path.exists(f): return pickle.load(open(f, "rb"))
    col, vf, mf = ZOO[name]
    a = Ttr[col].reset_index(drop=True)
    oof = np.zeros((len(y), 4))
    for ti, vi in StratifiedKFold(k, shuffle=True, random_state=SEED).split(a, y):
        Xa, (Xb,) = _vec(vf(), a.iloc[ti], [a.iloc[vi]])
        oof[vi] = _score(mf().fit(Xa, y[ti]), Xb)
    Xa, Xbs = _vec(vf(), a, [T[col] for T in Taps])
    m = mf().fit(Xa, y)
    out = (oof, [_score(m, Xb) for Xb in Xbs])
    os.makedirs("cache", exist_ok=True); pickle.dump(out, open(f, "wb"))
    return out


def texts(df):
    from pyvi import ViTokenizer
    t = df.comment.map(norm)
    return pd.DataFrame({"t": t.values,
                         "tok": t.map(ViTokenizer.tokenize).values,
                         "ctx": (t + " ||| " + df.product_name.map(norm)).values})
