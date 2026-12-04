"""Đặc trưng: (a) OOF xác suất từ mô hình văn bản tuyến tính, (b) đặc trưng meta tự thiết kế."""
import re
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold
from common import norm, SEED

EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")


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
    """OOF trên tập train + dự đoán (fit toàn bộ train) cho các tập áp dụng."""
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
    stack = lambda d: np.hstack([d[n] for n in names])
    return stack(oof), [stack(a) for a in aps]


def meta(df, dup_counts, cats):
    c = df.comment
    cn = c.map(norm)
    desc = df.description.map(norm); name = df.product_name.map(norm)
    tok = cn.str.split()
    def jacc(a, b):
        a, b = set(a.split()), set(b.split()); return len(a & b) / max(1, len(a))
    f = pd.DataFrame(index=df.index)
    f["rating"] = df.rating
    f["log_sold"] = np.log1p(df.num_sold); f["log_rev"] = np.log1p(df.num_review)
    f["rev_ratio"] = (df.num_review + 1) / (df.num_sold + 1)
    f["sold0"] = (df.num_sold == 0).astype(int)
    f["len"] = c.str.len(); f["ntok"] = tok.map(len)
    f["uniq_tok"] = tok.map(lambda t: len(set(t)) / max(1, len(t)))
    f["uniq_char"] = cn.map(lambda s: len(set(s)) / max(1, len(s)))
    f["n_emoji"] = c.map(lambda s: len(EMOJI.findall(s)))
    f["emoji_ratio"] = f.n_emoji / f.len.clip(lower=1)
    f["upper_ratio"] = c.map(lambda s: sum(ch.isupper() for ch in s) / max(1, len(s)))
    f["digit_ratio"] = c.map(lambda s: sum(ch.isdigit() for ch in s) / max(1, len(s)))
    f["punct_ratio"] = c.map(lambda s: sum((not ch.isalnum()) and (not ch.isspace()) for ch in s) / max(1, len(s)))
    f["n_lines"] = c.str.count("\n") + c.str.count("\t")
    f["has_url"] = cn.str.contains("url").astype(int)
    f["ov_desc"] = [jacc(a, b) for a, b in zip(cn, desc)]
    f["ov_name"] = [jacc(a, b) for a, b in zip(cn, name)]
    f["in_desc"] = [int(len(a) > 15 and a[:40] in b) for a, b in zip(cn, desc)]
    f["dup"] = cn.map(dup_counts).fillna(1)
    f["desc_len"] = df.description.str.len()
    for k in cats:
        f["cat_" + k] = (df.category == k).astype(int)
    return f
