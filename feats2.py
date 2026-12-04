"""Đặc trưng bổ sung (exp6): target encoding theo sản phẩm / danh mục (OOF) + đặc trưng chuỗi đệm."""
import re
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from common import SEED


def _te(keys_fit, y, keys_apply, alpha=5.0):
    """Tỉ lệ từng lớp theo khóa, làm mượt về prior với trọng số alpha. Trả về (n_apply, 5): 4 tỉ lệ + log count."""
    prior = np.bincount(y, minlength=4) / len(y)
    d = pd.DataFrame({"k": keys_fit.values, "y": y})
    cnt = pd.crosstab(d.k, d.y).reindex(columns=range(4), fill_value=0)
    n = cnt.sum(1)
    rate = (cnt.values + alpha * prior) / (n.values[:, None] + alpha)
    rate = pd.DataFrame(rate, index=cnt.index)
    out = rate.reindex(keys_apply.values).values
    out = np.where(np.isnan(out), prior, out)
    nn = n.reindex(keys_apply.values).fillna(0).values
    return np.column_stack([out, np.log1p(nn)])


def te_feats(df_fit, y, df_aps, cols=("product_name", "categories"), k=5):
    """OOF trên df_fit, full-fit cho từng df trong df_aps."""
    oof = []; aps = [[] for _ in df_aps]
    for c in cols:
        o = np.zeros((len(df_fit), 5))
        for ti, vi in StratifiedKFold(k, shuffle=True, random_state=SEED + 7).split(df_fit, y):
            o[vi] = _te(df_fit[c].iloc[ti], y[ti], df_fit[c].iloc[vi])
        oof.append(o)
        for j, d in enumerate(df_aps):
            aps[j].append(_te(df_fit[c], y, d[c]))
    return np.hstack(oof), [np.hstack(a) for a in aps]


def pad_feats(df):
    c = df.comment
    def maxrun(s):
        m = [len(x.group(0)) for x in re.finditer(r"(.)\1*", s.lower())]
        return max(m) if m else 0
    mr = c.map(maxrun)
    f = pd.DataFrame(index=df.index)
    f["max_run"] = mr
    f["max_run_ratio"] = mr / c.str.len().clip(lower=1)
    f["n_runs4"] = c.str.lower().str.count(r"(.)\1{3,}")
    f["repeat_word_ratio"] = c.str.lower().str.split().map(lambda t: 1 - len(set(t)) / max(1, len(t)))
    f["nonalpha_tail"] = c.map(lambda s: int(bool(re.search(r"([a-zA-Z])\1{5,}\W*$", s))))
    return f.values
