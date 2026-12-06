"""Fit toàn bộ pipeline trên train+dev và lưu thành 1 file để triển khai (không cần train lại).
Lưu: 5 mô hình TF-IDF tầng 1 (đã fit), thống kê cho đặc trưng meta, LightGBM tầng 2 (5 seed) ở 2 chế độ:
  - full: TF-IDF + transformer + meta (giống submission_v4)
  - lite: TF-IDF + meta, không cần transformer/GPU (giống submission_v2)
Chạy: python export_pipeline.py  ->  deploy/ds102_pipeline.joblib"""
import os, time, joblib, warnings
import numpy as np, pandas as pd, scipy.sparse as sp, lightgbm as lgb
warnings.filterwarnings("ignore")
from common import load, norm, f1m, folds, SEED
from feats import meta
from feats2 import pad_feats
from l1zoo import ZOO, run_l1, texts, _score

NAMES = ["wc_lr", "wc_svm", "ch16_svm", "vi_svm", "vi_nblr"]
BERT_CFG = {  # cách tiền xử lý đầu vào cho từng transformer (khớp notebook Kaggle)
    "visobert": dict(hf="uitnlp/visobert", segment=False, maxlen=256),
    "phobert": dict(hf="vinai/phobert-base-v2", segment=True, maxlen=256),
    "phobertl": dict(hf="vinai/phobert-large", segment=True, maxlen=256),
}

t0 = time.time()
tr, dv, te = load()
pool = pd.concat([tr, dv], ignore_index=True); y = pool.spam_label.values
dup = pd.concat([pool.comment, te.comment]).map(norm).value_counts()
cats = sorted(pool.category.unique())
Tp = texts(pool)

# --- Tầng 1: fit trên toàn bộ train+dev ---
l1 = {}
for n in NAMES:
    col, vf, mf = ZOO[n]
    vs = vf(); Xa = sp.hstack([v.fit_transform(Tp[col]) for v in vs]).tocsr()
    l1[n] = dict(col=col, vectorizers=vs, model=mf().fit(Xa, y))
    print(f"fit L1 {n} ({time.time()-t0:.0f}s)", flush=True)

# --- Đặc trưng cho tầng 2 = OOF tầng 1 (đã cache) + transformer OOF + meta ---
oof_l1 = [run_l1(n, None, y, None, "pool")[0] for n in NAMES]
bert_tags = [f[len("bert_oof_"):-4] for f in sorted(os.listdir(".")) if f.startswith("bert_oof_") and f.endswith(".npy")]
oof_bert = [np.load(f"bert_oof_{t}.npy") for t in bert_tags]
M = np.hstack([meta(pool, dup, cats).values, pad_feats(pool)])
cnt = np.bincount(y); w = ((cnt.max() / cnt) ** 0.5)[y]
P = lambda s: dict(objective="multiclass", num_class=4, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                   feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=s)


def fit_l2(X):
    return [lgb.train(P(s), lgb.Dataset(X, y, weight=w), 600) for s in range(5)]


X_full = np.hstack(oof_l1 + oof_bert + [M]); X_lite = np.hstack(oof_l1 + [M])
lgb_full = fit_l2(X_full); print(f"fit L2 full ({X_full.shape[1]} cột) ({time.time()-t0:.0f}s)", flush=True)
lgb_lite = fit_l2(X_lite); print(f"fit L2 lite ({X_lite.shape[1]} cột) ({time.time()-t0:.0f}s)", flush=True)

os.makedirs("deploy", exist_ok=True)
joblib.dump(dict(
    version="v4", names=NAMES, l1=l1, bert_tags=bert_tags, bert_cfg={t: BERT_CFG[t] for t in bert_tags},
    lgb_full=lgb_full, lgb_lite=lgb_lite, dup_counts=dup.to_dict(), cats=cats,
    labels={0: "No-spam", 1: "Fake review", 2: "Review on brand only", 3: "Non-review"},
), "deploy/ds102_pipeline.joblib", compress=3)
print(f"saved deploy/ds102_pipeline.joblib ({os.path.getsize('deploy/ds102_pipeline.joblib')/1e6:.0f} MB), bert_tags={bert_tags}")
