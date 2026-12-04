"""Mô hình stacking để nộp bài (cấu hình B, xem EXPERIMENTS.md):
L1: 5 mô hình văn bản (TF-IDF word+char LR/SVM, char1-6 SVM, pyvi word SVM, NB-LR) -> OOF 5-fold
L2: LightGBM (trọng số lớp sqrt-balanced, 600 vòng, trung bình 5 seed) trên [OOF L1 + 32 đặc trưng meta]
Huấn luyện trên train+dev, dự đoán test -> submission.csv"""
import numpy as np, pandas as pd, lightgbm as lgb, warnings
warnings.filterwarnings("ignore")
from common import *
from feats import meta
from l1zoo import run_l1, texts

NAMES = ["wc_lr", "wc_svm", "ch16_svm", "vi_svm", "vi_nblr"]
tr, dv, te = load()
pool = pd.concat([tr, dv], ignore_index=True); y = pool.spam_label.values
allc = pd.concat([pool.comment, te.comment]).map(norm).value_counts()
cats = sorted(pool.category.unique())
Mp, Mte = meta(pool, allc, cats).values, meta(te, allc, cats).values
Tp, Tte = texts(pool), texts(te)

oofs, tes = [], []
for n in NAMES:
    oof, (pte,) = run_l1(n, Tp, y, [Tte], "pool")
    print(f"L1 {n:10s} pool-cv={f1m(y, oof.argmax(1)):.4f}", flush=True)
    oofs.append(oof); tes.append(pte)
Xp, Xte = np.hstack(oofs + [Mp]), np.hstack(tes + [Mte])

cnt = np.bincount(y); w = ((cnt.max() / cnt) ** 0.5)[y]
P = lambda s: dict(objective="multiclass", num_class=4, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                   feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=s)
oo = np.zeros((len(y), 4))
for ti, vi in folds(y):
    oo[vi] = np.mean([lgb.train(P(s), lgb.Dataset(Xp[ti], y[ti], weight=w[ti]), 600).predict(Xp[vi]) for s in range(5)], 0)
print(f"L2 pool-cv F1-macro = {f1m(y, oo.argmax(1)):.4f}")

prob = np.mean([lgb.train(P(s), lgb.Dataset(Xp, y, weight=w), 600).predict(Xte) for s in range(5)], 0)
sub = pd.DataFrame({"id": te.id, "spam_label": prob.argmax(1)})
sub.to_csv("submission.csv", index=False)
print(sub.spam_label.value_counts(normalize=True).sort_index().round(3).to_dict())
