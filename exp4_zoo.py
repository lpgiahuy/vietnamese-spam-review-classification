"""Exp4: thêm mô hình L1 mới, đo từng cái, rồi đo stacking với các tổ hợp. Protocol: train-only (CV train + dev holdout)."""
import numpy as np, pandas as pd, lightgbm as lgb, pickle, time, warnings
warnings.filterwarnings("ignore")
from common import *
from feats import meta
from l1zoo import ZOO, run_l1, texts

tr, dv, te = load(); ytr, ydv = tr.spam_label.values, dv.spam_label.values
t = time.time(); Ttr, Tdv, Tte = texts(tr), texts(dv), texts(te); print(f"tokenize {time.time()-t:.0f}s")
pickle.dump((Ttr, Tdv, Tte), open("cache/texts.pkl", "wb")) if __import__("os").path.isdir("cache") else None

L = {}
for n in ZOO:
    t = time.time()
    oof, (pdv, pte) = run_l1(n, Ttr, ytr, [Tdv, Tte], "tr")
    L[n] = (oof, pdv, pte)
    print(f"L1 {n:10s} cv={f1m(ytr, oof.argmax(1)):.4f} dev={f1m(ydv, pdv.argmax(1)):.4f} ({time.time()-t:.0f}s)", flush=True)

S = pickle.load(open("l1_trainonly.pkl", "rb")); Mtr, Mdv = S["Mtr"].values, S["Mdv"].values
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


stack(["wc_lr", "wc_svm"])                     # = exp3 cấu hình đã chọn
for extra in ["ch16_svm", "vi_svm", "vi_nblr", "ctx_svm"]:
    stack(["wc_lr", "wc_svm", extra])
stack(["wc_lr", "wc_svm", "ch16_svm", "vi_svm", "vi_nblr"])
stack(list(ZOO))
