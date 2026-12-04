"""Exp5: so sánh ổn định. L2 = trung bình 5 seed LGB; CV L2 lặp 3 lần với fold seed khác nhau.
A = wc_lr+wc_svm ; B = A + ch16_svm + vi_svm + vi_nblr. Báo cáo F1 từng lớp."""
import numpy as np, lightgbm as lgb, pickle, warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from common import *
from l1zoo import run_l1

tr, dv, te = load(); ytr, ydv = tr.spam_label.values, dv.spam_label.values
L = {n: run_l1(n, None, ytr, None, "tr") for n in ["wc_lr", "wc_svm", "ch16_svm", "vi_svm", "vi_nblr"]}
S = pickle.load(open("l1_trainonly.pkl", "rb")); Mtr, Mdv = S["Mtr"].values, S["Mdv"].values
cnt = np.bincount(ytr); w = ((cnt.max() / cnt) ** 0.5)[ytr]


def P(seed): return dict(objective="multiclass", num_class=4, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                         feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=seed)


def fit_pred(Xa, ya, wa, Xb, seeds=range(5), rounds=600):
    return np.mean([lgb.train(P(s), lgb.Dataset(Xa, ya, weight=wa), rounds).predict(Xb) for s in seeds], 0)


for name, ns in [("A", ["wc_lr", "wc_svm"]), ("B", ["wc_lr", "wc_svm", "ch16_svm", "vi_svm", "vi_nblr"])]:
    Xtr = np.hstack([L[n][0] for n in ns] + [Mtr]); Xdv = np.hstack([L[n][1][0] for n in ns] + [Mdv])
    cvs, pcs = [], []
    for fs in (1, 2, 3):
        oo = np.zeros((len(ytr), 4))
        for ti, vi in StratifiedKFold(5, shuffle=True, random_state=fs).split(Xtr, ytr):
            oo[vi] = fit_pred(Xtr[ti], ytr[ti], w[ti], Xtr[vi])
        cvs.append(f1m(ytr, oo.argmax(1))); pcs.append(f1_score(ytr, oo.argmax(1), average=None))
    pd_ = fit_pred(Xtr, ytr, w, Xdv)
    print(f"{name}: cv={np.mean(cvs):.4f}±{np.std(cvs):.4f} dev={f1m(ydv, pd_.argmax(1)):.4f} "
          f"cv per-class={np.round(np.mean(pcs,0),3)} dev per-class={np.round(f1_score(ydv, pd_.argmax(1), average=None),3)}", flush=True)
