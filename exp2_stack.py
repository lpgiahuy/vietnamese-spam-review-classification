"""Exp2: stacking = OOF L1 (LR+SVM trên TF-IDF) + meta -> LightGBM. Cũng thử meta-only, và LR L2.
Đánh giá: (i) 5-fold CV trên train (dùng OOF L1), (ii) train->dev."""
import numpy as np, pandas as pd, lightgbm as lgb, pickle
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import classification_report
from common import *
from feats import *

tr, dv, te = load()
ytr, ydv = tr.spam_label.values, dv.spam_label.values
allc = pd.concat([tr.comment, dv.comment, te.comment]).map(norm).value_counts()
cats = sorted(tr.category.unique())
Mtr, Mdv, Mte = meta(tr, allc, cats), meta(dv, allc, cats), meta(te, allc, cats)

oof, (pdv, pte) = l1_oof(tr.comment.map(norm), ytr, [dv.comment.map(norm), te.comment.map(norm)])
pickle.dump(dict(oof=oof, pdv=pdv, pte=pte, Mtr=Mtr, Mdv=Mdv, Mte=Mte), open("l1_trainonly.pkl", "wb"))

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
