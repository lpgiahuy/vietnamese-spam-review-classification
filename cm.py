import numpy as np, pandas as pd, lightgbm as lgb, warnings
warnings.filterwarnings("ignore")
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from common import *
from feats import meta
from l1zoo import run_l1
NAMES = ["wc_lr", "wc_svm", "ch16_svm", "vi_svm", "vi_nblr"]
tr, dv, te = load()
pool = pd.concat([tr, dv], ignore_index=True); y = pool.spam_label.values
allc = pd.concat([pool.comment, te.comment]).map(norm).value_counts()
cats = sorted(pool.category.unique())
Mp = meta(pool, allc, cats)
Xp = np.hstack([run_l1(n, None, y, None, "pool")[0] for n in NAMES] + [Mp.values])
cnt = np.bincount(y); w = ((cnt.max() / cnt) ** 0.5)[y]
P = lambda s: dict(objective="multiclass", num_class=4, learning_rate=0.03, num_leaves=15, min_child_samples=20, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=s)
oo = np.zeros((len(y), 4))
for ti, vi in folds(y):
    oo[vi] = np.mean([lgb.train(P(s), lgb.Dataset(Xp[ti], y[ti], weight=w[ti]), 600).predict(Xp[vi]) for s in range(5)], 0)
p = oo.argmax(1)
print("f1", f1m(y,p)); print("P", precision_score(y,p,average=None).round(3)); print("R", recall_score(y,p,average=None).round(3)); print("F1", f1_score(y,p,average=None).round(3))
print(confusion_matrix(y,p))
m = lgb.train(P(0), lgb.Dataset(Xp, y, weight=w), 600)
names = [f"{n}_{c}" for n in NAMES for c in range(4)] + list(Mp.columns)
imp = pd.Series(m.feature_importance("gain"), index=names).sort_values(ascending=False)
print((imp/imp.sum()).round(3).head(20).to_string())
pool["pred"]=p
for a,b in [(2,0),(0,2),(1,0),(3,0),(0,3)]:
    print(f"--- true {a} pred {b}")
    for c in pool[(y==a)&(p==b)].comment.head(4): print("   ", c[:140].replace("\n"," "))
