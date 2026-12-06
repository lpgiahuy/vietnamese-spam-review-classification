"""Error analysis of the v1 stack: confusion matrix, precision/recall per class, LightGBM gain
importance and examples of misclassified comments (used in the report).

Historical experiment: the body is kept as it was run; only imports and file paths were
updated to the ds102 package. Run from the repository root.
"""
import numpy as np, pandas as pd, lightgbm as lgb, warnings
warnings.filterwarnings("ignore")
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without `pip install -e .`
from ds102.config import CACHE_DIR, SEED, TRANSFORMER_DIR  # noqa: E402
from ds102.data import f1_macro as f1m, load_splits as load, normalize_text as norm, stratified_folds as folds  # noqa: E402
from ds102.features import meta_features as meta  # noqa: E402
from ds102.level1 import out_of_fold as run_l1  # noqa: E402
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
