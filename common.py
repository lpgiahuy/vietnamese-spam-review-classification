import os, re, glob, unicodedata
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

# Thư mục dữ liệu: biến môi trường DS102_DATA, mặc định ./data (chứa ds102_train.csv, ds102_dev.csv, ds102_test.csv)
D = os.environ.get("DS102_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
SEED = 42


def _find(name):
    hits = sorted(glob.glob(os.path.join(D, f"*{name}")))
    assert hits, f"Không tìm thấy {name} trong {D} (đặt DS102_DATA hoặc copy dữ liệu vào ./data)"
    return hits[0]


def load():
    tr = pd.read_csv(_find("ds102_train.csv"))
    dv = pd.read_csv(_find("ds102_dev.csv"))
    te = pd.read_csv(_find("ds102_test.csv"))
    for d in (tr, dv, te):
        for c in ["comment", "product_name", "description", "category", "categories"]:
            d[c] = d[c].fillna("").astype(str)
    return tr, dv, te


def norm(s):
    s = unicodedata.normalize("NFC", s).lower()
    s = re.sub(r"https?://\S+|www\.\S+", " URL ", s)
    s = re.sub(r"\d+", lambda m: " NUM ", s)
    s = re.sub(r"(.)\1{3,}", r"\1\1\1", s)  # cắt ký tự lặp dài: "ngonnnnn" -> "ngonnn"
    s = re.sub(r"\s+", " ", s).strip()
    return s


def f1m(y, p):
    return f1_score(y, p, average="macro")


def folds(y, k=5):
    return list(StratifiedKFold(k, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))
