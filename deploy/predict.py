"""Dự đoán nhãn spam cho bình luận mới bằng pipeline đã lưu (không cần train lại).

Cách dùng:
  # Đầy đủ (TF-IDF + transformer + meta) - cần thư mục model transformer đã lưu từ Kaggle (MODE="deploy"):
  python deploy/predict.py input.csv output.csv --bert phobert=models/phobert_full --bert visobert=models/visobert_full
  # Nhẹ (không cần GPU/transformer):
  python deploy/predict.py input.csv output.csv --lite
  # Dùng xác suất transformer đã tính sẵn (.npy, cùng thứ tự dòng với input):
  python deploy/predict.py input.csv output.csv --bert phobert=bert_test_phobert.npy --bert visobert=bert_test_visobert.npy

input.csv cần cột `comment`; nên có thêm rating, category, product_name, description, num_sold, num_review
(thiếu cột nào thì điền mặc định). Cột `id`/`ID` (nếu có) được giữ lại trong output.

Trong Python:
  from predict import SpamPredictor
  p = SpamPredictor("ds102_pipeline.joblib", lite=True)
  p.predict_df(pd.DataFrame({"comment": ["Shop giao hàng nhanh, đóng gói cẩn thận"]}))
"""
import os, sys, argparse, re, unicodedata, zipfile, tempfile, warnings
import numpy as np, pandas as pd, scipy.sparse as sp, joblib
warnings.filterwarnings("ignore")
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]   # dùng chung module đặc trưng ở thư mục gốc repo
from feats import meta            # noqa: E402  (cùng hàm đặc trưng lúc train)
from feats2 import pad_feats      # noqa: E402
from l1zoo import texts, _score   # noqa: E402

DEFAULTS = dict(comment="", rating=5, category="Khác", categories="", product_name="", description="",
                num_sold=0, num_review=0)


def _bert_probs(src, cfg, comments):
    """src = file .npy (xác suất có sẵn) hoặc thư mục/zip model HuggingFace đã lưu."""
    if src.endswith(".npy"):
        p = np.load(src); assert p.shape == (len(comments), 4), (src, p.shape); return p
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    if src.endswith(".zip"):
        d = tempfile.mkdtemp(); zipfile.ZipFile(src).extractall(d)
        subs = [os.path.join(d, x) for x in os.listdir(d)]
        src = subs[0] if len(subs) == 1 and os.path.isdir(subs[0]) else d
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForSequenceClassification.from_pretrained(src, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
    seg = None
    if cfg["segment"]:
        from pyvi import ViTokenizer; seg = ViTokenizer.tokenize
    X = [re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(s))).strip() for s in comments]
    if seg: X = [seg(s) for s in X]
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 64):
            b = tok(X[i:i + 64], truncation=True, max_length=cfg["maxlen"], padding=True, return_tensors="pt").to(dev)
            out.append(torch.softmax(model(**b).logits.float(), -1).cpu().numpy())
    return np.concatenate(out)


class SpamPredictor:
    def __init__(self, path, bert_sources=None, lite=False):
        self.P = joblib.load(path); self.bert = bert_sources or {}; self.lite = lite
        if not lite:
            miss = [t for t in self.P["bert_tags"] if t not in self.bert]
            assert not miss, f"Thiếu nguồn transformer cho {miss}: dùng --bert TAG=path hoặc --lite"

    def predict_proba(self, df):
        df = df.copy()
        for c, v in DEFAULTS.items():
            if c not in df: df[c] = v
            df[c] = df[c].fillna(v)
        for c in ["comment", "category", "categories", "product_name", "description"]:
            df[c] = df[c].astype(str)
        T = texts(df)
        feats = []
        for n in self.P["names"]:
            m = self.P["l1"][n]
            X = sp.hstack([v.transform(T[m["col"]]) for v in m["vectorizers"]]).tocsr()
            feats.append(_score(m["model"], X))
        if not self.lite:
            for t in self.P["bert_tags"]:
                feats.append(_bert_probs(self.bert[t], self.P["bert_cfg"][t], df.comment.tolist()))
        dup = pd.Series(self.P["dup_counts"])
        feats.append(np.hstack([meta(df, dup, self.P["cats"]).values, pad_feats(df)]))
        X = np.hstack(feats)
        boosters = self.P["lgb_lite" if self.lite else "lgb_full"]
        return np.mean([b.predict(X) for b in boosters], 0)

    def predict_df(self, df):
        return self.predict_proba(df).argmax(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("input"); ap.add_argument("output")
    ap.add_argument("--model", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "ds102_pipeline.joblib"))
    ap.add_argument("--bert", action="append", default=[], help="TAG=đường_dẫn (thư mục, .zip hoặc .npy)")
    ap.add_argument("--lite", action="store_true", help="bỏ transformer, chỉ TF-IDF + meta")
    a = ap.parse_args()
    df = pd.read_csv(a.input)
    sp_ = SpamPredictor(a.model, dict(s.split("=", 1) for s in a.bert), lite=a.lite)
    pred = sp_.predict_df(df)
    idc = "ID" if "ID" in df else ("id" if "id" in df else None)
    out = pd.DataFrame({"ID": df[idc] if idc else np.arange(len(df)), "spam_label": pred})
    out.to_csv(a.output, index=False)
    print(f"{len(out)} dòng -> {a.output}; phân phối nhãn:", out.spam_label.value_counts().sort_index().to_dict())
