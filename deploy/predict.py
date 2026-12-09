"""Predict spam labels for new comments with the saved pipeline (no retraining).

Usage:
    # lite: TF-IDF + features only, CPU, no transformer needed
    python deploy/predict.py input.csv output.csv --lite
    # full: also run the fine-tuned transformers (folders or zips saved by the notebook, MODE="deploy"),
    # one --bert TAG=PATH per tag in config.STACK_TRANSFORMERS
    python deploy/predict.py input.csv output.csv --bert phobert=models/phobert_full.zip \
        --bert phobert_ctx=models/phobert_ctx_full.zip --bert visobert=models/visobert_full.zip \
        --bert visobert_ctx=models/visobert_ctx_full.zip --bert phobert_desc=models/phobert_desc_full.zip
    # full, with transformer probabilities computed elsewhere (.npy, same row order as input.csv), all five tags
    python deploy/predict.py input.csv output.csv --bert phobert=probs_phobert.npy \
        --bert phobert_ctx=probs_phobert_ctx.npy ... --bert phobert_desc=probs_phobert_desc.npy
    # a tag given more than once (runs with other fine-tuning seeds, exp19) uses the average of its runs
    python deploy/predict.py input.csv output.csv --bert phobert=models/phobert_full.zip \
        --bert phobert=models/phobert_s1_full.zip ...

input.csv needs a `comment` column; rating, category, product_name, description, num_sold and num_review
improve accuracy (missing ones get defaults). An `id`/`ID` column is copied to the output.

From Python:
    from predict import SpamPredictor
    predictor = SpamPredictor(lite=True)
    predictor.predict(pd.DataFrame({"comment": ["Shop giao hàng nhanh, đóng gói cẩn thận"]}))
"""
import argparse
import re
import sys
import tempfile
import unicodedata
import warnings
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without `pip install -e .`

from ds102.config import PIPELINE_FILE  # noqa: E402
from ds102.features import level2_meta_matrix  # noqa: E402
from ds102.level1 import score, text_views  # noqa: E402
from ds102.stacking import decide, predict_level2  # noqa: E402

warnings.filterwarnings("ignore")

DEFAULTS = dict(comment="", rating=5, category="Khác", categories="", product_name="", description="",
                num_sold=0, num_review=0)
TEXT_COLUMNS = ["comment", "category", "categories", "product_name", "description"]


def _unpack(source):
    """A saved Hugging Face model may be a folder or a zip of that folder."""
    if source.suffix != ".zip":
        return source
    target = Path(tempfile.mkdtemp())
    zipfile.ZipFile(source).extractall(target)
    children = list(target.iterdir())
    return children[0] if len(children) == 1 and children[0].is_dir() else target


def transformer_probs(source, config, comments, contexts, batch_size=64):
    """Class probabilities from a fine-tuned transformer, or loaded from a .npy file.

    With config["context"] the model reads (comment, context) pairs; the context (product name or description) is
    cut to 2000 characters before tokenising, as in the notebook.
    """
    source = Path(source)
    if source.suffix == ".npy":
        probs = np.load(source)
        if probs.shape != (len(comments), 4):
            raise ValueError(f"{source}: expected shape {(len(comments), 4)}, got {probs.shape}")
        return probs

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = _unpack(source)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, torch_dtype=dtype).to(device).eval()

    def clean(text):
        text = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(text))).strip()
        if config["segment"]:  # PhoBERT was trained on pyvi word-segmented text
            from pyvi import ViTokenizer
            text = ViTokenizer.tokenize(text)
        return text

    texts = [clean(c) for c in comments]
    pairs = [clean(str(c)[:2000]) for c in contexts] if config.get("context") else None

    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            args = [texts[i:i + batch_size]] + ([pairs[i:i + batch_size]] if pairs else [])
            batch = tokenizer(*args, truncation="longest_first" if pairs else True, max_length=config["max_len"],
                              padding=True, return_tensors="pt").to(device)
            out.append(torch.softmax(model(**batch).logits.float(), -1).cpu().numpy())
    return np.concatenate(out)


class SpamPredictor:
    def __init__(self, pipeline_file=PIPELINE_FILE, transformer_sources=None, lite=False):
        """`transformer_sources` maps a tag to a path, or to a list of paths whose probabilities are averaged."""
        self.pipeline = joblib.load(pipeline_file)
        self.sources = {tag: [s] if isinstance(s, (str, Path)) else list(s)
                        for tag, s in (transformer_sources or {}).items()}
        self.lite = lite
        missing = [] if lite else [t for t in self.pipeline["transformer_tags"] if t not in self.sources]
        if missing:
            raise ValueError(f"missing transformer sources for {missing}: pass --bert TAG=PATH or use --lite")
        for tag, seeds in ({} if lite else self.pipeline.get("transformer_seeds", {})).items():
            if len(self.sources[tag]) != 1 + len(seeds):
                warnings.warn(f"{tag} was trained on the average of {1 + len(seeds)} fine-tuning runs, "
                              f"{len(self.sources[tag])} given", stacklevel=2)

    def _prepare(self, df):
        df = df.copy()
        for col, default in DEFAULTS.items():
            df[col] = df[col].fillna(default) if col in df else default
        for col in TEXT_COLUMNS:
            df[col] = df[col].astype(str)
        return df

    def predict_proba(self, df):
        df = self._prepare(df)
        p = self.pipeline
        views = text_views(df)
        blocks = []
        for name in p["level1_names"]:
            m = p["level1"][name]
            X = sp.hstack([v.transform(views[m["column"]]) for v in m["vectorizers"]]).tocsr()
            blocks.append(score(m["model"], X))
        if not self.lite:
            for tag in p["transformer_tags"]:
                config = p["transformer_config"][tag]
                contexts = df[config.get("context_field", "product_name")].tolist()
                blocks.append(np.mean([transformer_probs(s, config, df.comment.tolist(), contexts)
                                       for s in self.sources[tag]], axis=0))
            if p.get("neighbors") is not None:
                blocks.append(p["neighbors"].transform(views.text.tolist()))
        blocks.append(level2_meta_matrix(df, pd.Series(p["comment_counts"]), p["categories"]))
        models = p["level2_lite"] if self.lite else p["level2_full"]
        return predict_level2(models, np.hstack(blocks))

    def predict(self, df):
        """Labels; the full model applies the label-1 weight it was exported with (D16)."""
        weight = 1.0 if self.lite else self.pipeline.get("class1_weight", 1.0)
        return decide(self.predict_proba(df), weight)


def main():
    parser = argparse.ArgumentParser(description="Predict DS102 spam labels with the saved pipeline.")
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--pipeline", default=PIPELINE_FILE)
    parser.add_argument("--bert", action="append", default=[], metavar="TAG=PATH",
                        help="transformer folder, .zip or .npy probabilities; repeat a tag to average its runs")
    parser.add_argument("--lite", action="store_true", help="skip transformers (TF-IDF + features only)")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    sources = {}
    for item in args.bert:
        tag, path = item.split("=", 1)
        sources.setdefault(tag, []).append(path)
    labels = SpamPredictor(args.pipeline, sources, lite=args.lite).predict(df)
    id_col = next((c for c in ("ID", "id") if c in df), None)
    out = pd.DataFrame({"ID": df[id_col] if id_col else np.arange(len(df)), "spam_label": labels})
    out.to_csv(args.output, index=False)
    print(f"{len(out)} rows -> {args.output}; label counts:", out.spam_label.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
