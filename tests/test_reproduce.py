"""End-to-end checks that the saved artifacts still reproduce the submitted predictions.

Skipped automatically when the competition data or the exported pipeline is not available.
"""
import sys

import numpy as np
import pandas as pd
import pytest

from ds102.config import FOLDS_FILE, PIPELINE_FILE, ROOT, TRANSFORMER_DIR
from ds102.data import load_pool, stratified_folds

try:
    POOL, TEST = load_pool()
except FileNotFoundError:
    POOL = TEST = None

needs_data = pytest.mark.skipif(POOL is None, reason="competition data not found (see README)")
needs_pipeline = pytest.mark.skipif(not PIPELINE_FILE.exists(), reason="run scripts/export_pipeline.py first")


@needs_data
def test_folds_file_matches_cv_split():
    fold_id = np.load(FOLDS_FILE)
    for k, (_, valid_idx) in enumerate(stratified_folds(POOL.spam_label.values)):
        assert (fold_id[valid_idx] == k).all()


def _predictor(**kwargs):
    sys.path.insert(0, str(ROOT / "deploy"))
    from predict import SpamPredictor
    return SpamPredictor(**kwargs)


@needs_data
@needs_pipeline
def test_lite_pipeline_reproduces_submission_v2():
    expected = pd.read_csv(ROOT / "submissions" / "submission_v2_ID.csv")
    assert (_predictor(lite=True).predict(TEST) == expected.spam_label.values).all()


# Submission produced by each exported configuration: (transformers, k-NN block, label-1 weight, logreg share).
FULL_SUBMISSIONS = {
    (("phobert", "visobert"), False, 1.0, 0.0): "submission_v4.csv",
    (("phobert", "phobertl", "visobert"), False, 1.0, 0.0): "submission_v5.csv",
    (("phobert", "phobert_ctx", "visobert"), False, 1.0, 0.0): "submission_v6.csv",
    (("phobert", "phobert_ctx", "visobert"), True, 2.0, 0.0): "submission_v7.csv",
    (("phobert", "phobert_ctx", "visobert", "visobert_ctx"), True, 2.0, 0.2): "submission_v8.csv",
    (("phobert", "phobert_ctx", "visobert", "visobert_ctx", "phobert_desc"), True, 2.0, 0.2): "submission_v9.csv",
}


@needs_data
@needs_pipeline
def test_full_pipeline_reproduces_matching_submission():
    import joblib

    pipeline = joblib.load(PIPELINE_FILE)
    tags = tuple(pipeline["transformer_tags"])
    level2 = pipeline["level2_full"]
    share = 0.0 if isinstance(level2, list) else level2.logreg_share
    key = (tags, pipeline.get("neighbors") is not None, pipeline.get("class1_weight", 1.0), share)
    if key not in FULL_SUBMISSIONS:
        pytest.skip(f"no reference submission for configuration {key}")
    sources = {tag: TRANSFORMER_DIR / f"bert_test_{tag}.npy" for tag in tags}
    expected = pd.read_csv(ROOT / "submissions" / FULL_SUBMISSIONS[key])
    assert (_predictor(transformer_sources=sources).predict(TEST) == expected.spam_label.values).all()
