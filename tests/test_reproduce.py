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


# Submission produced by each set of transformers in the exported pipeline.
FULL_SUBMISSIONS = {
    ("phobert", "visobert"): "submission_v4.csv",
    ("phobert", "phobertl", "visobert"): "submission_v5.csv",
    ("phobert", "phobert_ctx", "visobert"): "submission_v6.csv",
}


@needs_data
@needs_pipeline
def test_full_pipeline_reproduces_matching_submission():
    import joblib

    tags = tuple(joblib.load(PIPELINE_FILE)["transformer_tags"])
    if tags not in FULL_SUBMISSIONS:
        pytest.skip(f"no reference submission for transformers {tags}")
    sources = {tag: TRANSFORMER_DIR / f"bert_test_{tag}.npy" for tag in tags}
    expected = pd.read_csv(ROOT / "submissions" / FULL_SUBMISSIONS[tags])
    assert (_predictor(transformer_sources=sources).predict(TEST) == expected.spam_label.values).all()
