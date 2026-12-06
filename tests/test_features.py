"""Fast unit tests that need no data files."""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from ds102.data import normalize_text
from ds102.features import meta_features, padding_features
from ds102.level1 import NBLR
from ds102.stacking import class_weights


def _frame(comments):
    n = len(comments)
    return pd.DataFrame({
        "comment": comments, "rating": [5] * n, "category": ["Khác"] * n, "categories": [""] * n,
        "product_name": ["Áo thun cotton"] * n, "description": ["Áo thun cotton mềm mại, thoáng mát"] * n,
        "num_sold": [100] * n, "num_review": [10] * n,
    })


def test_normalize_text_masks_urls_numbers_and_long_runs():
    assert normalize_text("Ngonnnnnn quá 100%  https://shop.vn") == "ngonnn quá NUM % URL"


def test_padding_features_flag_filler_strings():
    f = padding_features(_frame(["Giao hàng nhanh. Xxxxxxxxxxxxx", "Giao hàng nhanh"]))
    assert f.loc[0, "max_run"] >= 12 and f.loc[0, "nonalpha_tail"] == 1
    assert f.loc[1, "nonalpha_tail"] == 0


def test_meta_features_columns_and_copied_description():
    df = _frame(["áo thun cotton mềm mại, thoáng mát", "shop giao nhanh"])
    f = meta_features(df, pd.Series(dtype=float), categories=["Khác", "Sách"])
    assert f.shape == (2, 21 + 2)
    assert f.loc[0, "in_desc"] == 1 and f.loc[1, "in_desc"] == 0
    assert (f["dup"] == 1).all()          # unseen comments count once


def test_class_weights_are_sqrt_balanced():
    y = np.array([0] * 100 + [1] * 4)
    w = class_weights(y)
    assert w[0] == 1.0 and np.isclose(w[-1], 5.0)


def test_nblr_returns_probabilities():
    rng = np.random.default_rng(0)
    X = sp.csr_matrix(rng.integers(0, 2, size=(80, 30)))
    y = np.arange(80) % 4
    p = NBLR().fit(X, y).predict_proba(X)
    assert p.shape == (80, 4) and np.allclose(p.sum(1), 1)
