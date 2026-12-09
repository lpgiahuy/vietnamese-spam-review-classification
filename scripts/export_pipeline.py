"""Fit the whole pipeline on train+dev and save it for deployment (no retraining needed later).

Saved to deploy/ds102_pipeline.joblib:
  * the fitted level-1 TF-IDF models and the k-NN reference set (train+dev comments and labels),
  * statistics needed by the hand-crafted features,
  * two level-2 LightGBM ensembles:
      full - level-1 + config.STACK_TRANSFORMERS + k-NN + features (same as the latest submission)
      lite - level-1 + features only, runs on CPU without any transformer

Usage:
    python scripts/export_pipeline.py                  # v10: each transformer averaged over config.TRANSFORMER_SEEDS
    python scripts/export_pipeline.py --single-seed    # v9: one run per transformer (five deploy zips)
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without `pip install -e .`

from ds102.config import (CLASS1_WEIGHT, LABELS, LEVEL1_MODELS, LOGREG_SHARE, PIPELINE_FILE, ROOT,  # noqa: E402
                          STACK_TRANSFORMERS, TRANSFORMER_SEEDS, TRANSFORMERS)
from ds102.data import comment_counts, load_pool  # noqa: E402
from ds102.features import level2_meta_matrix  # noqa: E402
from ds102.level1 import MODELS, fit_model, text_views  # noqa: E402
from ds102.neighbors import NeighborFeatures, neighbor_blocks  # noqa: E402
from ds102.stacking import fit_level2, level1_blocks, transformer_blocks  # noqa: E402

warnings.filterwarnings("ignore")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--single-seed", action="store_true",
                        help="one fine-tuning run per transformer (v9) instead of the config.TRANSFORMER_SEEDS average")
    args = parser.parse_args()
    seeds = {} if args.single_seed else TRANSFORMER_SEEDS
    start = time.time()
    pool, test = load_pool()
    y = pool.spam_label.values
    counts = comment_counts(pool, test)
    categories = sorted(pool.category.unique())
    pool_views, test_views = text_views(pool), text_views(test)

    level1 = {}
    for name in LEVEL1_MODELS:
        vectorizers, model = fit_model(name, pool_views, y)
        level1[name] = dict(column=MODELS[name][0], vectorizers=vectorizers, model=model)
        print(f"fitted level-1 {name} ({time.time() - start:.0f}s)", flush=True)

    # Level-2 is trained on out-of-fold level-1 scores, exactly as in scripts/train.py.
    l1_train, _ = level1_blocks(pool_views, y, test_views, LEVEL1_MODELS)
    tags = STACK_TRANSFORMERS
    bert_train, _ = transformer_blocks(tags, y, len(test), seeds=seeds)
    knn_train, _ = neighbor_blocks(pool_views.text.tolist(), y, test_views.text.tolist())
    meta = level2_meta_matrix(pool, counts, categories)
    level2_full = fit_level2(np.hstack(l1_train + bert_train + [knn_train, meta]), y, logreg_share=LOGREG_SHARE)
    level2_lite = fit_level2(np.hstack(l1_train + [meta]), y)
    print(f"fitted level-2 full and lite ({time.time() - start:.0f}s)")

    PIPELINE_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(dict(
        level1_names=LEVEL1_MODELS, level1=level1,
        transformer_tags=tags, transformer_config={t: TRANSFORMERS[t] for t in tags},
        transformer_seeds={t: seeds.get(t, []) for t in tags},  # extra fine-tuning runs averaged per tag (exp19)
        neighbors=NeighborFeatures().fit(pool_views.text.tolist(), y), class1_weight=CLASS1_WEIGHT,
        level2_full=level2_full, level2_lite=level2_lite,
        comment_counts=counts.to_dict(), categories=categories, labels=LABELS,
    ), PIPELINE_FILE, compress=3)
    saved = PIPELINE_FILE.relative_to(ROOT).as_posix()  # relative path: no absolute paths in logs
    print(f"saved {saved} ({PIPELINE_FILE.stat().st_size / 1e6:.0f} MB), transformers: {tags}")


if __name__ == "__main__":
    main()
