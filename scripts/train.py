"""Train the submitted stack on train+dev and write a Kaggle submission.

Level 1: the TF-IDF models in config.LEVEL1_MODELS (5-fold out-of-fold scores), the transformers in
config.STACK_TRANSFORMERS, read from artifacts/transformers/ (produced by the Kaggle notebook) and each averaged
over its fine-tuning seeds (config.TRANSFORMER_SEEDS), and the k-nearest-neighbour label features (ds102.neighbors).
Level 2: LightGBM on those scores plus 38 hand-crafted features, averaged over 5 seeds and blended with a logistic
regression (config.LOGREG_SHARE); the label-1 probability is scaled by config.CLASS1_WEIGHT before the argmax.

Usage:
    python scripts/train.py submissions/submission_vX.csv
    python scripts/train.py out.csv --transformers phobert visobert     # override the transformer set
    python scripts/train.py out.csv --transformers all                  # every file in artifacts/transformers
    python scripts/train.py out.csv --single-seed                       # the v9 recipe (seed 42 only)
    python scripts/train.py out.csv --transformers phobert phobert_ctx visobert --logreg-share 0 \
        --single-seed                                                                            # the v7 recipe
    python scripts/train.py out.csv --transformers phobert phobert_ctx visobert --logreg-share 0 \
        --single-seed --no-neighbors --class1-weight 1                                           # the v6 recipe
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without `pip install -e .`

from ds102.config import CLASS1_WEIGHT, LEVEL1_MODELS, LOGREG_SHARE, STACK_TRANSFORMERS  # noqa: E402
from ds102.data import comment_counts, f1_macro, load_pool  # noqa: E402
from ds102.features import level2_meta_matrix  # noqa: E402
from ds102.level1 import text_views  # noqa: E402
from ds102.neighbors import neighbor_blocks  # noqa: E402
from ds102.stacking import (cross_val_level2, decide, fit_level2, level1_blocks, predict_level2,  # noqa: E402
                            transformer_blocks, transformer_tags)

warnings.filterwarnings("ignore")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("output", nargs="?", default="submission.csv", help="submission CSV to write")
    parser.add_argument("--transformers", nargs="*", default=STACK_TRANSFORMERS,
                        help="transformer tags to stack, 'all' for every available one, nothing for none")
    parser.add_argument("--single-seed", action="store_true",
                        help="use only the seed-42 transformer runs, not the average with config.TRANSFORMER_SEEDS")
    parser.add_argument("--no-neighbors", action="store_true", help="leave out the k-NN label features")
    parser.add_argument("--class1-weight", type=float, default=CLASS1_WEIGHT, help="label-1 probability multiplier")
    parser.add_argument("--logreg-share", type=float, default=LOGREG_SHARE, help="logistic-regression share at level 2")
    args = parser.parse_args()
    tags = transformer_tags() if args.transformers == ["all"] else args.transformers

    pool, test = load_pool()
    y = pool.spam_label.values
    counts = comment_counts(pool, test)
    categories = sorted(pool.category.unique())

    pool_views, test_views = text_views(pool), text_views(test)
    train_blocks, test_blocks = level1_blocks(pool_views, y, test_views, LEVEL1_MODELS)
    bert_train, bert_test = transformer_blocks(tags, y, len(test), seeds={} if args.single_seed else None)
    train_blocks += bert_train
    test_blocks += bert_test
    if not args.no_neighbors:
        knn_train, knn_test = neighbor_blocks(pool_views.text.tolist(), y, test_views.text.tolist())
        print(f"k-NN label rates (5 nearest) CV F1-macro {f1_macro(y, knn_train[:, :4].argmax(1)):.4f}")
        train_blocks.append(knn_train)
        test_blocks.append(knn_test)
    X_train = np.hstack(train_blocks + [level2_meta_matrix(pool, counts, categories)])
    X_test = np.hstack(test_blocks + [level2_meta_matrix(test, counts, categories)])

    oof = cross_val_level2(X_train, y, logreg_share=args.logreg_share)
    print(f"level-2 CV F1-macro {f1_macro(y, oof.argmax(1)):.4f} (argmax), "
          f"{f1_macro(y, decide(oof, args.class1_weight)):.4f} (label-1 weight {args.class1_weight})  "
          f"({X_train.shape[1]} features)")

    probs = predict_level2(fit_level2(X_train, y, logreg_share=args.logreg_share), X_test)
    submission = pd.DataFrame({"ID": test.id, "spam_label": decide(probs, args.class1_weight)})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output, index=False)
    np.save(output.with_name(output.stem + "_prob.npy"), probs)
    print(f"wrote {output}; predicted label shares:",
          submission.spam_label.value_counts(normalize=True).sort_index().round(3).to_dict())


if __name__ == "__main__":
    main()
