"""Train the submitted stack on train+dev and write a Kaggle submission.

Level 1: the TF-IDF models in config.LEVEL1_MODELS (5-fold out-of-fold scores) and the transformers in
config.STACK_TRANSFORMERS, read from artifacts/transformers/ (produced by the Kaggle notebook).
Level 2: LightGBM on those scores plus 38 hand-crafted features, averaged over 5 seeds.

Usage:
    python scripts/train.py submissions/submission_vX.csv
    python scripts/train.py out.csv --transformers phobert visobert     # override the transformer set
    python scripts/train.py out.csv --transformers all                  # every file in artifacts/transformers
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without `pip install -e .`

from ds102.config import LEVEL1_MODELS, STACK_TRANSFORMERS  # noqa: E402
from ds102.data import comment_counts, f1_macro, load_pool  # noqa: E402
from ds102.features import level2_meta_matrix  # noqa: E402
from ds102.level1 import text_views  # noqa: E402
from ds102.stacking import (cross_val_level2, fit_level2, level1_blocks, predict_level2,  # noqa: E402
                            transformer_blocks, transformer_tags)

warnings.filterwarnings("ignore")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("output", nargs="?", default="submission.csv", help="submission CSV to write")
    parser.add_argument("--transformers", nargs="*", default=STACK_TRANSFORMERS,
                        help="transformer tags to stack, 'all' for every available one, nothing for none")
    args = parser.parse_args()
    tags = transformer_tags() if args.transformers == ["all"] else args.transformers

    pool, test = load_pool()
    y = pool.spam_label.values
    counts = comment_counts(pool, test)
    categories = sorted(pool.category.unique())

    train_blocks, test_blocks = level1_blocks(text_views(pool), y, text_views(test), LEVEL1_MODELS)
    bert_train, bert_test = transformer_blocks(tags, y, len(test))
    X_train = np.hstack(train_blocks + bert_train + [level2_meta_matrix(pool, counts, categories)])
    X_test = np.hstack(test_blocks + bert_test + [level2_meta_matrix(test, counts, categories)])

    oof = cross_val_level2(X_train, y)
    print(f"level-2 CV F1-macro {f1_macro(y, oof.argmax(1)):.4f}  ({X_train.shape[1]} features)")

    probs = predict_level2(fit_level2(X_train, y), X_test)
    submission = pd.DataFrame({"ID": test.id, "spam_label": probs.argmax(1)})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output, index=False)
    np.save(output.with_name(output.stem + "_prob.npy"), probs)
    print(f"wrote {output}; predicted label shares:",
          submission.spam_label.value_counts(normalize=True).sort_index().round(3).to_dict())


if __name__ == "__main__":
    main()
