# Vietnamese spam review classification (DS102)

Course project for **DS102 – Statistical Machine Learning**: classify Vietnamese product reviews into 4 classes,
evaluated by **F1-macro**.

| Label | Meaning |
|---|---|
| 0 | No spam |
| 1 | Fake review |
| 2 | Review on the brand / shop only |
| 3 | Not a review |

## Results
| Submission | Model | CV (train+dev) | Public LB |
|---|---|---|---|
| v1 | Stack of 5 TF-IDF models + meta features → LightGBM | 0.757 | – |
| v2 | + padding-string features | 0.761 | 0.76805 |
| v3 | + fine-tuned ViSoBERT | 0.776 | 0.77778 |
| v4 | + fine-tuned PhoBERT-base | 0.788 | 0.80432 |
| v5 | + fine-tuned PhoBERT-large | 0.792 (robust: +0.001 over v4) | 0.79707 |
| v6 | v4 + PhoBERT reading the product name (no PhoBERT-large) | 0.795 (robust: +0.004 over v4) | 0.80308 |
| v7 | v6 + k-NN label features + label-1 weight 2.0 | 0.798 (robust: +0.007 over v6) | 0.80958 |
| v8 | v7 + ViSoBERT reading the product name + 20% logistic regression at level 2 | 0.801 (robust: +0.002 over v7) | 0.80536 |
| v9 | v8 + PhoBERT reading the product description | 0.801 (robust: +0.001 over v8) | 0.80765 |
| v10 | v9 with every transformer averaged over two fine-tuning seeds | 0.801 (robust: +0.005 over v9, 7/7 fold seeds) | **0.81312** |

v10 is the latest and main model (`config.STACK_TRANSFORMERS` with `config.TRANSFORMER_SEEDS`) and has both the best
CV and the best leaderboard score. The leaderboard is computed on the whole test set (there is no private split), but with
about 35–40 label-1 test rows it moves by about 0.01 per label-1 prediction, so models are chosen by CV.

Every experiment, its numbers and the reason a design was kept or dropped (decisions D0–D23):
[`EXPERIMENTS.md`](EXPERIMENTS.md).

## Approach
- **Level 1:** five linear models on TF-IDF views of the comment (word+char, char 1-6, pyvi word tokens) and two
  Vietnamese transformers fine-tuned 5-fold on Kaggle/Colab GPUs: ViSoBERT, PhoBERT-base, both of them reading
  the comment together with the product name, and PhoBERT-base reading the comment with the product description.
  Each transformer is fine-tuned twice with different seeds and the two runs are averaged.
  A k-NN block adds the labels of the most similar training comments (fake reviews are often near-copies of
  templates). All produce out-of-fold scores.
- **Hand-crafted features (38):** copied product description, duplicate comments, sales and review counts, length,
  emoji, filler strings such as "Xxxxxxx", product category, …
- **Level 2:** LightGBM with sqrt-balanced class weights, 600 rounds, averaged over 5 seeds, blended 80/20 with a
  logistic regression; the label-1 probability
  is doubled before the argmax because label 1 is under-predicted.

## Repository layout
| Path | Contents |
|---|---|
| `src/ds102/` | Library: `config` (paths, hyperparameters), `data`, `features`, `level1`, `neighbors`, `stacking` |
| `scripts/` | `train.py` (train and write a submission), `export_pipeline.py`, `build_kaggle_notebook.py` |
| `experiments/` | Experiments 1–19 and the v1 error analysis, in the order they were run (outputs in `logs/`) |
| `notebooks/` | Kaggle notebook for fine-tuning a transformer (`cv` or `deploy` mode) |
| `artifacts/` | `folds.npy` (shared CV split) and `transformers/` (transformer probabilities) |
| `deploy/` | `predict.py` for new comments with the saved pipeline (no retraining) |
| `submissions/` | Files submitted to Kaggle |
| `tests/` | Unit tests and end-to-end reproduction checks |

## Quick start
```
pip install -r requirements.txt            # optionally: pip install -e .  and  pip install -r requirements-dev.txt
# put ds102_train.csv, ds102_dev.csv, ds102_test.csv in ./data (or set DS102_DATA)

python scripts/train.py submissions/submission_v10.csv    # reproduce the latest submission (~6 min CPU)
python scripts/export_pipeline.py                         # save deploy/ds102_pipeline.joblib (~1 min)
python deploy/predict.py data/ds102_test.csv predictions.csv --lite
python -m pytest
```
To add a transformer: run the Kaggle notebook (see `notebooks/`), copy `bert_oof_<tag>.npy` and
`bert_test_<tag>.npy` into `artifacts/transformers/`, then rerun `scripts/train.py`. The competition data is not
included in this repository.
