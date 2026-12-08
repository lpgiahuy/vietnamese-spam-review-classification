# Deployment

Predict spam labels for new comments with the saved pipeline, no retraining needed.

## Files
| File | Purpose |
|---|---|
| `ds102_pipeline.joblib` | Fitted level-1 TF-IDF models, level-2 LightGBM ensembles (`full` and `lite`) and feature statistics. **Not tracked in git**: download it from the GitHub release, or rebuild it with `python scripts/export_pipeline.py` (~1 min CPU). |
| `predict.py` | Command-line tool and `SpamPredictor` class. Uses the shared code in `src/ds102`. |
| `<tag>_full.zip` | Fine-tuned transformer (fp16), saved by the Kaggle notebook with `MODE = "deploy"`. The `full` mode needs five: `phobert`, `phobert_ctx`, `visobert`, `visobert_ctx` and `phobert_desc` (one per tag in `config.STACK_TRANSFORMERS`). The `_ctx` zips come from `CONTEXT = True`; the `phobert_desc` zip from `MODE = "deploy"`, `CONTEXT = True`, `CONTEXT_FIELD = "description"`. |

## Modes
| Mode | Needs | CV F1-macro | Public LB |
|---|---|---|---|
| `--lite` | CPU only | 0.761 | 0.768 |
| full (v9) | five zips (GPU faster, CPU works) | 0.801 | 0.808 |

```
pip install -r requirements.txt
pip install torch transformers sentencepiece        # full mode only

python deploy/predict.py input.csv output.csv --lite
python deploy/predict.py input.csv output.csv --bert phobert=phobert_full.zip --bert phobert_ctx=phobert_ctx_full.zip --bert visobert=visobert_full.zip --bert visobert_ctx=visobert_ctx_full.zip --bert phobert_desc=phobert_desc_full.zip
```
`input.csv` needs a `comment` column. `rating, category, product_name, description, num_sold, num_review` improve accuracy; missing ones get defaults.

From Python:
```python
from predict import SpamPredictor
tags = ["phobert", "phobert_ctx", "visobert", "visobert_ctx", "phobert_desc"]
predictor = SpamPredictor(transformer_sources={tag: f"{tag}_full.zip" for tag in tags})
labels = predictor.predict(df)   # 0 No-spam, 1 Fake review, 2 Review on brand only, 3 Non-review
```

## Verified
Running `predict.py` on the test set reproduces `submissions/submission_v9.csv` (full mode, using the saved transformer probabilities) and `submission_v2_ID.csv` (lite mode) exactly, on the machine that made the submissions (`tests/test_reproduce.py`; other machines differ on a few rows, see Known weaknesses in `EXPERIMENTS.md`). Loading a transformer folder or zip uses the standard `from_pretrained` API but has not been run end-to-end here, because Hugging Face is not reachable from the build environment.
