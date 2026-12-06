# Deployment

Predict spam labels for new comments with the saved pipeline, no retraining needed.

## Files
| File | Purpose |
|---|---|
| `ds102_pipeline.joblib` | Fitted level-1 TF-IDF models, level-2 LightGBM ensembles (`full` and `lite`) and feature statistics. **Not tracked in git**: download it from the GitHub release, or rebuild it with `python scripts/export_pipeline.py` (~1 min CPU). |
| `predict.py` | Command-line tool and `SpamPredictor` class. Uses the shared code in `src/ds102`. |
| `<tag>_full.zip` | Fine-tuned transformer (fp16), saved by the Kaggle notebook with `MODE = "deploy"`. Needed for the `full` mode only. |

## Modes
| Mode | Needs | CV F1-macro | Public LB |
|---|---|---|---|
| `--lite` | CPU only | 0.761 | 0.768 |
| full | `phobert_full.zip` + `visobert_full.zip` (GPU faster, CPU works) | 0.788 | 0.804 |

```
pip install -r requirements.txt
pip install torch transformers sentencepiece        # full mode only

python deploy/predict.py input.csv output.csv --lite
python deploy/predict.py input.csv output.csv --bert phobert=phobert_full.zip --bert visobert=visobert_full.zip
```
`input.csv` needs a `comment` column. `rating, category, product_name, description, num_sold, num_review` improve accuracy; missing ones get defaults.

From Python:
```python
from predict import SpamPredictor
predictor = SpamPredictor(transformer_sources={"phobert": "phobert_full.zip", "visobert": "visobert_full.zip"})
labels = predictor.predict(df)   # 0 No-spam, 1 Fake review, 2 Review on brand only, 3 Non-review
```

## Verified
Running `predict.py` on the test set reproduces `submissions/submission_v4.csv` (full mode, using the saved transformer probabilities) and `submission_v2_ID.csv` (lite mode) exactly. Loading a transformer folder or zip uses the standard `from_pretrained` API but has not been run end-to-end here, because Hugging Face is not reachable from the build environment.
