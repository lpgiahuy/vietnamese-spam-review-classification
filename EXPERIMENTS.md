# Experiment log and decisions

**Latest (v10, every transformer averaged over two fine-tuning seeds):** CV 0.8010 (robust 0.8056 vs v9 0.8007 over 7 fold seeds, 7/7 higher) · **public LB 0.81312** (best so far; v7 0.80958) · `submissions/submission_v10.csv`.
**v9 (+ PhoBERT reading the product description):** CV 0.8014 (robust 0.8019 vs v8 0.8006) · public LB 0.80765 · `submissions/submission_v9.csv`.
**v8 (+ context ViSoBERT and logistic blend at level 2):** CV 0.8014 (robust 0.8006 vs v7 0.7983) · public LB 0.80536 (v7: 0.80958) · `submissions/submission_v8.csv`.
**v7 (+ k-NN features and label-1 weight):** CV 0.7976 (robust: 0.7957 + 0.0024 from the weight, vs v6 0.7911) · public LB 0.80958 · `submissions/submission_v7.csv`.
**v6 (+ PhoBERT with product context):** CV 0.7953 (robust 0.7909 ± 0.0019) · public LB 0.80308 · `submissions/submission_v6.csv`.
**Best confirmed on the leaderboard (v4):** F1-macro **0.7875** (5-fold CV on train+dev) · **public LB 0.80432** · `submissions/submission_v4.csv`.
**v5 (+ PhoBERT-large):** CV 0.7915 · public LB 0.79707 (below v4; within noise, see exp9) · `submissions/submission_v5.csv`.
Earlier milestones: v1 0.757 CV · v2 0.761 CV / 0.768 LB · v3 0.776 CV / 0.778 LB.

## Decision index
| ID | Decision | Evidence |
|---|---|---|
| D0 | Select models by 5-fold CV on train; use dev only as a sanity check | dev has 17 label-1 rows; reruns move dev by ±0.02 |
| D1 | Word+char TF-IDF with class-balanced linear models; drop Naive Bayes | exp1 |
| D2 | Stack level-1 OOF scores with meta features in LightGBM | exp2, +0.02 CV |
| D3 | sqrt-balanced class weights, 600 rounds, no probability multipliers | exp3 |
| D4 | Drop the product-context level-1 model | exp4, hurts CV and dev |
| D5 | Use stack B (5 level-1 models), average 5 LightGBM seeds | exp5, +2 std over A |
| D6 | Retrain on train+dev for submissions | +11% data |
| D7 | Keep padding-string features; drop product target encoding | exp6 |
| D8 | Add fine-tuned transformers as level-1 models, trained on shared folds | classical models plateau at ~0.76 |
| D9 | Add ViSoBERT; keep the level-2 configuration | exp7 |
| D10 | Add PhoBERT-base | exp8 |
| D11 | Export the fitted pipeline for deployment; transformers trained once on all data | deploy |
| D12 | Keep PhoBERT-large as an extra level-1 model; gain is small (+0.001) but not negative | exp9 |
| D13 | Do not tune per-class probability thresholds | exp10, nested CV gain 0.0001 ± 0.0034 |
| D14 | Add PhoBERT reading (comment, product name) pairs; stack phobert + phobert_ctx + visobert, leave PhoBERT-large out | exp12, +0.004 in all 3 fold seeds |
| D15 | Add k-nearest-neighbour label features (char TF-IDF); not the word-token version, not product target encoding | exp13, +0.0046 in 6/6 fold seeds |
| D16 | Multiply the label-1 probability by 2.0 before the argmax (only label 1, unlike D13) | exp14, nested +0.0024, fixed 2.0: +0.0038 in 6/6 |
| D17 | Add ViSoBERT on (comment, product name); blend level 2 with 20% logistic regression | exp15, +0.0023 (6/6 seeds ≥ 0); neither part alone is reliable |
| D18 | Leave PhoBERT-large on (comment, product name) out of the stack | exp16, −0.0001 ± 0.0019 (2/6 seeds > 0) |
| D19 | No Shopee preset-phrase features; next try self-training the best transformer (notebook `SELF_TRAIN`) | error analysis of v8, −0.0007 |
| D20 | Leave the self-trained PhoBERT-context out of the stack | exp17, +0.0009 ± 0.0016 when added, −0.0013 as a replacement |
| D21 | Keep v8 as the main model; offer v8 + phobert_desc only as an extra selection (v9) | exp18, +0.0013 ± 0.0031 (4/6 seeds) |
| D22 | Make v9 the main model (supersedes D21) | robust CV best of v7-v9 (0.8019); public v9 > v8 |
| D23 | Average every stacked transformer over fine-tuning seeds 42 and 1 (v10); keep the label-1 weight 2.0 | exp19, +0.0055 ± 0.0021 (6/6 seeds); exp19b, +0.0049 (7/7) |

## Data and constraints
- Train 14,306 · dev 1,590 · test 3,974. Heavily imbalanced: label 0 = 73.5%, **label 1 = 1.5% (211 rows)**, label 2 = 7.7%, label 3 = 17.3%.
- Columns: `comment`, `rating`, `category`, `product_name`, `description`, `num_sold`, `num_review`.
- Development machine: 2 CPUs, no GPU, no access to Hugging Face. Transformers are therefore fine-tuned on Kaggle GPUs (from exp7 on).

## Evaluation protocol (D0)
- **Primary metric: 5-fold stratified CV on train** (211 label-1 rows). **Dev is a sanity check only**: it has 17 label-1 rows, so one row moves F1-macro by about ±0.008, and in exp4 rerunning the same configuration moved dev by ±0.02.
- Every hyperparameter and multiplier is learned on train only, so dev scores stay honest.
- From v2 on, models are trained on train+dev and evaluated by pooled 5-fold CV; the public leaderboard confirms the CV (v2: +0.007, v3: +0.0015, v4: +0.017).
- **The competition has a single leaderboard, computed on all of the test data**: there is no hidden private split. Notes up to D22 that speak of a "private score", a "public split (~2k rows)" or selecting submissions for the final evaluation assumed one; they are kept as written. The reasoning for choosing models by CV still holds: the test set has only about 35–40 label-1 rows, so one label-1 prediction moves F1-macro by about 0.01, while CV scores 15,896 rows (228 of label 1). The leaderboard is used to confirm, never to tune.

## Experiments

### Exp1 – Text-only baselines (`experiments/exp1_tfidf_baselines.py`)
Preprocessing: NFC, lowercase, URL → `URL`, digits → `NUM`, character runs longer than 3 shortened to 3.

| Features | Model | CV | Dev |
|---|---|---|---|
| word 1-2 | ComplementNB | 0.548 | 0.516 |
| word 1-2 | SVM balanced | 0.681 | 0.642 |
| char_wb 2-5 | SVM balanced | 0.706 | 0.645 |
| word+char | LR | 0.707 | 0.638 |
| word+char | LR balanced | 0.717 | 0.664 |
| **word+char** | **SVM balanced** | **0.720** | **0.674** |

**D1:** keep word+char TF-IDF; `class_weight="balanced"` always helps; drop Naive Bayes.

### EDA findings that motivated the features
- About 10% of fake reviews (label 1) **copy the product description verbatim** (0.06% for label 0).
- Duplicate comments (the same text several times across train+dev+test) concentrate in labels 1 and 3.
- Median `num_sold`: label 0 ≈ 2.7k, label 1 ≈ 24k, label 3 ≈ 22k, a strong platform/source signal.

### Exp2 – Stacking OOF scores with meta features (`experiments/exp2_stacking_meta_features.py`)
33 meta features (`ds102.features.meta_features`): rating, log num_sold / num_review, review/sold ratio, length, unique token/character ratios, emoji, uppercase, digits, punctuation, URL, word overlap with the product description and name, a "copied description" flag, duplicate count, and one indicator per category (12).

| Configuration | CV | Dev |
|---|---|---|
| Meta features only, LightGBM | 0.563 | 0.520 |
| Level 1 (LR+SVM) + meta, balanced, 400 rounds | 0.725 | 0.691 |
| Level 1 + meta, balanced, 800 rounds | 0.739 | 0.710 |
| Level 1 + meta, unweighted, 400 rounds | 0.740 | 0.704 |

Fully balanced weights push label-2 recall to 0.76 but precision drops to 0.43.
**D2:** use stacking (+~0.02 CV); class weighting must be softer and more rounds are needed.

### Exp3 – Class weights and probability multipliers (`experiments/exp3_class_weights.py`)
Class weight = (n_max / n_c)^power; per-class probability multipliers tuned on OOF predictions.

| power | rounds | CV raw | Dev raw | CV + multipliers | Dev + multipliers |
|---|---|---|---|---|---|
| 0 | 600 | 0.740 | 0.654 | 0.754 | 0.697 |
| 0 | 1200 | 0.739 | 0.652 | 0.753 | 0.723 |
| **0.5** | **600** | **0.751** | **0.719** | 0.753 | 0.719 |
| 0.5 | 1200 | 0.748 | 0.713 | 0.753 | 0.703 |
| 1.0 | 600 | 0.737 | 0.733 | 0.755 | 0.710 |
| level 2 = LR | – | 0.728 | 0.670 | 0.746 | 0.685 |

**D3:** power = 0.5, 600 rounds, **no multipliers**: best raw CV, and the tuned multipliers stay close to 1 without a consistent dev gain, so they are left out to avoid overfitting. LightGBM beats LR as the level-2 model.

### Exp4 – More level-1 models (`experiments/exp4_level1_models.py`)

| Level-1 model alone | CV | Dev |
|---|---|---|
| wc_lr (word+char LR) | 0.717 | 0.664 |
| wc_svm | 0.720 | 0.674 |
| ch16_svm (char 1-6) | **0.723** | 0.666 |
| vi_svm (pyvi tokens, 1-3 grams) | 0.680 | 0.640 |
| vi_nblr (NB-SVM on pyvi tokens) | 0.664 | 0.618 |
| ctx_svm (comment + product name) | 0.686 | 0.672 |

| Stack (level 1 + meta → LightGBM) | CV | Dev |
|---|---|---|
| wc_lr + wc_svm | 0.752 | 0.700* |
| + ch16_svm | 0.752 | 0.713 |
| + vi_svm | 0.751 | 0.714 |
| + vi_nblr | 0.752 | 0.706 |
| + ctx_svm | 0.749 | 0.677 |
| + ch16 + vi_svm + vi_nblr | 0.752 | 0.720 |
| all 6 | 0.751 | 0.696 |

\* The same configuration scored 0.719 on dev in exp3; LinearSVC had no fixed seed. This confirms dev noise of about ±0.02.
**D4:** drop `ctx_svm` (hurts both CV and dev). The remaining differences are within noise, so exp5 compares more robustly.

### Exp5 – Robust comparison (`experiments/exp5_stack_comparison.py`)
Level 2 = 5-seed LightGBM average; level-2 CV repeated with 3 different fold seeds.

| Stack | CV (mean ± std) | Dev | F1 per class (CV) 0/1/2/3 |
|---|---|---|---|
| A: wc_lr + wc_svm | 0.7549 ± 0.0011 | 0.7187 | 0.928 / 0.652 / 0.574 / 0.866 |
| **B: A + ch16_svm + vi_svm + vi_nblr** | **0.7571 ± 0.0008** | **0.7210** | 0.930 / 0.650 / 0.582 / 0.866 |

**D5:** stack B: about 2 standard deviations better on CV, slightly better on dev and less variable. Averaging 5 seeds alone also lifts A from 0.752 to 0.755.

### Submission v1 (`scripts/train.py`)
**D6:** retrain the whole pipeline on **train+dev** (+11% data; label 1 grows from 211 to 228 rows).
- Level-2 pooled CV: **0.7570** (matches exp5).
- Predicted test distribution: 0 = 72.2%, 1 = 1.0%, 2 = 9.0%, 3 = 17.8% (close to train).

### Error analysis (`experiments/error_analysis_v1.py`)
The largest confusion is label 2 ↔ label 0 (441 and 489 rows); the boundary is fuzzy in the labels themselves. Many label-1 errors are short generic praise templates. Many label-3 rows predicted as 0 are genuine reviews followed by filler such as "Xxxxxxxx", whose length was lost by shortening character runs during preprocessing. This led to exp6.

### Exp6 – Product target encoding and padding features (`experiments/exp6_padding_target_encoding.py`)
Two findings led to this experiment:
- 99.3% of test products also appear in train. A product's leave-one-out spam rate predicts the label well: rate 0 → 90% label 0, rate > 60% → 49% label 0.
- Error analysis: filler strings appended to genuine reviews (see above).

Padding features (`ds102.features.padding_features`): longest character run, its share of the comment length, number of runs ≥ 4, repeated-word ratio, a "filler tail" flag.
Target encoding: smoothed (α = 5) out-of-fold rates of the 4 labels per `product_name` and per `categories`.
Screening with 1 fold seed and 3 LightGBM seeds:

| Stack | CV | Dev | F1 per class (CV) 0/1/2/3 |
|---|---|---|---|
| B | 0.7562 | 0.718 | 0.929 / 0.656 / 0.574 / 0.866 |
| **B + padding** | **0.7605** | 0.723 | 0.931 / 0.654 / 0.579 / 0.878 |
| B + target encoding | 0.7511 | 0.726 | 0.930 / 0.622 / 0.589 / 0.864 |
| B + target encoding + padding | 0.7578 | 0.731 | 0.933 / 0.633 / 0.587 / 0.879 |

**D7:** keep the padding features: they improve both CV and dev, and label 3 improves exactly as the error analysis predicted. **Drop target encoding:** it lowers CV in both comparisons and label-1 F1 by 0.02–0.03; its dev gain (+0.008) is within the ±0.02 noise (D0).
Submission v2 on train+dev: **pooled CV 0.7614** (v1: 0.7570) → `submission_v2.csv`.

**D8 (next direction):** the classical stack plateaus around 0.76 and further feature work adds about +0.005 per step. The next step is Vietnamese transformers (ViSoBERT, PhoBERT) as level-1 models. They are fine-tuned on a cloud GPU because the development machine cannot reach Hugging Face (first a Colab notebook, then the Kaggle notebook in `notebooks/`). The notebook uses the fold split saved in `artifacts/folds.npy`, so its OOF probabilities plug straight into level 2: `scripts/train.py` picks up every `bert_oof_*.npy` / `bert_test_*.npy` in `artifacts/transformers/`.

### Leaderboard milestone
`submission_v2` (pooled CV 0.7614) → **public LB 0.76805**, about +0.007 above CV, so CV is a good, slightly conservative estimate. Kaggle requires the id column to be named `ID`.

### Exp7 – ViSoBERT as a level-1 model (`notebooks/`, `experiments/exp7_level2_variants.py`)
Fine-tuned `uitnlp/visobert` on a Kaggle T4: 5 folds from `folds.npy`, 4 epochs, lr 3e-5, max_len 256, cross-entropy weighted by √(n_max/n_c); 37 minutes.
ViSoBERT alone: OOF **0.7471** (per class 0.940 / 0.543 / 0.621 / 0.885); the best TF-IDF model alone reaches 0.725.

| Level 2 (pooled CV, 3 LightGBM seeds) | CV |
|---|---|
| **Level 1 + ViSoBERT + features (v3 configuration)** | **0.7806** |
| … class-weight power 0.75 | 0.7770 |
| … 1000 rounds, lr 0.02 | 0.7731 |
| … num_leaves 31 | 0.7735 |
| ViSoBERT + features (no TF-IDF) | 0.7684 |
| Blend of v3 with ViSoBERT probabilities (α = 0.2 / 0.35 / 0.5) | 0.7739 / 0.7739 / 0.7596 |

**D9:** keep the level-2 configuration (power 0.5, 600 rounds, 15 leaves) and only add ViSoBERT to level 1; no variant wins. Removing TF-IDF costs 0.012, so TF-IDF and the transformer complement each other. With 5 seeds: **pooled CV 0.7763** (+0.015 over v2) → `submission_v3.csv`.
**Leaderboard:** `submission_v3` → public LB **0.77778** (CV 0.7763: close match).

### Exp8 – PhoBERT (`vinai/phobert-base-v2`)
Same notebook: pyvi word segmentation, lr 2e-5, 4 epochs, max_len 256.
PhoBERT alone: OOF **0.7722** (per class 0.946 / 0.565 / 0.678 / 0.900; folds range 0.763–0.782), stronger than ViSoBERT (0.7471).
The two transformers agree on 92.5% of rows. A plain average of the two scores only 0.7648, below PhoBERT alone, so level 2 should learn how to combine them rather than blending by hand (stacking beats soft voting here).
**D10:** add PhoBERT to level 1, keep level 2. **Pooled CV 0.7875** (+0.011 over v3) → `submission_v4.csv`, public LB **0.80432**.

### Deployment (`scripts/export_pipeline.py`, `deploy/`)
**D11:** save the fitted pipeline (level-1 TF-IDF models, level-2 LightGBM in full and lite variants, feature statistics) to `deploy/ds102_pipeline.joblib` (37 MB, published as a release asset) together with `deploy/predict.py`.
Transformers for deployment are trained **once on all train+dev rows** (notebook `MODE = "deploy"`) instead of keeping 5 fold models: about 4× cheaper and 1/5 of the size, mirroring how the level-1 TF-IDF models are refit on all data.
Check: `predict.py` reproduces `submission_v4` (full, with the saved transformer probabilities) and `submission_v2` (lite) exactly; this is covered by `tests/test_reproduce.py`.

### Exp9 – PhoBERT-large (`vinai/phobert-large`, `experiments/exp9_phobert_large.py`)
Same notebook with pyvi segmentation, 3 epochs, lr 1e-5, batch 16 (about 1.5 h on a T4).
PhoBERT-large alone: OOF **0.7625** (per class 0.943 / 0.557 / 0.660 / 0.890; folds 0.758–0.769), *below* PhoBERT-base (0.7722), most likely under-trained with 3 epochs at lr 1e-5. It disagrees with PhoBERT-base on 5.3% of rows and with ViSoBERT on 7.8%.

A single `scripts/train.py` run reported level-2 CV 0.7915, but the robust comparison (3 fold seeds × 3 LightGBM seeds) shows most of that is split luck:

| Stack | CV (mean ± std over 3 fold seeds) | F1 per class 0/1/2/3 |
|---|---|---|
| v4: PhoBERT + ViSoBERT | 0.7867 ± 0.0011 | 0.946 / 0.618 / 0.676 / 0.908 |
| **v5: + PhoBERT-large** | **0.7877 ± 0.0011** | 0.947 / 0.615 / 0.679 / 0.910 |
| PhoBERT-large instead of base | 0.7834 ± 0.0008 | 0.945 / 0.618 / 0.662 / 0.909 |

**D12:** keep PhoBERT-large as an *additional* level-1 model (+0.001, about one standard deviation: not significant, but not negative) → `submission_v5.csv`. Do not replace the base model with it. Further gains from more transformers of the same family look small; a better-trained large model (more epochs, lr 2e-5) or a different architecture would be the next thing to test.

**Leaderboard:** `submission_v5` → public LB **0.79707**, 0.007 below v4. With a robust CV gain of only +0.001 this is within public-leaderboard noise; v4 stays the best submission.

### Exp10 – Per-class probability thresholds (`experiments/exp10_class_thresholds.py`)
F1-macro rewards the rare classes, so multipliers on the level-2 probabilities of classes 1–3 were tuned by coordinate search and evaluated with **nested CV**: tuned on 4/5 of the OOF rows, applied to the other 1/5.

| Stack | Fold seed | Raw | Nested multipliers |
|---|---|---|---|
| v4 | 1 / 2 / 3 | 0.7882 / 0.7872 / 0.7884 | 0.7865 / 0.7927 / 0.7849 |
| v4 | mean | **0.7879 ± 0.0005** | **0.7880 ± 0.0034** |
| v5 (run interrupted) | 1 / 2 | 0.7873 / 0.7883 | 0.7898 / 0.7950 |

The tuned multipliers point the same way every time (boost class 1 ×1.4–2.4, damp class 3 ×0.55–0.65) but their size varies and the held-out gain averages to zero with a large spread.
**D13:** do not tune thresholds; it adds variance (the risk that just cost v5 on the leaderboard) without a reliable gain. Same conclusion as exp3, now with a stronger stack.

### Exp11 – Second ViSoBERT run (seed averaging)
A Kaggle run intended for PhoBERT with `CONTEXT = True` ran the notebook's default configuration instead, i.e. ViSoBERT again with the same seed. GPU non-determinism still made it differ: OOF 0.7469 vs 0.7471, same argmax on 98.7% of rows; averaging both runs scores 0.7486 alone.
In the v4 stack (3 fold seeds × 3 LightGBM seeds) the averaged ViSoBERT gives CV 0.7860 ± 0.0003 vs 0.7867 ± 0.0011: no gain, so the run is not used and its files are not kept. Seed averaging of the same transformer adds little diversity; new input information (product context) remains the next thing to test.

### Exp12 – Transformer that also reads the product name (`experiments/exp12_product_context.py`)
Labels 1 (fake) and 2 (brand only) hinge on whether a comment is about *this* product, yet all transformers so far saw only the comment. The notebook's `CONTEXT = True` option feeds PhoBERT-base the pair (comment, product name). Run on Google Colab (T4), 5 folds × 4 epochs, lr 2e-5.
PhoBERT + context alone: OOF **0.7828** (per class 0.947 / **0.610** / 0.671 / 0.903; folds 0.766–0.796), the best single model so far: +0.011 over comment-only PhoBERT, driven by label 1 (0.565 → 0.610).

| Stack (3 fold seeds × 3 LightGBM seeds) | CV | F1 per class 0/1/2/3 | Runs |
|---|---|---|---|
| v4: phobert + visobert | 0.7867 ± 0.0011 | 0.946 / 0.618 / 0.676 / 0.908 | 0.7855 / 0.7865 / 0.7882 |
| **v4 + phobert_ctx** | **0.7909 ± 0.0019** | 0.947 / 0.637 / 0.670 / 0.910 | 0.7932 / 0.7885 / 0.7910 |
| phobert_ctx instead of phobert | 0.7898 ± 0.0013 | 0.946 / 0.637 / 0.667 / 0.909 | 0.7882 / 0.7900 / 0.7913 |
| all four (+ phobertl) | 0.7918 ± 0.0015 | 0.948 / 0.631 / 0.677 / 0.911 | 0.7909 / 0.7905 / 0.7939 |

Adding the context model beats v4 on every fold seed (+0.008 / +0.002 / +0.003), unlike PhoBERT-large in exp9. Adding PhoBERT-large on top changes CV by −0.002 / +0.002 / +0.003, the same noise pattern that cost v5 on the leaderboard.
**D14:** stack `phobert + phobert_ctx + visobert` (now explicit in `config.STACK_TRANSFORMERS` instead of "every file in artifacts/") → single-run pooled CV **0.7953** → `submission_v6.csv`. It changes 44 test predictions (1.1%) relative to v4.

**Leaderboard:** `submission_v6` → public LB **0.80308**, 0.0012 below v4 although robust CV is 0.004 higher. The public leaderboard is too small to separate them: the test set holds roughly 35–40 label-1 rows, and the public part only a fraction of those, so one label-1 prediction moves F1-macro by about 0.01. v4 and v6 differ on 44 rows, 4 of them involving label 1. Model choice therefore follows CV (15,896 rows, 228 of label 1); v4, v5 and v6 are all selected as final submissions so the private score takes the best of them.

### Data survey before v7 (after the v6 leaderboard score)
The v6 leaderboard score raised the question whether the data is skewed. Checks on train+dev vs test:
- **No covariate shift.** A classifier trained to tell test rows from train+dev rows reaches AUC 0.498 (train vs dev: 0.504), i.e. chance. Category, `num_sold` and comment-length distributions match.
- **No order leak:** the label does not depend on the row position.
- **Duplicates:** 80 groups of identical (normalised) comments in train+dev, 6 of them with conflicting labels; 57 test comments (1.4%) also occur in train+dev.
- **Predicted test label shares** (v6) 72.4 / 0.9 / 9.0 / 17.8% vs train 73.5 / 1.5 / 7.7 / 17.3%.
- **v6 OOF diagnosis:** label 1 is under-predicted (precision 0.73, recall 0.58, 179 predicted vs 228 true; its errors go to label 0 (65) and label 3 (26)); label 2 is over-predicted (1,297 vs 1,223).

So the data is not skewed between splits; the weak point is label 1. Two ideas follow: features that find near-copies of known fake templates (exp13), and correcting the label-1 under-prediction (exp14).

### Exp13 – k-nearest-neighbour label features (`src/ds102/neighbors.py`, `experiments/exp13_neighbor_features.py`)
Instance-based learning (k-NN): for each comment, the labels of the most similar labelled comments by cosine similarity of char_wb 2-5 TF-IDF vectors. 13 columns: similarity-weighted label rates of the 5 and of the 20 nearest, the highest similarity to each label among the 20 nearest, and the highest similarity overall. Out-of-fold on the shared split; test rows use all of train+dev as neighbours. Alone the 5-NN rates score 0.617.

| Stack (3 LightGBM seeds) | seed 1 | 2 | 3 | 4 | 5 | 6 | mean |
|---|---|---|---|---|---|---|---|
| v6 | 0.7932 | 0.7885 | 0.7910 | 0.7916 | 0.7883 | 0.7939 | 0.7911 |
| **v6 + char k-NN** | 0.7973 | 0.7914 | 0.8006 | 0.7959 | 0.7904 | 0.7986 | **0.7957** |

Gain +0.0046 ± 0.0024, positive for every fold seed. On top of it (fold seeds 1–3): the same features from pyvi word tokens −0.0038; product target encoding with stronger smoothing (α = 20) −0.0006, confirming D7.
**D15:** add the char k-NN block; keep the word version and target encoding out.

### Exp14 – Label-1 weight (`experiments/exp14_class1_weight.py`)
Exp10 tuned three multipliers and the noise cancelled the gain (D13). Here only the label-1 probability is scaled, the one direction exp10 always agreed on. On the v6 + k-NN stack, 6 fold seeds:

| Label-1 weight | Mean gain | Seeds ≥ 0 |
|---|---|---|
| nested (tuned on 4/5 of the OOF rows, applied to 1/5) | +0.0024 | 5/6 |
| fixed 1.3 | +0.0017 | 5/6 |
| fixed 1.5 | +0.0022 | 5/6 |
| **fixed 2.0** | **+0.0038** | **6/6** |

Weights tuned on all rows of each run lie between 1.7 and 2.5.
**D16:** multiply the label-1 probability by 2.0 (`config.CLASS1_WEIGHT`, `stacking.decide`). The nested +0.0024 is the honest estimate of the gain, since 2.0 was chosen after seeing these runs.

**Submission v7** (`scripts/train.py`, defaults): pooled CV **0.7976** (argmax 0.7972; v6 0.7953). 44 test rows are predicted as label 1 (v6: 36), still below the 1.5% train share (≈ 58 rows). Differs from v6 on 82 test rows. The exported pipeline reproduces it exactly.

**Leaderboard:** `submission_v7` → public LB **0.80958**, +0.0065 over v6 and +0.0053 over v4, in line with the robust CV gain (+0.007). First submission whose CV and leaderboard gains agree in size.

### Exp15 – Context ViSoBERT and a logistic-regression blend (`experiments/exp15_visobert_context_blend.py`)
After v7 the notebook was run with ViSoBERT and `CONTEXT = True` (Kaggle; Colab needed `transformers<5` and `use_fast=False` for the ViSoBERT tokenizer). Alone it scores **0.7455** (comment-only ViSoBERT 0.7471): unlike PhoBERT, ViSoBERT does not gain from the product name. Its argmax still differs from PhoBERT-context on 7.4% of rows.
A screening run on cached v7 features also suggested a second level-2 learner: logistic regression on standardised inputs (C = 0.05, sqrt-balanced), mixed in as p = 0.8 p_LightGBM + 0.2 p_logreg. Share and C were fixed before the comparison. Other level-2 variants in the same screening did not help (3 fold seeds, label-1 weight 2.0): learning rate 0.015 × 1200 rounds 0.7972, 7 leaves 0.7948, class-weight power 0.75 0.7939, vs 0.7973.

| Stack (6 fold seeds, label-1 weight 2.0) | LightGBM | + logistic blend |
|---|---|---|
| v7 | 0.7983 | 0.7996 |
| v7 + visobert_ctx | 0.7969 | **0.8006** |
| visobert → visobert_ctx | 0.7979 | 0.8000 |

Gain over v7: blend alone +0.0013 (5/6 seeds ≥ 0); visobert_ctx alone −0.0014; both together **+0.0023 (6/6 seeds ≥ 0)**. The logistic regression is trained with balanced weights and lifts the minority classes, so it overlaps with the label-1 weight: on the same OOF, share 0.3–0.4 with weight 1.0–1.5 scores about the same (0.801). The pre-set (0.2, 2.0) is kept rather than picking the best cell after the fact.
**D17:** stack `phobert + phobert_ctx + visobert + visobert_ctx`, blend level 2 with 20% logistic regression (`config.LOGREG_SHARE`) → pooled CV **0.8014** → `submission_v8.csv`. 48 test rows predicted as label 1; 54 rows differ from v7. The gains are now ~0.002 per step, well below public-leaderboard noise (±0.01).

**Leaderboard:** `submission_v8` → public LB **0.80536**, 0.0042 below v7. A paired subsampling check on OOF predictions (random public subsets of 30–50% of the test rows, ~17–28 label-1 rows) gives the v8 − v7 difference a standard deviation of 0.007–0.010, so a drop of 0.004 or more happens in 10–16% of draws even though v8 is ahead on OOF; one public score alone has a standard deviation of 0.02–0.027. The 0.009 gap between v7 and the leaderboard top is inside that noise. **Decision:** keep v8 as the best-CV model, select both v7 and v8 for the final (private) evaluation, and stop choosing between models by public score.

**Further ensembling checked (same 6 fold seeds, level-2 OOF of the exp15 stacks):** averaging the probabilities of the three exp15 stacks 0.8015, majority vote of v7 / v8 / swap 0.8012, vs v8 alone 0.8011; a plain average of the 4 transformers without stacking 0.7762 (best single transformer 0.7828). Level 2 already combines the same ingredients, so averaging or voting its variants adds nothing (+0.0004); only new, different level-1 models can still help. **Decision:** no submission-level ensembling.

### Exp16 – PhoBERT-large reading the product name (`experiments/exp16_phobert_large_context.py`)
Notebook with PhoBERT-large and `CONTEXT = True` (Kaggle T4, 3 epochs, batch 16, lr 1e-5). Alone it scores **0.7748**: the product name helps PhoBERT-large too (comment-only 0.7625), but it stays below PhoBERT-base with context (0.7828) and agrees with it on 95% of rows.

| Stack (v8 recipe, 6 fold seeds) | CV mean | Gain over v8 |
|---|---|---|
| v8 | 0.8006 | – |
| v8 + phobertl_ctx | 0.8004 | −0.0001 ± 0.0019 (2/6 seeds > 0) |
| phobert_ctx → phobertl_ctx | 0.8003 | −0.0003 ± 0.0017 (3/6 seeds > 0) |

**D18:** keep v8 unchanged. The stack has reached a plateau at about 0.801 CV: the last three additions (visobert_ctx alone, averaging/voting, phobertl_ctx) each moved it by less than ±0.002.

### Error analysis of v8 and preset-phrase features
Level-2 OOF of v8 (fold seed 1), confusion matrix (rows = true label):

| | pred 0 | pred 1 | pred 2 | pred 3 |
|---|---|---|---|---|
| **0** | 11,053 | 47 | 418 | 177 |
| **1** | 54 | 147 | 6 | 21 |
| **2** | 327 | 3 | 864 | 29 |
| **3** | 202 | 22 | 35 | 2,491 |

- **Label 1 vs 0 is partly label noise.** Many fake reviews are Shopee's preset phrases ("chất lượng sản phẩm tuyệt vời", "đóng gói sản phẩm rất đẹp và chắc chắn", …). Of the 134 train+dev comments containing "chất lượng sản phẩm tuyệt vời", 77 are labelled 0, 48 label 1 and 9 label 3; even comments made *only* of preset phrases are split 5 / 12 / 2. The same text gets different labels, so no model can get all of them right.
- **Label 2 vs 0 is a fuzzy boundary:** comments that talk about delivery, the shop or price but also say a word about the product ("shop giao nhanh, hàng chuẩn") fall on either side.
- **Preset-phrase features** (number of preset phrases, words left after removing them, their share, "only presets" flag) on top of v8, 6 fold seeds: 0.7999 vs 0.8006 (−0.0007). The k-NN block and TF-IDF already carry this signal.

**D19:** do not add the preset-phrase features. The remaining lever is the transformers themselves: the notebook gains a `SELF_TRAIN` option (self-training): each fold model labels the test rows, the rows it is ≥ 0.95 sure of are added to that fold's training data and the model is trained again. Pseudo-labels come only from the fold's own model, so the validation fold stays unseen and the OOF scores stay honest.

### Exp17 – Self-training PhoBERT with product context (`experiments/exp17_self_training.py`)
Notebook with PhoBERT-base, `CONTEXT = True`, `SELF_TRAIN = True` (Colab T4, about 1 h 40 min): in every fold the model labels the test rows, those it is ≥ 0.95 sure of are added to the fold's training data and the model is trained again. Alone: **0.7821** vs 0.7828 without self-training; the two agree on 97% of rows. Self-training adds only rows the model already gets right, so it learns little that is new.

| Stack (v8 recipe, 6 fold seeds) | CV mean | Gain over v8 |
|---|---|---|
| v8 | 0.8006 | – |
| v8 + phobert_ctx_st | 0.8015 | +0.0009 ± 0.0016 (5/6 seeds > 0) |
| phobert_ctx → phobert_ctx_st | 0.7993 | −0.0013 ± 0.0021 (1/6 seeds > 0) |

Adding it acts like a second seed of PhoBERT-context: a gain below one standard deviation, the same size that D12 accepted and the leaderboard then contradicted (v5).
**D20:** keep v8. The notebook's `EPOCH_SNAPSHOTS` option (OOF/test probabilities after every epoch) is ready for the remaining question, whether PhoBERT-large is under-trained (5 epochs, lr 2e-5).

### Exp18 – PhoBERT reading the product description (`experiments/exp18_description_context.py`)
The ViSpamReviews v2 paper (arXiv 2405.13292) gets its best spam-type F1-macro (73.49 vs 71.56 for comment-only PhoBERT) by adding the product description, and finds the product name less useful. The notebook gained `CONTEXT_FIELD = "description"`: PhoBERT-base reads (comment, description) pairs, the description truncated to fit 256 tokens (Colab T4, 4 epochs, lr 2e-5, about 1.5 h; `vinai/phobert-base-v2` now needs a Hugging Face token).

Alone it is the **best single transformer so far: 0.7869** (label-1 F1 0.631), vs 0.7828 with the product name and 0.7722 comment-only; it agrees with PhoBERT-context on 96% of rows. OOF F1 after each epoch: 0.7419 → 0.7756 → 0.7823 → 0.7869, still rising at epoch 4, so more epochs may help this model.

| Stack (v8 recipe, 6 fold seeds) | CV mean | Gain over v8 |
|---|---|---|
| v8 | 0.8006 | – |
| v8 + phobert_desc | 0.8019 | +0.0013 ± 0.0031 (4/6 seeds > 0) |
| phobert_ctx → phobert_desc | 0.8002 | −0.0004 ± 0.0034 (3/6 seeds > 0) |

The better single model does not carry through the stack reliably: the level-1 models already see much of what the description adds. Full run (`--transformers phobert phobert_ctx visobert visobert_ctx phobert_desc`): pooled CV 0.8014 with the label-1 weight (argmax 0.8038; v8 0.8014) → `submission_v9.csv`, 47 test rows labelled 1, 49 rows differ from v8.
**D21:** v8 stays the main model and `config.STACK_TRANSFORMERS` is unchanged. v9 is not better on CV, but not worse either; since the final private score is taken from the selected submissions, it is a reasonable extra selection, not a replacement.

**Leaderboard:** `submission_v9` → public LB **0.80765** (v8 0.80536, v7 0.80958). Public scores of v7–v9 span 0.0042 while their CV is within 0.004 of each other: all three are the same model quality seen through public-split noise.

### D22 – v9 becomes the main model
D21 kept v8 because the +0.0013 gain was within noise. But v9 has the best robust CV of v7–v9 (0.8019 vs v8 0.8006 and v7 0.7983), is never clearly worse, and scored higher than v8 on the public LB (0.80765 vs 0.80536). The private score is best estimated by CV on 15.9k rows rather than by the public split (~2k rows), so v9 replaces v8: `config.STACK_TRANSFORMERS` now includes `phobert_desc`, and the exported pipeline (`deploy/`) is v9.

### Exp19 – Averaging each transformer over fine-tuning seeds (`experiments/exp19_seed_averaging.py`)
Fine-tuning a transformer depends on its random seed (classifier initialisation, batch order, dropout). The notebook gained a seed suffix: `SEED = 1` writes `bert_oof_<tag>_s1.npy`. All five stacked transformers were trained again with seed 1 on the same folds (Kaggle T4, otherwise unchanged), so the average of the two runs is still out-of-fold. `config.TRANSFORMER_SEEDS` lists the extra seeds that `load_transformer_probs` averages in.

Seed 1 alone is no better than seed 42, but the average beats both for every model; the two runs agree on 96–97% of rows, so their errors partly cancel:

| Transformer | seed 42 | seed 1 | average |
|---|---|---|---|
| phobert | 0.7722 | 0.7703 | 0.7777 |
| phobert_ctx | 0.7828 | 0.7821 | 0.7858 |
| visobert | 0.7471 | 0.7496 | 0.7503 |
| visobert_ctx | 0.7455 | 0.7419 | 0.7500 |
| phobert_desc | 0.7869 | 0.7874 | 0.7942 |

| Stack (v9 recipe, 6 fold seeds) | CV mean | Gain over v9 |
|---|---|---|
| v9 (seed 42 only) | 0.8006 | – |
| **every transformer averaged** | **0.8061** | **+0.0055 ± 0.0021 (6/6 seeds > 0)** |
| only visobert averaged | 0.8044 | +0.0038 ± 0.0009 (6/6) |
| only phobert_desc averaged | 0.8037 | +0.0031 ± 0.0021 (6/6) |
| only visobert_ctx averaged | 0.8020 | +0.0014 ± 0.0006 (6/6) |
| only phobert averaged | 0.8019 | +0.0013 ± 0.0018 (4/6) |
| only phobert_ctx averaged | 0.8015 | +0.0009 ± 0.0015 (5/6) |

This is the largest gain since v7. The v9 baseline is 0.8006 here, not the 0.8019 of exp18, because this machine's TF-IDF level-1 scores differ slightly (Known weaknesses); both stacks share the same level-1 scores, so the comparison is fair.

**Exp19b – label-1 weight (`experiments/exp19b_class1_weight.py`).** The full run on the canonical split (fold seed 42) gave 0.8060 with argmax but 0.8010 with the label-1 weight 2.0 (v9: 0.8038 / 0.8014), so the weight was checked again over 7 fold seeds (42 and 1–6):

| Label-1 weight | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 |
|---|---|---|---|---|---|
| v9 | 0.8012 | 0.8027 | 0.8007 | 0.7986 | 0.7971 |
| v10 | 0.8057 | **0.8072** | 0.8056 | 0.8035 | 0.8011 |

v10 is ahead of v9 at every weight, and at 2.0 in all 7 fold seeds (+0.0049). Weight 1.5 is slightly better than 2.0 for both stacks (+0.0016 for v10, 6/7 fold seeds), but it is picked on the same CV it is scored on, and the difference is the size of one or two label-1 rows on the leaderboard.

**D23:** set `config.TRANSFORMER_SEEDS` to seed 1 for every stacked transformer → **v10**. Pooled CV 0.8010 with the label-1 weight (argmax 0.8060) → `submission_v10.csv`, 49 test rows labelled 1, 53 rows differ from v9. The label-1 weight stays 2.0 (D16): changing it would be a second decision on the same evidence. `scripts/train.py --single-seed` and `scripts/export_pipeline.py --single-seed` still give v9. Deploying v10 needs the seed-1 models too: the notebook with `MODE = "deploy"`, `SEED = 1` writes `<tag>_s1_full.zip`, and `predict.py` averages a tag given twice.

**Leaderboard:** `submission_v10` → **0.81312**, +0.0055 over v9 (0.80765) and +0.0035 over v7 (0.80958), the best so far. The gain over v9 matches the robust CV gain (+0.0049–0.0055); it is the first step since v7 whose CV and leaderboard gains agree in size.

## Current architecture (v10)
```
comment ─┬─ TF-IDF word 1-2 + char_wb 2-5 ─┬─ LogisticRegression (balanced) ─┐
         │                                  └─ LinearSVC (balanced)         ─┤
         ├─ TF-IDF char 1-6 ─────────────── LinearSVC (balanced)           ─┤
         ├─ pyvi tokens ─┬─ TF-IDF 1-3 ──── LinearSVC (balanced)           ─┤ 5-fold OOF scores
         │               └─ binary 1-3 ──── NB-LR (one-vs-rest)            ─┤ (40 columns)
         ├─ ViSoBERT (fine-tuned, Kaggle) ─────────────────────────────────┤
         ├─ PhoBERT-base (fine-tuned, Kaggle) ─────────────────────────────┤
         ├─ PhoBERT-base on (comment, product name) (Colab) ───────────────┤
         ├─ ViSoBERT on (comment, product name) (Kaggle) ──────────────────┤
         ├─ PhoBERT-base on (comment, product description) (Colab) ────────┤
         └─ char_wb 2-5 TF-IDF ── labels of nearest comments (k-NN, 13) ───┘
                                                                            ├─► 0.8 LightGBM × 5 seeds + 0.2 LogReg ─► label-1 prob × 2 ─► argmax
hand-crafted features (33 meta + 5 padding = 38 columns) ──────────────────┘    (sqrt-balanced, 600 rounds)
```
Each of the five transformers is the average of two fine-tuning runs with seeds 42 and 1 (D23).

## Known weaknesses
- Label 2 ("only rates the shop / delivery") is the hardest class: it is easily confused with label 0 because genuine reviews also mention delivery.
- Label 1 has only 228 training rows.
- LightGBM multi-threading makes the printed level-2 CV vary in the fourth decimal between runs; predictions are unaffected in practice (`tests/test_reproduce.py`).
- Submissions are byte-identical only on the machine that made them. On another machine (Windows, Python 3.12 or 3.13, same pinned packages and data) the TF-IDF level-1 scores differ slightly (wc_lr 0.7212 vs 0.7210, vi_nblr 0.6672 vs 0.6674), and the v8 and v9 recipes flip 18 and 17 of 3,974 test labels; CV stays at 0.801.

## Reproduce
```
pip install -r requirements.txt
# put ds102_train.csv, ds102_dev.csv, ds102_test.csv in ./data
python scripts/train.py submissions/submission_v10.csv     # ~6 min on 2 CPUs with cached level-1 scores
python -m pytest                                           # unit + reproduction tests
```
