"""Generate notebooks/ds102_transformer_kaggle.ipynb, which fine-tunes one Vietnamese transformer on Kaggle.

MODE = "cv"     -> 5-fold out-of-fold probabilities for stacking: bert_oof_<tag>.npy, bert_test_<tag>.npy
MODE = "deploy" -> one model trained on all train+dev rows, saved as <tag>_full.zip for deploy/predict.py

Usage:
    python scripts/build_kaggle_notebook.py
"""
import json
from pathlib import Path

OUTPUT = Path(__file__).resolve().parents[1] / "notebooks" / "ds102_transformer_kaggle.ipynb"
cells = []


def markdown(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text})


markdown("""# DS102 – Fine-tune a Vietnamese transformer for stacking (Kaggle)

**Before running (right panel → Settings / Session options):**
1. **Accelerator → GPU T4 x2** (P100 also works; T4 is faster in fp16).
2. **Internet → On** to download the model from Hugging Face (needs a phone-verified Kaggle account).
3. **Add Input / Upload** a dataset with `ds102_train.csv`, `ds102_dev.csv`, `ds102_test.csv` and
   `artifacts/folds.npy` from this repository. Files are found anywhere under `/kaggle/input`.
4. **Save Version → Save & Run All (Commit)** to run in the background, then download the outputs
   from the version's **Output** tab.

`MODE = "cv"` writes `bert_oof_<TAG>.npy` (15,896 × 4) and `bert_test_<TAG>.npy` (3,974 × 4). Put them in
`artifacts/transformers/` and run `python scripts/train.py submissions/submission_vX.csv`.

`CONTEXT = True` also feeds product information as a second segment: the product name (tag suffix `_ctx`) or,
with `CONTEXT_FIELD = "description"`, the start of the product description (tag suffix `_desc`; the ViSpamReviews v2
paper reports its best spam-type result with comment + description).

`SELF_TRAIN = True` (self-training, tag gets a `_st` suffix): each fold model labels the test rows, the rows it is
at least `ST_THRESHOLD` sure of are added to that fold's training data, and the fold model is trained again.
The pseudo-labels come only from the fold's own model, so the validation fold stays unseen. About 2.3× the time.

`SEED` other than 42 (tag suffix `_s<SEED>`) trains the same model with another random seed. Fine-tuning varies with
the seed, so `config.TRANSFORMER_SEEDS` averages these runs with the seed-42 one in the stack.

`EPOCH_SNAPSHOTS = True` (cv only) also saves the OOF/test probabilities after every epoch as
`bert_oof_<TAG>_e<n>.npy` / `bert_test_<TAG>_e<n>.npy`, so one long run shows how many epochs are enough.

`MODE = "deploy"` trains once on all train+dev rows and writes `<TAG>_full.zip` for
`deploy/predict.py --bert TAG=<TAG>_full.zip`; about 4× cheaper than 5-fold.

Approximate time on a T4: ViSoBERT / PhoBERT-base ~35 min (cv), PhoBERT-large ~1.5–2 h (cv).""")

code("""!pip -q install "transformers>=4.40" pyvi sentencepiece""")

code("""# ===== CONFIGURATION =====
MODEL, TAG, SEGMENT, MAXLEN, LR = "uitnlp/visobert", "visobert", False, 256, 3e-5        # social-media Vietnamese
# MODEL, TAG, SEGMENT, MAXLEN, LR = "vinai/phobert-base-v2", "phobert", True, 256, 2e-5  # needs pyvi word segmentation
# MODEL, TAG, SEGMENT, MAXLEN, LR = "vinai/phobert-large", "phobertl", True, 256, 1e-5   # large: use EPOCHS 3, BS 16
EPOCHS, BS, SEED = 4, 32, 42
MODE = "cv"                 # "cv": 5-fold OOF for stacking | "deploy": one full-data model for deployment
CONTEXT = False             # True: feed "comment </s> product info" so the model can judge relevance to the product
CONTEXT_FIELD = "product_name"   # second segment: "product_name" or "description" (truncated to fit MAXLEN)
if CONTEXT:
    TAG += "_ctx" if CONTEXT_FIELD == "product_name" else "_desc"
SELF_TRAIN = False           # True: retrain each model with its own confident test predictions added
ST_THRESHOLD = 0.95          # minimum predicted probability for a test row to be used as a pseudo-label
if SELF_TRAIN:
    TAG += "_st"
if SEED != 42:               # another fine-tuning seed of the same model, averaged with it in the stack
    TAG += f"_s{SEED}"
EPOCH_SNAPSHOTS = False     # cv only: also save OOF/test probabilities after every epoch (to choose EPOCHS)
assert not (EPOCH_SNAPSHOTS and SELF_TRAIN), "use EPOCH_SNAPSHOTS without SELF_TRAIN"
SAVE_FOLD_MODELS = False    # cv only: also save the 5 fold models (large, rarely needed)

import glob
import os


def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True)) + glob.glob(name)
    assert hits, f"{name} not found: add it with Add Input / Upload"
    print(name, "->", hits[0])
    return hits[0]


TRAIN, DEV, TEST, FOLDS = find("ds102_train.csv"), find("ds102_dev.csv"), find("ds102_test.csv"), find("folds.npy")

# Gated models (e.g. vinai/phobert-*) need a Hugging Face token. Colab reads the HF_TOKEN secret by itself;
# on Kaggle add it under Add-ons -> Secrets with the name HF_TOKEN.
try:
    from kaggle_secrets import UserSecretsClient
    os.environ.setdefault("HF_TOKEN", UserSecretsClient().get_secret("HF_TOKEN"))
except Exception:
    pass
if os.path.isdir("/kaggle/working"):
    os.chdir("/kaggle/working")""")

code("""import random
import re
import time
import unicodedata

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()   # silence the per-batch 'overflowing tokens' warning of sentence pairs

device = torch.device("cuda")
assert torch.cuda.is_available(), "Enable a GPU: Settings -> Accelerator"
print(torch.cuda.get_device_name(0))

train_df, dev_df, test_df = pd.read_csv(TRAIN), pd.read_csv(DEV), pd.read_csv(TEST)
pool = pd.concat([train_df, dev_df], ignore_index=True)   # same row order as scripts/train.py: train, then dev
y = pool.spam_label.values
fold = np.load(FOLDS)
assert len(fold) == len(pool) == 15896 and len(test_df) == 3974, (len(fold), len(pool), len(test_df))
assert np.bincount(y).tolist() == [11695, 228, 1223, 2750], "data differs from the original: folds would not match"


def prepare(text):
    text = re.sub(r"\\s+", " ", unicodedata.normalize("NFC", str(text))).strip()
    if SEGMENT:
        from pyvi import ViTokenizer
        text = ViTokenizer.tokenize(text)
    return text


if CONTEXT:   # sentence pair: the tokenizer inserts the separator between comment and product info
    X_pool = [(prepare(c), prepare(str(p)[:2000])) for c, p in zip(pool.comment, pool[CONTEXT_FIELD].fillna(""))]
    X_test = [(prepare(c), prepare(str(p)[:2000])) for c, p in zip(test_df.comment, test_df[CONTEXT_FIELD].fillna(""))]
else:
    X_pool = [prepare(t) for t in pool.comment]
    X_test = [prepare(t) for t in test_df.comment]
tokenizer = AutoTokenizer.from_pretrained(MODEL)
counts = np.bincount(y)
class_weights = torch.tensor((counts.max() / counts) ** 0.5, dtype=torch.float, device=device)  # as in level 2
print(len(X_pool), len(X_test), counts)""")

code("""class IndexDataset(Dataset):
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return i


def collate(texts, labels=None):
    def batch(indices):
        batch_texts = [texts[i] for i in indices]
        if CONTEXT:
            enc = tokenizer([c for c, _ in batch_texts], [p for _, p in batch_texts], truncation="longest_first",
                            max_length=MAXLEN, padding=True, return_tensors="pt")
        else:
            enc = tokenizer(batch_texts, truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
        if labels is not None:
            enc["labels"] = torch.tensor(labels[indices])
        return enc
    return batch


@torch.no_grad()
def predict(model, texts):
    model.eval()
    order = np.argsort([len(str(t)) for t in texts])   # length-sorted batches are faster
    loader = DataLoader(IndexDataset(len(texts)), batch_size=128, collate_fn=collate(texts), sampler=list(order))
    out = []
    for enc in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(**{k: v.to(device) for k, v in enc.items()}).logits
        out.append(torch.softmax(logits.float(), -1).cpu().numpy())
    probs = np.zeros((len(texts), 4))
    probs[order] = np.concatenate(out)
    return probs


def train_model(texts, labels, on_epoch=None):
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=4).to(device)
    loader = DataLoader(IndexDataset(len(texts)), batch_size=BS, shuffle=True, collate_fn=collate(texts, labels))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * len(loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * steps), steps)
    scaler = torch.cuda.amp.GradScaler()
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
    for epoch in range(EPOCHS):
        model.train()
        start, total = time.time(), 0.0
        for enc in loader:
            enc = {k: v.to(device) for k, v in enc.items()}
            target = enc.pop("labels")
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(model(**enc).logits.float(), target)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item()
        print(f"  epoch {epoch + 1}: loss={total / len(loader):.4f} ({time.time() - start:.0f}s)")
        if on_epoch is not None:
            on_epoch(epoch, model)   # predict() switches to eval mode; the next epoch switches back
    return model


def self_train(model, texts, labels):
    # add the test rows the model is confident about (with its predicted labels) and train a new model
    probs = predict(model, X_test)
    keep = np.where(probs.max(1) >= ST_THRESHOLD)[0]
    pseudo = probs[keep].argmax(1)
    print(f"  self-training: +{len(keep)} test rows, pseudo-label counts {np.bincount(pseudo, minlength=4)}")
    del model
    torch.cuda.empty_cache()
    return train_model(texts + [X_test[i] for i in keep], np.concatenate([labels, pseudo]))""")

code("""import shutil


def save_model(model, name):
    model.half().save_pretrained(name)                 # fp16 halves the size
    tokenizer.save_pretrained(name)
    shutil.make_archive(name, "zip", ".", name)        # a single zip is easy to download from the Output tab
    shutil.rmtree(name)
    print("saved", name + ".zip", f"{os.path.getsize(name + '.zip') / 1e6:.0f} MB")


if MODE == "cv":
    oof = np.zeros((len(X_pool), 4))
    test_probs = np.zeros((len(X_test), 4))
    oof_epochs = np.zeros((EPOCHS, len(X_pool), 4))
    test_epochs = np.zeros((EPOCHS, len(X_test), 4))
    for k in range(5):
        fit_idx, val_idx = np.where(fold != k)[0], np.where(fold == k)[0]
        print(f"fold {k}: train {len(fit_idx)} / val {len(val_idx)}")
        # fixed number of epochs; never select on the validation fold (keeps OOF honest)
        fit_texts, val_texts = [X_pool[i] for i in fit_idx], [X_pool[i] for i in val_idx]

        def snapshot(epoch, model, val_idx=val_idx, val_texts=val_texts):
            oof_epochs[epoch, val_idx] = predict(model, val_texts)
            test_epochs[epoch] += predict(model, X_test) / 5
            score = f1_score(y[val_idx], oof_epochs[epoch, val_idx].argmax(1), average="macro")
            print(f"    after epoch {epoch + 1}: fold F1-macro {score:.4f}")

        model = train_model(fit_texts, y[fit_idx], snapshot if EPOCH_SNAPSHOTS else None)
        if SELF_TRAIN:
            model = self_train(model, fit_texts, y[fit_idx])
        oof[val_idx] = predict(model, [X_pool[i] for i in val_idx])
        test_probs += predict(model, X_test) / 5
        print(f"  fold F1-macro = {f1_score(y[val_idx], oof[val_idx].argmax(1), average='macro'):.4f}")
        if SAVE_FOLD_MODELS:
            save_model(model, f"{TAG}_fold{k}")
        del model
        torch.cuda.empty_cache()
    print(f"OOF F1-macro {TAG}: {f1_score(y, oof.argmax(1), average='macro'):.4f}",
          f1_score(y, oof.argmax(1), average=None).round(3))
    np.save(f"bert_oof_{TAG}.npy", oof)
    np.save(f"bert_test_{TAG}.npy", test_probs)
    if EPOCH_SNAPSHOTS:
        for e in range(EPOCHS):
            print(f"after epoch {e + 1}: OOF F1-macro {f1_score(y, oof_epochs[e].argmax(1), average='macro'):.4f}")
            np.save(f"bert_oof_{TAG}_e{e + 1}.npy", oof_epochs[e])
            np.save(f"bert_test_{TAG}_e{e + 1}.npy", test_epochs[e])
else:
    print(f"deploy: training on all {len(X_pool)} rows")
    model = train_model(X_pool, y)
    if SELF_TRAIN:
        model = self_train(model, X_pool, y)
    np.save(f"bert_test_{TAG}_full.npy", predict(model, X_test))   # sanity check for the saved model
    save_model(model, f"{TAG}_full")""")

code("""print(sorted(os.listdir(".")))   # outputs are in /kaggle/working -> Output tab""")

notebook = {"cells": cells, "metadata": {"accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"}},
            "nbformat": 4, "nbformat_minor": 0}
OUTPUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUTPUT)
