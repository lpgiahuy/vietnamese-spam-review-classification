"""Tạo notebook Colab fine-tune transformer 5-fold -> bert_oof_<tag>.npy, bert_test_<tag>.npy"""
import json

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})

md("""# DS102 – Fine-tune transformer tiếng Việt (5-fold OOF) cho stacking · bản Kaggle

**Trước khi chạy (panel phải → Settings / Session options):**
1. **Accelerator → GPU T4 x2** (hoặc GPU P100).
2. **Internet → On**: cần để tải mô hình từ HuggingFace. Tài khoản Kaggle phải xác minh số điện thoại mới bật được.
3. **Upload `folds.npy`** vào dataset `spam-dataset` (hoặc một dataset riêng). Notebook tự tìm file trong `/kaggle/input`.
4. Bấm **Save Version → Save & Run All (Commit)** để chạy nền; đóng trình duyệt vẫn chạy. Xong, tải 2 file `.npy` ở tab **Output** của version đó.

Notebook tạo `bert_oof_<TAG>.npy` (15,896 × 4, xác suất OOF trên train+dev) và `bert_test_<TAG>.npy` (3,974 × 4).
Đặt 2 file này cạnh `train.py` rồi chạy `python train.py submission_vX.csv`: script tự thêm chúng vào tầng 2.

**Triển khai:** đặt `MODE = \"deploy\"` để train 1 model trên toàn bộ dữ liệu và lưu `<TAG>_full.zip` (dùng với `deploy/predict.py --bert TAG=<TAG>_full.zip`). Nhanh hơn chạy 5 fold khoảng 4 lần.

Chạy lần lượt cả hai mô hình (đổi `MODEL`/`TAG` ở ô cấu hình), mỗi mô hình ~25–35 phút trên T4.""")

code("""!pip -q install "transformers>=4.40" pyvi sentencepiece""")

code("""# ===== CẤU HÌNH =====
MODEL, TAG, SEGMENT, MAXLEN, LR = "uitnlp/visobert", "visobert", False, 256, 3e-5     # mô hình 1 (khuyến nghị: tiếng Việt mạng xã hội)
# MODEL, TAG, SEGMENT, MAXLEN, LR = "vinai/phobert-base-v2", "phobert", True, 256, 2e-5  # mô hình 2 (cần tách từ)
# MODEL, TAG, SEGMENT, MAXLEN, LR = "vinai/phobert-large", "phobertl", True, 256, 1e-5   # mô hình 3 (large: dùng EPOCHS 3, BS 16)
EPOCHS, BS, SEED = 4, 32, 42
# MODE = "cv":     5-fold -> bert_oof_<TAG>.npy + bert_test_<TAG>.npy (để stacking / nộp bài)
# MODE = "deploy": train 1 lần trên TOÀN BỘ train+dev (cùng EPOCHS, LR) -> lưu model fp16 vào <TAG>_full.zip để triển khai
MODE = "cv"
SAVE_FOLD_MODELS = False   # cv: True = lưu thêm cả 5 model fold (tốn dung lượng, thường không cần)
import glob, os
def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True)) + glob.glob(name)
    assert hits, f"Không tìm thấy {name}: thêm qua Add Input / Upload"
    print(name, "->", hits[0]); return hits[0]
TRAIN, DEV, TEST, FOLDS = find("ds102_train.csv"), find("ds102_dev.csv"), find("ds102_test.csv"), find("folds.npy")
if os.path.isdir("/kaggle/working"): os.chdir("/kaggle/working")""")

code("""import numpy as np, pandas as pd, torch, unicodedata, re, random, time
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score
dev_ = torch.device("cuda"); assert torch.cuda.is_available(), "Bật GPU: Settings → Accelerator"
print(torch.cuda.get_device_name(0))

tr, dv, te = pd.read_csv(TRAIN), pd.read_csv(DEV), pd.read_csv(TEST)
pool = pd.concat([tr, dv], ignore_index=True)          # THỨ TỰ PHẢI GIỐNG train.py: train rồi dev
y = pool.spam_label.values; fold = np.load(FOLDS)
assert len(fold) == len(pool) == 15896 and len(te) == 3974, (len(fold), len(pool), len(te))
assert np.bincount(y).tolist() == [11695, 228, 1223, 2750], "Dữ liệu khác bản gốc: fold sẽ không khớp"

def prep(s):
    s = unicodedata.normalize("NFC", str(s)); s = re.sub(r"\\s+", " ", s).strip()
    if SEGMENT:
        from pyvi import ViTokenizer; s = ViTokenizer.tokenize(s)
    return s
Xp, Xt = [prep(s) for s in pool.comment], [prep(s) for s in te.comment]
tok = AutoTokenizer.from_pretrained(MODEL)
cnt = np.bincount(y); cw = torch.tensor((cnt.max() / cnt) ** 0.5, dtype=torch.float, device=dev_)   # như tầng 2
print(len(Xp), len(Xt), cnt)""")

code("""class DS(Dataset):
    def __init__(s, X, y=None): s.X, s.y = X, y
    def __len__(s): return len(s.X)
    def __getitem__(s, i): return i
def collate(X, y):
    def f(idx):
        b = tok([X[i] for i in idx], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
        if y is not None: b["labels"] = torch.tensor(y[idx])
        return b
    return f

@torch.no_grad()
def predict(model, X):
    model.eval(); out = []
    order = np.argsort([len(x) for x in X])                  # sắp theo độ dài cho nhanh
    dl = DataLoader(DS(X), batch_size=128, collate_fn=collate(X, None), sampler=list(order))
    for b in dl:
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(torch.softmax(model(**{k: v.to(dev_) for k, v in b.items()}).logits.float(), -1).cpu().numpy())
    p = np.zeros((len(X), 4)); p[order] = np.concatenate(out); return p

def train_fold(Xa, ya):
    torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=4).to(dev_)
    dl = DataLoader(DS(Xa, ya), batch_size=BS, shuffle=True, collate_fn=collate(Xa, ya))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * len(dl); sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.cuda.amp.GradScaler(); lossf = torch.nn.CrossEntropyLoss(weight=cw)
    for ep in range(EPOCHS):
        model.train(); t = time.time(); tot = 0
        for b in dl:
            b = {k: v.to(dev_) for k, v in b.items()}; lab = b.pop("labels")
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(model(**b).logits.float(), lab)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step(); tot += loss.item()
        print(f"  epoch {ep+1}: loss={tot/len(dl):.4f} ({time.time()-t:.0f}s)")
    return model""")

code("""import shutil
def save_model(m, name):
    m.half().save_pretrained(name); tok.save_pretrained(name)          # fp16: nhẹ bằng 1/2
    shutil.make_archive(name, "zip", ".", name); shutil.rmtree(name)   # 1 file zip -> dễ tải ở tab Output
    print("saved", name + ".zip", f"{os.path.getsize(name + '.zip')/1e6:.0f} MB")

if MODE == "cv":
    oof = np.zeros((len(Xp), 4)); ptest = np.zeros((len(Xt), 4))
    for k in range(5):
        ti, vi = np.where(fold != k)[0], np.where(fold == k)[0]
        print(f"fold {k}: train {len(ti)} / val {len(vi)}")
        m = train_fold([Xp[i] for i in ti], y[ti])                 # số epoch cố định, KHÔNG chọn theo fold val (tránh OOF lạc quan)
        oof[vi] = predict(m, [Xp[i] for i in vi]); ptest += predict(m, Xt) / 5
        print(f"  fold F1-macro = {f1_score(y[vi], oof[vi].argmax(1), average='macro'):.4f}")
        if SAVE_FOLD_MODELS: save_model(m, f"{TAG}_fold{k}")
        del m; torch.cuda.empty_cache()
    print(f"OOF F1-macro {TAG}: {f1_score(y, oof.argmax(1), average='macro'):.4f}", f1_score(y, oof.argmax(1), average=None).round(3))
    np.save(f"bert_oof_{TAG}.npy", oof); np.save(f"bert_test_{TAG}.npy", ptest)
else:  # deploy
    print(f"deploy: train trên toàn bộ {len(Xp)} mẫu")
    m = train_fold(Xp, y)
    np.save(f"bert_test_{TAG}_full.npy", predict(m, Xt))           # để kiểm tra model đã lưu cho kết quả hợp lý
    save_model(m, f"{TAG}_full")""")

code("""print(sorted(os.listdir(".")))   # 2 file .npy nằm ở /kaggle/working -> tab Output""")


nb = {"cells": cells, "metadata": {"accelerator": "GPU",
      "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open("notebooks/ds102_transformer_kaggle.ipynb", "w"), ensure_ascii=False, indent=1)
print("ok")
