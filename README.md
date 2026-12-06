# DS102 – Phát hiện bình luận spam (Học máy thống kê)

Phân loại bình luận sản phẩm tiếng Việt thành 4 nhãn: **0** không spam · **1** review giả · **2** chỉ đánh giá shop/thương hiệu · **3** không phải review. Độ đo: **F1-macro**.

## Kết quả
| Bản nộp | Mô hình | CV (train+dev) | Public LB |
|---|---|---|---|
| v1 | Stacking 5 mô hình TF-IDF + meta → LightGBM | 0.757 | – |
| v2 | + đặc trưng chuỗi đệm | 0.761 | 0.76805 |
| v3 | + ViSoBERT | 0.776 | 0.77778 |
| v4 | + PhoBERT-base | 0.788 | **0.80432** |

Nhật ký đầy đủ từng thí nghiệm và lý do chọn/bỏ (D0–D11): [`EXPERIMENTS.md`](EXPERIMENTS.md).

## Kiến trúc
- **Tầng 1:** TF-IDF word+char (LR, LinearSVC), char 1–6 (LinearSVC), tách từ pyvi (LinearSVC, NB-LR); ViSoBERT và PhoBERT fine-tune 5-fold trên Kaggle GPU. Tất cả cho xác suất out-of-fold.
- **Đặc trưng meta (37):** chép mô tả sản phẩm, bình luận trùng lặp, num_sold/num_review, độ dài, emoji, chuỗi ký tự đệm, ngành hàng…
- **Tầng 2:** LightGBM (trọng số lớp √(n_max/n_c), 600 vòng, trung bình 5 seed).

## Cấu trúc repo
| Đường dẫn | Nội dung |
|---|---|
| `common.py`, `feats.py`, `feats2.py`, `l1zoo.py` | Đọc dữ liệu, đặc trưng, mô hình tầng 1 |
| `exp1_*.py` … `exp7_*.py` | Các thí nghiệm theo thứ tự thời gian (log trong `logs/`) |
| `train.py` | Huấn luyện stacking trên train+dev, sinh file nộp |
| `make_nb_kaggle.py`, `notebooks/` | Notebook fine-tune transformer trên Kaggle (cv / deploy) |
| `bert_oof_*.npy`, `bert_test_*.npy`, `folds.npy` | Xác suất transformer và cách chia fold dùng chung |
| `deploy/` | Pipeline đã lưu + `predict.py` để triển khai, không cần train lại |
| `submissions/` | Các file đã nộp |

## Chạy lại
```
pip install -r requirements.txt
# đặt ds102_train.csv, ds102_dev.csv, ds102_test.csv vào ./data (hoặc DS102_DATA=/đường/dẫn)
python train.py submissions/submission_v4.csv     # ~5 phút CPU, tự dùng các bert_oof_*.npy có sẵn
python deploy/predict.py data/ds102_test.csv pred.csv --lite
```
