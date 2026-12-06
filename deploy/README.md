# DS102 – Triển khai mô hình phát hiện bình luận spam

Mô hình đã huấn luyện xong và lưu sẵn, **không cần train lại**.

## Nội dung
| File | Vai trò |
|---|---|
| `ds102_pipeline.joblib` | 5 mô hình TF-IDF tầng 1 + LightGBM tầng 2 (bản `full` và `lite`) + thống kê đặc trưng meta. Đã fit trên train+dev. |
| `predict.py` | Script/lớp `SpamPredictor` để dự đoán |
| `../common.py`, `../feats.py`, `../feats2.py`, `../l1zoo.py` | Hàm tiền xử lý và đặc trưng dùng chung với code huấn luyện. `predict.py` tự import từ thư mục gốc repo. |
| `<TAG>_full.zip` (tải từ Kaggle) | Model transformer đã fine-tune, dạng fp16. Chỉ cần cho bản `full`. |

## Cài đặt
```
pip install -r requirements.txt
pip install torch transformers sentencepiece      # chỉ cần cho bản full
```

## Hai chế độ
| Chế độ | Cần | F1-macro (CV) | Leaderboard |
|---|---|---|---|
| `--lite` | CPU, không cần transformer | 0.761 | 0.768 |
| full | thêm `phobert_full.zip` + `visobert_full.zip` (GPU nhanh hơn, CPU vẫn chạy) | 0.788 | 0.804 |

```
python deploy/predict.py input.csv output.csv --lite
python deploy/predict.py input.csv output.csv --bert phobert=phobert_full.zip --bert visobert=visobert_full.zip
```
`input.csv` cần cột `comment`. Nên có thêm `rating, category, product_name, description, num_sold, num_review` (thiếu thì điền mặc định, độ chính xác có thể giảm nhẹ).

Dùng trong code (ví dụ API):
```python
from predict import SpamPredictor
p = SpamPredictor("ds102_pipeline.joblib", {"phobert": "phobert_full.zip", "visobert": "visobert_full.zip"})
labels = p.predict_df(df)          # 0 No-spam, 1 Fake review, 2 Review on brand only, 3 Non-review
```

## Lấy model transformer
Mở notebook `ds102_transformer_kaggle.ipynb`, đặt `MODE = "deploy"`, chọn mô hình ở ô cấu hình, rồi chạy Save & Run All. Tab Output sẽ có `<TAG>_full.zip`. Mỗi mô hình train một lần trên toàn bộ dữ liệu: ViSoBERT và PhoBERT-base mất khoảng 10 phút, PhoBERT-large khoảng 35 phút trên T4.

## Đã kiểm tra
- Chạy `predict.py` trên tập test với xác suất transformer có sẵn: khớp 100% với `submission_v4.csv`.
- Chạy `--lite`: khớp 100% với `submission_v2.csv`.
- Nhánh nạp thư mục hoặc zip model HuggingFace chưa chạy thử trong môi trường xây dựng, vì không có truy cập HuggingFace. Code dùng `save_pretrained`/`from_pretrained` tiêu chuẩn.
