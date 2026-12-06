# DS102 – Phân loại bình luận spam: Nhật ký thí nghiệm & quyết định

**Kết quả mới nhất (v4):** F1-macro **0.7875** (5-fold CV trên train+dev) · **public LB 0.80432**. File nộp: `submissions/submission_v4.csv`.
Các mốc trước: v1 0.757 CV · v2 0.761 CV / 0.768 LB · v3 0.776 CV / 0.778 LB.

## Dữ liệu & ràng buộc
- Train 14,306 · Dev 1,590 · Test 3,974. Mất cân bằng mạnh: nhãn 0 = 73.5%, **nhãn 1 = 1.5% (211 mẫu)**, nhãn 2 = 7.7%, nhãn 3 = 17.3%.
- Cột: `comment`, `rating`, `category`, `product_name`, `description`, `num_sold`, `num_review`.
- Môi trường: 2 CPU, không GPU, không truy cập HuggingFace → **không fine-tune PhoBERT được**; dùng ML cổ điển.

## Giao thức đánh giá (quyết định D0)
- **Chỉ số chính: 5-fold stratified CV trên train** (211 mẫu nhãn 1). **Dev chỉ dùng tham khảo**: dev chỉ có 17 mẫu nhãn 1, sai 1 mẫu ≈ ±0.008 F1-macro; exp4 cho thấy chạy lại cùng cấu hình dev dao động ±0.02.
- Mọi siêu tham số / hệ số chỉ học từ train → dev là đánh giá trung thực.

## Các lần thử

### Exp1 – Baseline chỉ dùng văn bản (`exp1_baselines.py`)
Tiền xử lý: NFC, lowercase, URL→URL, số→NUM, cắt ký tự lặp >3.

| Đặc trưng | Mô hình | CV | Dev |
|---|---|---|---|
| word 1-2 | ComplementNB | 0.548 | 0.516 |
| word 1-2 | SVM balanced | 0.681 | 0.642 |
| char_wb 2-5 | SVM balanced | 0.706 | 0.645 |
| word+char | LR | 0.707 | 0.638 |
| word+char | LR balanced | 0.717 | 0.664 |
| **word+char** | **SVM balanced** | **0.720** | **0.674** |

**Quyết định D1:** giữ TF-IDF word+char; `class_weight=balanced` luôn giúp; bỏ NB.

### Phân tích lỗi / EDA → ý tưởng đặc trưng
- ~10% review giả (nhãn 1) là **chép nguyên mô tả sản phẩm** (so với 0.06% ở nhãn 0).
- Bình luận trùng lặp (cùng câu xuất hiện nhiều lần trong train+dev+test) tập trung ở nhãn 1 và 3.
- `num_sold` trung vị: nhãn 0 ≈ 2.7k, nhãn 1 ≈ 24k, nhãn 3 ≈ 22k → tín hiệu nguồn/sàn mạnh.

### Exp2 – Stacking OOF + đặc trưng meta → LightGBM (`exp2_stack.py`, `feats.py`)
32 đặc trưng meta: rating, log num_sold/num_review, tỉ lệ review/sold, độ dài, tỉ lệ token/ký tự duy nhất, emoji, chữ hoa, số, dấu câu, URL, độ trùng từ với mô tả/tên sản phẩm, cờ "chép mô tả", số lần trùng lặp, one-hot category.

| Cấu hình | CV | Dev |
|---|---|---|
| Meta-only LGB | 0.563 | 0.520 |
| L1 (LR+SVM) + meta, LGB balanced, 400 vòng | 0.725 | 0.691 |
| L1 + meta, LGB balanced, 800 vòng | 0.739 | 0.710 |
| L1 + meta, LGB không cân bằng, 400 vòng | 0.740 | 0.704 |

Trọng số `balanced` đầy đủ đẩy recall nhãn 2 lên 0.76 nhưng precision chỉ 0.43.
**Quyết định D2:** dùng stacking (+~0.02 CV); cần giảm mức cân bằng lớp và tăng số vòng.

### Exp3 – Trọng số lớp & hệ số nhân xác suất (`exp3_tune.py`)
Trọng số lớp = (n_max/n_c)^power; tối ưu hệ số nhân xác suất từng lớp trên OOF.

| power | vòng | CV raw | Dev raw | CV +hệ số | Dev +hệ số |
|---|---|---|---|---|---|
| 0 | 600 | 0.740 | 0.654 | 0.754 | 0.697 |
| 0 | 1200 | 0.739 | 0.652 | 0.753 | 0.723 |
| **0.5** | **600** | **0.751** | **0.719** | 0.753 | 0.719 |
| 0.5 | 1200 | 0.748 | 0.713 | 0.753 | 0.703 |
| 1.0 | 600 | 0.737 | 0.733 | 0.755 | 0.710 |
| L2 = LR | – | 0.728 | 0.670 | 0.746 | 0.685 |

**Quyết định D3:** chọn power=0.5, 600 vòng, **không dùng hệ số nhân**. Lý do: cho CV raw cao nhất. Hệ số tối ưu lại gần 1 và không cải thiện dev ổn định, nên bỏ để tránh overfit. LGB hơn LR ở tầng 2.

### Exp4 – Mở rộng mô hình tầng 1 (`exp4_zoo.py`, `l1zoo.py`)

| L1 đơn | CV | Dev |
|---|---|---|
| wc_lr (word+char LR) | 0.717 | 0.664 |
| wc_svm | 0.720 | 0.674 |
| ch16_svm (char 1-6) | **0.723** | 0.666 |
| vi_svm (tách từ pyvi, 1-3 gram) | 0.680 | 0.640 |
| vi_nblr (NB-SVM, pyvi) | 0.664 | 0.618 |
| ctx_svm (comment + tên SP) | 0.686 | 0.672 |

| Stack (L1 + meta → LGB) | CV | Dev |
|---|---|---|
| wc_lr+wc_svm | 0.752 | 0.700* |
| + ch16_svm | 0.752 | 0.713 |
| + vi_svm | 0.751 | 0.714 |
| + vi_nblr | 0.752 | 0.706 |
| + ctx_svm | 0.749 | 0.677 |
| + ch16 + vi_svm + vi_nblr | 0.752 | 0.720 |
| tất cả 6 | 0.751 | 0.696 |

\* Cùng cấu hình nhưng ở exp3 cho dev 0.719, do LinearSVC không cố định seed. Điều này xác nhận nhiễu dev ≈ ±0.02.
**Quyết định D4:** loại `ctx_svm` (làm giảm cả CV và dev). Các khác biệt còn lại nhỏ hơn nhiễu → cần so sánh ổn định hơn (exp5).

### Exp5 – So sánh ổn định (`exp5_robust.py`)
Tầng 2 = trung bình 5 seed LGB; CV tầng 2 lặp với 3 cách chia fold.

| Cấu hình | CV (mean ± std) | Dev | F1 theo lớp (CV) 0/1/2/3 |
|---|---|---|---|
| A: wc_lr + wc_svm | 0.7549 ± 0.0011 | 0.7187 | 0.928 / 0.652 / 0.574 / 0.866 |
| **B: A + ch16_svm + vi_svm + vi_nblr** | **0.7571 ± 0.0008** | **0.7210** | 0.930 / 0.650 / 0.582 / 0.866 |

**Quyết định D5:** chọn B. B hơn A khoảng 2 độ lệch chuẩn trên CV, nhỉnh hơn trên dev, và có độ lệch nhỏ hơn. Việc lấy trung bình 5 seed cũng tự nâng CV của A từ 0.752 lên 0.755.

### Huấn luyện bản nộp (`train.py`)
**Quyết định D6:** huấn luyện lại toàn bộ pipeline trên **train+dev** (thêm 11% dữ liệu, nhãn 1 tăng từ 211 lên 228 mẫu).
- Pool-CV tầng 2: **0.7570** (khớp exp5).
- Phân phối dự đoán test: 0 = 72.2%, 1 = 1.0%, 2 = 9.0%, 3 = 17.8% (gần phân phối train).

### Exp6 – Target encoding theo sản phẩm + đặc trưng chuỗi đệm (`exp6_te.py`, `feats2.py`)
Hai phát hiện dẫn tới lần thử này:
- 99.3% sản phẩm trong test đã có trong train. Tỉ lệ spam của sản phẩm (leave-one-out) dự báo nhãn khá tốt: tỉ lệ 0 → 90% lớp 0, tỉ lệ > 60% → 49% lớp 0.
- Phân tích lỗi: nhiều bình luận lớp 3 là review thật nối thêm chuỗi đệm "Xxxxxxxx". Bước tiền xử lý cắt ký tự lặp nên làm mất tín hiệu này.

Đặc trưng chuỗi đệm gồm: độ dài chuỗi ký tự lặp dài nhất, tỉ lệ của nó trên độ dài câu, số chuỗi lặp ≥ 4, tỉ lệ từ lặp, cờ "đuôi đệm".
Target encoding: tỉ lệ 4 lớp theo `product_name` và theo `categories`, làm mượt (α = 5), tính OOF.
Sàng lọc với 1 cách chia fold và 3 seed LGB:

| Cấu hình | CV | Dev | F1 lớp 0/1/2/3 (CV) |
|---|---|---|---|
| B | 0.7562 | 0.718 | 0.929 / 0.656 / 0.574 / 0.866 |
| **B + đệm** | **0.7605** | 0.723 | 0.931 / 0.654 / 0.579 / 0.878 |
| B + TE | 0.7511 | 0.726 | 0.930 / 0.622 / 0.589 / 0.864 |
| B + TE + đệm | 0.7578 | 0.731 | 0.933 / 0.633 / 0.587 / 0.879 |

**Quyết định D7:** giữ đặc trưng chuỗi đệm vì nó tăng cả CV lẫn dev, và lớp 3 cải thiện đúng như phân tích lỗi dự đoán. **Loại target encoding:** CV giảm ở cả hai cặp so sánh, F1 lớp 1 giảm 0.02–0.03. Mức tăng trên dev (+0.008) nằm trong vùng nhiễu ±0.02 (D0).
Huấn luyện bản nộp v2 trên train+dev: **pool-CV 0.7614** (v1: 0.7570) → `submission_v2.csv`.

**Quyết định D8 (hướng tiếp theo):** mô hình cổ điển đã bão hòa ở khoảng 0.76. Các cải tiến đặc trưng chỉ thêm khoảng +0.005 mỗi lần. Bước tiếp theo là thêm transformer tiếng Việt (ViSoBERT, PhoBERT) làm mô hình tầng 1. Việc này phải chạy trên Colab GPU vì môi trường ở đây chặn HuggingFace (`ds102_transformer_colab.ipynb`). Notebook dùng đúng cách chia fold trong `folds.npy`, nên xác suất OOF ghép thẳng được vào tầng 2: `train.py` tự nhận các file `bert_oof_*.npy` và `bert_test_*.npy`.

### Mốc leaderboard
`submission_v2` (pool-CV 0.7614) → **public LB 0.76805**. Điểm LB cao hơn CV khoảng +0.007, nên CV là ước lượng tốt (hơi thận trọng). Kaggle yêu cầu cột `ID` (viết hoa).

### Exp7 – ViSoBERT làm mô hình tầng 1 (`ds102_transformer_kaggle.ipynb`, `exp7_l2.py`)
Fine-tune `uitnlp/visobert` trên Kaggle GPU T4: 5 fold theo `folds.npy`, 4 epoch, lr 3e-5, max_len 256, CE có trọng số √(n_max/n_c). Chạy 37 phút.
ViSoBERT đứng riêng: OOF **0.7471** (F1 lớp 0.940 / 0.543 / 0.621 / 0.885). Mô hình TF-IDF tốt nhất đứng riêng chỉ đạt 0.725.

| Tầng 2 (pool CV, LGB 3 seed) | CV |
|---|---|
| **L1 + ViSoBERT + meta (cấu hình v3)** | **0.7806** |
| … trọng số lớp power = 0.75 | 0.7770 |
| … 1000 vòng, lr 0.02 | 0.7731 |
| … num_leaves = 31 | 0.7735 |
| ViSoBERT + meta (bỏ TF-IDF) | 0.7684 |
| Trộn v3 với xác suất ViSoBERT (α = 0.2 / 0.35 / 0.5) | 0.7739 / 0.7739 / 0.7596 |

**Quyết định D9:** giữ nguyên cấu hình tầng 2 (power 0.5, 600 vòng, 15 lá) và chỉ thêm ViSoBERT vào tầng 1. Không biến thể nào thắng. Bỏ TF-IDF làm giảm 0.012, nên TF-IDF và transformer bổ sung cho nhau. Bản nộp dùng LGB 5 seed: **pool-CV 0.7763** (+0.015 so với v2) → `submission_v3.csv`. Ước tính LB khoảng 0.78.
**Mốc LB:** `submission_v3` → public LB **0.77778** (CV 0.7763: khớp sát).

### Exp8 – Thêm PhoBERT (`vinai/phobert-base-v2`)
Cùng notebook: tách từ pyvi, lr 2e-5, 4 epoch, max_len 256.
PhoBERT đứng riêng: OOF **0.7722** (F1 lớp 0.946 / 0.565 / 0.678 / 0.900; 5 fold dao động 0.763–0.782), mạnh hơn ViSoBERT (0.7471).
Hai transformer chỉ trùng dự đoán ở 92.5% mẫu. Lấy trung bình đơn giản hai mô hình chỉ đạt 0.7648, thấp hơn PhoBERT đứng riêng. Như vậy cần để tầng 2 học cách kết hợp chúng, không nên trộn thủ công.
**Quyết định D10:** thêm PhoBERT vào tầng 1, giữ nguyên tầng 2. Pool-CV **0.7875** (+0.011 so với v3) → `submission_v4.csv`. Ước tính LB khoảng 0.79.

### Triển khai (`export_pipeline.py`, `deploy/`)
**Quyết định D11:** lưu toàn bộ pipeline đã fit (TF-IDF tầng 1, LightGBM tầng 2 bản full và lite, thống kê meta) vào `ds102_pipeline.joblib` (37 MB), kèm `predict.py`.
Transformer cho triển khai được train lại **một lần trên toàn bộ train+dev** (notebook `MODE="deploy"`), không giữ 5 model fold. Cách này nhanh hơn khoảng 4 lần và tốn 1/5 dung lượng, giống cách tầng 1 TF-IDF được fit lại trên toàn bộ dữ liệu.
Kiểm tra: `predict.py` tái tạo `submission_v4` (full, dùng xác suất transformer có sẵn) và `submission_v2` (lite) khớp 100%.

## Kiến trúc (bản v1; bản hiện tại xem README)
```
comment ─┬─ TF-IDF word1-2 + char_wb2-5 ─┬─ LR (balanced)      ─┐
         │                               └─ LinearSVC (bal)    ─┤
         ├─ TF-IDF char 1-6 ── LinearSVC (balanced)            ─┤  OOF 5-fold (20 cột)
         └─ pyvi tokenize ─┬─ TF-IDF 1-3 ── LinearSVC (bal)    ─┤
                           └─ binary 1-3 ── NB-LR (OvR)        ─┘
                                                                ├─► LightGBM ×5 seed ─► argmax
meta (32 cột: rating, num_sold, trùng mô tả, trùng lặp, ...) ───┘   (w = sqrt-balanced, 600 vòng)
```

## Điểm yếu & hướng cải thiện
- Nhãn 2 ("chỉ đánh giá shop/giao hàng", F1 ≈ 0.58) là lớp khó nhất: thường lẫn với nhãn 0 vì review thật cũng nhắc giao hàng.
- Nhãn 1 (F1 ≈ 0.65) chỉ có 211 mẫu.
- Nếu có GPU và internet: fine-tune **PhoBERT / ViSoBERT** rồi đưa xác suất vào tầng 2. Các mô hình này thường hơn TF-IDF 3–6 điểm trên dữ liệu này.

## Chạy lại
```
pip install scikit-learn lightgbm pyvi pandas
python train.py     # → submission.csv (~5 phút trên 2 CPU)
```
Đường dẫn dữ liệu đặt trong `common.py` (`D`, `load()`).
