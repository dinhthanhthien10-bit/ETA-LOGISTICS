# Context-Aware ETA Prediction for Logistics using BIRCH-based Segmentation and LightGBM

## 1. Giới thiệu

Dự án xây dựng hệ thống dự đoán ETA trong logistics. Hệ thống sử dụng LightGBM để dự đoán thời gian giao hàng và Simple BIRCH để phân đoạn trạng thái vận hành như tải hệ thống, số tài xế đang bận, số đơn đang chờ và độ phức tạp đơn hàng.

## 2. Cấu trúc project

```text
nhom2/
├── main.ipynb
├── historical_data.csv
├── backend/
│   └── app.py
├── frontend/
│   └── index.html
├── model/
│   ├── twostage_global_model.txt
│   ├── lightgbm_with_context_cluster_model.txt
│   ├── cluster_models/
│   ├── birch_scaling.json
│   ├── simple_birch_artifacts.npz
│   └── ...
├── train_cleaned.csv
├── val_cleaned.csv
├── test_cleaned.csv
├── train_context.csv
├── val_context.csv
├── test_context.csv
└── model_comparison.csv
```

## 3. Dữ liệu

Bộ dữ liệu gốc: DoorDash `historical_data.csv` (~197.000 đơn giao hàng). Nhãn dự đoán `ETA_minutes` được tính bằng `actual_delivery_time - created_at` (phút), sau đó lọc các giá trị bất thường ngoài khoảng **5–180 phút**. Dữ liệu được sắp xếp theo thời gian (`created_at`) và chia theo tỷ lệ **70/15/15** (train/val/test) — chia theo thời gian thay vì ngẫu nhiên để tránh rò rỉ thông tin tương lai vào tập huấn luyện, sát với kịch bản triển khai thực tế.

## 4. Phương pháp

> Toàn bộ pipeline (trừ LightGBM — thuật toán boosting phức tạp nên dùng thư viện) đều **tự cài đặt, không dùng `scikit-learn`**: chia tập theo thời gian, robust scaling bằng median/IQR, phân cụm BIRCH, và các hàm đánh giá MAE/RMSE/R² đều tự code bằng NumPy/Pandas thuần.

- **Feature engineering**: đặc trưng thời gian (giờ, thứ, cuối tuần, giờ ăn trưa/tối, đêm khuya), tỷ lệ tài xế bận/rảnh (`busy_ratio`), độ chênh cung-cầu tài xế, cờ đánh dấu giá trị thiếu/âm, sửa lỗi min/max price bị đảo ngược.
- **Simple BIRCH (tự cài đặt)**: phân cụm trạng thái vận hành (tải hệ thống, số tài xế bận, đơn tồn, độ phức tạp đơn hàng) thành `context_cluster`. Cách làm: gom các điểm dữ liệu thành micro-cluster bằng CF vector (N, LS, SS — số điểm, tổng vector, tổng bình phương), điểm mới được gộp vào micro-cluster gần nhất nếu khoảng cách ≤ threshold; sau đó gom các micro-cluster thành macro-cluster bằng một KMeans tự code (có trọng số theo số điểm N của từng micro-cluster). `context_cluster` được dùng làm đặc trưng bổ sung hoặc để tách mô hình theo cụm.
- **3 phương án LightGBM** được huấn luyện và so sánh với baseline (median):
  1. **Global LightGBM**: một mô hình LightGBM duy nhất trên toàn bộ dữ liệu.
  2. **LightGBM + context_cluster**: thêm `context_cluster` (kết quả BIRCH) làm đặc trưng đầu vào cho một mô hình LightGBM duy nhất.
  3. **Two-stage BIRCH + LightGBM**: để tiết kiệm thời gian, chỉ huấn luyện riêng cho **2 cụm nhiều dữ liệu nhất** trong mẫu train (80.000 dòng) — **cluster 0** (39.045 dòng, ~49%) và **cluster 3** (14.515 dòng, ~18%); các cụm còn lại (1, 2, 4) dùng lại Global LightGBM để dự đoán (fallback). Đây là giới hạn thiết kế (chỉ train tối đa 2 cụm để nhanh), không phải vì các cụm đó thiếu dữ liệu — cluster 2 và 4 thật ra cũng có khá nhiều dữ liệu (~12.500 dòng mỗi cụm).

> Lưu ý: để rút ngắn thời gian train khi demo, notebook mặc định dùng 80.000 dòng train gần nhất (`TRAIN_SAMPLE_SIZE`) và bỏ đặc trưng `store_id` (`DROP_STORE_ID_FOR_SPEED`). Có thể tắt hai cờ này để train trên toàn bộ dữ liệu cho kết quả tốt hơn (thời gian train sẽ lâu hơn).

## 5. Kết quả

Đánh giá trên tập test (đơn vị MAE/RMSE: phút):

| Mô hình | Val MAE | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|
| **LightGBM + context_cluster** | 10.27 | **10.83** | 15.32 | **0.321** |
| Global LightGBM | 10.33 | 10.83 | 15.36 | 0.318 |
| Two-stage BIRCH + LightGBM | 10.29 | 10.89 | 15.39 | 0.315 |
| Median Baseline | 12.63 | 13.80 | 18.98 | -0.04 |

**Nhận xét:**

- Cả 3 mô hình LightGBM đều vượt rõ baseline median (giảm MAE khoảng **3 phút**, từ 13.80 → ~10.8 phút), cho thấy các đặc trưng vận hành (số tài xế, đơn tồn, giờ giấc...) có giá trị dự đoán thực sự.
- **`LightGBM + context_cluster`** cho kết quả tốt nhất trên tập test (MAE 10.83, R² 0.321), nhỉnh hơn Global LightGBM và rõ rệt hơn Two-stage. Việc đưa `context_cluster` làm một đặc trưng (thay vì tách hẳn thành nhiều mô hình) là cách tận dụng thông tin phân cụm hiệu quả hơn. Đây cũng là model mà `backend/app.py` dùng để phục vụ dự đoán thực tế (biến `CONTEXT_MODEL`).
- **Two-stage BIRCH + LightGBM** (huấn luyện thật cho cluster 0 và 3, không phải fallback) cải thiện nhẹ trên tập validation (val MAE 10.29 so với 10.33 của Global) nhưng **kém hơn** trên tập test (MAE 10.89, cao hơn cả Global và context) — dấu hiệu overfit nhẹ vào đặc điểm riêng của 2 cụm được train, không tổng quát hoá tốt bằng việc dùng `context_cluster` như một đặc trưng đơn giản.
- **R² ~0.32** trên cả 3 mô hình cho thấy vẫn còn nhiều biến động của ETA chưa được giải thích — đây là hạn chế của bộ đặc trưng hiện tại (thiếu thông tin khoảng cách thực/giao thông, lịch sử ETA theo cửa hàng...), là hướng cần cải thiện tiếp theo.

## 6. Hạn chế & hướng phát triển

- **Two-stage chưa chứng minh được lợi ích rõ ràng**: dù BIRCH tự code cho phân cụm cân bằng hơn nhiều so với thử nghiệm trước (cụm lớn nhất hiện chiếm ~49% thay vì ~96%), việc tách mô hình theo cụm vẫn không thắng được cách đưa `context_cluster` làm đặc trưng đơn giản trên tập test — có thể do mỗi cụm có ít dữ liệu hơn hẳn so với train trên toàn bộ, khiến model từng cụm dễ overfit hơn.
- Nên train trên toàn bộ dữ liệu (tắt `TRAIN_SAMPLE_SIZE`, giữ lại `store_id` bằng target encoding) và tối ưu hyperparameter (Optuna/GridSearch tự code hoặc thư viện) thay vì dùng tham số cố định.
- Bổ sung đặc trưng giàu thông tin hơn: khoảng cách/thời gian di chuyển thực tế, lịch sử ETA trung bình theo cửa hàng/khu vực, độ trễ chuẩn bị món theo `store_primary_category`.
- Phân tích residual theo phân khúc (khung giờ, market) và feature importance/SHAP để hiểu rõ hơn các yếu tố ảnh hưởng ETA và định hướng cải thiện mô hình.
- `requirements.txt` đã có `matplotlib` nhưng notebook hiện chưa dùng — có thể bổ sung biểu đồ phân bố cluster, feature importance, hoặc residual để báo cáo trực quan hơn.
