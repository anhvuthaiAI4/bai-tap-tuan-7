# Báo cáo Bài tập Week 7 — AIT1001

## 1. Cấu trúc thư mục
```text
week7-ai-ml-dl/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── iris.csv
│   ├── diem_thi.csv
│   └── khach_hang.csv
└── code/
    ├── 01_expert_system.py
    ├── 02_gd_regression.py
    ├── 03_linear_regression.py
    ├── 04_logistic_regression.py
    ├── 05_knn_scratch.py
    ├── 06_decision_tree.py
    ├── 07_kmeans_scratch.py
    ├── 08_q_learning.py
    ├── 09_single_neuron.py
    ├── 10_perceptron.py
    ├── 11_forward_backward.py
    ├── 12_mlp_xor.py
    ├── 13_mlp_iris.py
    ├── 14_compare_moons.py
    ├── 15_mlp_digits.py
    ├── 16_conv_sobel.py
    ├── 17_regularization_moons.py
    ├── 18_cv_compare_iris.py
    └── 19_eval_iris.py
```

## 2. Hướng dẫn chạy code
Chạy từ thư mục gốc `week7-ai-ml-dl/`:
```bash
pip install -r requirements.txt
python code/01_expert_system.py
```

## 3. Phân biệt Hệ chuyên gia, Học máy và Học sâu
- **Hệ chuyên gia:** Dựa trên luật `NẾU–THÌ` do chuyên gia và kỹ sư tri thức viết, kết hợp máy suy luận (suy luận tiến/lùi) trên cơ sở tri thức. Dễ giải thích, ít cần dữ liệu, nhưng khó bảo trì khi có nhiều luật và hạn chế với dữ liệu phi cấu trúc (ảnh, tiếng nói, ngôn ngữ tự do).
- **Học máy (ML):** Máy tự học quy luật từ dữ liệu thông qua tối ưu tham số (có giám sát, không giám sát, tăng cường). Phù hợp dữ liệu bảng/có cấu trúc khi quy luật khó viết thành luật.
- **Học sâu (DL):** Là nhánh của ML sử dụng mạng nơ-ron nhiều lớp để tự học biểu diễn đặc trưng phân cấp từ dữ liệu thô (ảnh, chuỗi, ngôn ngữ). Cần nhiều dữ liệu, năng lực tính toán (GPU/TPU) và khó giải thích hơn.

## 4. Kết quả thực nghiệm (đã chạy kiểm chứng trên bộ file trong repo)

> Lưu ý: Hai tệp `data/diem_thi.csv` (60 dòng) và `data/khach_hang.csv` (150 dòng) trong repo này được tái tạo mô phỏng theo cấu trúc cột và phân bố minh họa trên slide (do không kèm tệp gốc `gen_data.py`), nên một số chỉ số lệch nhẹ so với số minh họa trên slide. Nếu có bộ dữ liệu gốc của giảng viên, có thể ghi đè vào thư mục `data/` và chạy lại.

| File | Kết quả chạy thực tế | Số tham chiếu trên slide |
|---|---|---|
| `01_expert_system.py` | Suy ra `nghi_cum`, `nen_nghi_ngoi` | Khớp |
| `02_gd_regression.py` | `MSE`: `31.39` → `0.556`; `w = 0.834`, `b = 1.081` | `MSE`: `30.053` → `0.652`; `w = 0.873`, `b = 0.915` |
| `03_linear_regression.py` | Hệ số `[0.86, -0.36]`, chặn `1.76`, `RMSE = 0.46`, `R2 = 0.965`, dự đoán `[6.59]` | Hệ số `[0.88, -0.27]`, chặn `1.6`, `RMSE = 0.71`, `R2 = 0.897`, dự đoán `[6.6]` |
| `04_logistic_regression.py` | `Accuracy = 0.867`; `P(đậu)` ở 1/2/3/4/6 giờ: `0.001 / 0.004 / 0.027 / 0.167 / 0.910` | `Accuracy = 0.867`; `P(đậu)`: `0.004 / 0.023 / 0.131 / 0.492 / 0.976` |
| `05_knn_scratch.py` | `Accuracy (k=5) = 0.978` | `0.978` |
| `06_decision_tree.py` | `Accuracy = 0.978` (`max_depth=3`, `random_state=42`) | `0.933` |
| `07_kmeans_scratch.py` | Hội tụ sau `4` vòng lặp; cụm `[50, 60, 40]`; tâm `[28.8, 73.0]`, `[60.1, 48.9]`, `[88.4, 24.0]` | `8` vòng lặp; cụm `[50, 60, 40]`; tâm `[29.0, 73.5]`, `[60.3, 49.0]`, `[88.3, 24.9]` |
| `08_q_learning.py` | Chính sách tránh bẫy `X`, đi tới đích `G` | Khớp |
| `09_single_neuron.py` | `z = 0.9`, `ReLU = 0.9`, `sigmoid = 0.711` | Khớp |
| `10_perceptron.py` | `AND: 1.00`, `OR: 1.00`, `XOR: 0.50` | Khớp |
| `11_forward_backward.py` | `h = [0.646, 0.668]`, `p = 0.542`, `L = 0.21`, `dL/dW2 = [-0.147, -0.152]` | Khớp |
| `12_mlp_xor.py` | Loss giảm `0.2749` → `0.0006` (5000 epoch); dự đoán `[0.02, 0.98, 0.98, 0.03]` | Khớp |
| `13_mlp_iris.py` | `MLP accuracy = 0.956` | `0.956` |
| `14_compare_moons.py` | Logistic `0.908`, k-NN `0.950`, Cây `0.908`, MLP `0.942` (test) | Khớp |
| `15_mlp_digits.py` | Train `1.0`, Test `0.976` | Khớp |
| `16_conv_sobel.py` | `(8, 8)` → `(6, 6)` (nét dọc Sobel) | Khớp |
| `17_regularization_moons.py` | Không điều chuẩn `0.900/0.850`, Weight decay `0.878/0.850`, Early stopping `0.778/0.800` | `0.906/0.850`, `0.883/0.858`, `0.778/0.800` |
| `18_cv_compare_iris.py` | Cây `0.960 ± 0.025`, k-NN `0.960 ± 0.025`, MLP `0.960 ± 0.039` | Cây `0.960`, k-NN `0.960`, MLP `0.967` |
| `19_eval_iris.py` | `Accuracy = 0.956` (`43/45` đúng; 2 mẫu `virginica` nhầm sang `versicolor`) | Khớp |

## 5. Hoạt động so sánh trên tập Iris (theo slide 83)
- **k-NN (`k=5`, chia 70/30, `random_state=42`, stratify):** `Accuracy = 0.978` (`05_knn_scratch.py`).
- **MLP (`(16, 8)`, chuẩn hóa `StandardScaler` trên tập train):** `Accuracy = 0.956` (`13_mlp_iris.py`, `19_eval_iris.py`).
- **Kiểm tra chéo 5 phần (`cv=5`, đã chuẩn hóa):** Cây quyết định `0.960`, k-NN `0.960`, MLP `0.960` (`18_cv_compare_iris.py`).
- Nhận xét: Với bộ dữ liệu bảng nhỏ như Iris (150 mẫu, 4 đặc trưng số), k-NN và Cây quyết định đã cho độ chính xác ngang hoặc nhỉnh hơn MLP mà không cần huấn luyện phức tạp.

## 6. Câu hỏi thảo luận
- **Khi nào nên dùng hệ chuyên gia thay vì học máy?** Khi tri thức miền rõ ràng, ổn định, phạm vi hẹp, ít dữ liệu huấn luyện và cần giải thích minh bạch từng bước ra kết luận.
- **Vì sao học sâu cần rất nhiều dữ liệu và năng lực tính toán lớn?** Vì mạng nơ-ron nhiều lớp có rất nhiều tham số (hàng triệu đến hàng tỷ trọng số) cần nhiều ví dụ đa dạng để tự học đặc trưng và tránh quá khớp, đồng thời cần GPU/TPU tính toán ma trận song song để rút ngắn thời gian huấn luyện và suy luận.
