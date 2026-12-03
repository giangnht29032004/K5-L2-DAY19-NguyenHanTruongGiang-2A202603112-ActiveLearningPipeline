# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** YOLO26n COCO pretrained (`yolo26n.pt`).
- **Bộ test:** 30 ảnh, kích thước 480 × 300 pixel, gồm 100 bounding box:
  - `car`: 83 đối tượng.
  - `truck`: 10 đối tượng.
  - `pedestrian`: 7 đối tượng.
- **Cách chọn 20 ảnh vòng 0:** Sử dụng công cụ `tools/al.py init --seed 42` để chọn 20 ảnh từ pool. Giữ nguyên danh sách được công cụ tạo ra nhằm bảo đảm tính nhất quán và khả năng tái lập của thí nghiệm.
- **Quy ước gán nhãn:** Sử dụng ba lớp car, truck và pedestrian theo guideline. Bounding box bao sát phần đối tượng nhìn thấy, không suy đoán phần bị che khuất. Chỉ gán đối tượng có chiều cao box tối thiểu 16 pixel. Không gán các phương tiện ngoài ba lớp quy định.
- **Bộ test được khóa trước khi huấn luyện:** SHA-256 `72b208050c484f1d962fb03bdf8c0c479489c12fb3a1a2c8472845f1264f50ff`.

## 2. Kết quả từng phase

Sử dụng cùng một bộ test gồm 30 ảnh để đánh giá tất cả các giai đoạn. Model khởi tạo là YOLO26n COCO pretrained. Cấu hình huấn luyện được giữ cố định giữa các vòng.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0 | 0.668 | 0.776 | 0.760 | 0.768 | 0.862 | 0.399 | 0.742 |
| Round 0 | 20 | 0.714 | 0.856 | 0.770 | 0.811 | 0.912 | 0.565 | 0.667 |
| Round 1 | 35 | 0.776 | 0.800 | 0.800 | 0.800 | 0.906 | 0.613 | 0.810 |
| Round 2 | 50 | 0.780 | 0.853 | 0.810 | 0.831 | 0.915 | 0.533 | 0.893 |

**Cấu hình huấn luyện:**

- Model: YOLO26n.
- Epochs: 50.
- Image size: 640.
- Batch size: 8.
- Freeze: 23.
- Optimizer: AdamW.
- Learning rate ban đầu: 0.001.
- Seed: 19.
- Deterministic: True.

Nhận xét:

- Baseline đạt mAP50 0.668. Sau Round 0, chỉ số tăng lên 0.714, cho thấy việc bổ sung nhãn thủ công ban đầu có tác động tích cực.
- Sau Round 1, mAP50 tăng lên 0.776, thể hiện hiệu quả của việc lựa chọn ảnh có độ bất định cao và kiểm tra lại pre-label.
- Round 2 đạt mAP50 0.780, Precision 0.853, Recall 0.810 và F1 0.831. Đây là kết quả tổng thể tốt nhất trong các phase.
- So với baseline, mAP50 tăng 0.112, tương đương 11.2 điểm phần trăm.

## 3. Từng vòng active learning

Đã hoàn thành toàn bộ ảnh được lựa chọn trong hai vòng active learning.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Giữ | Chỉnh | Đổi lớp | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| Round 1 | 15/15 | 54 | 9 | 0 | 9 | 8 |
| Round 2 | 15/15 | 31 | 8 | 0 | 8 | 6 |
| **Tổng** | **30/30** | **85** | **17** | **0** | **17** | **14** |

**Phân tích Round 1:**

Model lựa chọn 15 ảnh có độ bất định cao từ pool. Sau khi kiểm tra, giữ nguyên 54 box, chỉnh 9 box, bổ sung 9 box bị bỏ sót và xóa 8 box không chính xác. Không có trường hợp cần đổi lớp.

**Phân tích Round 2:**

Tiếp tục lựa chọn 15 ảnh mới dựa trên kết quả của model Round 1. Giữ nguyên 31 box, chỉnh 8 box, bổ sung 8 box và xóa 6 box không chính xác. Không có trường hợp cần đổi lớp.

Các thao tác chỉnh sửa cho thấy pre-label của mô hình chưa thể sử dụng trực tiếp mà cần có người kiểm duyệt. Đặc biệt, việc bổ sung box giúp cải thiện độ bao phủ đối tượng, còn việc xóa box giúp giảm các dự đoán không chính xác trong dữ liệu huấn luyện.

## 4. Phân tích

### 4.1. So sánh model sau train với baseline COCO

Sau ba vòng huấn luyện, mAP50 tăng từ 0.668 lên 0.780.

- **Car:** AP50 tăng từ 0.862 lên 0.915. Đây là lớp có độ chính xác cao và tương đối ổn định qua các vòng.
- **Truck:** AP50 tăng từ 0.399 lên 0.613 ở Round 1, sau đó giảm còn 0.533 ở Round 2. Điều này cho thấy lớp truck vẫn còn khó học và có thể bị ảnh hưởng bởi số lượng mẫu hạn chế hoặc sự đa dạng về hình dạng phương tiện.
- **Pedestrian:** AP50 tăng từ 0.742 lên 0.893. Đây là lớp cải thiện nhiều nhất, tăng 0.151 so với baseline.

Nhìn chung, Active Learning giúp cải thiện kết quả phát hiện trên bộ test, đặc biệt đối với pedestrian và car. Tuy nhiên, hiệu quả không đồng đều giữa các lớp.

### 4.2. Phân tích lỗi theo ID ảnh

**Trường hợp bỏ sót (False Negative):**

- Ảnh `d19_042.jpg`: Nhãn ground truth có một đối tượng pedestrian với bounding box từ (368, 133) đến (380, 164). Model Round 2 không đưa ra dự đoán pedestrian tương ứng.
- Giả thuyết: Người đi bộ có kích thước tương đối nhỏ so với toàn bộ ảnh, khiến đặc trưng nhận dạng khó hơn so với các phương tiện có diện tích lớn.

**Trường hợp nhận nhầm (False Positive):**

- Ảnh `d19_267.jpg`: Ground truth không có đối tượng thuộc ba lớp cần phát hiện, nhưng model dự đoán một đối tượng truck với confidence 0.5989.
- Giả thuyết: Một vùng hình ảnh có đặc trưng hình dạng hoặc kết cấu tương tự phương tiện tải có thể khiến mô hình nhận nhầm thành truck.

Theo metrics.json của Round 2:
- Car: TP = 72, FP = 11, FN = 11.
- Truck: TP = 4, FP = 3, FN = 6.
- Pedestrian: TP = 5, FP = 0, FN = 2.

Lớp truck có số lượng bỏ sót cao nhất so với số đối tượng ground truth, cho thấy đây là lớp cần được ưu tiên bổ sung dữ liệu và cải thiện chất lượng nhãn trong các lần huấn luyện tiếp theo.

### 4.3. So sánh cách lựa chọn ảnh

Round 0 sử dụng cách chọn ảnh cố định với seed 42, sau đó gán nhãn thủ công từ đầu.

Round 1 và Round 2 sử dụng chiến lược Active Learning, trong đó mô hình đánh giá độ bất định của các ảnh chưa được gán nhãn và ưu tiên lựa chọn những ảnh có dự đoán kém chắc chắn.

Điểm khác biệt chính là Round 0 dựa trên danh sách chọn ban đầu, trong khi hai vòng tiếp theo tận dụng thông tin từ model để tập trung vào những trường hợp khó hơn.

Kết quả cho thấy việc lựa chọn ảnh dựa trên độ bất định giúp cải thiện mAP50 từ 0.714 ở Round 0 lên 0.780 ở Round 2.

## 5. Giới hạn

**Giới hạn của bộ test:**

Bộ test chỉ gồm 30 ảnh từ ba đoạn ghi, với 100 đối tượng được gán nhãn. Số lượng dữ liệu còn nhỏ, đặc biệt lớp truck chỉ có 10 đối tượng và pedestrian có 7 đối tượng.

Do đó, kết quả đánh giá có thể bị ảnh hưởng bởi sự phân bố đối tượng trong từng ảnh và chưa đại diện cho toàn bộ các điều kiện giao thông thực tế. Không nên khẳng định mô hình có khả năng tổng quát hóa tốt trên mọi môi trường chỉ dựa vào bộ test này.

**Lý do dừng tại Round 2:**

Tôi dừng tại Round 2 vì đã hoàn thành hai vòng Active Learning bắt buộc và đạt được kết quả mAP50 tốt nhất là 0.780. Việc tiếp tục thu thập và gán nhãn cần được cân nhắc dựa trên thời gian và mức cải thiện thực tế.

Nếu có thêm hai giờ, tôi sẽ ưu tiên:
1. Bổ sung các ảnh có đối tượng truck và pedestrian khó nhận dạng.
2. Kiểm tra các trường hợp model bỏ sót và nhận nhầm.
3. Cải thiện chất lượng pre-label của hai lớp có kết quả thấp.
4. Thực hiện thêm một vòng huấn luyện để đánh giá mức cải thiện trên cùng bộ test đã khóa.

**Kết luận:**

Bài thực hành đã hoàn thành quy trình Active Learning gồm bộ test cố định, baseline, Round 0, Round 1 và Round 2. Kết quả cuối cùng đạt mAP50 0.780, tăng 0.112 so với baseline. Thí nghiệm cho thấy việc lựa chọn ảnh dựa trên độ bất định kết hợp với kiểm duyệt nhãn thủ công có thể cải thiện hiệu quả huấn luyện khi nguồn dữ liệu gán nhãn còn hạn chế.