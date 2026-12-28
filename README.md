# Badminton Player Heatmap AI

Đồ án cuối kỳ môn **Nhập môn Trí tuệ nhân tạo (Intro to AI 1)** — Trường Đại học Sư phạm Kỹ thuật TP.HCM (HCMUTE).

Dự án xây dựng pipeline tự động phát hiện người chơi cầu lông từ video trận đấu và tạo **bản đồ nhiệt (heatmap)** di chuyển trên mặt sân đơn chuẩn BWF (chiếu từ góc nhìn 2D trên xuống), sử dụng mô hình **YOLO11n** tự huấn luyện kết hợp phép biến đổi phối cảnh **Homography** — **không sử dụng** các thư viện ước lượng tư thế (pose estimation) dựng sẵn như MediaPipe.

---

## Thành viên nhóm

| STT | Họ và tên | MSSV | Phân công chính |
| :---: | :--- | :---: | :--- |
| 1 | **Nguyễn Ngọc Diệu Hương** | `25134039` | Chuẩn bị video trận đấu, cắt frame, gán nhãn và xây dựng dataset |
| 2 | **Đặng Thành Tâm** | `25134096` | Huấn luyện mô hình YOLO11n trên Google Colab, đánh giá, xuất trọng số `best.pt` và `positions.csv` |
| 3 | **Đặng Thị Bích Trâm** | `25134109` | Tính toán Homography, lọc nhiễu tọa độ, sinh heatmap, tạo video so sánh và quản lý GitHub repository |
| 4 | **Trần Thị Tuyết Giang** | `25134024` | Tổng hợp báo cáo PDF (≤ 10 trang) và dựng video demo (< 2 phút) |

---

## Cấu trúc thư mục

```text
badminton-heatmap-ai/
├── notebooks/
│   └── train_yolo11_badminton.ipynb   # Notebook huấn luyện và đánh giá YOLO11n trên Google Colab
├── outputs/
│   ├── heatmap_all.png                # Heatmap tổng hợp cả hai người chơi
│   ├── heatmap_player_top.png         # Heatmap người chơi sân xa
│   ├── heatmap_player_bottom.png      # Heatmap người chơi sân gần
│   ├── homography.npy                 # Ma trận biến đổi phối cảnh Homography đã hiệu chỉnh
│   ├── positions.csv                  # Tọa độ phát hiện người chơi theo frame
│   ├── sample_frame.jpg               # Khung hình mẫu dùng xác định góc sân
│   └── warp_check.jpg                 # Ảnh kiểm tra kết quả biến đổi phối cảnh sân đấu
├── src/
│   ├── select_corners.py              # Công cụ chọn 4 góc sân trên khung hình mẫu
│   ├── fix_homography.py              # Tính và lưu ma trận Homography chuẩn sân đơn BWF
│   ├── make_heatmap.py                # Ánh xạ tọa độ, lọc nhiễu biên và vẽ heatmap Gaussian
│   └── make_comparison_video.py       # Dựng video đối chiếu song song (video gốc + mặt sân 2D)
├── weights/
│   └── best.pt                        # Trọng số mô hình YOLO11n tốt nhất sau huấn luyện
├── .gitignore
├── README.md
└── requirements.txt
```

> **Lưu ý:** Các tệp video dung lượng lớn (`.mp4`, `.webm`) không được đẩy trực tiếp lên GitHub nhằm giữ repository gọn nhẹ; video demo và tài liệu bổ trợ được lưu trữ riêng trên Google Drive của nhóm.

---

## Pipeline thực hiện

1. **Chuẩn bị dữ liệu:** Trích xuất khung hình từ video trận đấu cầu lông, gán nhãn duy nhất 1 lớp người chơi (`nc=1`) và xuất dataset theo định dạng YOLOv8 (`badminton-player.v1i.yolov8.zip`, tổng **349 ảnh**: train `244` | valid `70` | test `35`).
2. **Huấn luyện mô hình phát hiện người chơi:** Fine-tune mô hình **YOLO11n** (`yolo11n.pt`) trong `notebooks/train_yolo11_badminton.ipynb` để phát hiện bounding box của từng người chơi.
3. **Biến đổi phối cảnh (Homography):** Xác định 4 góc sân đơn theo kích thước tiêu chuẩn BWF (`5.18 m × 13.40 m`) và ánh xạ điểm chạm sân (cạnh dưới bounding box) từ hệ tọa độ ảnh sang tọa độ thực trên mặt sân 2D.
4. **Lọc nhiễu & tạo Heatmap:** Loại bỏ người chơi ở sân kế bên, khán giả và các điểm nhiễu ngoài biên bằng ngưỡng tin cậy (`CONF_MIN`) cùng biên lọc tách riêng theo trục ngang/dọc (`MARGIN_X`, `MARGIN_Y`), sau đó làm mượt bằng bộ lọc Gaussian để trực quan hóa heatmap.
5. **Kiểm chứng trực quan:** Đối chiếu đồng thời video gốc và chấm tọa độ 2D trên mặt sân thông qua `make_comparison_video.py`.

---

## Thông số huấn luyện & kết quả đánh giá

> Lưu ý: Nhóm sử dụng mô hình **YOLO11n** (`yolo11n.pt`, 5.4 MB); hậu tố `.yolov8` trong tên tệp dữ liệu chỉ thể hiện định dạng tệp nhãn xuất ra.

### Cấu hình huấn luyện
* **Môi trường:** Google Colab — GPU **Tesla T4** (`14913 MiB` VRAM), Ultralytics `v8.4.0`, Python `3.13.18`, PyTorch `2.14.1+cu130`
* **Siêu tham số chính:** `epochs=60`, `imgsz=512`, `batch=16`, `nc=1`, `device=0`, `amp=True`, `auto_augment=randaugment`, `box=7.5`, `angle=1.0`, `augment=False`, `cache=False`, `close_mosaic=10`
* **Thời gian huấn luyện:** ~4 phút 17 giây

### Kết quả trên tập Validation (`70` ảnh / `255` instances)

| Chỉ số | Giá trị |
| :--- | :---: |
| **Precision (P)** | `0.926` (92.6%) |
| **Recall (R)** | `0.898` (89.8%) |
| **mAP@50** | **`0.970`** (97.0%) |
| **mAP@50-95** | **`0.785`** (78.5%) |
| **Tốc độ Inference** | `2.6 ms/ảnh` |
| **Tốc độ Postprocess** | `0.5 ms/ảnh` |

---

## Homography & thống kê Heatmap

### Tham số chính
* **Kích thước sân đơn chuẩn BWF:** `W = 5.18 m`, `L = 13.40 m`, `SCALE = 60` px/m, `PAD = 1.0 m`
* **Tọa độ 4 góc sân (`fix_homography.py`):** `[[586, 1198], [964, 1296], [585, 1693], [224, 1288]]`
* **Ngưỡng lọc & làm mượt:** `CONF_MIN = 0.35`, `MARGIN_X = 0.4 m`, `MARGIN_Y = 0.6 m`, Gaussian `sigma = 20`, `use_log = False`

### Thống kê điểm tọa độ từ `outputs/positions.csv` (tổng `10,508` điểm)

| Cấu hình biên lọc | Tổng hợp lệ | Sân xa (`top`) | Sân gần (`bottom`) | Điểm đã lọc ngoài sân |
| :--- | :---: | :---: | :---: | :---: |
| Thử nghiệm cũ (`MARGIN = 0.8 m`) | `5,100` (~48.5%) | `2,147` | `2,953` | `5,408` (~51.5%) |
| **Bản chốt (`MARGIN_X = 0.4 m`, `MARGIN_Y = 0.6 m`)** | **`5,042` (~48.0%)** | **`2,098` (~41.6%)** | **`2,944` (~58.4%)** | **`5,466` (~52.0%)** |

Việc siết riêng biên ngang (`MARGIN_X = 0.4 m`) giúp loại bỏ thêm **58 điểm nhiễu sát biên** (sân xa giảm `49`, sân gần giảm `9`), xử lý sạch vệt nhiễu tràn ra ngoài biên đơn bên phải gần khu vực lưới mà vẫn giữ được các pha lùi sâu cuối sân nhờ `MARGIN_Y = 0.6 m`.

---

## Kết quả trực quan

| Kiểm tra Homography | Heatmap tổng hợp |
| :---: | :---: |
| ![Warp Check](outputs/warp_check.jpg) | ![Heatmap All](outputs/heatmap_all.png) |

| Người chơi sân xa (`player_top`) | Người chơi sân gần (`player_bottom`) |
| :---: | :---: |
| ![Heatmap Top](outputs/heatmap_player_top.png) | ![Heatmap Bottom](outputs/heatmap_player_bottom.png) |

---

## Hướng dẫn chạy lại

### 1. Cài đặt môi trường
```bash
git clone [https://github.com/TramDang18/badminton-heatmap-ai.git](https://github.com/TramDang18/badminton-heatmap-ai.git)
cd badminton-heatmap-ai
pip install -r requirements.txt
```

### 2. Chạy các bước tạo Heatmap
1. *(Tùy chọn nếu đổi video mới)* Cập nhật đường dẫn video trong mã nguồn, chạy lần lượt:
   ```bash
   python src/select_corners.py
   python src/fix_homography.py
   ```
2. Sinh heatmap từ `outputs/positions.csv` và `outputs/homography.npy`:
   ```bash
   python src/make_heatmap.py
   ```
3. Tạo video đối chiếu song song (cần đặt sẵn video gốc tại đường dẫn cấu hình trong script):
   ```bash
   python src/make_comparison_video.py
   ```

---

## Hạn chế & hướng cải tiến

* **Che khuất (Occlusion) do góc quay thấp:** Ở một số khung hình, người chơi sân gần che khuất một phần người chơi sân xa, khiến số điểm ghi nhận ở sân xa (`2,098`) thấp hơn sân gần (`2,944`).
* **Sai số phối cảnh sát vạch cuối sân:** Khi người chơi cúi người hoặc bật nhảy, điểm thấp nhất của bounding box có thể lệch nhẹ so với vị trí tiếp đất thực tế.
* **Hướng cải tiến:** Đặt góc máy cao hơn (bao quát toàn sân từ trên xuống), mở rộng dữ liệu huấn luyện ở nhiều góc quay/điều kiện ánh sáng khác nhau, và kết hợp thuật toán tracking theo ID (như ByteTrack) để phân tách quỹ đạo mượt hơn.
