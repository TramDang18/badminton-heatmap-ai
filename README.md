# Badminton Player Heatmap AI (MOG2 + PyTorch PlayerCNN + Homography)

Bài tập cuối kỳ môn **Nhập môn Trí tuệ Nhân tạo (Intro to AI 1)** — HCMUTE.  
Hệ thống tạo **bản đồ nhiệt (heatmap) vị trí di chuyển của 2 vận động viên đánh đơn** trên sân cầu lông chuẩn BWF (`5.18 m × 13.40 m`) từ video góc quay cố định, **không sử dụng thư viện ước lượng tư thế dựng sẵn** (như MediaPipe) và **không dùng mô hình phát hiện người pre-trained**.

## Thành viên nhóm

| STT | Họ và tên | MSSV | Vai trò chính |
| :---: | :--- | :---: | :--- |
| 1 | Nguyễn Ngọc Diệu Hương | 25134039 | Quản lý dataset (`badminton-dataset-349.zip`), dọn tài nguyên cũ |
| 2 | Đặng Thành Tâm | 25134096 | Xây dựng notebook & huấn luyện `PlayerCNN` từ đầu trên Colab T4, trích xuất `positions.csv` |
| 3 | Đặng Thị Bích Trâm | 25134109 | Hiệu chuẩn Homography, viết bộ lọc hậu xử lý, sinh heatmap, video so sánh & quản lý GitHub |
| 4 | Trần Thị Tuyết Giang | 25134024 | Biên soạn báo cáo PDF (≤ 10 trang) & dựng video demo (< 2 phút) |

## Kiến trúc pipeline

1. **Phát hiện vùng chuyển động:** OpenCV `MOG2` background subtraction tạo các hộp bao ứng viên chuyển động từ từng khung hình.
2. **Phân loại nhị phân tự huấn luyện (`PlayerCNN`):** Mạng CNN viết bằng PyTorch (`weights/best_cnn.pt`) huấn luyện từ đầu trên 3.065 ảnh crop (`128 × 64`) để phân biệt `player` và `background`.
3. **Chiếu tọa độ sân 2D (Homography):** Chuyển đổi tọa độ đáy hộp bao `(x_foot, y_foot)` sang mặt phẳng sân chuẩn BWF (`W = 5.18 m`, `L = 13.40 m`) bằng ma trận `outputs/homography.npy`.
4. **Hậu xử lý & trực quan hóa (`src/make_heatmap.py`):** Lọc độ tin cậy, kích thước/tỉ lệ hộp bao, vùng sân mở rộng, gộp mảnh rời & khử trùng (tối đa 1 VĐV/nửa sân/frame), lọc hộp sân gần mất thân trên, rồi phủ bộ lọc Gaussian (`sigma = 20`) và `COLORMAP_JET`.

## Cấu trúc thư mục

```text
badminton-heatmap-ai/
├── notebooks/
│   └── MOG2_PlayerCNN_Person2.ipynb   # Notebook huấn luyện PlayerCNN & chạy MOG2 xuất CSV
├── src/
│   ├── select_corners.py              # Chọn 4 góc sân chuẩn BWF, tính homography.npy
│   ├── fix_homography.py              # Kiểm tra / hiệu chỉnh phép chiếu Homography
│   ├── make_heatmap.py                # Hậu xử lý positions.csv -> positions_clean.csv & 3 heatmap
│   └── make_comparison_video.py       # Xuất video đối chiếu song song (demo_side_by_side.mp4)
├── weights/
│   └── best_cnn.pt                    # Trọng số PlayerCNN tốt nhất (890 KB)
├── outputs/
│   ├── homography.npy                 # Ma trận Homography 3×3
│   ├── sample_frame.jpg               # Khung hình mẫu chọn 4 góc sân
│   ├── warp_check.jpg                 # Ảnh kiểm tra nắn phẳng sân
│   ├── positions.csv                  # Tọa độ phát hiện thô mới nhất từ notebook (7.122 dòng)
│   ├── positions_clean.csv            # Tọa độ sau hậu xử lý chốt dùng vẽ heatmap (4.641 dòng)
│   ├── results.png                    # Đồ thị Loss / Accuracy / Metrics qua 30 epoch
│   ├── confusion_matrix.png           # Ma trận nhầm lẫn trên tập Validation (173 crop)
│   ├── val_batch0_pred.jpg            # Mẫu dự đoán trên tập Validation
│   ├── heatmap_all.png                # Heatmap tổng hợp cả 2 VĐV
│   ├── heatmap_player_top.png         # Heatmap VĐV sân xa
│   ├── heatmap_player_bottom.png      # Heatmap VĐV sân gần
│   └── demo_side_by_side.mp4          # Video so sánh đối chiếu (xuất với OUT_FPS = 8)
├── requirements.txt
└── README.md
```

## Dữ liệu & kết quả huấn luyện `PlayerCNN`

- **Nguồn ảnh:** `badminton-dataset-349.zip` — **349 ảnh**, **351 file nhãn `.txt`** (giữ nguyên split gốc nếu có; tự chia 70/20/10 nếu chưa có).
- **Tập crop (`128 × 64`):** tổng **3.065 crop** (`1.125` `player`, `1.940` `background`).
  - `train`: 2.764 crop (`1.012` `player`, `1.752` `background`)
  - `val`: 173 crop (`67` `player`, `106` `background`)
  - `test`: 128 crop (`46` `player`, `82` `background`)
- **Thiết lập huấn luyện:** Google Colab GPU T4, **30 epoch**, `batch_size = 32`, tăng cường `RandomHorizontalFlip` và `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15)`.
- **Đánh giá trên tập Validation (`confusion_matrix.png`, 173 crop):** `TN = 106`, `FP = 0`, `FN = 0`, `TP = 67` (`Accuracy = 100%`, `Precision = 100%`, `Recall = 100%`, `F1-Score = 100%` ở 3 epoch cuối).

## Thống kê lọc hậu xử lý (`src/make_heatmap.py`)

| Bước lọc | Số điểm | Ghi chú |
| :--- | :---: | :--- |
| Dữ liệu thô ban đầu (lượt chạy lập bảng lọc) | **8.004** | Đầu ra từ `MOG2 + PlayerCNN` |
| Loại `conf < 0.90` | 99 | Hộp độ tin cậy thấp |
| Loại chiều rộng / tỉ lệ lỗi (`bw > 480` hoặc `bw/bh > 1.8`) | 9 | Mảng nhiễu quá rộng hoặc bẹt ngang |
| Loại ngoài sân (`MARGIN_X = 0.4 m`, `MARGIN_Y = 0.6 m`) | 2.783 | Chuyển động ngoài biên sân |
| Gộp mảnh / khử trùng nửa sân (`MERGE_GAP_X = 90`, `MERGE_GAP_Y = 50`) | 390 | Giữ 1 hộp lớn nhất mỗi nửa sân/frame |
| Loại hộp sân gần mất thân trên / bóng sàn (`y_foot ≥ 1450`, `y1 > 1180`) | 80 | Mảnh chân/dư ảnh tụt thấp ở sân gần |
| Loại theo chiều cao phối cảnh (`MIN_H_TOP = 50`, `MIN_H_BOT_MID = 80`, `MIN_H_BOT_NEAR = 170`) | 2 | Mảnh vụn nhỏ bất thường |
| Loại biên sau gộp | 0 | — |
| **Điểm hợp lệ cuối (`outputs/positions_clean.csv`)** | **4.641** | **58,0%** dữ liệu gốc (**2.009** sân xa / **2.632** sân gần) |

> *Lưu ý đồng bộ:* Bảng thống kê lọc trên được ghi nhận trên tập tọa độ thô ban đầu (8.004 dòng) để chốt `outputs/positions_clean.csv` (**4.641 dòng**). Tệp `outputs/positions.csv` đồng bộ mới nhất trên repo từ notebook của nhóm gồm **7.122 dòng** thô (cùng cấu trúc cột, phủ toàn bộ khung hình của `positions_clean.csv`).

- Video đối chiếu `outputs/demo_side_by_side.mp4` được xuất lại từ `src/make_comparison_video.py` với `OUT_FPS = 8` và tinh chỉnh offset tự động để chấm đỏ bám sát chân vận động viên hơn trên toàn bộ clip.

## Kết quả trực quan

### 1. Hiệu chuẩn Homography & đánh giá mô hình
| Kiểm tra nắn phẳng sân (`warp_check.jpg`) | Ma trận nhầm lẫn Val (`confusion_matrix.png`) |
| :---: | :---: |
| ![warp_check](outputs/warp_check.jpg) | ![confusion_matrix](outputs/confusion_matrix.png) |

| Đồ thị huấn luyện (`results.png`) | Mẫu dự đoán Val (`val_batch0_pred.jpg`) |
| :---: | :---: |
| ![results](outputs/results.png) | ![val_batch0_pred](outputs/val_batch0_pred.jpg) |

### 2. Bản đồ nhiệt 2D (sân chuẩn BWF 5.18 m × 13.40 m)
| VĐV sân xa (`heatmap_player_top.png`) | VĐV sân gần (`heatmap_player_bottom.png`) | Tổng hợp (`heatmap_all.png`) |
| :---: | :---: | :---: |
| ![heatmap_top](outputs/heatmap_player_top.png) | ![heatmap_bottom](outputs/heatmap_player_bottom.png) | ![heatmap_all](outputs/heatmap_all.png) |

## Cài đặt & chạy lại

```bash
pip install -r requirements.txt
```

Chạy từ thư mục gốc của repo (nếu dùng video khác để xuất clip so sánh, cập nhật biến `VIDEO_PATH` trong `src/make_comparison_video.py`):

```bash
python src/make_heatmap.py
python src/make_comparison_video.py
```

## Hạn chế & hướng phát triển

### Hạn chế kỹ thuật hiện tại
- **Phạm vi dữ liệu & đánh giá:** 349 ảnh (3.065 crop) đều lấy từ cùng một sân và góc máy cố định; chỉ số 100% hiện mới tổng hợp trên tập Validation (173 crop), chưa có bảng đánh giá độc lập trên tập Test (128 crop).
- **Bóng đổ sàn & mất thân trên (`MOG2`):** Khi VĐV di chuyển nhanh, đứng dậy hoặc dưới ánh đèn mạnh, bóng đổ dễ dính vào mặt nạ làm kéo dài cạnh đáy `y_foot` xuống sàn; bộ lọc hiện tại (`y1 > 1180`, `y_foot ≥ 1450`) mới loại được các trường hợp rõ nhất.
- **Che khuất & sai số phối cảnh:** Camera đặt thấp phía sau sân khiến VĐV sân gần che khuất VĐV sân xa ở một số pha, gây lệch số điểm (2.009 sân xa vs 2.632 sân gần) và nhạy hơn khi VĐV cúi người/bật nhảy.
- **Cắt khuất góc sân & chưa có Tracking ID:** Góc quay mất 2 góc biên cuối gần camera (vùng tam giác đen ở `warp_check.jpg`), đồng thời hệ thống tách người theo nửa sân qua lưới chứ chưa gán ID xuyên suốt cho đánh đôi hay tính quãng đường/vận tốc.

### Hướng cải tiến
- **Nâng góc đặt camera cao hơn** (khán đài/trần) để bao quát đủ 4 góc sân, giảm che khuất và hạn chế sai số phối cảnh.
- **Khử bóng đổ & mở rộng dữ liệu đa bối cảnh:** Kết hợp tách bóng (`detectShadows` / không gian màu HSV-Lab) và thu thập thêm dữ liệu đa sân, đa ánh sáng.
- **Hoàn thiện đánh giá tập Test:** Báo cáo đầy đủ các chỉ số Precision/Recall/F1 trên tập Test (128 crop) và kiểm chứng chéo đa trận.
- **Tích hợp theo dõi đa đối tượng:** Áp dụng Kalman Filter / ByteTrack để duy trì ID VĐV, hỗ trợ tính tổng quãng đường chạy và vận tốc.
