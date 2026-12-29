import csv
import os
from collections import defaultdict
import cv2
import numpy as np
from make_heatmap import W, L, MARGIN_X, MARGIN_Y, CONF_MIN, MAP_W, MAP_H, to_px, pixel_to_court, draw_court, overlay_heatmap

VIDEO_PATH = 'ten_video.webm.webm'
CSV_PATH = 'outputs/positions_clean.csv'
OUT_VIDEO = 'outputs/demo_side_by_side.mp4'
MAX_SEC = 180   # lấy 3 phút đầu (ở 5fps mẫu xuất 20fps ~4x tốc độ -> clip dài ~40-45 giây)
OUT_FPS = 8

assert os.path.exists(CSV_PATH), f'Chưa có {CSV_PATH} — hãy chạy python src\\make_heatmap.py trước!'
H = np.load('outputs/homography.npy')

dets = defaultdict(list)
with open(CSV_PATH, 'r', newline='', encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        frame_id = int(float(row['frame']))
        t_sec = float(row.get('time_sec') or frame_id / 30.0)
        if float(row.get('conf') or 1.0) < CONF_MIN or t_sec > MAX_SEC:
            continue
        dets[frame_id].append(row)

assert dets, f'Không có điểm hợp lệ nào trong {MAX_SEC} giây đầu của {CSV_PATH}!'
max_frame = max(dets.keys())

cap = cv2.VideoCapture(VIDEO_PATH)
assert cap.isOpened(), f'Không mở được {VIDEO_PATH}'

vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
left_w = int(vid_w * (MAP_H / vid_h)) // 2 * 2

court = draw_court()
heat = np.zeros((MAP_H, MAP_W), dtype=np.float32)
writer = cv2.VideoWriter(OUT_VIDEO, cv2.VideoWriter_fourcc(*'mp4v'), OUT_FPS, (left_w + MAP_W, MAP_H))
assert writer.isOpened(), f'Không ghi được {OUT_VIDEO} — nhớ tắt cửa sổ đang mở file video cũ!'

frame_idx = written = total_pts = 0
while frame_idx <= max_frame:
    ret, frame = cap.read()
    if not ret:
        break
    if frame_idx in dets:
        curr_pts = []
        for row in dets[frame_idx]:
            xf, yf = float(row['x_foot']), float(row['y_foot'])
            if yf >= 850.0:
                y2_raw = row.get('y2', '')
                try:
                    y2 = float(y2_raw) if y2_raw not in ('', None) else None
                except ValueError:
                    y2 = None

                if y2 is not None and y2 > yf:
                    # Chỉ kéo nhẹ về sát đáy khung, giới hạn tối đa 30 px để không văng xa chân
                    delta = min(max(y2 - yf - 4.0, 0.0), 30.0)
                    yf += delta
                else:
                    # Fallback nhẹ khi thiếu y2
                    yf += 18.0

            X, Y = pixel_to_court(xf, yf, H)
            if -MARGIN_X <= X <= W + MARGIN_X and -MARGIN_Y <= Y <= L + MARGIN_Y:
                cv2.circle(frame, (int(round(xf)), int(round(yf))), 12, (0, 0, 255), -1)
                cv2.circle(frame, (int(round(xf)), int(round(yf))), 14, (255, 255, 255), 2)
                px, py = to_px(X, Y)
                if 0 <= px < MAP_W and 0 <= py < MAP_H:
                    heat[py, px] += 1.0
                    curr_pts.append((px, py))
                    total_pts += 1

        left = cv2.resize(frame, (left_w, MAP_H))
        right = overlay_heatmap(court, heat, sigma=20, use_log=False)
        for px, py in curr_pts:
            cv2.circle(right, (px, py), 6, (0, 255, 0), -1)
            cv2.circle(right, (px, py), 7, (255, 255, 255), 1)

        writer.write(np.hstack([left, right]))
        written += 1

    frame_idx += 1

cap.release()
writer.release()
print(f'Xong! Đã xuất {written} frame ({total_pts} điểm) vào {OUT_VIDEO}')