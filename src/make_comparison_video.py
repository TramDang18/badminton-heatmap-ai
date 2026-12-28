import csv
from collections import defaultdict
import cv2
import numpy as np
from make_heatmap import W, L, MARGIN, CONF_MIN, MAP_W, MAP_H, to_px, pixel_to_court, draw_court, overlay_heatmap

VIDEO_PATH = 'ten_video.webm.webm'
CSV_PATH = 'outputs/positions.csv'
OUT_VIDEO = 'outputs/demo_side_by_side.mp4'
MAX_SEC = 180   # lấy 3 phút đầu (ở 5fps mẫu xuất 20fps ~4x tốc độ → clip dài ~45 giây)
OUT_FPS = 20

H = np.load('outputs/homography.npy')

dets = defaultdict(list)
with open(CSV_PATH, 'r', newline='') as f:
    for row in csv.DictReader(f):
        if float(row['conf']) < CONF_MIN or float(row['time_sec']) > MAX_SEC:
            continue
        dets[int(row['frame'])].append(row)

max_frame = max(dets.keys()) if dets else 0
cap = cv2.VideoCapture(VIDEO_PATH)
assert cap.isOpened(), f'Không mở được {VIDEO_PATH}'

vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
left_w = int(vid_w * (MAP_H / vid_h))

court = draw_court()
heat = np.zeros((MAP_H, MAP_W), dtype=np.float32)
writer = cv2.VideoWriter(OUT_VIDEO, cv2.VideoWriter_fourcc(*'mp4v'), OUT_FPS, (left_w + MAP_W, MAP_H))

frame_idx = written = 0
while frame_idx <= max_frame:
    ret, frame = cap.read()
    if not ret:
        break
    if frame_idx in dets:
        for row in dets[frame_idx]:
            x1, y1 = int(float(row['x1'])), int(float(row['y1']))
            x2, y2 = int(float(row['x2'])), int(float(row['y2']))
            xf, yf = float(row['x_foot']), float(row['y_foot'])
            X, Y = pixel_to_court(xf, yf, H)
            if -MARGIN <= X <= W + MARGIN and -MARGIN <= Y <= L + MARGIN:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.circle(frame, (int(xf), int(yf)), 5, (0, 0, 255), -1)
                px, py = to_px(X, Y)
                if 0 <= px < MAP_W and 0 <= py < MAP_H:
                    heat[py, px] += 1.0

        left = cv2.resize(frame, (left_w, MAP_H))
        right = overlay_heatmap(court, heat, sigma=20, use_log=False)
        writer.write(np.hstack([left, right]))
        written += 1

    frame_idx += 1

cap.release()
writer.release()
print(f'Xong! Đã xuất {written} frame vào {OUT_VIDEO}')