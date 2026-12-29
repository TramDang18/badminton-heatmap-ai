import csv
import os
from collections import defaultdict
import cv2
import numpy as np

# Kích thước sân chuẩn BWF (m) - phải khớp với select_corners.py
W, L = 5.18, 13.40
SCALE = 60
PAD = 1.0
MARGIN_X = 0.4        # lọc nhiễu ngang (sát hành lang đôi 0.46 m)
MARGIN_Y = 0.6        # giữ bước lùi đỡ cầu sau vạch cuối sân

# Ngưỡng hậu xử lý lọc nhiễu MOG2 + PlayerCNN (khung 1080x1920)
CONF_MIN = 0.90       # đa số mẫu đúng ở 0.96-1.00
MAX_BW = 480          # loại mảng nhiễu quá rộng chạm biên (500-666 px)
MAX_ASPECT = 1.8      # loại hộp bẹt nằm ngang (bw / bh > 1.8)
MERGE_GAP_X = 90      # gộp mảnh tách ngang (vd: 2 chân khi đứng rộng)
MERGE_GAP_Y = 50      # gộp mảnh tách dọc (vd: thân và chân cách nhau 20 px)
MIN_H_TOP = 50        # VĐV sân xa thực tế cao khoảng 66-114 px
MIN_H_BOT_MID = 80    # nửa sân gần đứng sát lưới (y_foot < 1500)
MIN_H_BOT_NEAR = 170  # nửa sân gần vùng đáy (y_foot >= 1500)
MAX_Y1_BOT = 1180     # loại hộp sân gần mất thân trên / dư ảnh bóng sàn (y_foot >= 1450)

MAP_W = int((W + 2 * PAD) * SCALE)
MAP_H = int((L + 2 * PAD) * SCALE)

def to_px(x_m, y_m):
    return int(round((x_m + PAD) * SCALE)), int(round((y_m + PAD) * SCALE))

def pixel_to_court(x_foot, y_foot, H):
    pt = np.float32([[[x_foot, y_foot]]])
    res = cv2.perspectiveTransform(pt, H)[0][0]
    return float(res[0]), float(res[1])

def in_court_margin(X, Y):
    return (-MARGIN_X <= X <= W + MARGIN_X) and (-MARGIN_Y <= Y <= L + MARGIN_Y)

def merge_boxes(boxes, gap_x=MERGE_GAP_X, gap_y=MERGE_GAP_Y, max_bw=MAX_BW):
    merged = [dict(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        out = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            cur = merged[i]
            used[i] = True
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                nxt = merged[j]
                x_gap = max(0.0, max(cur['x1'], nxt['x1']) - min(cur['x2'], nxt['x2']))
                y_gap = max(0.0, max(cur['y1'], nxt['y1']) - min(cur['y2'], nxt['y2']))
                new_x1 = min(cur['x1'], nxt['x1'])
                new_x2 = max(cur['x2'], nxt['x2'])
                if x_gap <= gap_x and y_gap <= gap_y and (new_x2 - new_x1) <= max_bw:
                    new_y1 = min(cur['y1'], nxt['y1'])
                    new_y2 = max(cur['y2'], nxt['y2'])
                    cur = {
                        'frame': cur['frame'],
                        'time_sec': cur['time_sec'],
                        'x1': new_x1,
                        'y1': new_y1,
                        'x2': new_x2,
                        'y2': new_y2,
                        'x_foot': (new_x1 + new_x2) / 2.0,
                        'y_foot': new_y2,
                        'conf': max(cur['conf'], nxt['conf']),
                        'class': cur['class'],
                    }
                    used[j] = True
                    changed = True
            out.append(cur)
        merged = out
    return merged

def draw_court():
    img = np.full((MAP_H, MAP_W, 3), (62, 128, 48), dtype=np.uint8)
    white = (240, 240, 240)
    t = 2

    # Biên ngoài sân
    cv2.rectangle(img, to_px(0, 0), to_px(W, L), white, t)
    # Lưới giữa sân (Y = 6.7m)
    cv2.line(img, to_px(-0.2, L / 2), to_px(W + 0.2, L / 2), (255, 255, 255), 3)
    # Vạch giao cầu ngắn (cách lưới 1.98m)
    y_top_srv = L / 2 - 1.98
    y_bot_srv = L / 2 + 1.98
    cv2.line(img, to_px(0, y_top_srv), to_px(W, y_top_srv), white, t)
    cv2.line(img, to_px(0, y_bot_srv), to_px(W, y_bot_srv), white, t)
    # Vạch giữa chia 2 ô giao cầu
    cv2.line(img, to_px(W / 2, 0), to_px(W / 2, y_top_srv), white, t)
    cv2.line(img, to_px(W / 2, y_bot_srv), to_px(W / 2, L), white, t)
    # Vạch giao cầu dài đánh đôi (cách biên cuối 0.76m)
    cv2.line(img, to_px(0, 0.76), to_px(W, 0.76), white, 1)
    cv2.line(img, to_px(0, L - 0.76), to_px(W, L - 0.76), white, 1)
    return img

def overlay_heatmap(court_img, heat, sigma=20, use_log=False):
    if heat.max() <= 0:
        return court_img.copy()

    h = np.log1p(heat) if use_log else heat.copy()
    h_blur = cv2.GaussianBlur(h, (0, 0), sigmaX=sigma, sigmaY=sigma)
    h_norm = cv2.normalize(h_blur, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    h_color = cv2.applyColorMap(h_norm, cv2.COLORMAP_JET)

    # Chỉ phủ màu ở vùng có di chuyển để nền sân xanh vẫn sạch
    alpha = np.clip((h_norm.astype(np.float32) - 5.0) / 40.0, 0.0, 1.0) * 0.68
    alpha = alpha[:, :, None]
    out = court_img.astype(np.float32) * (1 - alpha) + h_color.astype(np.float32) * alpha
    return out.astype(np.uint8)

def main():
    H = np.load('outputs/homography.npy')
    os.makedirs('outputs', exist_ok=True)

    heat_all = np.zeros((MAP_H, MAP_W), dtype=np.float32)
    heat_top = np.zeros((MAP_H, MAP_W), dtype=np.float32)
    heat_bot = np.zeros((MAP_H, MAP_W), dtype=np.float32)

    cnt_raw = 0
    cnt_drop_conf = 0
    cnt_drop_box = 0
    cnt_drop_court = 0
    cnt_dedup = 0
    cnt_drop_y1 = 0
    cnt_drop_persp = 0
    cnt_drop_post = 0
    cnt_top = 0
    cnt_bot = 0

    grouped = defaultdict(list)

    with open('outputs/positions.csv', 'r', newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            cnt_raw += 1
            conf = float(row.get('conf') or 1.0)
            if conf < CONF_MIN:
                cnt_drop_conf += 1
                continue

            x1 = float(row['x1'])
            y1 = float(row['y1'])
            x2 = float(row['x2'])
            y2 = float(row['y2'])
            bw = x2 - x1
            bh = y2 - y1
            if bw <= 0 or bh <= 0 or bw > MAX_BW or (bw / bh) > MAX_ASPECT:
                cnt_drop_box += 1
                continue

            x_foot = float(row['x_foot'])
            y_foot = float(row['y_foot'])
            X, Y = pixel_to_court(x_foot, y_foot, H)
            if not in_court_margin(X, Y):
                cnt_drop_court += 1
                continue

            frame_id = int(float(row['frame']))
            side = 'top' if Y < L / 2 else 'bot'
            grouped[(frame_id, side)].append({
                'frame': frame_id,
                'time_sec': row.get('time_sec', ''),
                'x1': x1,
                'y1': y1,
                'x2': x2,
                'y2': y2,
                'x_foot': x_foot,
                'y_foot': y_foot,
                'conf': conf,
                'class': row.get('class', 'player'),
            })

    clean_rows = []
    for (frame_id, side) in sorted(grouped.keys()):
        boxes = grouped[(frame_id, side)]
        cnt_dedup += len(boxes) - 1

        merged = merge_boxes(boxes)
        best = max(merged, key=lambda b: (b['x2'] - b['x1']) * (b['y2'] - b['y1']))

        bh = best['y2'] - best['y1']
        if side == 'top':
            if bh < MIN_H_TOP:
                cnt_drop_persp += 1
                continue
        else:
            if best['y_foot'] >= 1450 and best['y1'] > MAX_Y1_BOT:
                cnt_drop_y1 += 1
                continue
            min_h = MIN_H_BOT_NEAR if best['y_foot'] >= 1500 else MIN_H_BOT_MID
            if bh < min_h:
                cnt_drop_persp += 1
                continue

        X, Y = pixel_to_court(best['x_foot'], best['y_foot'], H)
        if not in_court_margin(X, Y):
            cnt_drop_post += 1
            continue

        px, py = to_px(X, Y)
        if not (0 <= px < MAP_W and 0 <= py < MAP_H):
            cnt_drop_post += 1
            continue

        heat_all[py, px] += 1.0
        if Y < L / 2:
            heat_top[py, px] += 1.0
            cnt_top += 1
        else:
            heat_bot[py, px] += 1.0
            cnt_bot += 1

        clean_rows.append({
            'frame': best['frame'],
            'time_sec': best['time_sec'],
            'x1': int(round(best['x1'])),
            'y1': int(round(best['y1'])),
            'x2': int(round(best['x2'])),
            'y2': int(round(best['y2'])),
            'x_foot': f"{best['x_foot']:.1f}",
            'y_foot': f"{best['y_foot']:.1f}",
            'conf': f"{best['conf']:.4f}",
            'class': best['class'],
        })

    # Lưu bản CSV đã lọc để make_comparison_video.py dùng chung (không ghi đè file gốc)
    fieldnames = ['frame', 'time_sec', 'x1', 'y1', 'x2', 'y2', 'x_foot', 'y_foot', 'conf', 'class']
    with open('outputs/positions_clean.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(clean_rows)

    court = draw_court()
    cv2.imwrite('outputs/heatmap_all.png', overlay_heatmap(court, heat_all, use_log=False))
    cv2.imwrite('outputs/heatmap_player_top.png', overlay_heatmap(court, heat_top, use_log=False))
    cv2.imwrite('outputs/heatmap_player_bottom.png', overlay_heatmap(court, heat_bot, use_log=False))

    print(f'Tổng dòng CSV gốc              : {cnt_raw}')
    print(f'- Loại do conf < {CONF_MIN:.2f}          : {cnt_drop_conf}')
    print(f'- Loại do rộng/tỉ lệ lỗi       : {cnt_drop_box}')
    print(f'- Loại ngoài sân (Homography)  : {cnt_drop_court}')
    print(f'- Gộp mảnh / trùng nửa sân     : {cnt_dedup}')
    print(f'- Loại box mất thân trên/bóng  : {cnt_drop_y1}')
    print(f'- Loại do cao thấp phối cảnh   : {cnt_drop_persp}')
    print(f'- Loại biên sau gộp            : {cnt_drop_post}')
    print(f'Điểm hợp lệ cuối -> Sân xa: {cnt_top} | Sân gần: {cnt_bot} | Tổng: {cnt_top + cnt_bot}')
    print('Đã lưu: outputs/positions_clean.csv')

if __name__ == '__main__':
    main()
    