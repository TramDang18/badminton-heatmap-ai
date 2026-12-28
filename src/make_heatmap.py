import csv
import os
import cv2
import numpy as np

# Kích thước sân chuẩn BWF (m) - phải khớp với select_corners.py
W, L = 5.18, 13.40
SCALE = 60
PAD = 1.0
MARGIN_X = 0.4   # lọc nhiễu ngang (sát hành lang đôi 0.46 m)
MARGIN_Y = 0.6   # giữ bước lùi đỡ cầu sau vạch cuối sân
CONF_MIN = 0.35

MAP_W = int((W + 2 * PAD) * SCALE)
MAP_H = int((L + 2 * PAD) * SCALE)

def to_px(x_m, y_m):
    return int(round((x_m + PAD) * SCALE)), int(round((y_m + PAD) * SCALE))

def pixel_to_court(x_foot, y_foot, H):
    pt = np.float32([[[x_foot, y_foot]]])
    res = cv2.perspectiveTransform(pt, H)[0][0]
    return float(res[0]), float(res[1])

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

    # Chỉ phủ màu ở vùng có di chuyển để nền sân xanh vẫn sạch và giống ảnh mẫu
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
    cnt_top = cnt_bot = cnt_drop = 0

    with open('outputs/positions.csv', 'r', newline='') as f:
        for row in csv.DictReader(f):
            if float(row.get('conf') or 1.0) < CONF_MIN:
                continue
            X, Y = pixel_to_court(float(row['x_foot']), float(row['y_foot']), H)
            if not (-MARGIN_X <= X <= W + MARGIN_X and -MARGIN_Y <= Y <= L + MARGIN_Y):
                cnt_drop += 1
                continue

            px, py = to_px(X, Y)
            if 0 <= px < MAP_W and 0 <= py < MAP_H:
                heat_all[py, px] += 1.0
                if Y < L / 2:
                    heat_top[py, px] += 1.0
                    cnt_top += 1
                else:
                    heat_bot[py, px] += 1.0
                    cnt_bot += 1

    court = draw_court()
    # Nếu chỗ đứng chờ giao cầu đỏ rực quá và làm mờ vùng khác, đổi use_log=True
    cv2.imwrite('outputs/heatmap_all.png', overlay_heatmap(court, heat_all, use_log=False))
    cv2.imwrite('outputs/heatmap_player_top.png', overlay_heatmap(court, heat_top, use_log=False))
    cv2.imwrite('outputs/heatmap_player_bottom.png', overlay_heatmap(court, heat_bot, use_log=False))

    print(f'Điểm hợp lệ -> Sân xa: {cnt_top} | Sân gần: {cnt_bot} | Đã lọc ngoài sân: {cnt_drop}')

if __name__ == '__main__':
    main()
    