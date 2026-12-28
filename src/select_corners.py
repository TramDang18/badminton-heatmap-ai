import os
import cv2
import numpy as np

# Kích thước sân đánh đơn BWF (m): X từ 0 -> 5.18, Y từ 0 (xa) -> 13.40 (gần)
W, L = 5.18, 13.40
ALLEY = 0.46        # bề rộng hành lang đánh đôi mỗi bên
SCALE = 60          # 1 mét = 60 pixel trên bản đồ kiểm tra 2D
PAD = 1.0           # lề ngoài biên đơn (mét)

VIDEO_PATH = 'ten_video.webm.webm'
FRAME_IDX = 552     # mở thẳng quanh frame 552
SKIP_STEP = 150     # mỗi lần nhấn N tua tiến 150 frame

MAX_VIEW_W = 720    # chiều rộng tối đa phần ảnh sân (không dãn tỉ lệ)
MAX_VIEW_H = 680    # chiều cao tối đa cửa sổ (vừa màn hình laptop)
PANEL_W = 240       # bảng kính lúp 3x bên phải
ZOOM_CROP = 72      # vùng ảnh gốc cắt để phóng to vào kính lúp
ZOOM_BOX = 216      # kích thước ô kính lúp (216/72 = phóng to 3x)

OUT_SAMPLE = 'outputs/sample_frame.jpg'
OUT_H = 'outputs/homography.npy'
OUT_CHECK = 'outputs/warp_check.jpg'
WIN_NAME = 'Chon 4 goc san'

os.makedirs('outputs', exist_ok=True)

dst_meter = np.float32([
    [W / 2, 4.72],   # 1. Chữ T sân xa
    [W,     8.68],   # 2. Vạch giao cầu ngắn sân gần x biên dọc đơn PHẢI
    [W / 2, 12.64],  # 3. Ngã tư dưới (vạch chia đôi x vạch giao cầu dài đôi)
    [0.0,   8.68],   # 4. Vạch giao cầu ngắn sân gần x biên dọc đơn TRÁI
])

labels = [
    '1. T-xa',
    '2. SSL-Phai',
    '3. Nga-tu-duoi',
    '4. SSL-Trai',
]

cap = cv2.VideoCapture(VIDEO_PATH)
assert cap.isOpened(), f'Không mở được {VIDEO_PATH}'

frame_idx = 0
for _ in range(FRAME_IDX):
    if not cap.grab():
        break
    frame_idx += 1

ret, img = cap.read()
if not ret or img is None:
    cap.release()
    cap = cv2.VideoCapture(VIDEO_PATH)
    frame_idx = 0
    ret, img = cap.read()
assert ret and img is not None, f'Không đọc được frame từ {VIDEO_PATH}'

h, w = img.shape[:2]
points = []
use_crop = True
hover_pt = [w // 2, int(h * 0.7)]
view_state = {'base': None, 'y0': 0, 'scale': 1.0, 'disp_w': 0, 'disp_h': 0}

def rebuild_view():
    y0 = int(h * 0.45) if (use_crop and h > w) else 0
    crop_h = h - y0
    scale = min(MAX_VIEW_W / w, MAX_VIEW_H / crop_h)
    disp_w = int(round(w * scale))
    disp_h = int(round(crop_h * scale))

    view = cv2.resize(img[y0:h, 0:w], (disp_w, disp_h), interpolation=cv2.INTER_AREA)

    pts_disp = []
    for i, (ox, oy) in enumerate(points):
        dx = int(round(ox * scale))
        dy = int(round((oy - y0) * scale))
        pts_disp.append((dx, dy))
        if 0 <= dy < disp_h:
            cv2.circle(view, (dx, dy), 5, (0, 0, 255), -1)
            cv2.putText(view, labels[i], (dx + 6, max(15, dy - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    for i in range(1, len(pts_disp)):
        cv2.line(view, pts_disp[i - 1], pts_disp[i], (0, 255, 0), 2)
    if len(pts_disp) == 4:
        cv2.line(view, pts_disp[3], pts_disp[0], (0, 255, 0), 2)

    view_state.update({'base': view, 'y0': y0, 'scale': scale, 'disp_w': disp_w, 'disp_h': disp_h})

def draw_window():
    view = view_state['base']
    disp_w = view_state['disp_w']
    disp_h = view_state['disp_h']

    panel_h = max(disp_h, 470)
    canvas = np.zeros((panel_h, disp_w + PANEL_W, 3), dtype=np.uint8)
    canvas[:disp_h, :disp_w] = view

    hx, hy = hover_pt
    patch = cv2.getRectSubPix(img, (ZOOM_CROP, ZOOM_CROP), (float(hx), float(hy)))
    zoom = cv2.resize(patch, (ZOOM_BOX, ZOOM_BOX), interpolation=cv2.INTER_NEAREST)
    c = ZOOM_BOX // 2
    cv2.line(zoom, (c - 12, c), (c + 12, c), (0, 0, 255), 1)
    cv2.line(zoom, (c, c - 12), (c, c + 12), (0, 0, 255), 1)
    cv2.rectangle(zoom, (0, 0), (ZOOM_BOX - 1, ZOOM_BOX - 1), (180, 180, 180), 1)

    px0 = disp_w + (PANEL_W - ZOOM_BOX) // 2
    canvas[12:12 + ZOOM_BOX, px0:px0 + ZOOM_BOX] = zoom

    y_txt = 12 + ZOOM_BOX + 26
    info_lines = [
        f'Zoom 3x | ({hx}, {hy})',
        f'Frame: {frame_idx}',
        f'Da cham: {len(points)}/4',
        f'Tiep: {labels[len(points)] if len(points) < 4 else "Nhan ENTER"}',
        '---',
        'C: Cat san / Toan canh',
        'N: Doi frame (+150)',
        'R: Cham lai',
        'Enter/Space: Luu',
        'Q: Thoat',
    ]
    for line in info_lines:
        color = (0, 255, 255) if line.startswith('Tiep:') else (230, 230, 230)
        cv2.putText(canvas, line, (disp_w + 12, y_txt),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        y_txt += 22

    cv2.imshow(WIN_NAME, canvas)

def on_mouse(event, mx, my, flags, param):
    if mx >= view_state['disp_w'] or my >= view_state['disp_h']:
        return
    ox = max(0, min(w - 1, int(round(mx / view_state['scale']))))
    oy = max(0, min(h - 1, int(round(my / view_state['scale'])) + view_state['y0']))
    if event == cv2.EVENT_MOUSEMOVE:
        hover_pt[0], hover_pt[1] = ox, oy
        draw_window()
    elif event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append([ox, oy])
        hover_pt[0], hover_pt[1] = ox, oy
        print(f'Điểm {len(points)} ({labels[len(points) - 1]}): ({ox}, {oy})')
        rebuild_view()
        draw_window()

cv2.namedWindow(WIN_NAME, cv2.WINDOW_AUTOSIZE)
cv2.setMouseCallback(WIN_NAME, on_mouse)
rebuild_view()
draw_window()

print(f'Đang mở frame {frame_idx} ({w}x{h}) - giữ đúng tỉ lệ, đã cắt phần trần nhà')
print('Rê chuột soi tâm chữ thập đỏ ở ô Zoom 3x góc phải rồi click đủ 4 điểm!')

while True:
    key = cv2.waitKey(20) & 0xFF
    if key in (ord('r'), ord('R')):
        points.clear()
        rebuild_view()
        draw_window()
    elif key in (ord('c'), ord('C')):
        use_crop = not use_crop
        rebuild_view()
        draw_window()
    elif key in (ord('n'), ord('N')):
        grabbed = 0
        for _ in range(SKIP_STEP):
            if not cap.grab():
                break
            grabbed += 1
        ret, new_img = cap.read()
        if ret and new_img is not None:
            img = new_img
            h, w = img.shape[:2]
            frame_idx += grabbed + 1
            points.clear()
            rebuild_view()
            draw_window()
            print(f'Đã chuyển sang frame {frame_idx}')
        else:
            print('Đã gần cuối video, không tua thêm được.')
    elif key in (13, 32) and len(points) == 4:
        break
    elif key in (ord('q'), ord('Q')):
        cap.release()
        cv2.destroyAllWindows()
        raise SystemExit('Đã hủy.')

cap.release()
cv2.destroyAllWindows()

cv2.imwrite(OUT_SAMPLE, img)

src_pts = np.float32(points)
H = cv2.getPerspectiveTransform(src_pts, dst_meter)
np.save(OUT_H, H)

dst_px = np.float32([[(x + PAD) * SCALE, (y + PAD) * SCALE] for x, y in dst_meter])
H_px = cv2.getPerspectiveTransform(src_pts, dst_px)
warped = cv2.warpPerspective(img, H_px, (int((W + 2 * PAD) * SCALE), int((L + 2 * PAD) * SCALE)))

def m2p(x, y):
    return (int((x + PAD) * SCALE), int((y + PAD) * SCALE))

CYAN = (255, 255, 0)
ORANGE = (0, 165, 255)
RED = (0, 0, 255)

cv2.rectangle(warped, m2p(0, 0), m2p(W, L), CYAN, 1)
cv2.line(warped, m2p(-ALLEY, 0), m2p(-ALLEY, L), ORANGE, 1)
cv2.line(warped, m2p(W + ALLEY, 0), m2p(W + ALLEY, L), ORANGE, 1)
for y_line in (0.76, 4.72, 8.68, 12.64):
    cv2.line(warped, m2p(-ALLEY, y_line), m2p(W + ALLEY, y_line), CYAN, 1)
cv2.line(warped, m2p(-ALLEY, 6.70), m2p(W + ALLEY, 6.70), RED, 2)
cv2.line(warped, m2p(W / 2, 0), m2p(W / 2, 4.72), CYAN, 1)
cv2.line(warped, m2p(W / 2, 8.68), m2p(W / 2, L), CYAN, 1)
for x, y in dst_meter:
    cv2.circle(warped, m2p(x, y), 5, (0, 255, 0), -1)

cv2.imwrite(OUT_CHECK, warped)

print('src_pts =', points)
print(f'Đã lưu: {OUT_SAMPLE}, {OUT_H}, {OUT_CHECK}')