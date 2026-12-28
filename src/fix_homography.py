import cv2
import numpy as np

W, L = 5.18, 13.40
ALLEY = 0.46
SCALE = 60
PAD = 1.0

SAMPLE_PATH = 'outputs/sample_frame.jpg'
OUT_H = 'outputs/homography.npy'
OUT_CHECK = 'outputs/warp_check.jpg'
WIN_NAME = 'Chinh 4 diem Homography'

img = cv2.imread(SAMPLE_PATH)
assert img is not None, f'Khong mo duoc {SAMPLE_PATH}'
h, w = img.shape[:2]

# Toa do hien tai tren frame 6441 (1080x1920)
pts = [
    [586, 1192],  # 1. T-xa
    [957, 1293],  # 2. SSL-Phai
    [585, 1693],  # 3. Nga-tu-duoi
    [229, 1288],  # 4. SSL-Trai
]
names = ['1. T-xa', '2. SSL-Phai', '3. Nga-tu-duoi', '4. SSL-Trai']

dst_meter = np.float32([
    [W / 2, 4.72],
    [W,     8.68],
    [W / 2, 12.64],
    [0.0,   8.68],
])
dst_px = np.float32([[(x + PAD) * SCALE, (y + PAD) * SCALE] for x, y in dst_meter])
warp_full_w = int((W + 2 * PAD) * SCALE)   # 430
warp_full_h = int((L + 2 * PAD) * SCALE)   # 924

def m2p(x, y):
    return (int((x + PAD) * SCALE), int((y + PAD) * SCALE))

def make_warp(current_pts):
    src = np.float32(current_pts)
    H_px = cv2.getPerspectiveTransform(src, dst_px)
    warped = cv2.warpPerspective(img, H_px, (warp_full_w, warp_full_h))
    CYAN, ORANGE, RED = (255, 255, 0), (0, 165, 255), (0, 0, 255)
    cv2.rectangle(warped, m2p(0, 0), m2p(W, L), CYAN, 1)
    cv2.line(warped, m2p(-ALLEY, 0), m2p(-ALLEY, L), ORANGE, 1)
    cv2.line(warped, m2p(W + ALLEY, 0), m2p(W + ALLEY, L), ORANGE, 1)
    for y_line in (0.76, 4.72, 8.68, 12.64):
        cv2.line(warped, m2p(-ALLEY, y_line), m2p(W + ALLEY, y_line), CYAN, 1)
    cv2.line(warped, m2p(-ALLEY, 6.70), m2p(W + ALLEY, 6.70), RED, 2)
    cv2.line(warped, m2p(W / 2, 0), m2p(W / 2, 4.72), CYAN, 1)
    cv2.line(warped, m2p(W / 2, 8.68), m2p(W / 2, L), CYAN, 1)
    for x, y in dst_meter:
        cv2.circle(warped, m2p(x, y), 4, (0, 255, 0), -1)
    return warped

CROP_R = 60          # vung cat quanh diem dang chon (120x120 px)
ZOOM_S = 380         # kich thuoc o zoom ben trai
WARP_H = 620
WARP_W = int(round(warp_full_w * WARP_H / warp_full_h))
PAD_X = 16
CANVAS_W = ZOOM_S + WARP_W + PAD_X * 3
CANVAS_H = WARP_H + 20

active = 0
crop_center = [float(pts[0][0]), float(pts[0][1])]

def render():
    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    cx, cy = crop_center
    size = CROP_R * 2
    patch = cv2.getRectSubPix(img, (size, size), (cx, cy))
    zoom = cv2.resize(patch, (ZOOM_S, ZOOM_S), interpolation=cv2.INTER_LINEAR)

    px, py = pts[active]
    zx = int(round((px - (cx - CROP_R)) * ZOOM_S / size))
    zy = int(round((py - (cy - CROP_R)) * ZOOM_S / size))
    if 0 <= zx < ZOOM_S and 0 <= zy < ZOOM_S:
        cv2.line(zoom, (zx - 12, zy), (zx + 12, zy), (0, 0, 255), 1)
        cv2.line(zoom, (zx, zy - 12), (zx, zy + 12), (0, 0, 255), 1)
        cv2.circle(zoom, (zx, zy), 3, (0, 255, 0), -1)

    canvas[10:10 + ZOOM_S, PAD_X:PAD_X + ZOOM_S] = zoom
    cv2.rectangle(canvas, (PAD_X, 10), (PAD_X + ZOOM_S - 1, 10 + ZOOM_S - 1), (180, 180, 180), 1)

    info = [
        f'Dang chon: {names[active]} = ({px}, {py})',
        '---',
        '1/2/3/4 : Doi diem can chinh',
        'Mui ten : Nhich tung 1 px',
        'Click o trai : Dat lai nhanh',
        'Enter / Space : Luu file moi',
        'Q : Thoat khong luu',
    ]
    yt = 10 + ZOOM_S + 26
    for line in info:
        col = (0, 255, 255) if line.startswith('Dang chon') else (230, 230, 230)
        cv2.putText(canvas, line, (PAD_X, yt), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
        yt += 24

    warped = make_warp(pts)
    wview = cv2.resize(warped, (WARP_W, WARP_H), interpolation=cv2.INTER_AREA)
    wx0 = PAD_X * 2 + ZOOM_S
    canvas[10:10 + WARP_H, wx0:wx0 + WARP_W] = wview
    cv2.rectangle(canvas, (wx0, 10), (wx0 + WARP_W - 1, 10 + WARP_H - 1), (180, 180, 180), 1)

    cv2.imshow(WIN_NAME, canvas)

def on_mouse(event, mx, my, flags, param):
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    if PAD_X <= mx < PAD_X + ZOOM_S and 10 <= my < 10 + ZOOM_S:
        size = CROP_R * 2
        cx, cy = crop_center
        ox = int(round((mx - PAD_X) * size / ZOOM_S + (cx - CROP_R)))
        oy = int(round((my - 10) * size / ZOOM_S + (cy - CROP_R)))
        pts[active][0] = max(0, min(w - 1, ox))
        pts[active][1] = max(0, min(h - 1, oy))
        render()

cv2.namedWindow(WIN_NAME, cv2.WINDOW_AUTOSIZE)
cv2.setMouseCallback(WIN_NAME, on_mouse)
render()

KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT = 2490368, 2621440, 2424832, 2555904

while True:
    k = cv2.waitKeyEx(20)
    if k == -1:
        continue
    if k in (ord('1'), ord('2'), ord('3'), ord('4')):
        active = k - ord('1')
        crop_center = [float(pts[active][0]), float(pts[active][1])]
        render()
    elif k == KEY_UP:
        pts[active][1] = max(0, pts[active][1] - 1)
        render()
    elif k == KEY_DOWN:
        pts[active][1] = min(h - 1, pts[active][1] + 1)
        render()
    elif k == KEY_LEFT:
        pts[active][0] = max(0, pts[active][0] - 1)
        render()
    elif k == KEY_RIGHT:
        pts[active][0] = min(w - 1, pts[active][0] + 1)
        render()
    elif k in (13, 32):
        break
    elif k in (ord('q'), ord('Q'), 27):
        cv2.destroyAllWindows()
        raise SystemExit('Da huy, khong ghi de file cu.')

cv2.destroyAllWindows()

src_pts = np.float32(pts)
H = cv2.getPerspectiveTransform(src_pts, dst_meter)
np.save(OUT_H, H)
cv2.imwrite(OUT_CHECK, make_warp(pts))

print('src_pts =', pts)
print(f'Da cap nhat: {OUT_H} va {OUT_CHECK}')