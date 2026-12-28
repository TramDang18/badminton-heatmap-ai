import os
import cv2
import numpy as np

# Kích thước sân đánh đơn BWF (m). Nếu click 4 góc ngoài cùng (đánh đôi) thì đổi W = 6.10
W, L = 5.18, 13.40
SCALE = 60          # 1 mét = 60 pixel trên bản đồ 2D
PAD = 1.0           # lề ngoài biên sân (mét)

IMG_PATH = 'outputs/sample_frame.jpg'
OUT_H = 'outputs/homography.npy'
OUT_CHECK = 'outputs/warp_check.jpg'

os.makedirs('outputs', exist_ok=True)
img = cv2.imread(IMG_PATH)
assert img is not None, f'Không mở được {IMG_PATH}'

display = img.copy()
points = []
labels = ['1. Tren-Trai', '2. Tren-Phai', '3. Duoi-Phai', '4. Duoi-Trai']

def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append([x, y])
        cv2.circle(display, (x, y), 6, (0, 0, 255), -1)
        cv2.putText(display, labels[len(points) - 1], (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if len(points) > 1:
            cv2.line(display, tuple(points[-2]), tuple(points[-1]), (0, 255, 0), 2)
        if len(points) == 4:
            cv2.line(display, tuple(points[3]), tuple(points[0]), (0, 255, 0), 2)
        cv2.imshow('Chon 4 goc san', display)

cv2.namedWindow('Chon 4 goc san', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Chon 4 goc san', 1280, 720)
cv2.setMouseCallback('Chon 4 goc san', on_mouse)
cv2.imshow('Chon 4 goc san', display)

print('Click đúng thứ tự: Trên-Trái → Trên-Phải → Dưới-Phải → Dưới-Trái')
print('Nhấn R để chọn lại, Enter/Space để lưu, Q để thoát.')

while True:
    key = cv2.waitKey(20) & 0xFF
    if key in (ord('r'), ord('R')):
        points.clear()
        display = img.copy()
        cv2.imshow('Chon 4 goc san', display)
    elif key in (13, 32) and len(points) == 4:
        break
    elif key in (ord('q'), ord('Q')):
        cv2.destroyAllWindows()
        raise SystemExit('Đã hủy.')

cv2.destroyAllWindows()

src_pts = np.float32(points)
dst_meter = np.float32([[0, 0], [W, 0], [W, L], [0, L]])
H = cv2.getPerspectiveTransform(src_pts, dst_meter)
np.save(OUT_H, H)

# Xuất ảnh thử phép chiếu để kiểm tra các vạch sân đã thẳng hình chữ nhật chưa
dst_px = np.float32([
    [PAD * SCALE, PAD * SCALE],
    [(W + PAD) * SCALE, PAD * SCALE],
    [(W + PAD) * SCALE, (L + PAD) * SCALE],
    [PAD * SCALE, (L + PAD) * SCALE]
])
H_px = cv2.getPerspectiveTransform(src_pts, dst_px)
warped = cv2.warpPerspective(img, H_px, (int((W + 2 * PAD) * SCALE), int((L + 2 * PAD) * SCALE)))
cv2.imwrite(OUT_CHECK, warped)

print('src_pts =', points)
print('Đã lưu:', OUT_H, 'và', OUT_CHECK)