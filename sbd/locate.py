"""Định vị lưới ô tròn của vùng số báo danh (SBD) trong ảnh.

Ý tưởng:
1. Tách mực in khỏi nền giấy bằng phép đóng hình thái (morphological closing)
   để ước lượng nền giấy, sau đó lấy các điểm tối hơn nền.
2. Mỗi thành phần liên thông của mực in là một ứng viên (lưới SBD, lưới mã đề,
   khung chữ, ...). Với từng ứng viên: xấp xỉ contour ngoài thành tứ giác rồi
   nắn phẳng (perspective warp) về hình chữ nhật.
3. Trong ảnh đã nắn phẳng, đường kẻ dọc được nhận ra bằng phép mở hình thái
   (morphological opening) với nhân dài theo chiều dọc: chỉ đường kẻ liền mạch
   mới sống sót, các ô tròn/chữ số bị loại. Số đường kẻ dọc cho biết số cột.
   Ứng viên hợp lệ phải có 10 hàng (10 đường kẻ ngang cách đều) và 4..9 cột.
4. Ưu tiên lưới 6 cột (đúng mẫu phiếu); nếu không có thì lấy lưới ngoài cùng bên
   trái.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

ROWS = 10  # 10 hàng tương ứng 10 chữ số 0..9
MIN_COLS = 4
MAX_COLS = 9
PREFERRED_COLS = 6  # phiếu mẫu: số báo danh gồm 6 chữ số
MARGIN = 4  # lề (px) thêm vào ảnh nắn phẳng để không cắt mất đường viền ngoài

# Ngưỡng profile để một cột/hàng được coi là có đường kẻ (sau phép mở hình thái).
# Đường kẻ thật cho profile ~0.95-1.0; các cột lân cận do nội suy chỉ ~0.6-0.8.
LINE_THRESHOLD = 0.85

# Các đường kẻ dọc phải cách đều nhau: độ lệch tối đa cho phép so với trung vị.
LINE_GAP_TOLERANCE = 0.3


class SBDNotFoundError(ValueError):
    """Không tìm thấy lưới số báo danh trong ảnh."""


@dataclass
class Grid:
    """Lưới ô tròn đã định vị."""

    quad: np.ndarray  # (4, 2) float32: 4 góc lưới trong ảnh gốc (tl, tr, br, bl)
    rows: int
    cols: int
    x_lines: list[float]  # toạ độ x các đường kẻ dọc trong ảnh nắn phẳng
    y_lines: list[float]  # toạ độ y các đường kẻ ngang trong ảnh nắn phẳng
    width: int  # kích thước lưới sau khi nắn phẳng (chưa kể lề)
    height: int
    to_rect: np.ndarray  # ma trận biến đổi ảnh gốc -> ảnh nắn phẳng
    to_source: np.ndarray  # ma trận nghịch đảo

    @property
    def rect_size(self) -> tuple[int, int]:
        return (self.width + 2 * MARGIN, self.height + 2 * MARGIN)

    def warp(self, image: np.ndarray, border_value: int = 255) -> np.ndarray:
        """Nắn phẳng ảnh theo lưới (dùng chung cho ảnh màu và ảnh mặt nạ)."""
        return cv2.warpPerspective(
            image,
            self.to_rect,
            self.rect_size,
            flags=cv2.INTER_LINEAR,
            borderValue=border_value,
        )


def to_bgr(image: np.ndarray) -> np.ndarray:
    """Chuẩn hoá ảnh đầu vào về ảnh BGR 3 kênh."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def ink_mask(gray: np.ndarray) -> np.ndarray:
    """Mặt nạ nhị phân của mực in (nét kẻ, ô tròn, chữ, vết tô)."""
    h, w = gray.shape
    k = min(31, max(9, (min(h, w) // 40) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    paper = float(np.percentile(gray, 90))
    darker = background.astype(np.int16) - gray.astype(np.int16)
    return np.where(darker > max(16.0, 0.07 * paper), 255, 0).astype(np.uint8)


def _order_quad(points: np.ndarray) -> np.ndarray:
    """Sắp xếp 4 điểm theo thứ tự: trên-trái, trên-phải, dưới-phải, dưới-trái."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype=np.float32,
    )


def _quad_from_contour(contour: np.ndarray) -> np.ndarray | None:
    """Xấp xỉ contour ngoài của một thành phần thành tứ giác (nếu có)."""
    perimeter = cv2.arcLength(contour, True)
    for eps in (0.01, 0.02, 0.03, 0.04, 0.05):
        approx = cv2.approxPolyDP(contour, eps * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return _order_quad(approx)
    return None


def _group_centers(profile: np.ndarray, threshold: float, max_gap: int = 2) -> list[float]:
    """Gom các vị trí có profile >= threshold thành từng cụm (mỗi cụm là 1 đường kẻ)."""
    idx = np.where(profile >= threshold)[0]
    if len(idx) == 0:
        return []
    groups = np.split(idx, np.where(np.diff(idx) > max_gap)[0] + 1)
    return [float(g.mean()) for g in groups]


def _grid_from_quad(component: np.ndarray, quad: np.ndarray) -> Grid | None:
    """Kiểm tra một thành phần mực in (đã xấp xỉ tứ giác) có phải lưới SBD không."""
    top = np.linalg.norm(quad[1] - quad[0])
    bottom = np.linalg.norm(quad[2] - quad[3])
    left = np.linalg.norm(quad[3] - quad[0])
    right = np.linalg.norm(quad[2] - quad[1])
    width = int(round((top + bottom) / 2))
    height = int(round((left + right) / 2))
    if width < 30 or height < 60:
        return None

    dst = np.array(
        [
            [MARGIN, MARGIN],
            [width + MARGIN, MARGIN],
            [width + MARGIN, height + MARGIN],
            [MARGIN, height + MARGIN],
        ],
        dtype=np.float32,
    )
    to_rect = cv2.getPerspectiveTransform(quad, dst)
    size = (width + 2 * MARGIN, height + 2 * MARGIN)
    mask = cv2.warpPerspective(
        component, to_rect, size, flags=cv2.INTER_LINEAR, borderValue=0
    )
    mask_h, mask_w = mask.shape

    # Đường kẻ dọc: phép mở với nhân dài theo chiều dọc (chỉ giữ nét liền mạch).
    v_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, max(5, int(round(mask_h * 0.3))))
    )
    v_open = cv2.morphologyEx(mask, cv2.MORPH_OPEN, v_kernel)
    x_lines = _group_centers((v_open > 0).sum(axis=0) / float(mask_h), LINE_THRESHOLD)
    cols = len(x_lines) - 1
    if not (MIN_COLS <= cols <= MAX_COLS):
        return None

    # Các đường kẻ dọc của lưới phải cách đều nhau. Nếu ảnh quá nhỏ/nhòe làm
    # đường kẻ bị tách thành nhiều cụm, khoảng cách sẽ chênh lệch lớn -> loại.
    gaps = np.diff(x_lines)
    median_gap = float(np.median(gaps))
    if np.max(np.abs(gaps - median_gap)) > LINE_GAP_TOLERANCE * median_gap:
        return None

    # 10 đường kẻ ngang (kể cả viền trên/dưới) phải cách đều và có mực gần như
    # liên tục trên toàn chiều rộng. Ảnh nắn phẳng đã khử phối cảnh nên các
    # đường ngang nằm đúng tại MARGIN + k * height / ROWS.
    row_ink = (mask > 0).sum(axis=1) / float(mask_w)
    tol = max(1, int(round(height * 0.012)))
    peaks = []
    for k in range(1, ROWS):
        y = int(round(MARGIN + k * height / ROWS))
        peaks.append(float(row_ink[max(0, y - tol) : y + tol + 1].max()))
    if np.mean(peaks) < 0.7 or min(peaks) < 0.5:
        return None

    y_lines = [MARGIN + k * height / ROWS for k in range(ROWS + 1)]
    return Grid(
        quad=quad,
        rows=ROWS,
        cols=cols,
        x_lines=x_lines,
        y_lines=y_lines,
        width=width,
        height=height,
        to_rect=to_rect,
        to_source=np.linalg.inv(to_rect),
    )


def find_sbd_grid(image: np.ndarray) -> Grid | None:
    """Tìm lưới số báo danh trong ảnh; trả về None nếu không có."""
    img = to_bgr(image)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = ink_mask(gray)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    candidates: list[tuple[int, Grid]] = []
    for i in range(1, count):
        x, y, w, h, _ = stats[i]
        if w < 25 or h < 50:
            continue
        component = np.where(labels == i, 255, 0).astype(np.uint8)
        contours, _ = cv2.findContours(
            component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        quad = _quad_from_contour(max(contours, key=cv2.contourArea))
        if quad is None:
            continue
        grid = _grid_from_quad(component, quad)
        if grid is not None:
            candidates.append((int(x), grid))

    if not candidates:
        return None
    # Ưu tiên lưới 6 cột (SBD); nếu nhiều lưới cùng loại thì lấy lưới bên trái.
    candidates.sort(key=lambda item: (item[1].cols != PREFERRED_COLS, item[0]))
    return candidates[0][1]


def locate_sbd_region(image: np.ndarray) -> tuple[int, int, int, int]:
    """Trả về hộp bao (x, y, w, h) của vùng số báo danh trong ảnh tờ giấy."""
    img = to_bgr(image)
    grid = find_sbd_grid(img)
    if grid is None:
        raise SBDNotFoundError("Không tìm thấy lưới số báo danh trong ảnh")
    h, w = img.shape[:2]
    x, y, bw, bh = cv2.boundingRect(grid.quad.astype(np.float32))
    pad = max(4, int(round(0.08 * max(bw, bh))))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
    return (x0, y0, x1 - x0, y1 - y0)


def crop_sbd_region(image: np.ndarray) -> np.ndarray:
    """Tự động cắt vùng số báo danh từ ảnh chụp toàn bộ tờ giấy thi."""
    x, y, w, h = locate_sbd_region(image)
    return image[y : y + h, x : x + w].copy()
