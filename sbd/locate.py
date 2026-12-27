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
   Ứng viên hợp lệ phải có 10 hàng (các đường kẻ ngang cách đều) và đúng 6 cột.
4. Nếu nhiều lưới 6 cột cùng hợp lệ thì lấy lưới ngoài cùng bên trái.
5. Ảnh vùng SBD đã cắt thường nhỏ, nhân đóng mặc định có thể nhỏ hơn vết tô làm
   đứt nét kẻ trong mặt nạ mực in; khi đó thử lại với nhân lớn hơn.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

ROWS = 10  # 10 hàng tương ứng 10 chữ số 0..9
COLS = 6  # phiếu mẫu: số báo danh gồm đúng 6 chữ số
MARGIN = 4  # lề (px) thêm vào ảnh nắn phẳng để không cắt mất đường viền ngoài

# Các cỡ nhân tối thiểu của phép đóng, thử lần lượt từ nhỏ đến lớn.
MIN_KERNELS = (9, 19, 31)

# Ngưỡng profile để một cột/hàng được coi là có đường kẻ (sau phép mở hình thái).
# Đường kẻ thật cho profile ~0.95-1.0 khi ảnh rõ; ở ảnh nhỏ bị xoay/nén, "lõi"
# đường kẻ có thể chỉ còn ~0.8-0.9, còn các cột lân cận do nội suy chỉ ~0.5-0.75.
LINE_THRESHOLD = 0.80

# Dung sai khớp cụm đường kẻ dọc vào lưới đều 6 cột, tính theo bước cột (width/6).
# Đo trên ảnh mẫu: lưới rõ lệch ≤ 0.07 bước cột; ảnh nhỏ bị xoay/nén tới ~0.22;
# lưới 7-9 cột lệch ≥ 0.25 bước cột nên bị loại.
LATTICE_TOLERANCE = 0.24

# Phát hiện ảnh tờ phiếu bị xoay 180 độ: dải khung ghi 6 chữ số nằm ngay trên
# lưới SBD (mật độ mực ~0.19), còn dải ngay dưới lưới là giấy trắng (~0.00).
ORIENT_MIN_INK = 0.06  # mật độ mực tối thiểu của dải khung ghi số
ORIENT_MAX_BLANK = 0.04  # mật độ mực tối đa cho phép của dải trống
STRIP_DARK_RATIO = 0.82  # ngưỡng tối (so với nền giấy) khi đo mực ở dải


class SBDNotFoundError(ValueError):
    """Không tìm thấy lưới số báo danh trong ảnh."""


class SBDUnreadableError(ValueError):
    """Tìm thấy lưới nhưng không đọc được số báo danh (quá nhiều ô bị đánh dấu)."""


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
    """Chuẩn hoá ảnh đầu vào về ảnh BGR 3 kênh; báo ValueError nếu không hợp lệ."""
    if image is None:
        raise ValueError("Ảnh đầu vào là None")
    img = np.asarray(image)
    if img.size == 0:
        raise ValueError("Ảnh đầu vào rỗng")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3:
        channels = img.shape[2]
        if channels == 1:
            return cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
        if channels == 3:
            return img
        if channels == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    raise ValueError(f"Ảnh phải có 1, 3 hoặc 4 kênh màu; nhận được shape={img.shape}")


def ink_mask(gray: np.ndarray, min_k: int = 9) -> np.ndarray:
    """Mặt nạ nhị phân của mực in (nét kẻ, ô tròn, chữ, vết tô).

    min_k là cỡ nhân tối thiểu của phép đóng dùng để ước lượng nền giấy; nhân
    phải lớn hơn vết tô lớn nhất, nếu không vết tô sẽ bị loại khỏi mặt nạ.
    """
    h, w = gray.shape
    k = min(31, max(min_k, (min(h, w) // 40) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    paper = float(np.percentile(gray, 90))
    darker = background.astype(np.int16) - gray.astype(np.int16)
    return np.where(darker > max(16.0, 0.07 * paper), 255, 0).astype(np.uint8)


def _dst_rect(width: int, height: int) -> np.ndarray:
    """4 điểm đích của lưới trong ảnh nắn phẳng (kèm lề MARGIN)."""
    return np.array(
        [
            [MARGIN, MARGIN],
            [width + MARGIN, MARGIN],
            [width + MARGIN, height + MARGIN],
            [MARGIN, height + MARGIN],
        ],
        dtype=np.float32,
    )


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


def _fit_column_lattice(clusters: list[float], width: int) -> list[float] | None:
    """Khớp các cụm đường kẻ dọc vào lưới đều COLS cột.

    Sau khi nắn phẳng, COLS + 1 đường kẻ dọc nằm tại MARGIN + k·width/COLS.
    Mỗi vị trí mong đợi phải có một cụm cách nó không quá LATTICE_TOLERANCE lần
    bước cột; các cụm thừa (nhiễu do ảnh nhỏ/xoay/nén) bị bỏ qua. Trả về
    COLS + 1 vị trí đường kẻ, hoặc None nếu thiếu đường kẻ nào.
    """
    if not clusters:
        return None
    step = width / COLS
    tolerance = LATTICE_TOLERANCE * step
    matched: list[float] = []
    for k in range(COLS + 1):
        expected = MARGIN + k * step
        nearest = min(clusters, key=lambda value: abs(value - expected))
        if abs(nearest - expected) > tolerance:
            return None
        matched.append(float(nearest))
    if any(b <= a for a, b in zip(matched, matched[1:])):
        return None
    # Không được có cụm đường kẻ nào lạc quá xa mọi đường kẻ đã khớp (nửa bước
    # cột): nếu có nghĩa là lưới có nhiều hơn COLS cột (ví dụ lưới 7-8 cột).
    for center in clusters:
        if min(abs(center - line) for line in matched) > 0.5 * step:
            return None
    return matched


def _grid_from_quad(component: np.ndarray, quad: np.ndarray) -> Grid | None:
    """Kiểm tra một thành phần mực in (đã xấp xỉ tứ giác) có phải lưới SBD không.

    component và quad cùng hệ toạ độ (ảnh gốc hoặc ảnh cắt theo hộp bao).
    """
    top = np.linalg.norm(quad[1] - quad[0])
    bottom = np.linalg.norm(quad[2] - quad[3])
    left = np.linalg.norm(quad[3] - quad[0])
    right = np.linalg.norm(quad[2] - quad[1])
    width = int(round((top + bottom) / 2))
    height = int(round((left + right) / 2))
    if width < 30 or height < 60:
        return None

    to_rect = cv2.getPerspectiveTransform(quad, _dst_rect(width, height))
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
    clusters = _group_centers((v_open > 0).sum(axis=0) / float(mask_h), LINE_THRESHOLD)
    x_lines = _fit_column_lattice(clusters, width)
    if x_lines is None:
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
        cols=COLS,
        x_lines=x_lines,
        y_lines=y_lines,
        width=width,
        height=height,
        to_rect=to_rect,
        to_source=np.linalg.inv(to_rect),
    )


def _find_grid(image: np.ndarray, min_k: int) -> Grid | None:
    """Tìm lưới SBD với một cỡ nhân tối thiểu cho trước của phép đóng."""
    img = to_bgr(image)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = ink_mask(gray, min_k)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    candidates: list[tuple[int, Grid]] = []
    for i in range(1, count):
        x, y, w, h, _ = stats[i]
        if w < 25 or h < 50:
            continue
        # Chỉ dựng mặt nạ trong hộp bao của thành phần (không cấp phát cả ảnh).
        component = np.where(labels[y : y + h, x : x + w] == i, 255, 0).astype(np.uint8)
        contours, _ = cv2.findContours(
            component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        quad = _quad_from_contour(max(contours, key=cv2.contourArea))
        if quad is None:
            continue
        grid = _grid_from_quad(component, quad)
        if grid is None:
            continue
        # Đổi tứ giác và ma trận biến đổi từ toạ độ hộp bao về toạ độ ảnh gốc.
        quad_full = quad + np.array([x, y], dtype=np.float32)
        grid.quad = quad_full
        grid.to_rect = cv2.getPerspectiveTransform(
            quad_full, _dst_rect(grid.width, grid.height)
        )
        grid.to_source = np.linalg.inv(grid.to_rect)
        candidates.append((int(x), grid))

    if not candidates:
        return None
    # Nhiều lưới 6 cột cùng hợp lệ (hiếm) thì lấy lưới ngoài cùng bên trái.
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def find_sbd_grid(image: np.ndarray) -> Grid | None:
    """Tìm lưới số báo danh (6 cột, 10 hàng) trong ảnh; trả về None nếu không có.

    Ảnh vùng SBD đã cắt thường nhỏ nên nhân đóng mặc định (9 px) có thể nhỏ hơn
    vết tô, làm đứt nét kẻ trong mặt nạ mực in. Khi đó thử lại với nhân lớn hơn
    trước khi kết luận ảnh không có lưới.
    """
    img = to_bgr(image)
    for min_k in MIN_KERNELS:
        grid = _find_grid(img, min_k)
        if grid is not None:
            return grid
    return None


def region_from_grid(grid: Grid, image_shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """Hộp bao (x, y, w, h) của vùng SBD quanh lưới, nới thêm 8% cạnh lớn nhất."""
    h, w = image_shape[:2]
    x, y, bw, bh = cv2.boundingRect(grid.quad.astype(np.float32))
    pad = max(4, int(round(0.08 * max(bw, bh))))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
    return (x0, y0, x1 - x0, y1 - y0)


def locate_sbd_region(image: np.ndarray) -> tuple[int, int, int, int]:
    """Trả về hộp bao (x, y, w, h) của vùng số báo danh trong ảnh tờ giấy."""
    img = to_bgr(image)
    grid = find_sbd_grid(img)
    if grid is None:
        raise SBDNotFoundError("Không tìm thấy lưới số báo danh trong ảnh")
    return region_from_grid(grid, img.shape)


def crop_sbd_region(image: np.ndarray) -> np.ndarray:
    """Tự động cắt vùng số báo danh từ ảnh chụp toàn bộ tờ giấy thi."""
    x, y, w, h = locate_sbd_region(image)
    return image[y : y + h, x : x + w].copy()


def _box_strip_ink(gray: np.ndarray, grid: Grid, above: bool) -> float:
    """Mật độ mực ở dải ngay trên/dưới lưới (nơi phiếu mẫu có khung ghi 6 số)."""
    cell_h = grid.height / grid.rows
    width, height = grid.rect_size
    oy = int(round(1.6 * cell_h))
    shift = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, float(oy)], [0.0, 0.0, 1.0]])
    extended = cv2.warpPerspective(
        gray,
        shift @ grid.to_rect,
        (width, height + 2 * oy),
        flags=cv2.INTER_LINEAR,
        borderValue=255,
    )
    top = MARGIN + oy
    bottom = top + grid.height
    x0, x1 = int(round(grid.x_lines[0])), int(round(grid.x_lines[-1]))
    if above:
        y0, y1 = top - 1.45 * cell_h, top - 0.45 * cell_h
    else:
        y0, y1 = bottom + 0.45 * cell_h, bottom + 1.45 * cell_h
    strip = extended[max(0, int(round(y0))) : int(round(y1)), x0:x1]
    if strip.size == 0:
        return 0.0
    paper = float(np.percentile(extended[top:bottom, x0:x1], 90))
    return float((strip < paper * STRIP_DARK_RATIO).mean())


def is_upside_down(image: np.ndarray, grid: Grid) -> bool:
    """Đoán ảnh tờ phiếu có bị xoay 180 độ hay không.

    Phiếu mẫu có dải khung ghi 6 chữ số nằm ngay trên lưới SBD và khoảng giấy
    trắng ngay dưới lưới. Nếu dải dưới có mực còn dải trên trắng thì ảnh đang
    bị lộn ngược.
    """
    img = to_bgr(image)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    above = _box_strip_ink(gray, grid, above=True)
    below = _box_strip_ink(gray, grid, above=False)
    return below >= ORIENT_MIN_INK and above <= ORIENT_MAX_BLANK
