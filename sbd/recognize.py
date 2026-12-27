"""Nhận diện các ô được tô và suy ra chuỗi số báo danh."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .locate import (
    SBDNotFoundError,
    SBDUnreadableError,
    Grid,
    find_sbd_grid,
    is_upside_down,
    region_from_grid,
    to_bgr,
)

# Một ô được coi là "đã tô" khi tỉ lệ điểm ảnh tối (không phải màu hồng của
# nét in) trong lòng ô >= ngưỡng này. Ô trống thực tế cho giá trị ~0.0,
# ô được tô cho ~0.4-0.6 (bút chì) đến ~0.9-1.0 (bút mực đen tô kín).
MARK_THRESHOLD = 0.30

# Điểm ảnh được coi là "tối" khi độ xám < DARK_RATIO * độ xám nền giấy cục bộ.
# 0.83 bắt được cả vết bút chì nhạt (xám ~210 trên giấy trắng 255).
DARK_RATIO = 0.83

# Một cột bị đánh dấu nhiều ô: chỉ chọn ô đậm nhất khi độ đậm của nó gấp ít
# nhất AMBIGUITY_RATIO lần ô kế tiếp; nếu không thì cột đó là '*' (mơ hồ).
AMBIGUITY_RATIO = 1.5

# Số ô "đã tô" tối đa = MAX_MARKS_FACTOR * số cột. Vượt quá nghĩa là ảnh bị
# mất màu mực in (ví dụ ảnh xám) hoặc không phải phiếu SBD.
MAX_MARKS_FACTOR = 2

# Ngưỡng nhận biết mực in màu hồng/đỏ (nét kẻ, ô tròn, chữ số in sẵn).
PINK_RG = 35  # kênh đỏ trội hơn kênh lục
PINK_RB = 15  # kênh đỏ trội hơn kênh lam

# Bỏ qua viền ngoài của mỗi ô khi tính mật độ tô (tránh dính đường kẻ ô).
INNER_MARGIN = 0.18

# Cỡ nhân ước lượng nền giấy cục bộ = BACKGROUND_FACTOR * chiều cao ô.
BACKGROUND_FACTOR = 1.6

# recognize_auto: ảnh được coi là "cả tờ" khi diện tích lưới SBD chiếm chưa tới
# tỉ lệ này diện tích ảnh; ngược lại coi là ảnh vùng SBD đã cắt.
AUTO_SHEET_GRID_RATIO = 0.5


@dataclass(frozen=True)
class Mark:
    """Một ô được đánh dấu."""

    row: int  # hàng 0..9 = chữ số được chọn
    col: int  # cột 0..cols-1 (0 là chữ số ngoài cùng bên trái)
    x: float  # hoành độ tâm vết tô trong ảnh đầu vào
    y: float  # tung độ tâm vết tô trong ảnh đầu vào
    score: float  # mật độ tô trong lòng ô (0..1)


@dataclass
class SBDResult:
    """Kết quả nhận diện số báo danh."""

    text: str  # chuỗi SBD: chữ số, '?' nếu cột trống, '*' nếu cột mơ hồ
    marks: list[Mark]  # toạ độ các ô được đánh dấu (theo thứ tự hàng, cột)
    scores: np.ndarray  # ma trận (10, cols) mật độ tô của từng ô
    cols: int  # số cột của lưới
    quad: np.ndarray  # (4, 2) 4 góc lưới trong ảnh đầu vào
    region: tuple[int, int, int, int] | None = field(default=None)
    # region = (x, y, w, h) vùng SBD đã cắt, chỉ có khi nhận diện từ tờ giấy

    def to_dict(self) -> dict:
        """Chuyển kết quả sang dict để in JSON / lưu trữ."""
        return {
            "text": self.text,
            "cols": self.cols,
            "marks": [
                {
                    "row": m.row,
                    "col": m.col,
                    "x": round(m.x, 1),
                    "y": round(m.y, 1),
                    "score": round(m.score, 3),
                }
                for m in self.marks
            ],
            "scores": [[round(float(v), 3) for v in row] for row in self.scores],
            "quad": [[round(float(px), 1), round(float(py), 1)] for px, py in self.quad],
            "region": list(self.region) if self.region is not None else None,
        }


def _local_background(gray: np.ndarray, cell_h: float) -> np.ndarray:
    """Ước lượng nền giấy cục bộ: phép đóng với nhân lớn hơn chiều cao ô.

    Nhân lớn hơn vết tô (kể cả vết tô kín ô) nên nền ước lượng là mức sáng của
    riêng giấy, bám theo ánh sáng không đều của ảnh.
    """
    k = max(9, int(round(BACKGROUND_FACTOR * cell_h)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)


def _recognize_grid(img: np.ndarray, grid: Grid) -> SBDResult:
    """Tính mật độ tô cho từng ô của lưới đã định vị và tổng hợp kết quả."""
    rect = grid.warp(img)
    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(rect.astype(np.int16))
    pink = (r - g > PINK_RG) & (r - b > PINK_RB)

    x_lines, y_lines = grid.x_lines, grid.y_lines
    cell_h = grid.height / grid.rows
    background = _local_background(gray, cell_h)
    limit = background * DARK_RATIO
    fill = (gray < limit) & ~pink
    # Độ đậm của từng điểm ảnh (0..1), dùng để phân định khi một cột có nhiều ô tô.
    depth_px = np.where(
        pink, 0.0, np.clip((limit.astype(np.float32) - gray) / limit, 0.0, 1.0)
    ).astype(np.float32)

    scores = np.zeros((grid.rows, grid.cols), dtype=np.float32)
    depth = np.zeros((grid.rows, grid.cols), dtype=np.float32)
    marks: list[Mark] = []
    for row in range(grid.rows):
        cy0, cy1 = y_lines[row], y_lines[row + 1]
        iy0 = int(round(cy0 + INNER_MARGIN * (cy1 - cy0)))
        iy1 = int(round(cy1 - INNER_MARGIN * (cy1 - cy0)))
        for col in range(grid.cols):
            cx0, cx1 = x_lines[col], x_lines[col + 1]
            ix0 = int(round(cx0 + INNER_MARGIN * (cx1 - cx0)))
            ix1 = int(round(cx1 - INNER_MARGIN * (cx1 - cx0)))
            cell = fill[iy0:iy1, ix0:ix1]
            score = float(cell.mean()) if cell.size else 0.0
            scores[row, col] = score
            depth[row, col] = float(depth_px[iy0:iy1, ix0:ix1].mean()) if cell.size else 0.0
            if score < MARK_THRESHOLD:
                continue
            ys, xs = np.nonzero(cell)
            # Tâm vết tô trong ảnh nắn phẳng -> đổi về toạ độ ảnh gốc.
            rx, ry = float(xs.mean()) + ix0, float(ys.mean()) + iy0
            px, py, pw = grid.to_source @ np.array([rx, ry, 1.0])
            marks.append(
                Mark(row=row, col=col, x=float(px / pw), y=float(py / pw), score=score)
            )

    max_marks = MAX_MARKS_FACTOR * grid.cols
    if len(marks) > max_marks:
        raise SBDUnreadableError(
            f"Có {len(marks)} ô được đánh dấu (tối đa {max_marks}); ảnh có thể bị "
            "mất màu mực in (ảnh xám) hoặc không phải phiếu số báo danh"
        )

    text = ""
    for col in range(grid.cols):
        chosen = np.flatnonzero(scores[:, col] >= MARK_THRESHOLD)
        if len(chosen) == 0:
            text += "?"
        elif len(chosen) == 1:
            text += str(int(chosen[0]))
        else:
            # Nhiều ô cùng cột: chỉ chọn ô đậm hơn hẳn (vết thật thắng vết tẩy).
            order = chosen[np.argsort(depth[chosen, col])[::-1]]
            best, second = int(order[0]), int(order[1])
            if depth[best, col] >= AMBIGUITY_RATIO * max(float(depth[second, col]), 1e-6):
                text += str(best)
            else:
                text += "*"

    return SBDResult(
        text=text,
        marks=marks,
        scores=scores,
        cols=grid.cols,
        quad=grid.quad.copy(),
    )


def recognize_sbd(image: np.ndarray) -> SBDResult:
    """Nhận diện số báo danh trên ảnh vùng SBD đã được cắt sẵn.

    Trả về SBDResult gồm chuỗi số báo danh và toạ độ các ô được tô.
    Ném SBDNotFoundError nếu ảnh không chứa lưới số báo danh; ném
    SBDUnreadableError nếu có quá nhiều ô bị đánh dấu (ảnh mất màu mực in).
    """
    img = to_bgr(image)
    grid = find_sbd_grid(img)
    if grid is None:
        raise SBDNotFoundError("Không tìm thấy lưới số báo danh trong ảnh")
    return _recognize_grid(img, grid)


def _recognize_upside_down(img: np.ndarray) -> SBDResult:
    """Lật ảnh 180 độ, nhận diện rồi đổi toạ độ về ảnh gốc."""
    rotated = cv2.rotate(img, cv2.ROTATE_180)
    grid = find_sbd_grid(rotated)
    if grid is None:  # lưới đã tìm thấy trên ảnh gốc nên gần như không xảy ra
        raise SBDNotFoundError("Không tìm thấy lưới số báo danh trong ảnh")
    result = _recognize_grid(rotated, grid)
    h, w = img.shape[:2]
    result.marks = [
        Mark(row=m.row, col=m.col, x=(w - 1) - m.x, y=(h - 1) - m.y, score=m.score)
        for m in result.marks
    ]
    result.quad = np.array(
        [[(w - 1) - px, (h - 1) - py] for px, py in result.quad], dtype=np.float32
    )
    x, y, rw, rh = region_from_grid(grid, rotated.shape)
    result.region = (w - x - rw, h - y - rh, rw, rh)
    return result


def _recognize_sheet_grid(img: np.ndarray, grid: Grid) -> SBDResult:
    """Nhận diện trên lưới của ảnh cả tờ: xử lý ảnh lộn ngược và gắn region."""
    if is_upside_down(img, grid):
        return _recognize_upside_down(img)
    result = _recognize_grid(img, grid)
    result.region = region_from_grid(grid, img.shape)
    return result


def recognize_sheet(image: np.ndarray) -> SBDResult:
    """Tự động xác định vùng số báo danh trên ảnh tờ giấy thi rồi nhận diện.

    Lưới chỉ được dò một lần trên ảnh gốc (không dò lại trên ảnh đã cắt).
    Ảnh bị xoay 180 độ được phát hiện qua dải khung ghi số và lật lại.
    Toạ độ trong kết quả (marks, quad) tính theo ảnh tờ giấy đầu vào;
    region là hộp bao (x, y, w, h) của vùng SBD đã cắt.
    """
    img = to_bgr(image)
    grid = find_sbd_grid(img)
    if grid is None:
        raise SBDNotFoundError("Không tìm thấy lưới số báo danh trong ảnh")
    return _recognize_sheet_grid(img, grid)


def recognize_auto(image: np.ndarray) -> SBDResult:
    """Tự nhận biết ảnh cả tờ hay vùng SBD đã cắt rồi nhận diện.

    Lưới chỉ được dò một lần. Nếu diện tích lưới nhỏ hơn AUTO_SHEET_GRID_RATIO
    diện tích ảnh thì coi là ảnh cả tờ (trả kèm region, tự lật 180 độ); ngược
    lại coi là ảnh vùng SBD đã cắt (region = None).
    """
    img = to_bgr(image)
    grid = find_sbd_grid(img)
    if grid is None:
        raise SBDNotFoundError("Không tìm thấy lưới số báo danh trong ảnh")
    x, y, w, h = cv2.boundingRect(grid.quad.astype(np.float32))
    area_ratio = (w * h) / float(img.shape[0] * img.shape[1])
    if area_ratio < AUTO_SHEET_GRID_RATIO:
        return _recognize_sheet_grid(img, grid)
    return _recognize_grid(img, grid)


def result_warnings(result: SBDResult) -> list[str]:
    """Liệt kê cảnh báo của kết quả: cột bỏ trống, cột bị tô nhiều ô."""
    messages: list[str] = []
    blank_cols: list[int] = []
    for col in range(result.cols):
        rows = [
            row
            for row in range(result.scores.shape[0])
            if result.scores[row, col] >= MARK_THRESHOLD
        ]
        symbol = result.text[col] if col < len(result.text) else "?"
        if not rows:
            blank_cols.append(col)
        elif len(rows) > 1:
            listed = ", ".join(str(row) for row in rows)
            if symbol == "*":
                messages.append(
                    f"Cột {col}: tô {len(rows)} ô (hàng {listed}) — "
                    "không xác định được chữ số → '*'"
                )
            else:
                messages.append(
                    f"Cột {col}: tô {len(rows)} ô (hàng {listed}) — tạm chọn hàng "
                    f"{symbol} vì đậm hơn hẳn, cần kiểm tra lại"
                )
    if len(blank_cols) == 1:
        messages.insert(
            0, f"Cột {blank_cols[0]}: bỏ trống (không có ô nào được tô) → '?'"
        )
    elif blank_cols:
        listed = ", ".join(str(col) for col in blank_cols)
        messages.insert(
            0, f"Các cột {listed}: bỏ trống (không có ô nào được tô) → '?'"
        )
    return messages
