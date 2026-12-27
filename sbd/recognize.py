"""Nhận diện các ô được tô và suy ra chuỗi số báo danh."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .locate import (
    SBDNotFoundError,
    Grid,
    find_sbd_grid,
    locate_sbd_region,
    to_bgr,
)

# Một ô được coi là "đã tô" khi tỉ lệ điểm ảnh tối (không phải màu hồng của
# nét in) trong lòng ô >= ngưỡng này. Ô trống thực tế cho giá trị ~0.0,
# ô được tô cho ~0.4-0.6.
MARK_THRESHOLD = 0.25

# Điểm ảnh được coi là "tối" khi độ xám < DARK_RATIO * độ xám nền giấy.
DARK_RATIO = 0.75

# Ngưỡng nhận biết mực in màu hồng/đỏ (nét kẻ, ô tròn, chữ số in sẵn).
PINK_RG = 35  # kênh đỏ trội hơn kênh lục
PINK_RB = 15  # kênh đỏ trội hơn kênh lam

# Bỏ qua viền ngoài của mỗi ô khi tính mật độ tô (tránh dính đường kẻ ô).
INNER_MARGIN = 0.18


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

    text: str  # chuỗi số báo danh; cột không xác định được là '?'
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


def _recognize_grid(img: np.ndarray, grid: Grid) -> SBDResult:
    """Tính mật độ tô cho từng ô của lưới đã định vị và tổng hợp kết quả."""
    rect = grid.warp(img)
    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(rect.astype(np.int16))
    pink = (r - g > PINK_RG) & (r - b > PINK_RB)

    x_lines, y_lines = grid.x_lines, grid.y_lines
    # Độ xám nền giấy: percentile 90 trong lòng lưới (bền với vùng tối cục bộ).
    inner = gray[
        int(y_lines[0]) : int(y_lines[-1]) + 1, int(x_lines[0]) : int(x_lines[-1]) + 1
    ]
    paper = float(np.percentile(inner, 90))
    fill = (gray < paper * DARK_RATIO) & ~pink

    scores = np.zeros((grid.rows, grid.cols), dtype=np.float32)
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
            if score < MARK_THRESHOLD:
                continue
            ys, xs = np.nonzero(cell)
            # Tâm vết tô trong ảnh nắn phẳng -> đổi về toạ độ ảnh gốc.
            rx, ry = float(xs.mean()) + ix0, float(ys.mean()) + iy0
            px, py, pw = grid.to_source @ np.array([rx, ry, 1.0])
            marks.append(
                Mark(row=row, col=col, x=float(px / pw), y=float(py / pw), score=score)
            )

    text = ""
    for col in range(grid.cols):
        best = int(np.argmax(scores[:, col]))
        text += str(best) if scores[best, col] >= MARK_THRESHOLD else "?"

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
    Ném SBDNotFoundError nếu ảnh không chứa lưới số báo danh.
    """
    img = to_bgr(image)
    grid = find_sbd_grid(img)
    if grid is None:
        raise SBDNotFoundError("Không tìm thấy lưới số báo danh trong ảnh")
    return _recognize_grid(img, grid)


def recognize_sheet(image: np.ndarray) -> SBDResult:
    """Tự cắt vùng số báo danh từ ảnh tờ giấy thi rồi nhận diện.

    Toạ độ trong kết quả (marks, quad) tính theo ảnh tờ giấy đầu vào;
    region là hộp bao (x, y, w, h) của vùng SBD đã cắt.
    """
    img = to_bgr(image)
    region = locate_sbd_region(img)
    x, y, w, h = region
    result = recognize_sbd(img[y : y + h, x : x + w])
    result.marks = [
        Mark(row=m.row, col=m.col, x=m.x + x, y=m.y + y, score=m.score)
        for m in result.marks
    ]
    result.quad = result.quad + np.array([x, y], dtype=np.float32)
    result.region = region
    return result
