"""Vẽ kết quả nhận diện lên ảnh để kiểm tra trực quan."""
from __future__ import annotations

import cv2
import numpy as np

from .recognize import SBDResult


def draw_result(
    image: np.ndarray,
    result: SBDResult,
    offset: tuple[float, float] = (0.0, 0.0),
    show_text: bool = True,
) -> np.ndarray:
    """Trả về bản sao ảnh có khung lưới, khoanh các ô được tô và chuỗi SBD.

    offset=(dx, dy): trừ vào toạ độ của result khi vẽ trên ảnh đã cắt
    (ví dụ ảnh vùng SBD cắt từ ảnh tờ phiếu, dx = region.x, dy = region.y).
    show_text=False: không vẽ chuỗi SBD lên ảnh (dùng cho giao diện).
    """
    out = image.copy()
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    h, w = out.shape[:2]
    unit = max(1, int(round(min(h, w) / 700)))
    dx, dy = offset

    quad = (result.quad - np.array([dx, dy], dtype=np.float32)).astype(np.int32)
    cv2.polylines(out, [quad.reshape(-1, 1, 2)], True, (0, 160, 0), unit)

    # Kích thước ô ước lượng từ tứ giác lưới để khoanh vừa ô được tô.
    cell_w = float(np.linalg.norm(result.quad[1] - result.quad[0])) / max(result.cols, 1)
    cell_h = float(np.linalg.norm(result.quad[3] - result.quad[0])) / 10.0
    axes = (
        max(2, int(round(cell_w * 0.46))),
        max(2, int(round(cell_h * 0.44))),
    )
    for m in result.marks:
        center = (int(round(m.x - dx)), int(round(m.y - dy)))
        cv2.ellipse(out, center, axes, 0, 0, 360, (0, 0, 255), unit + 1, cv2.LINE_AA)
        cv2.circle(out, center, max(1, 2 * unit), (0, 0, 255), -1)
        cv2.putText(
            out,
            f"{m.col}:{m.row}",
            (center[0] + axes[0] // 2 + 2 * unit, center[1] - axes[1] // 2 - unit),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35 * unit,
            (0, 0, 255),
            unit,
            cv2.LINE_AA,
        )
    if show_text:
        cv2.putText(
            out,
            f"SBD: {result.text}",
            (8 * unit, 20 * unit),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7 * unit,
            (0, 0, 255),
            max(1, int(round(1.5 * unit))),
            cv2.LINE_AA,
        )
    return out
