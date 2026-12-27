"""Vẽ kết quả nhận diện lên ảnh để kiểm tra trực quan."""
from __future__ import annotations

import cv2
import numpy as np

from .recognize import SBDResult


def draw_result(image: np.ndarray, result: SBDResult) -> np.ndarray:
    """Trả về bản sao ảnh có khung lưới, tâm các ô được tô và chuỗi SBD."""
    out = image.copy()
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    h, w = out.shape[:2]
    unit = max(1, int(round(min(h, w) / 700)))

    cv2.polylines(
        out, [np.round(result.quad).astype(np.int32).reshape(-1, 1, 2)], True, (0, 160, 0), unit
    )
    for m in result.marks:
        center = (int(round(m.x)), int(round(m.y)))
        cv2.circle(out, center, 4 * unit, (0, 0, 255), -1)
        cv2.putText(
            out,
            f"{m.col}:{m.row}",
            (center[0] + 5 * unit, center[1] - 4 * unit),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35 * unit,
            (0, 0, 255),
            unit,
            cv2.LINE_AA,
        )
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
