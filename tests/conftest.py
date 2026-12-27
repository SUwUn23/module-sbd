"""Tiện ích dùng chung cho bộ kiểm thử: tạo phiếu mẫu tổng hợp và biến đổi ảnh."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

PINK = (140, 105, 225)  # BGR: nét in màu hồng/đỏ như phiếu mẫu
SAMPLES = Path(__file__).resolve().parents[1] / "samples"


def _load(name: str) -> np.ndarray:
    image = cv2.imread(str(SAMPLES / name))
    assert image is not None, f"thiếu ảnh mẫu {name}"
    return image


@pytest.fixture(scope="session")
def sample_screenshot() -> np.ndarray:
    """Ảnh chụp màn hình đề bài (có chữ và lưới SBD mẫu)."""
    return _load("sample_screenshot.png")


@pytest.fixture(scope="session")
def sample_sbd() -> np.ndarray:
    """Vùng SBD đã cắt từ ảnh mẫu."""
    return _load("sample_sbd.png")


@pytest.fixture(scope="session")
def full_sheet() -> np.ndarray:
    """Ảnh toàn bộ phiếu trả lời trắc nghiệm (chưa tô)."""
    return _load("full_sheet.png")


@pytest.fixture(scope="session")
def full_sheet_marked() -> np.ndarray:
    """Phiếu đầy đủ đã tô sẵn số báo danh 240715."""
    return _load("full_sheet_marked.png")


@pytest.fixture(scope="session")
def sample_sbd_path() -> Path:
    return SAMPLES / "sample_sbd.png"


@pytest.fixture(scope="session")
def full_sheet_path() -> Path:
    return SAMPLES / "full_sheet.png"


@pytest.fixture(scope="session")
def full_sheet_marked_path() -> Path:
    return SAMPLES / "full_sheet_marked.png"


def make_form(
    digits: str = "123456",
    cols: int = 6,
    cell: tuple[int, int] = (48, 68),
    margin: int = 30,
    mark_gray: int = 75,
    seed: int = 0,
):
    """Vẽ một phiếu SBD tổng hợp (lưới cols x 10 ô tròn) có các ô được tô.

    digits: mỗi ký tự là chữ số được tô ở cột tương ứng; '?' = cột để trống.
    Trả về (ảnh, danh sách (row, col, cx, cy) kỳ vọng, (x0, y0, grid_w, grid_h)).
    """
    cw, ch = cell
    gw, gh = cols * cw, 10 * ch
    width, height = gw + 2 * margin, gh + 2 * margin
    img = np.full((height, width, 3), 255, np.uint8)
    x0, y0 = margin, margin

    for c in range(cols + 1):
        cv2.line(img, (x0 + c * cw, y0), (x0 + c * cw, y0 + gh), PINK, 2)
    for r in range(11):
        cv2.line(img, (x0, y0 + r * ch), (x0 + gw, y0 + r * ch), PINK, 2)

    radius = int(round(cw * 0.36))
    for r in range(10):
        for c in range(cols):
            cx = x0 + c * cw + cw // 2
            cy = y0 + r * ch + ch // 2
            cv2.circle(img, (cx, cy), radius, PINK, 2, cv2.LINE_AA)
            label = str(r)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.putText(
                img,
                label,
                (cx - tw // 2, cy + th // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                PINK,
                2,
                cv2.LINE_AA,
            )

    rng = np.random.default_rng(seed)
    marks = []
    for c, ch_digit in enumerate(digits):
        if ch_digit == "?":
            continue
        r = int(ch_digit)
        cx = x0 + c * cw + cw // 2 + int(rng.integers(-2, 3))
        cy = y0 + r * ch + ch // 2 + int(rng.integers(-2, 3))
        cv2.ellipse(
            img,
            (cx, cy),
            (int(cw * 0.30), int(ch * 0.27)),
            0,
            0,
            360,
            (mark_gray, mark_gray, mark_gray + 4),
            -1,
            cv2.LINE_AA,
        )
        marks.append((r, c, cx, cy))
    return img, marks, (x0, y0, gw, gh)


def pad(image: np.ndarray, px: int = 80) -> np.ndarray:
    """Thêm nền trắng quanh ảnh để khi xoay/nghiêng không bị cắt mất góc lưới."""
    return cv2.copyMakeBorder(image, px, px, px, px, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def rotate(image: np.ndarray, angle: float) -> np.ndarray:
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(image, matrix, (w, h), borderValue=(255, 255, 255))


def perspective(image: np.ndarray, strength: float = 0.03, seed: int = 1) -> np.ndarray:
    h, w = image.shape[:2]
    rng = np.random.default_rng(seed)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    shift = rng.uniform(-strength, strength, src.shape).astype(np.float32)
    dst = (src + shift * np.array([w, h], dtype=np.float32)).astype(np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, matrix, (w, h), borderValue=(255, 255, 255))


def jpeg(image: np.ndarray, quality: int = 50) -> np.ndarray:
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def darken(image: np.ndarray, strength: float = 0.25) -> np.ndarray:
    """Mô phỏng ánh sáng không đều: một phía ảnh tối dần."""
    w = image.shape[1]
    ramp = np.linspace(1.0 - strength, 1.0, w, dtype=np.float32)[None, :, None]
    return np.clip(image.astype(np.float32) * ramp, 0, 255).astype(np.uint8)


def gradient(image: np.ndarray, x0: int = 520, x1: int = 680, dark: float = 0.45) -> np.ndarray:
    """Làm tối dần trên dải cột [x0, x1) — ánh sáng không đều cục bộ quanh vùng SBD."""
    out = image.astype(np.float32)
    ramp = np.linspace(dark, 1.0, x1 - x0, dtype=np.float32)
    out[:, x0:x1, :] *= ramp[None, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_mark(
    image: np.ndarray,
    geo: tuple[int, int, int, int],
    row: int,
    col: int,
    gray: int = 75,
    scale: float = 0.30,
    cols: int = 6,
) -> np.ndarray:
    """Vẽ thêm một vết tô vào ô (row, col) của phiếu tổng hợp; trả về ảnh mới."""
    x0, y0, gw, gh = geo
    cw, ch = gw // cols, gh // 10
    cx = x0 + col * cw + cw // 2
    cy = y0 + row * ch + ch // 2
    out = image.copy()
    cv2.ellipse(
        out,
        (cx, cy),
        (int(cw * scale), int(ch * scale * 0.9)),
        0,
        0,
        360,
        (gray, gray, gray + 4),
        -1,
        cv2.LINE_AA,
    )
    return out


def fill_sheet_cells(
    image: np.ndarray,
    digits: str,
    ax: float = 0.42,
    ay: float = 0.40,
    gray: int = 70,
) -> np.ndarray:
    """Tô kín ô (ellipse bán trục ax·cw, ay·ch) trên lưới SBD của ảnh tờ phiếu."""
    from sbd import find_sbd_grid

    grid = find_sbd_grid(image)
    assert grid is not None
    cw = np.linalg.norm(grid.quad[1] - grid.quad[0]) / grid.cols
    ch = np.linalg.norm(grid.quad[3] - grid.quad[0]) / grid.rows
    out = image.copy()
    for col, ch_digit in enumerate(digits):
        row = int(ch_digit)
        rx = (grid.x_lines[col] + grid.x_lines[col + 1]) / 2
        ry = (grid.y_lines[row] + grid.y_lines[row + 1]) / 2
        px, py, pw = grid.to_source @ np.array([rx, ry, 1.0])
        cv2.ellipse(
            out,
            (int(round(px / pw)), int(round(py / pw))),
            (int(round(cw * ax)), int(round(ch * ay))),
            0,
            0,
            360,
            (gray, gray, gray + 4),
            -1,
        )
    return out
