"""Kiểm thử định vị lưới, tự cắt vùng SBD và nhận diện từ tờ giấy thi (yêu cầu c)."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from sbd import (
    SBDNotFoundError,
    SBDUnreadableError,
    crop_sbd_region,
    find_sbd_grid,
    locate_sbd_region,
    recognize_sbd,
    recognize_sheet,
    result_warnings,
)
from conftest import darken, fill_sheet_cells, gradient, jpeg, perspective, rotate


def test_find_grid_on_full_sheet(full_sheet):
    grid = find_sbd_grid(full_sheet)

    assert grid is not None
    assert grid.rows == 10
    assert grid.cols == 6
    assert len(grid.x_lines) == 7
    assert len(grid.y_lines) == 11
    # Lưới SBD (6 cột) nằm góc trên-phải, bên trái lưới "Mã đề thi" (3 cột).
    expected = np.array([[570, 111], [662, 111], [662, 332], [569, 332]], np.float32)
    assert np.abs(grid.quad - expected).max() <= 2.0


def test_locate_region_wraps_grid_with_padding(full_sheet):
    grid = find_sbd_grid(full_sheet)
    x, y, w, h = locate_sbd_region(full_sheet)
    gx, gy, gw, gh = cv2.boundingRect(grid.quad.astype(np.float32))

    assert x < gx and y < gy
    assert x + w > gx + gw and y + h > gy + gh
    assert w < full_sheet.shape[1] and h < full_sheet.shape[0]
    assert 0 < gx - x <= 30 and 0 < gy - y <= 30

    crop = crop_sbd_region(full_sheet)
    assert crop.shape == (h, w, 3)
    assert np.array_equal(crop, full_sheet[y : y + h, x : x + w])


def test_crop_then_recognize_on_marked_sheet(full_sheet_marked):
    crop = crop_sbd_region(full_sheet_marked)

    result = recognize_sbd(crop)

    assert result.text == "240715"
    assert len(result.marks) == 6
    # Toạ độ sau khi cắt là toạ độ tương đối trong vùng đã cắt.
    assert result.marks[0].x < crop.shape[1]
    assert result.marks[0].y < crop.shape[0]


def test_recognize_sheet_returns_sheet_coordinates(full_sheet_marked):
    result = recognize_sheet(full_sheet_marked)

    assert result.text == "240715"
    assert result.region == locate_sbd_region(full_sheet_marked)
    assert result.cols == 6
    assert [(m.row, m.col) for m in result.marks] == [
        (0, 2),
        (1, 4),
        (2, 0),
        (4, 1),
        (5, 5),
        (7, 3),
    ]

    # Toạ độ phải nằm trong lưới SBD trên ảnh tờ giấy gốc.
    grid = find_sbd_grid(full_sheet_marked)
    for m in result.marks:
        assert 569 <= m.x <= 663
        assert 111 <= m.y <= 333
        # Đối chiếu với tâm ô tính từ phép nắn phẳng lưới.
        rx = (grid.x_lines[m.col] + grid.x_lines[m.col + 1]) / 2
        ry = (grid.y_lines[m.row] + grid.y_lines[m.row + 1]) / 2
        px, py, pw = grid.to_source @ np.array([rx, ry, 1.0])
        assert abs(m.x - px / pw) <= 3.0
        assert abs(m.y - py / pw) <= 3.0
        assert m.score > 0.4


def test_recognize_sheet_blank_returns_question_marks(full_sheet):
    result = recognize_sheet(full_sheet)

    assert result.text == "??????"
    assert result.marks == []
    assert result.region is not None


def test_recognize_sheet_without_grid_raises():
    with pytest.raises(SBDNotFoundError):
        recognize_sheet(np.full((400, 300, 3), 255, dtype=np.uint8))


@pytest.mark.parametrize(
    "transform",
    [
        lambda im: rotate(im, 5),
        lambda im: rotate(im, -7),
        lambda im: perspective(im, 0.02, seed=11),
        lambda im: jpeg(cv2.GaussianBlur(im, (3, 3), 0.6), quality=60),
        lambda im: darken(im, 0.2),
    ],
    ids=["rotate+5", "rotate-7", "perspective", "blur+jpeg", "uneven-light"],
)
def test_recognize_sheet_on_degraded_photo(full_sheet_marked, transform):
    result = recognize_sheet(transform(full_sheet_marked))

    assert result.text == "240715"
    assert len(result.marks) == 6


@pytest.mark.parametrize(
    "transform",
    [
        lambda im: cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
        lambda im: rotate(
            jpeg(cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), 50), 3
        ),
        lambda im: jpeg(
            rotate(cv2.resize(im, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA), -5), 60
        ),
    ],
    ids=["half-size", "half-size+rotate+jpeg", "40pct+rotate+jpeg"],
)
def test_recognize_sheet_on_small_image(full_sheet_marked, transform):
    result = recognize_sheet(transform(full_sheet_marked))

    assert result.text == "240715"
    assert len(result.marks) == 6


@pytest.mark.parametrize(
    ("ax", "ay"),
    [(0.42, 0.40), (0.48, 0.47)],
    ids=["filled-bubble", "filled-cell"],
)
def test_recognize_sheet_with_fully_filled_cells(full_sheet, ax, ay):
    # Tô kín ô làm nét kẻ bị đứt trong mặt nạ mực in nếu nhân đóng quá nhỏ.
    image = fill_sheet_cells(full_sheet, "240715", ax=ax, ay=ay)

    sheet_result = recognize_sheet(image)
    crop_result = recognize_sbd(crop_sbd_region(image))

    assert sheet_result.text == "240715"
    assert len(sheet_result.marks) == 6
    assert crop_result.text == "240715"


def test_recognize_sheet_with_black_ink_marks(full_sheet):
    # Học sinh tô chủ yếu bằng bút mực đen (xám ~5).
    image = fill_sheet_cells(full_sheet, "240715", ax=0.36, ay=0.33, gray=5)

    sheet_result = recognize_sheet(image)
    crop_result = recognize_sbd(crop_sbd_region(image))

    assert sheet_result.text == "240715"
    assert len(sheet_result.marks) == 6
    assert result_warnings(sheet_result) == []
    assert crop_result.text == "240715"


def test_recognize_sheet_black_ink_small_rotated_jpeg(full_sheet):
    image = fill_sheet_cells(full_sheet, "240715", ax=0.36, ay=0.33, gray=5)
    small = jpeg(
        rotate(cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), 3), 50
    )

    result = recognize_sheet(small)

    assert result.text == "240715"
    assert len(result.marks) == 6
    assert result_warnings(result) == []


@pytest.mark.parametrize(
    "transform",
    [
        lambda im: cv2.rotate(im, cv2.ROTATE_180),
        lambda im: rotate(cv2.rotate(im, cv2.ROTATE_180), 5),
        lambda im: perspective(cv2.rotate(im, cv2.ROTATE_180), 0.03, seed=13),
    ],
    ids=["upside-down", "upside-down+tilt", "upside-down+perspective"],
)
def test_recognize_sheet_handles_upside_down_photo(full_sheet_marked, transform):
    image = transform(full_sheet_marked)
    h, w = image.shape[:2]

    result = recognize_sheet(image)

    assert result.text == "240715"
    assert len(result.marks) == 6
    for m in result.marks:
        assert 0 <= m.x <= w and 0 <= m.y <= h
    rx, ry, rw, rh = result.region
    assert 0 <= rx and rx + rw <= w and 0 <= ry and ry + rh <= h


def test_recognize_sheet_upside_down_coordinates_in_input_image(full_sheet_marked):
    image = cv2.rotate(full_sheet_marked, cv2.ROTATE_180)
    h, w = image.shape[:2]

    result = recognize_sheet(image)

    # Toạ độ trả về nằm trên ảnh đầu vào (đã lật), đối xứng với tâm ô trên ảnh gốc.
    upright = {
        (0, 2): (608.0, 121.9),
        (7, 3): (623.1, 276.2),
    }
    for (row, col), (ux, uy) in upright.items():
        mark = next(m for m in result.marks if m.row == row and m.col == col)
        assert abs(mark.x - ((w - 1) - ux)) <= 4.0
        assert abs(mark.y - ((h - 1) - uy)) <= 4.0


def test_recognize_sheet_with_strong_local_gradient(full_sheet, full_sheet_marked):
    blank = gradient(full_sheet, dark=0.45)
    marked = gradient(full_sheet_marked, dark=0.45)

    blank_result = recognize_sheet(blank)
    marked_result = recognize_sheet(marked)

    assert blank_result.text == "??????"
    assert blank_result.marks == []
    assert marked_result.text == "240715"
    assert len(marked_result.marks) == 6


def test_recognize_sheet_grayscale_blank_raises_unreadable(full_sheet):
    # Ảnh xám làm mất thông tin màu hồng: ô tròn trống bị tính là "đã tô".
    gray_sheet = cv2.cvtColor(full_sheet, cv2.COLOR_BGR2GRAY)

    with pytest.raises(SBDUnreadableError):
        recognize_sheet(gray_sheet)
    with pytest.raises(SBDUnreadableError):
        recognize_sbd(crop_sbd_region(gray_sheet))
