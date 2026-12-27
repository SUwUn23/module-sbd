"""Kiểm thử nhận diện trên ảnh vùng SBD đã cắt (yêu cầu a, b)."""
from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from sbd import Mark, SBDNotFoundError, recognize_sbd
from conftest import darken, draw_mark, jpeg, make_form, pad, perspective, rotate


def test_synthetic_form_returns_digits_and_coordinates():
    digits = "905172"
    image, expected, _ = make_form(digits, seed=1)

    result = recognize_sbd(image)

    assert result.text == digits
    assert result.cols == 6
    assert result.scores.shape == (10, 6)
    assert len(result.marks) == 6
    marked_cells = {(row, col) for row, col, _, _ in expected}
    for row, col, cx, cy in expected:
        mark = next(m for m in result.marks if m.row == row and m.col == col)
        assert abs(mark.x - cx) <= 3.0
        assert abs(mark.y - cy) <= 3.0
        assert mark.score > 0.4
    # Các ô không được tô có mật độ ~0.
    for row in range(10):
        for col in range(6):
            if (row, col) not in marked_cells:
                assert result.scores[row, col] < 0.1


def test_sample_screenshot_returns_000319(sample_screenshot):
    result = recognize_sbd(sample_screenshot)

    assert result.text == "000319"
    assert [(m.row, m.col) for m in result.marks] == [
        (0, 0),
        (0, 1),
        (0, 2),
        (1, 4),
        (3, 3),
        (9, 5),
    ]
    expected_centers = {
        (0, 0): (284.6, 201.8),
        (0, 1): (307.8, 202.0),
        (0, 2): (331.3, 202.0),
        (1, 4): (377.9, 236.5),
        (3, 3): (354.6, 305.3),
        (9, 5): (401.8, 514.7),
    }
    for m in result.marks:
        ex, ey = expected_centers[(m.row, m.col)]
        assert abs(m.x - ex) <= 3.0
        assert abs(m.y - ey) <= 3.0


def test_cropped_sample_has_same_digits_with_shifted_coordinates(
    sample_screenshot, sample_sbd
):
    full = recognize_sbd(sample_screenshot)
    crop = recognize_sbd(sample_sbd)

    assert crop.text == "000319"
    assert len(crop.marks) == len(full.marks)
    # Vùng cắt được lấy tại (x=252, y=168) trong ảnh chụp màn hình.
    for m_full, m_crop in zip(full.marks, crop.marks):
        assert m_crop.row == m_full.row and m_crop.col == m_full.col
        assert abs((m_crop.x + 252) - m_full.x) <= 0.5
        assert abs((m_crop.y + 168) - m_full.y) <= 0.5


def test_missing_column_becomes_question_mark():
    image, expected, _ = make_form("12?456", seed=2)

    result = recognize_sbd(image)

    assert result.text == "12?456"
    assert len(result.marks) == 5
    assert {(m.row, m.col) for m in result.marks} == {
        (1, 0),
        (2, 1),
        (4, 3),
        (5, 4),
        (6, 5),
    }


def test_blank_form_returns_only_question_marks():
    image, _, _ = make_form("??????", seed=3)

    result = recognize_sbd(image)

    assert result.text == "??????"
    assert result.marks == []
    assert result.scores.max() < 0.1


@pytest.mark.parametrize("cols", [3, 4, 5, 8, 9])
def test_non_six_column_grid_is_rejected(cols):
    # Phiếu SBD có đúng 6 cột; lưới khác số cột (kể cả lưới "Mã đề thi" 3 cột)
    # không được nhận để tránh trả về chuỗi thiếu chữ số.
    digits = "".join(str((i * 3 + 1) % 10) for i in range(cols))
    image, _, _ = make_form(digits, cols=cols, seed=6)

    with pytest.raises(SBDNotFoundError):
        recognize_sbd(image)


def test_two_marks_in_one_column_is_ambiguous():
    image, _, geo = make_form("123456", seed=8)
    # Tô thêm ô hàng 8 cùng cột 2 với độ đậm tương đương ô hàng 3.
    image = draw_mark(image, geo, row=8, col=2, gray=78)

    result = recognize_sbd(image)

    assert result.text == "12*456"
    assert {(m.row, m.col) for m in result.marks if m.col == 2} == {(3, 2), (8, 2)}


def test_eraser_residue_does_not_win_over_real_mark():
    image, _, geo = make_form("?23456", seed=9)
    image = draw_mark(image, geo, row=3, col=0, gray=70)  # vết tô thật
    image = draw_mark(image, geo, row=0, col=0, gray=150)  # vết tẩy còn sót

    result = recognize_sbd(image)

    assert result.text == "323456"
    assert {(m.row, m.col) for m in result.marks if m.col == 0} == {(0, 0), (3, 0)}


@pytest.mark.parametrize("gray_level", [200, 210])
def test_light_pencil_marks_are_detected(gray_level):
    image, _, _ = make_form("240715", mark_gray=gray_level, seed=10)

    assert recognize_sbd(image).text == "240715"


@pytest.mark.parametrize("gray_level", [0, 5, 30])
def test_black_ink_marks_are_detected(gray_level):
    image, _, _ = make_form("905172", mark_gray=gray_level, seed=11)

    result = recognize_sbd(image)

    assert result.text == "905172"
    assert len(result.marks) == 6


def test_invalid_input_raises_value_error():
    with pytest.raises(ValueError):
        recognize_sbd(None)
    with pytest.raises(ValueError):
        recognize_sbd(np.zeros((0, 0, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        recognize_sbd(np.zeros((40, 40, 2), dtype=np.uint8))


def test_single_channel_3d_input_is_accepted(sample_sbd):
    gray = cv2.cvtColor(sample_sbd, cv2.COLOR_BGR2GRAY)[:, :, None]

    assert recognize_sbd(gray).text == "000319"


def test_low_resolution_form():
    image, _, _ = make_form("738204", cell=(26, 36), margin=12, seed=4)

    assert recognize_sbd(image).text == "738204"


def test_accepts_grayscale_image(sample_sbd):
    gray = cv2.cvtColor(sample_sbd, cv2.COLOR_BGR2GRAY)

    result = recognize_sbd(gray)

    assert result.text == "000319"


@pytest.mark.parametrize(
    "transform",
    [
        lambda im: rotate(pad(im), 6),
        lambda im: rotate(pad(im), -9),
        lambda im: perspective(pad(im), 0.03, seed=7),
        lambda im: jpeg(cv2.GaussianBlur(pad(im), (3, 3), 0.8), quality=45),
        lambda im: darken(pad(im), 0.3),
    ],
    ids=["rotate+6", "rotate-9", "perspective", "blur+jpeg", "uneven-light"],
)
def test_robust_to_image_degradation(transform):
    digits = "314159"
    image, _, _ = make_form(digits, seed=5)

    assert recognize_sbd(transform(image)).text == digits


def test_image_without_grid_raises(sample_screenshot):
    text_only = sample_screenshot[:150, :]
    white = np.full((300, 300, 3), 255, dtype=np.uint8)

    with pytest.raises(SBDNotFoundError):
        recognize_sbd(text_only)
    with pytest.raises(SBDNotFoundError):
        recognize_sbd(white)


def test_result_to_dict_is_json_serializable(sample_sbd):
    result = recognize_sbd(sample_sbd)

    payload = json.loads(json.dumps(result.to_dict(), ensure_ascii=False))

    assert payload["text"] == "000319"
    assert payload["cols"] == 6
    assert payload["region"] is None
    assert len(payload["marks"]) == 6
    assert set(payload["marks"][0]) == {"row", "col", "x", "y", "score"}
    assert all(isinstance(m, Mark) for m in result.marks)
