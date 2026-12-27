"""Kiểm thử nhận diện trên ảnh vùng SBD đã cắt (yêu cầu a, b)."""
from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from sbd import Mark, SBDNotFoundError, recognize_sbd
from conftest import darken, jpeg, make_form, pad, perspective, rotate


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


@pytest.mark.parametrize("cols", [4, 5, 8, 9])
def test_other_column_counts_use_fallback(cols):
    digits = "".join(str((i * 3 + 1) % 10) for i in range(cols))
    image, _, _ = make_form(digits, cols=cols, seed=6)

    result = recognize_sbd(image)

    assert result.text == digits
    assert result.cols == cols


def test_three_column_grid_is_not_sbd():
    image, _, _ = make_form("123", cols=3, seed=7)

    with pytest.raises(SBDNotFoundError):
        recognize_sbd(image)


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
