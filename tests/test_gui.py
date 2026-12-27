"""Kiểm thử chế độ tự nhận biết, cảnh báo và giao diện tkinter."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from sbd import (
    SBDNotFoundError,
    recognize_auto,
    recognize_sbd,
    result_warnings,
)
from conftest import draw_mark, make_form


def test_auto_detects_full_sheet(full_sheet_marked):
    result = recognize_auto(full_sheet_marked)

    assert result.text == "240715"
    assert result.region is not None


def test_auto_detects_cropped_region(sample_sbd):
    result = recognize_auto(sample_sbd)

    assert result.text == "000319"
    assert result.region is None


def test_auto_detects_sheet_screenshot(sample_screenshot):
    result = recognize_auto(sample_screenshot)

    assert result.text == "000319"
    assert result.region is not None


def test_auto_handles_upside_down_sheet(full_sheet_marked):
    rotated = cv2.rotate(full_sheet_marked, cv2.ROTATE_180)

    result = recognize_auto(rotated)

    assert result.text == "240715"
    assert result.region is not None


def test_auto_without_grid_raises():
    with pytest.raises(SBDNotFoundError):
        recognize_auto(np.full((200, 200, 3), 255, dtype=np.uint8))


def test_warnings_empty_when_every_column_has_one_mark(sample_sbd):
    assert result_warnings(recognize_sbd(sample_sbd)) == []


def test_warnings_list_blank_column():
    image, _, _ = make_form("12?456", seed=2)

    warnings = result_warnings(recognize_sbd(image))

    assert len(warnings) == 1
    assert "Cột 2" in warnings[0] and "bỏ trống" in warnings[0]


def test_warnings_group_all_blank_columns():
    image, _, _ = make_form("??????", seed=3)

    warnings = result_warnings(recognize_sbd(image))

    assert len(warnings) == 1
    assert "Các cột 0, 1, 2, 3, 4, 5" in warnings[0] and "bỏ trống" in warnings[0]


def test_warnings_for_two_marks_in_one_column():
    image, _, geo = make_form("123456", seed=8)
    image = draw_mark(image, geo, row=8, col=2, gray=78)
    result = recognize_sbd(image)

    warnings = result_warnings(result)

    assert result.text == "12*456"
    assert len(warnings) == 1
    assert "Cột 2" in warnings[0] and "tô 2 ô" in warnings[0] and "'*'" in warnings[0]


def test_warnings_when_darker_mark_resolved():
    image, _, geo = make_form("?23456", seed=9)
    image = draw_mark(image, geo, row=3, col=0, gray=70)
    image = draw_mark(image, geo, row=0, col=0, gray=150)
    result = recognize_sbd(image)

    warnings = result_warnings(result)

    assert result.text == "323456"
    assert len(warnings) == 1
    assert "Cột 0" in warnings[0] and "tạm chọn hàng 3" in warnings[0]


# ----------------------------- giao diện tkinter -----------------------------

tk = pytest.importorskip("tkinter")


@pytest.fixture()
def app():
    from sbd.gui import SBDApp

    root = None
    for _ in range(2):  # đôi khi Tk lỗi tạm thời khi màn hình vừa đổi trạng thái
        try:
            root = tk.Tk()
            break
        except tk.TclError:
            root = None
    if root is None:
        pytest.skip("không có màn hình để chạy giao diện")
    root.withdraw()
    application = SBDApp(root)
    yield application
    root.destroy()


def test_gui_shows_result_for_full_sheet(app, full_sheet_marked_path):
    app.load_image(str(full_sheet_marked_path))
    app.root.update()

    assert app.result is not None and app.result.text == "240715"
    assert app.mode_actual == "sheet"
    assert app.text_var.get() == "240715"
    assert app.warning_lines == []
    assert app.error_message is None
    rows = [app.table.item(item, "values") for item in app.table.get_children()]
    assert len(rows) == 6
    assert rows[0][0] == "2" and rows[0][1] == "0"
    assert app.orig_label.image is not None and app.crop_label.image is not None
    assert "Vùng cắt" in app.status_var.get()


def test_gui_auto_and_mode_switch(app, sample_sbd_path, full_sheet_marked_path):
    app.load_image(str(sample_sbd_path))
    app.root.update()
    assert app.result.text == "000319"
    assert app.mode_actual == "crop"

    app.load_image(str(full_sheet_marked_path))
    app.root.update()
    assert app.mode_actual == "sheet"

    app.set_mode("crop")
    app.root.update()
    assert app.result.text == "240715"
    assert app.mode_actual == "crop"

    app.set_mode("sheet")
    app.root.update()
    assert app.mode_actual == "sheet"

    app.set_mode("auto")
    app.root.update()
    assert app.mode_actual == "sheet"


def test_gui_warns_blank_and_two_marks(app):
    blank_col, _, _ = make_form("12?456", seed=2)
    app.load_array(blank_col)
    app.root.update()
    assert app.result.text == "12?456"
    assert any("bỏ trống" in line for line in app.warning_lines)

    two_marks, _, geo = make_form("123456", seed=8)
    two_marks = draw_mark(two_marks, geo, row=8, col=2, gray=78)
    app.load_array(two_marks)
    app.root.update()
    assert app.result.text == "12*456"
    assert any("tô 2 ô" in line for line in app.warning_lines)


def test_gui_shows_error_when_no_grid(app):
    app.load_array(np.full((200, 200, 3), 255, dtype=np.uint8))
    app.root.update()

    assert app.result is None
    assert app.error_message is not None
    assert "Không tìm thấy lưới" in app.error_message
    assert app.text_var.get() == "—"
    assert list(app.table.get_children()) == []
    assert any("Không tìm thấy lưới" in line for line in app.warning_lines)


def test_gui_missing_file_shows_error(app):
    app.load_image("khong/co/tep.png")
    app.root.update()

    assert app.result is None
    assert app.error_message is not None
    assert "Không đọc được" in app.error_message
