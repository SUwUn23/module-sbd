"""Module nhận diện số báo danh trên phiếu trả lời trắc nghiệm.

Cách dùng nhanh:
    from sbd import recognize_sbd, recognize_sheet

    kq = recognize_sbd(anh_vung_sbd)    # ảnh đã cắt vùng số báo danh
    kq = recognize_sheet(anh_to_giay)   # ảnh chụp toàn bộ tờ giấy thi
    kq.text       # chuỗi số báo danh, ví dụ "000319"
    kq.marks      # danh sách các ô được tô kèm toạ độ (x, y)

Ký tự đặc biệt trong kq.text: '?' = cột không có ô nào được tô,
'*' = cột bị tô nhiều ô với độ đậm tương đương (không xác định được chữ số).
"""
from .locate import (
    Grid,
    SBDNotFoundError,
    SBDUnreadableError,
    crop_sbd_region,
    find_sbd_grid,
    is_upside_down,
    locate_sbd_region,
    region_from_grid,
)
from .recognize import (
    MARK_THRESHOLD,
    Mark,
    SBDResult,
    recognize_auto,
    recognize_sbd,
    recognize_sheet,
    result_warnings,
)
from .visualize import draw_result

__all__ = [
    "Grid",
    "MARK_THRESHOLD",
    "Mark",
    "SBDNotFoundError",
    "SBDResult",
    "SBDUnreadableError",
    "crop_sbd_region",
    "draw_result",
    "find_sbd_grid",
    "is_upside_down",
    "locate_sbd_region",
    "recognize_auto",
    "recognize_sbd",
    "recognize_sheet",
    "region_from_grid",
    "result_warnings",
]
