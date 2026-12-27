"""Module nhận diện số báo danh trên phiếu trả lời trắc nghiệm.

Cách dùng nhanh:
    from sbd import recognize_sbd, recognize_sheet

    kq = recognize_sbd(anh_vung_sbd)    # ảnh đã cắt vùng số báo danh
    kq = recognize_sheet(anh_to_giay)   # ảnh chụp toàn bộ tờ giấy thi
    kq.text       # chuỗi số báo danh, ví dụ "000319"
    kq.marks      # danh sách các ô được tô kèm toạ độ (x, y)
"""
from .locate import (
    Grid,
    SBDNotFoundError,
    crop_sbd_region,
    find_sbd_grid,
    locate_sbd_region,
)
from .recognize import (
    MARK_THRESHOLD,
    Mark,
    SBDResult,
    recognize_sbd,
    recognize_sheet,
)
from .visualize import draw_result

__all__ = [
    "Grid",
    "MARK_THRESHOLD",
    "Mark",
    "SBDNotFoundError",
    "SBDResult",
    "crop_sbd_region",
    "draw_result",
    "find_sbd_grid",
    "locate_sbd_region",
    "recognize_sbd",
    "recognize_sheet",
]
