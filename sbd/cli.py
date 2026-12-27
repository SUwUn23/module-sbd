"""Giao diện dòng lệnh: python -m sbd.cli <ảnh> [--sheet] [--json] [--out]."""
from __future__ import annotations

import argparse
import json
import sys

import cv2
import numpy as np

from .locate import SBDNotFoundError, SBDUnreadableError
from .recognize import recognize_sbd, recognize_sheet
from .visualize import draw_result


def _imread(path: str) -> np.ndarray | None:
    """Đọc ảnh, hỗ trợ đường dẫn có dấu tiếng Việt trên Windows."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:  # tệp rỗng
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _imwrite(path: str, image: np.ndarray) -> bool:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        return False
    try:
        encoded.tofile(path)
    except OSError:
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m sbd.cli",
        description="Nhận diện số báo danh trên phiếu trả lời trắc nghiệm.",
    )
    parser.add_argument("image", help="đường dẫn ảnh đầu vào")
    parser.add_argument(
        "--sheet",
        action="store_true",
        help="ảnh chụp toàn bộ tờ giấy thi: tự cắt vùng SBD rồi nhận diện",
    )
    parser.add_argument("--json", action="store_true", help="in kết quả dạng JSON")
    parser.add_argument("--out", metavar="FILE", help="lưu ảnh đã vẽ kết quả")
    args = parser.parse_args(argv)

    image = _imread(args.image)
    if image is None:
        print(f"Không đọc được ảnh: {args.image}", file=sys.stderr)
        return 2

    try:
        result = recognize_sheet(image) if args.sheet else recognize_sbd(image)
    except (SBDNotFoundError, SBDUnreadableError) as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        return 1

    if args.out and not _imwrite(args.out, draw_result(image, result)):
        print(f"Không ghi được ảnh: {args.out}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"Số báo danh: {result.text}")
        if result.region is not None:
            x, y, w, h = result.region
            print(f"Vùng SBD đã cắt: x={x}, y={y}, w={w}, h={h}")
        for m in result.marks:
            print(
                f"  ô (hàng {m.row}, cột {m.col}): "
                f"x={m.x:.1f}, y={m.y:.1f}, mật độ tô={m.score:.2f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
