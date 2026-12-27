"""Kiểm thử giao diện dòng lệnh."""
from __future__ import annotations

import json

import cv2
import numpy as np

from sbd import cli


def test_cli_prints_digits_for_sample(sample_sbd_path, capsys):
    code = cli.main([str(sample_sbd_path)])

    out = capsys.readouterr().out
    assert code == 0
    assert "Số báo danh: 000319" in out
    assert "ô (hàng 0, cột 0)" in out


def test_cli_sheet_mode_and_json(full_sheet_marked_path, tmp_path, capsys):
    out_image = tmp_path / "demo.png"

    code = cli.main(
        [str(full_sheet_marked_path), "--sheet", "--json", "--out", str(out_image)]
    )

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["text"] == "240715"
    assert len(payload["marks"]) == 6
    assert payload["region"] == [551, 93, 130, 258]
    assert out_image.exists() and out_image.stat().st_size > 0


def test_cli_empty_file_returns_2(tmp_path, capsys):
    empty = tmp_path / "rong.png"
    empty.write_bytes(b"")

    code = cli.main([str(empty)])

    assert code == 2
    assert "Không đọc được ảnh" in capsys.readouterr().err


def test_cli_missing_file_returns_2(tmp_path, capsys):
    code = cli.main([str(tmp_path / "khong_co.png")])

    assert code == 2
    assert "Không đọc được ảnh" in capsys.readouterr().err


def test_cli_image_without_grid_returns_1(tmp_path, capsys):
    path = tmp_path / "trang.png"
    cv2.imwrite(str(path), np.full((200, 200, 3), 255, dtype=np.uint8))

    code = cli.main([str(path)])

    assert code == 1
    assert "Lỗi:" in capsys.readouterr().err


def test_cli_grayscale_blank_sheet_returns_1(full_sheet_path, tmp_path, capsys):
    gray = cv2.cvtColor(cv2.imread(str(full_sheet_path)), cv2.COLOR_BGR2GRAY)
    path = tmp_path / "xam.png"
    cv2.imwrite(str(path), gray)

    code = cli.main([str(path), "--sheet"])

    assert code == 1
    assert "Lỗi:" in capsys.readouterr().err
