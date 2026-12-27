"""Giao diện đồ hoạ (tkinter) cho module nhận diện số báo danh.

Chạy: python -m sbd.gui

Giao diện gồm:
- Nút "Chọn ảnh..." và lựa chọn chế độ: Tự nhận biết / Ảnh cả tờ / Vùng đã cắt.
- Ảnh gốc có khoanh các ô được tô và ảnh vùng số báo danh đã cắt.
- Chuỗi số báo danh cỡ lớn, cảnh báo (bỏ trống, tô nhiều ô, không tìm thấy lưới)
  và bảng toạ độ các ô được đánh dấu.
"""
from __future__ import annotations

from pathlib import Path

try:
    import tkinter as tk
    from tkinter import filedialog, ttk
except ImportError as exc:  # pragma: no cover - phụ thuộc bản Python
    raise SystemExit(
        "Không tìm thấy tkinter. Hãy dùng bản Python có tkinter (Windows: bản cài "
        "đầy đủ từ python.org; Ubuntu: sudo apt install python3-tk) rồi tạo lại .venv."
    ) from exc

import cv2
import numpy as np

from .locate import SBDNotFoundError, SBDUnreadableError
from .recognize import (
    SBDResult,
    recognize_auto,
    recognize_sbd,
    recognize_sheet,
    result_warnings,
)
from .visualize import draw_result

MODES = (("auto", "Tự nhận biết"), ("sheet", "Ảnh cả tờ"), ("crop", "Vùng đã cắt"))
ORIG_MAX = (440, 600)  # kích thước tối đa (rộng, cao) của ảnh gốc trên giao diện
CROP_MAX = (250, 600)  # kích thước tối đa của ảnh vùng SBD đã cắt
MAX_UPSCALE = 3.0  # phóng to tối đa ảnh nhỏ cho dễ nhìn

BG = "#f8fafc"
CARD = "#ffffff"
COLOR_OK = "#15803d"
COLOR_WARN = "#b45309"
COLOR_ERROR = "#b91c1c"
COLOR_MUTED = "#6b7280"


def read_image(path: str) -> np.ndarray | None:
    """Đọc ảnh từ đường dẫn (hỗ trợ tên tệp có dấu tiếng Việt trên Windows)."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def fit_image(image: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    """Thu/phóng ảnh giữ nguyên tỉ lệ để vừa khung max_w × max_h."""
    h, w = image.shape[:2]
    scale = min(max_w / w, max_h / h, MAX_UPSCALE)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    if (new_w, new_h) == (w, h):
        return image
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(image, (new_w, new_h), interpolation=interpolation)


def to_ppm_bytes(bgr: np.ndarray) -> bytes:
    """Chuyển ảnh BGR sang dữ liệu PPM (P6) để tkinter hiển thị, không cần Pillow."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return f"P6\n{w} {h}\n255\n".encode("ascii") + rgb.tobytes()


def run_recognition(image: np.ndarray, mode: str) -> tuple[SBDResult, str]:
    """Chạy nhận diện theo chế độ ('auto' | 'sheet' | 'crop').

    Trả về (kết quả, chế độ thực tế đã dùng: 'sheet' hoặc 'crop').
    """
    if mode == "sheet":
        return recognize_sheet(image), "sheet"
    if mode == "crop":
        return recognize_sbd(image), "crop"
    result = recognize_auto(image)
    return result, "sheet" if result.region is not None else "crop"


class SBDApp:
    """Cửa sổ giao diện chính."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.image: np.ndarray | None = None
        self.result: SBDResult | None = None
        self.mode_actual: str | None = None
        self.error_message: str | None = None
        self.warning_lines: list[str] = []

        root.title("Nhận diện số báo danh — phiếu trả lời trắc nghiệm")
        root.geometry("1200x820")
        root.minsize(1060, 700)
        root.configure(bg=BG)

        self.mode_var = tk.StringVar(value="auto")
        self.file_var = tk.StringVar(value="Chưa chọn ảnh")
        self.text_var = tk.StringVar(value="—")
        self.note_var = tk.StringVar(
            value="Chuỗi 6 chữ số đọc theo cột; hàng 0..9 là chữ số được tô."
        )
        self.warn_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(
            value="Hãy chọn ảnh phiếu (ảnh cả tờ hoặc vùng SBD đã cắt)."
        )

        self._build_ui()

    # ------------------------- dựng giao diện -------------------------
    def _build_ui(self) -> None:
        style = ttk.Style(self.root)
        style.configure("Treeview", rowheight=26, font=("Segoe UI", 10))
        style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"))
        style.configure("TLabelframe.Label", font=("Segoe UI", 10, "bold"))

        top = tk.Frame(self.root, bg=BG, padx=12, pady=10)
        top.pack(side=tk.TOP, fill=tk.X)

        tk.Button(
            top,
            text="Chọn ảnh...",
            font=("Segoe UI", 11, "bold"),
            padx=14,
            pady=5,
            command=self.choose_image,
        ).pack(side=tk.LEFT)

        tk.Label(
            top, text="Chế độ:", font=("Segoe UI", 10), bg=BG, fg="#334155"
        ).pack(side=tk.LEFT, padx=(18, 6))
        for value, label in MODES:
            tk.Radiobutton(
                top,
                text=label,
                value=value,
                variable=self.mode_var,
                command=self._on_mode_change,
                font=("Segoe UI", 10),
                bg=BG,
                activebackground=BG,
            ).pack(side=tk.LEFT, padx=(0, 8))

        tk.Label(
            top, textvariable=self.file_var, font=("Segoe UI", 10), bg=BG, fg=COLOR_MUTED
        ).pack(side=tk.LEFT, padx=(16, 0))

        body = tk.Frame(self.root, bg=BG, padx=12)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=(0, 12))

        # Cột trái: ảnh gốc (khoanh ô) + ảnh vùng SBD đã cắt.
        left = tk.Frame(body, bg=BG)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.orig_frame = ttk.LabelFrame(
            left, text="Ảnh gốc — khoanh các ô được tô", padding=6
        )
        self.orig_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))
        self.orig_label = tk.Label(
            self.orig_frame,
            text="Chưa có ảnh",
            bg=BG,
            fg=COLOR_MUTED,
            font=("Segoe UI", 11),
        )
        self.orig_label.pack(expand=True)

        self.crop_frame = ttk.LabelFrame(
            left, text="Vùng số báo danh đã cắt", padding=6
        )
        self.crop_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.crop_label = tk.Label(
            self.crop_frame,
            text="Chưa có ảnh",
            bg=BG,
            fg=COLOR_MUTED,
            font=("Segoe UI", 11),
        )
        self.crop_label.pack(expand=True)

        # Cột phải: số báo danh lớn, cảnh báo, bảng toạ độ.
        right = tk.Frame(
            body, bg=CARD, width=470, highlightbackground="#e2e8f0", highlightthickness=1
        )
        right.pack(side=tk.LEFT, fill=tk.Y, padx=(12, 0))
        right.pack_propagate(False)

        tk.Label(
            right, text="SỐ BÁO DANH", font=("Segoe UI", 11, "bold"), bg=CARD, fg="#475569"
        ).pack(anchor="w", padx=16, pady=(14, 0))

        self.text_label = tk.Label(
            right,
            textvariable=self.text_var,
            font=("Consolas", 46, "bold"),
            bg=CARD,
            fg=COLOR_OK,
        )
        self.text_label.pack(anchor="w", padx=16)

        tk.Label(
            right,
            textvariable=self.note_var,
            font=("Segoe UI", 9),
            bg=CARD,
            fg=COLOR_MUTED,
            justify="left",
        ).pack(anchor="w", padx=16, pady=(0, 10))

        self.warn_label = tk.Label(
            right,
            textvariable=self.warn_var,
            justify="left",
            anchor="w",
            wraplength=410,
            font=("Segoe UI", 10),
            padx=10,
            pady=8,
            highlightthickness=1,
            bg="#f0fdf4",
            fg=COLOR_OK,
            highlightbackground="#86efac",
        )
        self.warn_label.pack(fill=tk.X, padx=16, pady=(0, 12))

        tk.Label(
            right,
            text="Bảng toạ độ các ô được đánh dấu",
            font=("Segoe UI", 10, "bold"),
            bg=CARD,
            fg="#334155",
        ).pack(anchor="w", padx=16, pady=(0, 4))

        table_frame = tk.Frame(right, bg=CARD)
        table_frame.pack(fill=tk.BOTH, expand=True, padx=16)
        columns = ("col", "row", "x", "y", "score")
        self.table = ttk.Treeview(
            table_frame, columns=columns, show="headings", height=6
        )
        headings = {
            "col": ("Cột", 46),
            "row": ("Hàng (chữ số)", 110),
            "x": ("x", 76),
            "y": ("y", 76),
            "score": ("Mật độ tô", 88),
        }
        for key, (title, width) in headings.items():
            self.table.heading(key, text=title)
            self.table.column(key, width=width, anchor="center", stretch=True)
        scrollbar = ttk.Scrollbar(
            table_frame, orient="vertical", command=self.table.yview
        )
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.LEFT, fill=tk.Y)

        tk.Label(
            right,
            textvariable=self.status_var,
            font=("Segoe UI", 9),
            bg=CARD,
            fg=COLOR_MUTED,
            justify="left",
            anchor="w",
            wraplength=430,
        ).pack(fill=tk.X, padx=16, pady=(10, 12))

    # ------------------------- xử lý sự kiện -------------------------
    def choose_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Chọn ảnh phiếu trả lời trắc nghiệm",
            filetypes=[
                ("Ảnh", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"),
                ("Tất cả tệp", "*.*"),
            ],
        )
        if path:
            self.load_image(path)

    def load_image(self, path: str) -> None:
        """Đọc ảnh từ tệp rồi nhận diện (dùng cho nút chọn ảnh và kiểm thử)."""
        image = read_image(path)
        if image is None:
            self.file_var.set(f"Tệp: {Path(path).name}")
            self._show_error(
                "Không đọc được ảnh", f"Không đọc được tệp ảnh:\n{path}"
            )
            return
        self.file_var.set(f"Tệp: {Path(path).name}")
        self.load_array(image)

    def load_array(self, image: np.ndarray) -> None:
        """Nhận ảnh (mảng BGR) đã có sẵn rồi nhận diện."""
        self.image = image
        self._process()

    def set_mode(self, mode: str) -> None:
        """Đổi chế độ ('auto' | 'sheet' | 'crop') và nhận diện lại nếu có ảnh."""
        self.mode_var.set(mode)
        if self.image is not None:
            self._process()

    def _on_mode_change(self) -> None:
        if self.image is not None:
            self._process()

    def _process(self) -> None:
        if self.image is None:
            return
        mode = self.mode_var.get()
        try:
            result, actual = run_recognition(self.image, mode)
        except SBDNotFoundError as exc:
            self._show_error(
                "Không tìm thấy lưới số báo danh",
                f"{exc}. Kiểm tra: ảnh cần thấy trọn lưới 6 cột × 10 hàng, đủ sáng, "
                "không bị cắt góc hay che khuất. Nếu ảnh đã cắt sẵn vùng SBD, hãy "
                "chọn chế độ 'Vùng đã cắt'.",
            )
            return
        except SBDUnreadableError as exc:
            self._show_error("Không đọc được số báo danh", str(exc))
            return
        except ValueError as exc:
            self._show_error("Ảnh không hợp lệ", str(exc))
            return
        self._show_result(result, actual)

    # ------------------------- hiển thị kết quả -------------------------
    def _show_result(self, result: SBDResult, actual: str) -> None:
        self.result = result
        self.mode_actual = actual
        self.error_message = None
        img = self.image
        assert img is not None

        annotated = draw_result(img, result, show_text=False)
        if actual == "sheet" and result.region is not None:
            rx, ry, rw, rh = result.region
            crop = img[ry : ry + rh, rx : rx + rw]
            annotated_crop = draw_result(crop, result, offset=(rx, ry), show_text=False)
            crop_note = f"Vùng cắt: x={rx}, y={ry}, w={rw}, h={rh}"
        else:
            annotated_crop = annotated
            crop_note = "Ảnh đã cắt sẵn: vùng SBD chính là ảnh đầu vào"

        self._set_image(self.orig_label, annotated, *ORIG_MAX)
        self._set_image(self.crop_label, annotated_crop, *CROP_MAX)

        text = result.text
        self.text_var.set(text)
        self.text_label.configure(fg=COLOR_OK if text.isdigit() else COLOR_WARN)

        self.warning_lines = result_warnings(result)
        if self.warning_lines:
            self._set_warning_box(
                "\n".join("• " + line for line in self.warning_lines), kind="warn"
            )
        else:
            self._set_warning_box(
                "Không có cảnh báo: mỗi cột có đúng một ô được tô.", kind="ok"
            )

        for item in self.table.get_children():
            self.table.delete(item)
        for mark in result.marks:
            self.table.insert(
                "",
                tk.END,
                values=(
                    mark.col,
                    mark.row,
                    f"{mark.x:.1f}",
                    f"{mark.y:.1f}",
                    f"{mark.score:.2f}",
                ),
            )

        mode_name = dict(MODES)[self.mode_var.get()]
        mode_actual_name = dict(MODES)[actual]
        mode_note = (
            f"Chế độ: {mode_name} → {mode_actual_name}"
            if self.mode_var.get() == "auto"
            else f"Chế độ: {mode_actual_name}"
        )
        self.status_var.set(
            f"{mode_note} — {crop_note} — {len(result.marks)} ô được đánh dấu."
        )

    def _show_error(self, title: str, message: str) -> None:
        self.result = None
        self.mode_actual = None
        self.error_message = f"{title}: {message}"
        self.warning_lines = [message]
        if self.image is not None:
            self._set_image(self.orig_label, self.image, *ORIG_MAX)
        self._clear_image(self.crop_label)
        self.text_var.set("—")
        self.text_label.configure(fg=COLOR_ERROR)
        self._set_warning_box(f"{title}\n{message}", kind="error")
        for item in self.table.get_children():
            self.table.delete(item)
        self.status_var.set("Không nhận diện được ảnh này.")

    def _set_image(self, label: tk.Label, bgr: np.ndarray, max_w: int, max_h: int) -> None:
        fitted = fit_image(bgr, max_w, max_h)
        photo = tk.PhotoImage(data=to_ppm_bytes(fitted))
        label.configure(image=photo, text="")
        label.image = photo  # giữ tham chiếu để ảnh không bị thu gom

    @staticmethod
    def _clear_image(label: tk.Label) -> None:
        label.configure(image="", text="(không có ảnh)")
        label.image = None

    def _set_warning_box(self, text: str, kind: str) -> None:
        if kind == "error":
            bg, fg, border = "#fef2f2", COLOR_ERROR, "#fca5a5"
        elif kind == "warn":
            bg, fg, border = "#fff7ed", COLOR_WARN, "#fdba74"
        else:
            bg, fg, border = "#f0fdf4", COLOR_OK, "#86efac"
        self.warn_label.configure(text=text, bg=bg, fg=fg, highlightbackground=border)
        self.warn_var.set(text)


def main() -> int:
    root = tk.Tk()
    SBDApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
