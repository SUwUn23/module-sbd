# Module nhận diện số báo danh trên phiếu trả lời trắc nghiệm

Module Python dùng OpenCV để đọc **số báo danh (SBD)** trên phiếu trả lời trắc nghiệm:
nhận ảnh vùng SBD đã cắt sẵn (hoặc ảnh chụp toàn bộ tờ phiếu), tìm các ô được tô,
trả về **toạ độ** của từng ô được đánh dấu và **chuỗi số báo danh** tương ứng.

Tài liệu cơ sở lý thuyết (kiến thức xử lý ảnh, Python, OpenCV):
[`docs/CO_SO_LY_THUYET.md`](docs/CO_SO_LY_THUYET.md).

## 1. Yêu cầu bài toán

| Yêu cầu | Cài đặt trong module |
|---|---|
| a) Nhận ảnh, xác định vị trí các vùng được đánh dấu (toạ độ) | `recognize_sbd().marks`: danh sách `Mark(row, col, x, y, score)` |
| b) Xuất ra chuỗi số báo danh dạng ký tự | `recognize_sbd().text` (ví dụ `"000319"`) |
| c) Tự động cắt vùng SBD từ ảnh chụp toàn bộ tờ giấy thi | `locate_sbd_region()`, `crop_sbd_region()`, `recognize_sheet()` |
| Dùng OpenCV để nhận diện các vùng được khoanh/tô | Ngưỡng mực in + hình thái học + biến đổi phối cảnh của OpenCV |

Quy ước: lưới SBD gồm **10 hàng** (hàng 0..9 = chữ số được chọn) và **đúng 6 cột**
(mỗi cột là một chữ số của SBD, cột 0 ngoài cùng bên trái). Chuỗi SBD đọc theo cột.

Ký tự đặc biệt trong `result.text`:

- `'?'`: cột không có ô nào được tô;
- `'*'`: cột bị tô nhiều ô với độ đậm tương đương (không xác định được chữ số).

## 2. Cấu trúc thư mục

```
sbd/
  locate.py      Định vị lưới SBD, tự cắt vùng SBD, phát hiện ảnh lộn ngược
  recognize.py   Tính mật độ tô từng ô, xuất toạ độ + chuỗi SBD, cảnh báo
  visualize.py   Vẽ khung lưới, khoanh các ô được tô lên ảnh
  cli.py         Giao diện dòng lệnh (python -m sbd.cli)
  gui.py         Giao diện đồ hoạ tkinter (python -m sbd.gui)
samples/         Ảnh mẫu và ảnh demo kết quả
docs/
  CO_SO_LY_THUYET.md  Cơ sở lý thuyết: xử lý ảnh, Python, OpenCV
tests/           Bộ kiểm thử pytest
pytest.ini       Cấu hình pytest
requirements.txt      Thư viện để chạy module
requirements-dev.txt  Thư viện để chạy kiểm thử (pytest)
LICENSE          Giấy phép MIT
.github/workflows/tests.yml  CI: chạy pytest trên GitHub Actions
```

## 3. Cài đặt

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt        # chỉ chạy module
pip install -r requirements-dev.txt    # thêm pytest để chạy kiểm thử
```

Giao diện đồ hoạ dùng `tkinter` (có sẵn trong bản Python cài đặt tiêu chuẩn trên
Windows/macOS; trên Ubuntu cần `sudo apt install python3-tk`). Nếu Python đang dùng
không có `tkinter`, hãy tạo lại `.venv` từ bản Python có `tkinter`.

## 4. Cách sử dụng

### 4.1. Ảnh vùng SBD đã cắt (yêu cầu a, b)

```python
import cv2
from sbd import recognize_sbd

image = cv2.imread("samples/sample_sbd.png")
result = recognize_sbd(image)

print(result.text)    # "000319"
for m in result.marks:
    print(m.col, m.row, round(m.x, 1), round(m.y, 1), round(m.score, 2))
```

Kết quả trên `samples/sample_sbd.png` (toạ độ theo ảnh vùng SBD đã cắt):

| Cột | Hàng = chữ số | x | y | Mật độ tô |
|---|---|---|---|---|
| 0 | 0 | 32.5 | 33.9 | 0.57 |
| 1 | 0 | 55.4 | 33.9 | 0.57 |
| 2 | 0 | 79.0 | 33.9 | 0.55 |
| 3 | 3 | 102.1 | 137.4 | 0.57 |
| 4 | 1 | 125.7 | 68.6 | 0.56 |
| 5 | 9 | 149.7 | 346.8 | 0.51 |

→ SBD = `000319`. (Ảnh này được cắt từ ảnh chụp màn hình đề bài tại lệch `(252, 168)`.)

> Lưu ý Windows: `cv2.imread` không đọc được đường dẫn có dấu tiếng Việt. Khi gọi
> API với đường dẫn loại này, hãy đọc ảnh bằng `np.fromfile` + `cv2.imdecode`
> (CLI trong `sbd/cli.py` đã làm sẵn).

### 4.2. Ảnh chụp toàn bộ tờ giấy thi (yêu cầu c)

```python
import cv2
from sbd import recognize_sheet, locate_sbd_region, crop_sbd_region

sheet = cv2.imread("samples/full_sheet_marked.png")

region = locate_sbd_region(sheet)   # (x, y, w, h) -> (551, 93, 130, 258)
crop = crop_sbd_region(sheet)       # ảnh vùng SBD đã cắt

result = recognize_sheet(sheet)     # tự xác định vùng SBD rồi nhận diện
print(result.text)                  # "240715"
print(result.region)                # (551, 93, 130, 258)
print(result.marks[0])              # Mark(row=0, col=2, x=608.0, y=121.9, score=...)
```

`recognize_sheet` chỉ dò lưới **một lần** trên ảnh gốc (không dò lại trên ảnh đã cắt),
tự phát hiện ảnh bị xoay 180° để lật lại, và trả toạ độ `marks`/`quad` theo ảnh đầu
vào (kể cả ảnh đã lật). Ảnh `samples/full_sheet.png` (chưa tô) cho `"??????"`,
`marks = []`.

### 4.3. Giao diện dòng lệnh

```bash
# Ảnh vùng SBD đã cắt
python -m sbd.cli samples/sample_sbd.png

# Ảnh toàn bộ tờ giấy thi: tự cắt vùng SBD
python -m sbd.cli samples/full_sheet_marked.png --sheet

# In JSON (text, marks, scores, quad, region)
python -m sbd.cli samples/full_sheet_marked.png --sheet --json

# Lưu ảnh đã vẽ khung lưới + tâm các ô được tô
python -m sbd.cli samples/full_sheet_marked.png --sheet --out demo.png
```

Mã thoát: `0` thành công, `1` không tìm thấy lưới hoặc không đọc được SBD
(`SBDNotFoundError` / `SBDUnreadableError`), `2` không đọc/ghi được ảnh (kể cả tệp rỗng).
Ảnh demo: `samples/demo_sample.png`, `samples/demo_full_sheet.png`.

### 4.4. Giao diện đồ hoạ (`python -m sbd.gui`)

```bash
python -m sbd.gui
```

Cửa sổ gồm:

- **Nút "Chọn ảnh..."** và 3 lựa chọn chế độ: **Tự nhận biết** (mặc định, tự phân
  biệt ảnh cả tờ hay vùng đã cắt), **Ảnh cả tờ**, **Vùng đã cắt**.
- **Ảnh gốc** có khung lưới (xanh) và **khoanh đỏ các ô được tô** (kèm nhãn `cột:hàng`).
- **Ảnh vùng số báo danh đã cắt** (với ảnh cả tờ là vùng cắt quanh lưới; với ảnh đã
  cắt sẵn thì chính là ảnh đầu vào), cũng được khoanh các ô được tô.
- **Số báo danh chữ lớn** (xanh khi đủ 6 chữ số; cam khi có `?`/`*`).
- **Cảnh báo rõ ràng** (khung màu):
  - cam: cột bỏ trống (`?`), cột bị tô nhiều ô (`*`, hoặc tạm chọn ô đậm hơn hẳn
    nhưng nhắc kiểm tra lại);
  - đỏ: không tìm thấy lưới số báo danh, ảnh xám/quá nhiều ô đánh dấu
    (`SBDUnreadableError`), không đọc được tệp ảnh;
  - xanh: không có cảnh báo.
- **Bảng toạ độ** các ô được đánh dấu: Cột, Hàng (chữ số), x, y, Mật độ tô.
- **Dòng trạng thái**: chế độ đã dùng (tự nhận biết → ảnh cả tờ / vùng đã cắt),
  vùng SBD đã cắt `x, y, w, h`, số ô được đánh dấu.

Hình ảnh được hiển thị bằng `tk.PhotoImage` với dữ liệu PPM dựng từ mảng OpenCV nên
không cần cài thêm Pillow. Phần nhận diện và logic cảnh báo nằm ở
`recognize_auto` / `result_warnings` (không phụ thuộc tkinter), giao diện chỉ hiển thị.

### 4.5. API

| Hàm / lớp | Ý nghĩa |
|---|---|
| `recognize_sbd(image) -> SBDResult` | Nhận diện trên ảnh vùng SBD đã cắt |
| `recognize_sheet(image) -> SBDResult` | Tự xác định vùng SBD từ ảnh tờ phiếu rồi nhận diện |
| `recognize_auto(image) -> SBDResult` | Tự nhận biết ảnh cả tờ hay vùng đã cắt rồi nhận diện |
| `result_warnings(result) -> list[str]` | Cảnh báo: cột bỏ trống, cột bị tô nhiều ô |
| `find_sbd_grid(image) -> Grid \| None` | Định vị lưới SBD 6 cột (4 góc, các đường kẻ) |
| `locate_sbd_region(image) -> (x, y, w, h)` | Hộp bao vùng SBD (có lề) |
| `crop_sbd_region(image) -> ndarray` | Ảnh vùng SBD đã cắt |
| `is_upside_down(image, grid) -> bool` | Đoán ảnh tờ phiếu bị xoay 180° |
| `draw_result(image, result, offset=(0, 0), show_text=True) -> ndarray` | Vẽ khung lưới, khoanh ô được tô (và chuỗi SBD) lên ảnh |
| `SBDNotFoundError` | Ảnh không có lưới SBD 6 cột |
| `SBDUnreadableError` | Có lưới nhưng quá nhiều ô bị đánh dấu (ảnh mất màu mực in) |
| `SBDResult.to_dict()` | Chuyển kết quả sang `dict` (in JSON) |

`SBDResult` gồm: `text`, `marks`, `scores` (ma trận 10 × cols), `cols`, `quad`,
`region` (chỉ có khi gọi `recognize_sheet`).

Đầu vào không hợp lệ (`None`, ảnh rỗng, số kênh màu khác 1/3/4) → `ValueError`.
Ảnh xám 2D, ảnh 3 kênh BGR, ảnh 4 kênh BGRA và ảnh `(H, W, 1)` đều được chấp nhận.

## 5. Thuật toán

### Bước 1 — Mặt nạ mực in (`locate.ink_mask`)

- Chuyển ảnh sang độ xám. Ước lượng nền giấy bằng phép **đóng hình thái**
  (`MORPH_CLOSE`, nhân ellipse) — nền giấy thích nghi theo vùng sáng tối.
- Điểm ảnh là mực in nếu tối hơn nền: `nền - xám > max(16, 0.07 × nền)`
  (nền = percentile 90 của độ xám).
- Cỡ nhân đóng: `k = min(31, max(min_k, (min(H, W) // 40) | 1))`. Ảnh vùng SBD cắt
  sẵn thường nhỏ nên nhân mặc định (9 px) có thể **nhỏ hơn vết tô kín ô**, làm vết
  tô bị loại khỏi mặt nạ và đứt nét kẻ. Vì vậy `find_sbd_grid` thử lần lượt
  `MIN_KERNELS = (9, 19, 31)` cho đến khi tìm thấy lưới.

### Bước 2 — Định vị lưới SBD (`locate.find_sbd_grid`)

1. Tách các thành phần liên thông của mực in (`connectedComponentsWithStats`);
   bỏ thành phần nhỏ (`w < 25` hoặc `h < 50`). Mỗi thành phần chỉ được dựng mặt nạ
   trong hộp bao của nó (không cấp phát cả ảnh).
2. Với mỗi thành phần: xấp xỉ contour ngoài thành **tứ giác** (`approxPolyDP`),
   rồi **nắn phẳng phối cảnh** (`getPerspectiveTransform` + `warpPerspective`)
   về hình chữ nhật (thêm lề 4 px). Nhờ vậy ảnh bị xoay/nghiêng phối cảnh vẫn
   được xử lý.
3. Trong ảnh nắn phẳng, tìm **đường kẻ dọc** bằng phép **mở hình thái**
   (`MORPH_OPEN`) với nhân dọc dài 30% chiều cao: chỉ nét kẻ liền mạch sống sót,
   các ô tròn và chữ số bị loại. Các cụm cột có mực (profile ≥ 0.80) được **khớp
   vào lưới đều 6 cột** (`_fit_column_lattice`): 7 vị trí mong đợi
   `MARGIN + k·W/6` mỗi vị trí phải có một cụm cách không quá 0.24 bước cột, và
   không cụm nào được lạc quá nửa bước cột khỏi mọi đường kẻ đã khớp. Nhờ vậy lưới
   "8. Mã đề thi" (3 cột) hay lưới 7–9 cột bị loại, ảnh mất một cột không trả về
   chuỗi thiếu chữ số, còn ảnh nhỏ bị xoay/nén có thêm cụm nhiễu vẫn khớp đúng 6 cột.
4. Kiểm tra **10 hàng**: sau khi nắn phẳng, 9 đường kẻ ngang bên trong phải nằm
   đúng vị trí cách đều `MARGIN + k·H/10` và có mực gần như liên tục
   (mỗi đường ≥ 0.5, trung bình ≥ 0.7). Các khung chữ, khối đáp án không đạt
   điều kiện này.
5. Nếu nhiều lưới 6 cột cùng hợp lệ (hiếm) thì lấy lưới ngoài cùng bên trái.

### Bước 3 — Tự cắt vùng SBD và phát hiện ảnh lộn ngược

- Hộp bao vùng SBD: `boundingRect(quad)` mở rộng mỗi phía thêm 8% cạnh lớn nhất
  (tối thiểu 4 px) — `region_from_grid`, `locate_sbd_region`, `crop_sbd_region`.
- `recognize_sheet` = định vị lưới một lần trên ảnh gốc → nhận diện trực tiếp theo
  lưới đó → gắn `region`; **không dò lại lưới trên ảnh đã cắt** (ảnh cắt nhỏ làm
  nhân hình thái co lại, dễ đứt lưới khi ô được tô kín).
- Phát hiện ảnh xoay 180°: phiếu mẫu có dải khung ghi 6 chữ số ngay **trên** lưới
  SBD và khoảng giấy trắng ngay **dưới** lưới. Nếu dải dưới có mực (≥ 0.06) còn dải
  trên trắng (≤ 0.04) thì ảnh bị lộn ngược → lật 180°, nhận diện rồi đổi toạ độ về
  ảnh gốc (`(x, y) → (W−1−x, H−1−y)`).

### Bước 4 — Phát hiện ô được tô (`recognize._recognize_grid`)

1. Nắn phẳng ảnh màu theo lưới (cùng ma trận với bước 2).
2. **Nền giấy cục bộ**: phép đóng trên ảnh nắn phẳng với nhân ellipse
   `k ≈ 1.6 × chiều cao ô` (lớn hơn vết tô kín ô) → `background` bám theo ánh sáng
   không đều.
3. Điểm ảnh là **vết tô** nếu đồng thời:
   - tối: `xám < 0.83 × background`, và
   - **không phải mực in hồng/đỏ**: không thoả `R − G > 35` và `R − B > 15`.
   Nhờ vậy nét kẻ, ô tròn và chữ số in sẵn màu hồng không bị tính là tô; ngưỡng
   0.83 bắt được cả vết bút chì nhạt (xám ~210 trên giấy trắng) lẫn bút mực đen
   (xám 0–60, kể cả tô kín ô hay gạch dấu X).
4. Với mỗi ô: bỏ 18% viền mỗi cạnh (tránh dính đường kẻ), tính
   `score` = tỉ lệ điểm ảnh là vết tô trong lòng ô, và `depth` = độ đậm trung bình
   của vùng tô (0..1, càng đậm càng gần 1).
5. Ô có `score ≥ 0.30` là **ô được đánh dấu**. Toạ độ `(x, y)` là trọng tâm vùng
   tô trong ô, đổi ngược về ảnh gốc bằng ma trận nghịch đảo. (Bút chì cho
   `score ≈ 0.4–0.6`; bút mực đen tô kín cho `≈ 0.9–1.0`; ngưỡng 0.30 loại được
   vệt lem nhỏ ~0.25 khi ảnh thu nhỏ mạnh.)
6. Nếu tổng số ô đánh dấu > `2 × 6 = 12` → `SBDUnreadableError` (ảnh xám làm mất
   màu hồng khiến ô tròn trống bị tính là tô, hoặc không phải phiếu SBD).
7. Mỗi cột:
   - 0 ô đạt ngưỡng → `'?'`;
   - đúng 1 ô → chữ số của ô đó;
   - nhiều ô → chỉ chọn ô có `depth` gấp ≥ 1.5 lần ô kế tiếp (vết tô thật thắng
     vết tẩy còn sót); nếu không thì `'*'`.

## 6. Tham số

| Hằng số | Giá trị | Ý nghĩa |
|---|---|---|
| `locate.ROWS` | 10 | Số hàng của lưới (chữ số 0..9) |
| `locate.COLS` | 6 | Số cột bắt buộc của lưới SBD |
| `locate.MIN_KERNELS` | (9, 19, 31) | Các cỡ nhân đóng thử lần lượt khi dò lưới |
| `locate.LINE_THRESHOLD` | 0.80 | Ngưỡng profile để nhận một đường kẻ |
| `locate.LATTICE_TOLERANCE` | 0.24 | Dung sai khớp cụm đường kẻ dọc vào lưới đều 6 cột (theo bước cột) |
| `locate.ORIENT_MIN_INK`, `ORIENT_MAX_BLANK` | 0.06, 0.04 | Ngưỡng mực dải khung ghi số để phát hiện ảnh lộn ngược |
| `locate.STRIP_DARK_RATIO` | 0.82 | Ngưỡng tối khi đo mực ở dải khung ghi số |
| `locate.MARGIN` | 4 px | Lề ảnh sau khi nắn phẳng |
| `recognize.MARK_THRESHOLD` | 0.30 | Ngưỡng mật độ tô để coi là đã tô |
| `recognize.DARK_RATIO` | 0.83 | Ngưỡng tối so với nền giấy cục bộ |
| `recognize.AMBIGUITY_RATIO` | 1.5 | Độ đậm tối thiểu (so với ô kế tiếp) để chọn khi một cột tô nhiều ô |
| `recognize.MAX_MARKS_FACTOR` | 2 | Số ô đánh dấu tối đa = 2 × số cột |
| `recognize.BACKGROUND_FACTOR` | 1.6 | Cỡ nhân ước lượng nền cục bộ theo chiều cao ô |
| `recognize.PINK_RG`, `PINK_RB` | 35, 15 | Nhận biết mực in hồng/đỏ |
| `recognize.INNER_MARGIN` | 0.18 | Tỉ lệ viền ô bỏ qua khi tính mật độ |

## 7. Kiểm thử

```bash
python -m pytest -q
```

Kết quả: **73 passed**. Nội dung chính:

- `tests/test_recognize.py`
  - phiếu tổng hợp: đúng chuỗi, đúng toạ độ tâm vết tô (sai số ≤ 3 px), ô trống ≈ 0;
  - ảnh mẫu đề bài → `"000319"`, đúng 6 toạ độ; ảnh cắt sẵn cho cùng kết quả
    với toạ độ lệch đúng `(252, 168)`;
  - cột bỏ trống → `'?'`; phiếu trắng → `"??????"`; phiếu độ phân giải thấp;
    ảnh xám; ảnh không có lưới → `SBDNotFoundError`; `to_dict()` ra JSON;
  - lưới 3/4/5/8/9 cột bị từ chối (chỉ nhận đúng 6 cột);
  - tô 2 ô cùng cột (độ đậm tương đương) → `'*'`; vết tẩy nhạt không thắng vết tô thật;
    vết bút chì nhạt (xám 200–210) vẫn nhận; vết bút mực đen (xám 0/5/30) nhận đúng;
    đầu vào `None`/rỗng/sai kênh → `ValueError`; ảnh `(H, W, 1)` được chấp nhận;
  - bền với xoay ±6°/9°, nghiêng phối cảnh, mờ + nén JPEG, ánh sáng không đều.
- `tests/test_locate.py`
  - ảnh tờ phiếu: lưới 6 cột (không nhầm lưới "Mã đề thi" 3 cột), 4 góc đúng;
  - vùng cắt có lề bao trọn lưới; cắt rồi nhận diện → `"240715"`;
  - `recognize_sheet` trả toạ độ theo ảnh tờ phiếu gốc, đúng tâm các ô;
  - phiếu trắng → `"??????"`; ảnh không có lưới → lỗi;
  - bền với xoay, phối cảnh, mờ + JPEG, ánh sáng không đều;
  - ảnh tờ phiếu thu nhỏ còn 50% và 40% kèm xoay/JPEG vẫn nhận đúng `"240715"`;
  - tô kín ô (kín ô tròn và kín cả ô) trên ảnh tờ phiếu và ảnh đã cắt → vẫn đúng;
  - **tô bằng bút mực đen** (xám ~5): ảnh cả tờ, ảnh đã cắt, và ảnh thu nhỏ 50% +
    xoay 3° + JPEG 50 → đúng `"240715"`, đủ 6 ô, không có cảnh báo;
  - ảnh xoay 180° (kể cả kèm nghiêng/phối cảnh) → tự lật, đúng `"240715"`, toạ độ
    theo ảnh đầu vào;
  - ánh sáng chênh lệch mạnh quanh vùng SBD: phiếu trắng không báo thừa ô, phiếu tô đúng;
  - phiếu trắng dạng ảnh xám → `SBDUnreadableError`.
- `tests/test_cli.py`
  - in kết quả mẫu, chế độ `--sheet --json --out`, tệp rỗng/không tồn tại → mã thoát 2,
    ảnh không có lưới hoặc phiếu xám → mã thoát 1.
- `tests/test_gui.py`
  - `recognize_auto`: ảnh cả tờ → có `region`; ảnh đã cắt → `region = None`; ảnh chụp
    màn hình đề bài → cả tờ; ảnh lộn ngược 180° → đúng; không có lưới → lỗi;
  - `result_warnings`: rỗng khi đủ 6 ô; báo cột bỏ trống (gộp nhiều cột); báo cột tô
    nhiều ô (`*`, hoặc "tạm chọn hàng … cần kiểm tra lại");
  - giao diện tkinter (bỏ qua nếu môi trường không có tkinter/màn hình): nạp ảnh cả
    tờ và vùng đã cắt, đổi chế độ auto/sheet/crop, hiện đúng chữ lớn, bảng toạ độ,
    cảnh báo bỏ trống/tô 2 ô, báo lỗi khi không có lưới hoặc không đọc được tệp.

Ảnh mẫu trong `samples/`:
- `sample_screenshot.png`: ảnh chụp màn hình đề bài (chứa lưới mẫu);
- `sample_sbd.png`: vùng SBD cắt từ ảnh trên;
- `full_sheet.png`: phiếu trả lời trắc nghiệm (chưa tô);
- `full_sheet_marked.png`: phiếu đã tô sẵn SBD `240715` (tạo tổng hợp để minh hoạ).

## 8. Giả định và hạn chế

- Phiếu in nét kẻ/ô tròn màu hồng hoặc đỏ như mẫu. Với phiếu in đen trắng hoặc ảnh
  xám, phần loại mực hồng không hoạt động: ô tròn trống bị tính là đã tô và module
  báo `SBDUnreadableError` (quá nhiều ô đánh dấu) thay vì trả số sai.
- Tô bằng bút mực hồng/đỏ sẽ bị bộ lọc màu loại (coi là nét in). Bút mực **đen**
  (kể cả tô kín ô, gạch dấu X) được nhận bình thường, `score` gần 1.0.
- Vết tô rất nhạt (xám > ~0.83 × nền, tức > ~210 trên giấy trắng) bị bỏ qua.
- Ảnh tờ phiếu bị thu nhỏ rất mạnh (≤ 50%, lưới chỉ còn ~46 px rộng) kèm xoay và
  nén JPEG có thể không tìm thấy lưới (`SBDNotFoundError`); ảnh thu nhỏ 60–75% trở
  lên, ảnh gốc và ảnh chụp điện thoại thông thường đều nhận đúng.
- Góc xoay: đã kiểm thử tới ±30°; ảnh tờ phiếu bị xoay 180° được tự động lật.
  Ảnh xoay 90°/270° hoặc nghiêng ≥ 45° chưa hỗ trợ (báo `SBDNotFoundError`).
  Ảnh vùng SBD đã cắt sẵn (không có dải khung ghi số) không tự phát hiện được 180°.
- Ảnh quá mờ, lưới bị che khuất hoặc bị cắt mất góc có thể không định vị được
  (`SBDNotFoundError`). Bóng đổ có cạnh sắc hoặc vùng loá mạnh có thể làm mất lưới.
- Một cột tô nhiều ô: chọn ô đậm hơn hẳn nếu có, nếu không thì `'*'`; `marks` vẫn
  liệt kê tất cả các ô được đánh dấu để nơi gọi kiểm tra.
- Module chỉ đọc vùng số báo danh; không chấm phần trả lời trắc nghiệm và không
  đọc phần chữ viết tay.
