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

Quy ước: lưới SBD gồm **10 hàng** (hàng 0..9 = chữ số được chọn) và **6 cột**
(mỗi cột là một chữ số của SBD, cột 0 ngoài cùng bên trái). Chuỗi SBD đọc theo cột.

## 2. Cấu trúc thư mục

```
sbd/
  locate.py      Định vị lưới SBD, tự cắt vùng SBD từ ảnh tờ phiếu
  recognize.py   Tính mật độ tô từng ô, xuất toạ độ + chuỗi SBD
  visualize.py   Vẽ khung lưới, tâm các ô được tô lên ảnh
  cli.py         Giao diện dòng lệnh (python -m sbd.cli)
samples/         Ảnh mẫu và ảnh demo kết quả
docs/
  CO_SO_LY_THUYET.md  Cơ sở lý thuyết: xử lý ảnh, Python, OpenCV
tests/           Bộ kiểm thử pytest
pytest.ini       Cấu hình pytest
requirements.txt Thư viện cần cài
```

## 3. Cài đặt

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt
```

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
| 0 | 0 | 32.6 | 33.8 | 0.52 |
| 1 | 0 | 55.8 | 34.1 | 0.50 |
| 2 | 0 | 79.3 | 33.9 | 0.49 |
| 3 | 3 | 102.3 | 137.3 | 0.50 |
| 4 | 1 | 125.9 | 68.6 | 0.51 |
| 5 | 9 | 149.8 | 346.7 | 0.39 |

→ SBD = `000319`. (Ảnh này được cắt từ ảnh chụp màn hình đề bài tại lệch `(252, 168)`.)

### 4.2. Ảnh chụp toàn bộ tờ giấy thi (yêu cầu c)

```python
import cv2
from sbd import recognize_sheet, locate_sbd_region, crop_sbd_region

sheet = cv2.imread("samples/full_sheet_marked.png")

region = locate_sbd_region(sheet)   # (x, y, w, h) -> (551, 93, 130, 258)
crop = crop_sbd_region(sheet)       # ảnh vùng SBD đã cắt

result = recognize_sheet(sheet)     # tự cắt rồi nhận diện
print(result.text)                  # "240715"
print(result.region)                # (551, 93, 130, 258)
print(result.marks[0])              # Mark(row=0, col=2, x=608.0, y=121.9, score=...)
```

Toạ độ trong `result.marks` và `result.quad` của `recognize_sheet` tính theo ảnh
tờ giấy đầu vào. Ảnh `samples/full_sheet.png` (chưa tô) cho kết quả `"??????"`,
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

Ảnh demo: `samples/demo_sample.png`, `samples/demo_full_sheet.png`.

### 4.4. API

| Hàm / lớp | Ý nghĩa |
|---|---|
| `recognize_sbd(image) -> SBDResult` | Nhận diện trên ảnh vùng SBD đã cắt |
| `recognize_sheet(image) -> SBDResult` | Tự cắt vùng SBD từ ảnh tờ phiếu rồi nhận diện |
| `find_sbd_grid(image) -> Grid \| None` | Định vị lưới SBD (4 góc, số cột, các đường kẻ) |
| `locate_sbd_region(image) -> (x, y, w, h)` | Hộp bao vùng SBD (có lề) |
| `crop_sbd_region(image) -> ndarray` | Ảnh vùng SBD đã cắt |
| `draw_result(image, result) -> ndarray` | Vẽ kết quả lên ảnh |
| `SBDNotFoundError` | Lỗi khi ảnh không có lưới SBD |
| `SBDResult.to_dict()` | Chuyển kết quả sang `dict` (in JSON) |

`SBDResult` gồm: `text`, `marks`, `scores` (ma trận 10 × cols), `cols`, `quad`,
`region` (chỉ có khi gọi `recognize_sheet`).

## 5. Thuật toán

### Bước 1 — Mặt nạ mực in (`locate.ink_mask`)

- Chuyển ảnh sang độ xám. Ước lượng nền giấy bằng phép **đóng hình thái**
  (`MORPH_CLOSE`, nhân ellipse) — nền giấy thích nghi theo vùng sáng tối.
- Điểm ảnh là mực in nếu tối hơn nền: `nền - xám > max(16, 0.07 × nền)`
  (nền = percentile 90 của độ xám). Ngưỡng này bắt được cả nét kẻ hồng nhạt
  lẫn vết tô chì đậm.

### Bước 2 — Định vị lưới SBD (`locate.find_sbd_grid`)

1. Tách các thành phần liên thông của mực in (`connectedComponentsWithStats`);
   bỏ thành phần nhỏ (`w < 25` hoặc `h < 50`).
2. Với mỗi thành phần: xấp xỉ contour ngoài thành **tứ giác** (`approxPolyDP`),
   rồi **nắn phẳng phối cảnh** (`getPerspectiveTransform` + `warpPerspective`)
   về hình chữ nhật (thêm lề 4 px). Nhờ vậy ảnh bị xoay/nghiêng phối cảnh vẫn
   được xử lý.
3. Trong ảnh nắn phẳng, tìm **đường kẻ dọc** bằng phép **mở hình thái**
   (`MORPH_OPEN`) với nhân dọc dài 30% chiều cao: chỉ nét kẻ liền mạch sống sót,
   các ô tròn và chữ số bị loại. Đếm cụm cột có mực (profile ≥ 0.85) → số cột
   = số đường kẻ − 1; chấp nhận 4..9 cột và các đường kẻ phải **cách đều nhau**
   (lệch so với trung vị ≤ 30%), tránh nhận nhầm khi ảnh quá nhỏ/nhòe làm một
   đường kẻ bị tách thành nhiều cụm.
4. Kiểm tra **10 hàng**: sau khi nắn phẳng, 9 đường kẻ ngang bên trong phải nằm
   đúng vị trí cách đều `MARGIN + k·H/10` và có mực gần như liên tục
   (mỗi đường ≥ 0.5, trung bình ≥ 0.7). Các khung chữ, khối đáp án không đạt
   điều kiện này.
5. Chọn ứng viên: ưu tiên lưới **6 cột** (đúng mẫu SBD), nếu không có thì lấy
   lưới ngoài cùng bên trái. Lưới "8. Mã đề thi" trên phiếu mẫu chỉ có 3 cột nên
   bị loại ngay từ điều kiện số cột (4..9), không bao giờ bị nhầm với lưới SBD.

### Bước 3 — Tự cắt vùng SBD (`locate.locate_sbd_region`, `crop_sbd_region`)

Lấy hộp bao của 4 góc lưới, mở rộng mỗi phía thêm 8% cạnh lớn nhất (tối thiểu
4 px), cắt ảnh. `recognize_sheet` = định vị → cắt → gọi `recognize_sbd` trên
vùng đã cắt → cộng lệch toạ độ để trả về toạ độ trên ảnh tờ phiếu gốc.

### Bước 4 — Phát hiện ô được tô (`recognize._recognize_grid`)

1. Nắn phẳng ảnh màu theo lưới (cùng ma trận với bước 2).
2. `paper` = percentile 90 độ xám trong lòng lưới.
3. Điểm ảnh được coi là **vết tô** nếu đồng thời:
   - tối: `xám < 0.75 × paper`, và
   - **không phải mực in hồng/đỏ**: không thoả `R − G > 35` và `R − B > 15`.
   Nhờ vậy nét kẻ, ô tròn và chữ số in sẵn màu hồng không bị tính là tô.
4. Với mỗi ô: bỏ 18% viền mỗi cạnh (tránh dính đường kẻ), tính
   `score` = tỉ lệ điểm ảnh là vết tô trong lòng ô.
5. Ô có `score ≥ 0.25` là **ô được đánh dấu**. Toạ độ `(x, y)` là trọng tâm
   vùng tô trong ô, được đổi ngược về ảnh gốc bằng ma trận nghịch đảo.
   (Ô trống thực tế cho `score ≈ 0`, ô được tô cho `score ≈ 0.4–0.6`.)
6. Mỗi cột: chọn hàng có `score` lớn nhất → chữ số; nếu `< 0.25` → `'?'`.

## 6. Tham số

| Hằng số | Giá trị | Ý nghĩa |
|---|---|---|
| `locate.ROWS` | 10 | Số hàng của lưới (chữ số 0..9) |
| `locate.PREFERRED_COLS` | 6 | Số cột ưu tiên (SBD 6 chữ số) |
| `locate.MIN_COLS`, `MAX_COLS` | 4, 9 | Khoảng số cột chấp nhận |
| `locate.LINE_THRESHOLD` | 0.85 | Ngưỡng profile để nhận một đường kẻ |
| `locate.LINE_GAP_TOLERANCE` | 0.3 | Độ lệch tối đa giữa các khoảng cách đường kẻ dọc |
| `locate.MARGIN` | 4 px | Lề ảnh sau khi nắn phẳng |
| `recognize.MARK_THRESHOLD` | 0.25 | Ngưỡng mật độ tô để coi là đã tô |
| `recognize.DARK_RATIO` | 0.75 | Ngưỡng tối so với nền giấy |
| `recognize.PINK_RG`, `PINK_RB` | 35, 15 | Nhận biết mực in hồng/đỏ |
| `recognize.INNER_MARGIN` | 0.18 | Tỉ lệ viền ô bỏ qua khi tính mật độ |

## 7. Kiểm thử

```bash
python -m pytest -q
```

Kết quả: **33 passed**. Nội dung chính:

- `tests/test_recognize.py`
  - phiếu tổng hợp: đúng chuỗi, đúng toạ độ tâm vết tô (sai số ≤ 3 px), ô trống ≈ 0;
  - ảnh mẫu đề bài → `"000319"`, đúng 6 toạ độ; ảnh cắt sẵn cho cùng kết quả
    với toạ độ lệch đúng `(252, 168)`;
  - cột bỏ trống → `'?'`; phiếu trắng → `"??????"`; phiếu độ phân giải thấp;
    ảnh xám; ảnh không có lưới → `SBDNotFoundError`; `to_dict()` ra JSON;
  - lưới 4/5/8/9 cột vẫn nhận được (dự phòng khi phiếu khác mẫu); lưới 3 cột bị từ chối;
  - bền với xoay ±6°/9°, nghiêng phối cảnh, mờ + nén JPEG, ánh sáng không đều.
- `tests/test_locate.py`
  - ảnh tờ phiếu: lưới 6 cột (không nhầm lưới "Mã đề thi" 3 cột), 4 góc đúng;
  - vùng cắt có lề bao trọn lưới; cắt rồi nhận diện → `"240715"`;
  - `recognize_sheet` trả toạ độ theo ảnh tờ phiếu gốc, đúng tâm các ô;
  - phiếu trắng → `"??????"`; ảnh không có lưới → lỗi;
  - bền với xoay, phối cảnh, mờ + JPEG, ánh sáng không đều;
  - ảnh tờ phiếu thu nhỏ còn 50% và 40% kèm xoay/JPEG vẫn nhận đúng `"240715"`.

Ảnh mẫu trong `samples/`:
- `sample_screenshot.png`: ảnh chụp màn hình đề bài (chứa lưới mẫu);
- `sample_sbd.png`: vùng SBD cắt từ ảnh trên;
- `full_sheet.png`: phiếu trả lời trắc nghiệm (chưa tô);
- `full_sheet_marked.png`: phiếu đã tô sẵn SBD `240715` (tạo tổng hợp để minh hoạ).

## 8. Giả định và hạn chế

- Phiếu in nét kẻ/ô tròn màu hồng hoặc đỏ như mẫu. Với phiếu in đen trắng,
  phần loại mực hồng không hoạt động nên ô tròn trống có thể bị tính là đã tô.
- Tô bằng bút mực hồng/đỏ sẽ bị bộ lọc màu loại (coi là nét in).
- Ảnh quá mờ, lưới bị che khuất hoặc bị cắt mất góc có thể không định vị được
  (khi đó `recognize_*` ném `SBDNotFoundError`).
- Một cột tô nhiều ô: chuỗi lấy ô có mật độ lớn nhất, còn `marks` vẫn liệt kê
  tất cả các ô được đánh dấu để nơi gọi kiểm tra.
- Module chỉ đọc vùng số báo danh; không chấm phần trả lời trắc nghiệm và không
  đọc phần chữ viết tay.
