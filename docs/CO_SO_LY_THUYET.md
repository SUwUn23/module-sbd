# Cơ sở lý thuyết — Module nhận diện số báo danh trên phiếu trả lời trắc nghiệm

Tài liệu này trình bày phần lý thuyết phục vụ hai yêu cầu:

- **a) Kiến thức xử lý ảnh**: ảnh số, cách đọc ảnh và các giải thuật cơ bản được dùng
  trong module (ngưỡng, hình thái học, thành phần liên thông, contour, biến đổi phối cảnh,
  phân tích profile, trích đặc trưng).
- **b) Python và OpenCV**: cách tổ chức mã nguồn, kiểu dữ liệu ảnh của NumPy/OpenCV và
  danh mục hàm OpenCV đã sử dụng.

Mỗi phần lý thuyết đều chỉ rõ hàm tương ứng trong mã nguồn (`sbd/locate.py`,
`sbd/recognize.py`) để đối chiếu giữa lý thuyết và cài đặt.

---

## Phần A. Kiến thức xử lý ảnh

### A.1. Ảnh số và cách đọc ảnh

**Ảnh số** là một bảng điểm ảnh (pixel) xếp theo hàng và cột. Với ảnh độ xám 8-bit:

```
I(y, x) ∈ {0, 1, ..., 255},  y = 0..H-1 (hàng),  x = 0..W-1 (cột)
```

- `0` là đen, `255` là trắng.
- **Ảnh màu** là 3 ma trận xếp chồng, mỗi điểm ảnh có 3 giá trị kênh màu; trong
  OpenCV thứ tự kênh mặc định là **B, G, R** (không phải R, G, B).
- **Hệ toạ độ ảnh**: gốc ở góc trên-trái, trục `x` hướng sang phải, trục `y` hướng
  xuống dưới. Điểm ảnh có toạ độ `(x, y)` nằm ở phần tử `image[y, x]` của mảng.
- Trong Python, ảnh là `numpy.ndarray` kiểu `uint8`:
  - ảnh xám: kích thước `(H, W)`;
  - ảnh màu: kích thước `(H, W, 3)`.

**Đọc ảnh** bằng OpenCV:

```python
img = cv2.imread("samples/sample_sbd.png", cv2.IMREAD_COLOR)  # BGR, (H, W, 3)
gray = cv2.imread("samples/sample_sbd.png", cv2.IMREAD_GRAYSCALE)  # (H, W)
```

- `IMREAD_COLOR` (mặc định): ảnh BGR 3 kênh; `IMREAD_GRAYSCALE`: ảnh xám 1 kênh;
  `IMREAD_UNCHANGED`: giữ nguyên kênh alpha nếu có.
- Trên Windows, `cv2.imread` không đọc được đường dẫn có dấu tiếng Việt. Module
  `sbd/cli.py` đọc bằng `np.fromfile` + `cv2.imdecode`, và ghi bằng `cv2.imencode`
  + `ndarray.tofile` để tránh lỗi này.
- Ghi ảnh: `cv2.imwrite(path, image)`.

**Ví dụ đọc ảnh và truy cập điểm ảnh:**

```python
h, w = gray.shape
print(h, w, gray.dtype)      # 374 184 uint8 (ảnh samples/sample_sbd.png)
print(gray[10, 20])          # độ xám tại hàng 10, cột 20
```

### A.2. Không gian màu và chuyển đổi sang ảnh xám

Ảnh màu được chuyển sang độ xám theo công thức (OpenCV dùng đúng các hệ số này cho
ảnh 8-bit):

```
Gray = 0.299·R + 0.587·G + 0.114·B
```

```python
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
```

Ý nghĩa trong module:

- **Ảnh xám** dùng để tách mực in khỏi nền giấy (`locate.ink_mask`) vì chỉ cần độ
  tương phản sáng/tối, không cần màu.
- **Các kênh R, G, B** vẫn được giữ lại để phân biệt mực in màu hồng/đỏ với vết tô
  chì/đen. Một điểm ảnh được coi là mực hồng khi:

```
R − G > 35  và  R − B > 15        (hằng số PINK_RG, PINK_RB trong sbd/recognize.py)
```

  Nét kẻ, ô tròn và chữ số in sẵn màu hồng có `R` trội hơn hẳn `G`, `B`; còn vết tô
  bút chì/bút mực đen có 3 kênh gần bằng nhau nên không bị loại.

### A.3. Ngưỡng hoá (thresholding) và ngưỡng thích nghi

**Ngưỡng hoá** biến ảnh xám thành ảnh nhị phân (0/255):

```
nhị phân(x, y) = 255 nếu Gray(x, y) < T, ngược lại 0
```

Các biến thể thường gặp: ngưỡng cố định, ngưỡng Otsu (tự chọn `T` tối ưu theo
histogram), ngưỡng thích nghi (`cv2.adaptiveThreshold` — mỗi vùng có ngưỡng riêng).

Module dùng **ngưỡng thích nghi theo nền giấy** (`locate.ink_mask`):

1. Ước lượng nền giấy `background` bằng phép đóng hình thái (mục A.4) — nền này
   "trải phẳng" các nét in nhưng vẫn bám theo độ sáng tối của từng vùng ảnh.
2. `paper` = percentile 90 của độ xám toàn ảnh (mức sáng điển hình của giấy).
3. Điểm ảnh là mực in nếu tối hơn nền:

```
background − Gray > max(16, 0.07 · paper)
```

Ưu điểm so với ngưỡng cố định: ảnh chụp bị tối một phía hoặc ánh sáng không đều vẫn
tách được nét in, vì ngưỡng so với nền cục bộ chứ không so với một hằng số.

Ngoài ra, trong bước chấm ô (`recognize._recognize_grid`), ngưỡng "tối" được đặt
tương đối theo nền giấy **cục bộ** của lưới:

```
background = đóng hình thái ảnh xám nắn phẳng, nhân ellipse ≈ 1.6 × chiều cao ô
điểm tối  ⇔  Gray < 0.83 · background      (hằng số DARK_RATIO)
điểm tô   ⇔  điểm tối  và  không phải mực hồng
```

Nhân đóng lớn hơn cả vết tô kín ô nên `background` là mức sáng của riêng giấy, bám
theo ánh sáng không đều (vùng tối một phía không làm ô trống bị tính là tô).

### A.4. Hình thái học (morphology)

Hình thái học thao tác trên ảnh nhị phân với một **phần tử cấu trúc** (structuring
element) `B`:

| Phép toán | Ký hiệu | Cách làm | Tác dụng |
|---|---|---|---|
| Giãn | `A ⊕ B` | quét `B` qua ảnh, điểm trắng lan ra | nối nét gần nhau, lấp khe nhỏ |
| Co | `A ⊖ B` | điểm trắng bị thu hẹp | xoá nhiễu nhỏ, làm mảnh nét |
| **Mở** (opening) | `A ∘ B = (A ⊖ B) ⊕ B` | co rồi giãn | **xoá vật thể nhỏ hơn `B`**, giữ nét dài theo hướng của `B` |
| **Đóng** (closing) | `A • B = (A ⊕ B) ⊖ B` | giãn rồi co | **lấp lỗ hổng tối nhỏ hơn `B`**, giữ hình dạng vật thể lớn |

OpenCV: `cv2.getStructuringElement(shape, (w, h))` tạo phần tử cấu trúc;
`cv2.morphologyEx(src, cv2.MORPH_OPEN / MORPH_CLOSE, kernel)` thực hiện phép toán.

Module dùng hình thái học ở hai chỗ:

1. **Ước lượng nền giấy** — `MORPH_CLOSE` với nhân ellipse kích thước
   `k = min(31, max(min_k, (min(H, W) // 40) | 1))` (số lẻ). Phép đóng "lấp" các nét
   kẻ, ô tròn, chữ số (đều nhỏ hơn `k`) thành màu giấy, nên `background` trở thành
   bản đồ độ sáng của riêng nền giấy. Ảnh vùng SBD đã cắt thường nhỏ nên `min_k`
   mặc định chỉ 9 px — nhỏ hơn vết tô kín ô (≈ 13–21 px), làm vết tô bị loại khỏi
   mặt nạ và đứt nét kẻ. Vì vậy `find_sbd_grid` thử lần lượt
   `MIN_KERNELS = (9, 19, 31)` cho đến khi tìm thấy lưới.
2. **Tìm đường kẻ dọc** — `MORPH_OPEN` với nhân chữ nhật `(1, 0.3·H)` (dài theo
   phương dọc, rộng 1 px). Chỉ những nét liền mạch dài ít nhất 30% chiều cao lưới
   mới tồn tại sau phép mở; các ô tròn (đường kính ≈ 13 px) và chữ số bị xoá sạch.
   Nhờ vậy profile theo cột chỉ còn các đỉnh tại đường kẻ dọc.

### A.5. Thành phần liên thông (connected components)

Hai điểm ảnh foreground được coi là kề nhau theo lân cận **4** (trên, dưới, trái,
phải) hoặc **8** (thêm 4 đường chéo). **Thành phần liên thông** là tập điểm ảnh
foreground nối được với nhau qua các điểm kề. Giải thuật gán nhãn điển hình quét ảnh
hai lượt và dùng cấu trúc disjoint-set (union–find) để hợp nhất nhãn.

```python
count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
# stats[i] = [x, y, width, height, area] của thành phần i
# labels[y, x] = nhãn thành phần chứa điểm ảnh (x, y)
```

Trong module (`locate.find_sbd_grid`):

- Mỗi thành phần liên thông của mặt nạ mực in là một **ứng viên**: lưới SBD, lưới
  "Mã đề thi", khung thông tin thí sinh, dòng chữ, ...
- Bỏ ngay thành phần nhỏ (`width < 25` hoặc `height < 50`) để giảm khối lượng tính.
- Với từng ứng viên, chỉ dựng lại mặt nạ trong **hộp bao** của thành phần
  (`np.where(labels[y:y+h, x:x+w] == i, 255, 0)`) thay vì cấp phát cả ảnh, rồi mới
  phân tích tiếp.

### A.6. Contour và xấp xỉ đa giác

**Contour** là đường bao các điểm ảnh foreground cùng giá trị, thu được bằng
`cv2.findContours`:

```python
contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
outer = max(contours, key=cv2.contourArea)
```

- `RETR_EXTERNAL`: chỉ lấy đường bao ngoài cùng (bỏ qua lỗ bên trong như lòng ô tròn).
- `CHAIN_APPROX_SIMPLE`: nén các đoạn thẳng ngang/dọc liên tiếp thành 2 điểm cuối.

**Xấp xỉ đa giác** bằng giải thuật Douglas–Peucker (`cv2.approxPolyDP`): giữ các
điểm làm đường bao lệch khỏi đường nối nhiều nhất; tham số `epsilon` là sai số cho
phép. Module thử `epsilon = 1%, 2%, 3%, 4%, 5%` của chu vi (`cv2.arcLength`) và nhận
tứ giác đầu tiên thoả:

- có đúng 4 đỉnh;
- là đa giác lồi (`cv2.isContourConvex`).

Lưới SBD (một hình chữ nhật có viền liền) cho contour ngoài đúng là hình chữ nhật,
nên xấp xỉ 4 đỉnh rất ổn định kể cả khi ảnh bị xoay hay nghiêng phối cảnh.

**Sắp xếp 4 đỉnh** (`locate._order_quad`) để luôn có thứ tự trên-trái (TL),
trên-phải (TR), dưới-phải (BR), dưới-trái (BL):

| Đỉnh | Đặc trưng |
|---|---|
| TL | `x + y` nhỏ nhất |
| BR | `x + y` lớn nhất |
| TR | `y − x` nhỏ nhất |
| BL | `y − x` lớn nhất |

### A.7. Biến đổi hình học và phối cảnh

Phép biến đổi phối cảnh (homography) biểu diễn bằng ma trận 3×3:

```
[x', y', w']ᵀ = H · [x, y, 1]ᵀ ,   x_đích = x'/w',  y_đích = y'/w'
```

`H` có 8 bậc tự do (chuẩn hoá `H[2,2] = 1`), xác định duy nhất từ 4 cặp điểm tương
ứng không thẳng hàng:

```python
H = cv2.getPerspectiveTransform(src_quad, dst_rect)
warped = cv2.warpPerspective(image, H, (width, height), flags=cv2.INTER_LINEAR,
                             borderValue=255)
```

- `warpPerspective` biến mỗi điểm ảnh đích ngược về nguồn theo `H⁻¹` rồi lấy mẫu
  màu bằng **nội suy song tuyến tính** (`INTER_LINEAR`).
- `borderValue` là giá trị cho các điểm ảnh nằm ngoài ảnh nguồn (dùng 255 cho ảnh
  màu/giấy trắng, 0 cho mặt nạ).

Module dùng biến đổi phối cảnh theo hai chiều:

1. **Nắn phẳng lưới** (`locate._grid_from_quad`): 4 đỉnh tứ giác của lưới được ánh xạ
   về hình chữ nhật `W × H` (kèm lề `MARGIN = 4 px` để không cắt mất đường viền
   ngoài). Sau bước này, lưới dù bị xoay/nghiêng phối cảnh đều trở thành lưới
   thẳng hàng với trục toạ độ — điều kiện để phép chiếu profile ở mục A.8 chính xác.
2. **Đổi toạ độ về ảnh gốc** (`recognize._recognize_grid`): tâm vết tô được tính
   trong ảnh nắn phẳng, sau đó nhân với ma trận nghịch đảo `H⁻¹`:

```python
H_inv = np.linalg.inv(H)                     # lưu sẵn trong Grid.to_source
x', y', w' = H_inv @ [x_rect, y_rect, 1]
x_gốc, y_gốc = x' / w', y' / w'
```

Nhờ vậy toạ độ trả về cho người dùng luôn nằm trên ảnh đầu vào (ảnh vùng SBD hoặc
ảnh tờ giấy gốc), kể cả khi lưới bị xoay.

Ngoài ra, kiểm thử dùng các biến đổi hình học khác để tạo ảnh thử:

- `cv2.getRotationMatrix2D` + `cv2.warpAffine`: xoay ảnh quanh tâm (biến đổi affine,
  2×3).
- `cv2.getPerspectiveTransform` + `cv2.warpPerspective`: tạo ảnh nghiêng phối cảnh.

### A.8. Phân tích profile (projection profile)

Cho mặt nạ nhị phân `M(y, x) ∈ {0, 1}` kích thước `H × W`, **profile theo cột** là tỉ
lệ điểm foreground trên mỗi cột:

```
p_x(x) = (1/H) · Σ_y M(y, x)
```

- Đường kẻ dọc liền mạch cho `p_x(x) ≈ 1` tại (các) cột của nó.
- Các ô tròn/chữ chỉ cho `p_x(x)` thấp, không liên tục theo `y`, nên bị phép mở
  (mục A.4) loại trước khi tính profile.

**Gom cụm đỉnh** (`locate._group_centers`): lấy các chỉ số có `profile ≥ 0.80`
(`LINE_THRESHOLD`); các chỉ số liên tiếp (cách nhau không quá 2 cột) thuộc cùng một
đường kẻ (do nét kẻ dày 1–3 px hoặc bị nhòe khi nội suy); vị trí đường kẻ là trung
bình cộng các chỉ số trong cụm. Ngưỡng 0.80 đủ thấp để giữ "lõi" đường kẻ ở ảnh nhỏ
bị xoay/nén (profile có thể chỉ còn ~0.8–0.9) nhưng đủ cao để không bắt các cột lân
cận do nội suy (profile ~0.5–0.75).

**Khớp vào lưới đều 6 cột** (`locate._fit_column_lattice`): sau khi nắn phẳng, 7
đường kẻ dọc của lưới SBD phải nằm tại các vị trí cách đều

```
e_k = MARGIN + k · W / 6,   k = 0..6        (W = chiều rộng lưới sau nắn phẳng)
```

Với mỗi `e_k`, lấy cụm gần nhất; yêu cầu:

```
|cluster(e_k) − e_k| ≤ 0.24 · (W/6)          với mọi k   (LATTICE_TOLERANCE)
và mọi cụm còn lại phải cách một đường kẻ đã khớp ≤ 0.5 · (W/6)
```

- Thiếu đường kẻ nào (ảnh mất cột) → loại ứng viên (báo lỗi, không trả chuỗi thiếu
  chữ số).
- Cụm nhiễu sát đường kẻ thật (ảnh nhỏ, xoay, nén JPEG) → bị bỏ qua, không làm hỏng
  phép đếm như cách đếm thô trước đây.
- Lưới có nhiều hơn 6 cột (7–9 cột) → có cụm lạc quá nửa bước cột hoặc lệch > 0.24
  bước cột → bị loại.
- Lưới "8. Mã đề thi" trên phiếu mẫu chỉ có 3 cột nên không bao giờ khớp lưới 6 cột.

**Kiểm tra 10 hàng** (`locate._grid_from_quad`): sau khi nắn phẳng, nếu lưới có 10
hàng thì 9 đường kẻ ngang bên trong phải nằm tại các vị trí cách đều

```
y_k = MARGIN + k · H / 10,   k = 1..9
```

với dung sai `tol = max(1, round(0.012·H))`. Tại mỗi vị trí, lấy giá trị profile
theo hàng lớn nhất trong cửa sổ `[y_k − tol, y_k + tol]`; yêu cầu **mỗi đường ≥ 0.5**
và **trung bình ≥ 0.7**. Các khung chữ nhật lớn (khối đáp án, khung thông tin) không
có 9 đường ngang cách đều kiểu này nên bị loại.

**Chọn lưới SBD**: mọi ứng viên hợp lệ đều có đúng 6 cột; nếu có nhiều lưới như
vậy (hiếm) thì lấy lưới ngoài cùng bên trái (`x` nhỏ nhất).

### A.9. Trích đặc trưng và phân loại ô được tô

Với mỗi ô `(hàng r, cột c)`, lấy vùng lòng ô sau khi bỏ `INNER_MARGIN = 18%` mỗi
cạnh (tránh dính đường kẻ và viền ô), rồi tính **mật độ tô**:

```
score(r, c) = số điểm ảnh "tô" trong lòng ô / tổng số điểm ảnh lòng ô
```

Điểm ảnh "tô" được xác định ở mục A.3 (tối hơn `0.83·background` và không phải mực
hồng). Đây là bài toán **phân loại nhị phân một đặc trưng** với ngưỡng cố định:

```
ô được đánh dấu  ⇔  score ≥ 0.30        (MARK_THRESHOLD)
```

Thực nghiệm trên ảnh mẫu: ô trống cho `score ≈ 0.00` (ảnh nhỏ bị nén tới ~0.06); ô
được tô cho `score ≈ 0.51–0.57` (ảnh chụp màn hình độ phân giải thấp), `≈ 0.81–0.90`
(vết tô trong ảnh phiếu tổng hợp) và `≈ 0.9–1.0` khi tô kín bằng bút mực đen. Ngưỡng
0.30 nằm giữa hai cụm và loại được vệt lem rất nhỏ (~0.25) khi ảnh bị thu nhỏ mạnh.

**Vết tô bằng bút mực đen**: mực đen có độ xám rất thấp (0–60, kể cả bút dạ tô kín
ô hay gạch dấu X) nên luôn thoả `Gray < 0.83·background` và không bị bộ lọc mực hồng
loại; `score` đạt gần 1.0. Khi tô kín cả ô, phần tô có thể chạm đường kẻ — nhờ phép
đóng với nhân 9/19/31 px ở bước định vị lưới, nét kẻ trong mặt nạ mực in không bị
đứt nên lưới vẫn được tìm thấy.

**Độ đậm** (`depth`): với mỗi điểm ảnh trong lòng ô, đặt

```
d(x, y) = clip((0.83·background − Gray) / (0.83·background), 0, 1)   (0 nếu là mực hồng)
depth(r, c) = trung bình d(x, y) trên lòng ô
```

Vết tô chì đậm hoặc bút mực đen cho `depth` lớn (≈ 0.4–0.7), vết tẩy còn sót hoặc
vết tô nhạt cho `depth` nhỏ hơn nhiều (≈ 0.15–0.25). `depth` chỉ dùng để phân định
khi một cột có nhiều ô đạt ngưỡng.

**Toạ độ vết tô**: trọng tâm các điểm ảnh "tô" trong lòng ô:

```
x_rect = (1/N) · Σ x_i ,   y_rect = (1/N) · Σ y_i
```

rồi đổi về ảnh gốc bằng homography nghịch đảo (mục A.7).

**Kiểm tra số ô đánh dấu bất thường**: nếu tổng số ô có `score ≥ 0.30` lớn hơn
`2 × 6 = 12` thì ném `SBDUnreadableError`. Một phiếu hợp lệ chỉ có tối đa 6 ô chính
(cùng vài vết tẩy); con số quá lớn là dấu hiệu ảnh bị mất màu mực in (ảnh xám làm ô
tròn trống cũng bị tính là "tô") hoặc không phải phiếu SBD.

**Suy ra chuỗi số báo danh**: với mỗi cột `c`, gọi `chosen` là các hàng có
`score ≥ 0.30`:

```
chosen rỗng            → '?'      (cột không được tô)
chosen có đúng 1 hàng  → chữ số của hàng đó
chosen có ≥ 2 hàng     → gọi a, b là hai hàng có depth lớn nhất
                         nếu depth(a) ≥ 1.5 · depth(b)  → chữ số a  (vết thật thắng vết tẩy)
                         ngược lại                      → '*'        (mơ hồ)
```

Chuỗi kết quả ghép theo thứ tự cột từ trái sang phải. Danh sách `marks` vẫn liệt kê
**tất cả** các ô có `score ≥ 0.30` (kể cả khi một cột bị tô nhiều ô), để nơi gọi tự
kiểm tra tính hợp lệ.

### A.10. Các kỹ thuật khác dùng trong kiểm thử

| Kỹ thuật | Hàm OpenCV / NumPy | Mục đích trong bộ test |
|---|---|---|
| Lọc Gaussian | `cv2.GaussianBlur` | mô phỏng ảnh chụp bị mờ |
| Nén JPEG | `cv2.imencode(".jpg", ...)` + `cv2.imdecode` | mô phỏng ảnh bị nén, mất mát |
| Xoay ảnh | `cv2.getRotationMatrix2D`, `cv2.warpAffine`, `cv2.rotate` | mô phỏng chụp lệch góc, ảnh lộn ngược |
| Biến đổi phối cảnh | `cv2.getPerspectiveTransform`, `cv2.warpPerspective` | mô phỏng chụp nghiêng |
| Đổi sáng theo dải | nhân mảng với `np.linspace` | mô phỏng ánh sáng không đều |
| Vẽ ảnh tổng hợp | `cv2.line`, `cv2.circle`, `cv2.ellipse`, `cv2.putText` | tạo phiếu SBD giả để kiểm thử |

### A.11. Phát hiện ảnh tờ phiếu bị xoay 180°

Lưới SBD không đối xứng qua tâm: hàng 0 nằm trên, hàng 9 nằm dưới, cột 0 nằm trái.
Nếu ảnh bị xoay 180°, module sẽ đọc hàng thành `9 − r`, cột thành `5 − c` và trả về
một số báo danh **sai** (ví dụ `240715` thành `482957`). Ảnh tờ phiếu còn một dấu
hiệu định hướng không đối xứng: **dải khung ghi 6 chữ số** nằm ngay phía trên lưới
SBD (cách đáy lưới phía trên khoảng 0.45–1.45 chiều cao ô), còn ngay phía dưới lưới
là khoảng giấy trắng.

Cách phát hiện (`locate.is_upside_down`):

1. Mở rộng phép nắn phẳng lưới thêm `1.6 × chiều cao ô` về cả hai phía
   (`shift @ grid.to_rect`), cắt hai dải cùng chiều rộng với lưới:
   - dải trên: từ `top − 1.45·cell_h` đến `top − 0.45·cell_h`;
   - dải dưới: từ `bottom + 0.45·cell_h` đến `bottom + 1.45·cell_h`.
2. Tính mật độ mực mỗi dải (điểm ảnh tối hơn `0.82 × nền`). Phiếu mẫu cho dải trên
   ≈ 0.19–0.22, dải dưới ≈ 0.00; ảnh lộn ngược thì ngược lại.
3. Nếu `dải_dưới ≥ 0.06` và `dải_trên ≤ 0.04` → ảnh bị xoay 180°.

Khi đó `recognize_sheet` lật ảnh bằng `cv2.rotate(img, cv2.ROTATE_180)`, dò lưới và
nhận diện trên ảnh đã lật, rồi đổi toạ độ về ảnh gốc:

```
x_gốc = (W − 1) − x_lật ,   y_gốc = (H − 1) − y_lật
region_gốc = (W − x_lật − w , H − y_lật − h , w , h)
```

Ảnh vùng SBD đã cắt sẵn (không có dải khung ghi số) không đủ thông tin để phát hiện
180°, nên `recognize_sbd` giả định ảnh đã đúng chiều.

---

## Phần B. Python và thư viện OpenCV

### B.1. Tổ chức mã nguồn Python

```
sbd/
  __init__.py     API công khai: recognize_sbd, recognize_sheet, recognize_auto, ...
  locate.py       định vị lưới 6 cột + cắt vùng SBD + phát hiện ảnh lộn ngược
  recognize.py    chấm mật độ tô, độ đậm, tổng hợp chuỗi SBD, cảnh báo
  visualize.py    vẽ khung lưới + khoanh các ô được tô lên ảnh
  cli.py          giao diện dòng lệnh (argparse)
  gui.py          giao diện đồ hoạ (tkinter)
```

Các đặc điểm Python được sử dụng:

- **Package và import tương đối** (`from .locate import ...`), tách module theo trách
  nhiệm: định vị (`locate`) và nhận diện (`recognize`).
- **`dataclass`** cho các kiểu dữ liệu kết quả: `Mark`, `SBDResult`, `Grid`.
- **Type hints** (`np.ndarray | None`, `tuple[int, int, int, int]`) giúp đọc hiểu và
  kiểm tra kiểu tĩnh.
- **Virtual environment** (`python -m venv .venv`) cô lập thư viện; cài đặt bằng
  `pip install -r requirements.txt` (chạy module) và `pip install -r requirements-dev.txt`
  (thêm pytest để chạy kiểm thử).
- **pytest** cho kiểm thử tự động (`tests/test_recognize.py`, `tests/test_locate.py`,
  `tests/test_cli.py`); CI chạy pytest trên GitHub Actions (`.github/workflows/tests.yml`).
- **Xử lý lỗi đầu vào**: `to_bgr` kiểm tra `None`, ảnh rỗng, số kênh màu và ném
  `ValueError` với thông báo rõ ràng; `cli._imread` trả `None` cho tệp rỗng.

### B.2. NumPy — mảng đa chiều và phép toán vector hoá

Ảnh trong OpenCV là `numpy.ndarray`; module khai thác trực tiếp mảng:

| Cú pháp | Ý nghĩa | Ví dụ trong module |
|---|---|---|
| `img.shape` | `(H, W, 3)` hoặc `(H, W)` | `gray.shape` |
| `img[y, x]`, `img[y0:y1, x0:x1]` | lấy điểm ảnh / vùng ảnh | cắt vùng SBD, lòng ô |
| `a < b`, `a > b` | so sánh từng phần tử → mảng bool | `gray < limit` |
| `&`, `|`, `~` | AND / OR / NOT trên mảng bool | `(gray < limit) & ~pink` |
| `arr.mean()`, `arr.sum(axis=...)` | trung bình / tổng theo trục | mật độ tô, profile |
| `np.percentile(a, 90)` | percentile | `paper` trong `ink_mask`, `_box_strip_ink` |
| `np.where(cond, a, b)` | chọn theo điều kiện | dựng mặt nạ từng thành phần |
| `np.flatnonzero(a)`, `np.argsort(a)` | chỉ số phần tử khác 0 / sắp xếp | chọn ô theo cột khi một cột tô nhiều ô |
| `np.clip(a, 0, 1)` | chặn giá trị trong đoạn | tính `depth` |
| `np.nonzero(a)` | toạ độ các phần tử khác 0 | trọng tâm vết tô |
| `np.linalg.inv(M)` | ma trận nghịch đảo | đổi toạ độ về ảnh gốc |
| `M @ v` | nhân ma trận với vector | `grid.to_source @ [x, y, 1]` |
| `np.fromfile`, `ndarray.tofile` | đọc/ghi nhị phân | đọc ảnh đường dẫn tiếng Việt |

Lưu ý kiểu dữ liệu: ảnh `uint8` (0–255) — khi trừ hai ảnh phải ép sang `int16` để
tránh tràn số (`background.astype(np.int16) - gray.astype(np.int16)`); khi cộng
trừ toạ độ dùng `float32`.

### B.3. Các hàm OpenCV đã sử dụng

| Hàm OpenCV | Công dụng | Nơi dùng |
|---|---|---|
| `cv2.imread`, `cv2.imdecode`, `cv2.imencode`, `cv2.imwrite` | đọc/ghi ảnh | `cli.py` |
| `cv2.cvtColor` | đổi không gian màu (BGR→Gray) | `locate.ink_mask`, `recognize` |
| `cv2.getStructuringElement` | tạo phần tử cấu trúc | `locate.ink_mask`, `_grid_from_quad` |
| `cv2.morphologyEx` (`MORPH_CLOSE`, `MORPH_OPEN`) | đóng/mở hình thái | `locate.ink_mask`, `_grid_from_quad` |
| `cv2.connectedComponentsWithStats` | gán nhãn thành phần liên thông | `locate.find_sbd_grid` |
| `cv2.findContours` | tìm contour | `locate.find_sbd_grid` |
| `cv2.contourArea`, `cv2.arcLength` | diện tích, chu vi contour | `locate` |
| `cv2.approxPolyDP`, `cv2.isContourConvex` | xấp xỉ đa giác, kiểm tra lồi | `locate._quad_from_contour` |
| `cv2.getPerspectiveTransform`, `cv2.warpPerspective` | biến đổi phối cảnh, nắn phẳng | `locate`, `recognize` |
| `cv2.boundingRect` | hộp bao | `locate.region_from_grid` |
| `cv2.split` | tách kênh B, G, R | `recognize._recognize_grid` |
| `cv2.rotate` (`ROTATE_180`) | lật ảnh 180° | `recognize._recognize_upside_down` |
| `cv2.line`, `cv2.circle`, `cv2.ellipse`, `cv2.putText`, `cv2.polylines` | vẽ | `visualize.draw_result`, kiểm thử |
| `cv2.GaussianBlur`, `cv2.warpAffine`, `cv2.getRotationMatrix2D` | lọc mờ, xoay ảnh | kiểm thử |

### B.4. Quy trình xử lý tổng quát của module

```
Ảnh đầu vào (vùng SBD hoặc toàn tờ phiếu) ──► kiểm tra hợp lệ (to_bgr)
        │
        ▼
Chuyển ảnh xám ──► Ước lượng nền giấy (MORPH_CLOSE) ──► Mặt nạ mực in
        │           (thử nhân min_k = 9, 19, 31 nếu chưa ra lưới)
        ▼
Thành phần liên thông (connectedComponentsWithStats) — chỉ xét trong hộp bao
        │  lọc kích thước
        ▼
Contour ngoài ──► approxPolyDP ──► tứ giác 4 đỉnh
        │
        ▼
Nắn phẳng phối cảnh (getPerspectiveTransform + warpPerspective)
        │
        ▼
Tìm đường kẻ dọc (MORPH_OPEN, nhân dọc) ──► số cột = số đường − 1
Kiểm tra khoảng cách đều, đúng 6 cột
Kiểm tra 9 đường ngang cách đều           ──► hợp lệ 10 hàng?
        │  (nhiều lưới 6 cột -> lấy lưới trái nhất)
        ▼
Lưới SBD: quad, cols, x_lines, y_lines, ma trận thuận/nghịch
        │
        ├──► Vùng SBD: boundingRect(quad) + lề 8%  (yêu cầu c)
        │
        ├──► (chỉ recognize_sheet) dải khung ghi số trên/dưới lưới
        │      └─ nếu dải dưới có mực, dải trên trắng -> lật 180° rồi làm lại
        ▼
Nắn phẳng ảnh màu ──► background = MORPH_CLOSE (nhân ≈ 1.6 × chiều cao ô)
        │
        ▼
Mặt nạ "tô" = (xám < 0.83·background) & không phải mực hồng
        │
        ▼
Mỗi ô: bỏ 18% viền ──► score = tỉ lệ điểm tô, depth = độ đậm trung bình
        │
        ├──► tổng số ô tô > 12  -> SBDUnreadableError
        ├──► score ≥ 0.30: trọng tâm vùng tô ──► đổi về ảnh gốc ──► toạ độ (yêu cầu a)
        │
        ▼
Mỗi cột: 0 ô -> '?'; 1 ô -> chữ số; nhiều ô -> ô đậm hơn hẳn hoặc '*'
        │
        ▼
Chuỗi số báo danh (yêu cầu b)
```

### B.5. Cài đặt và chạy thử

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt   # gồm cả requirements.txt và pytest

python -m pytest -q                                   # 73 test
python -m sbd.cli samples/sample_sbd.png              # SBD: 000319
python -m sbd.cli samples/full_sheet_marked.png --sheet   # SBD: 240715
python -m sbd.gui                                     # mở giao diện đồ hoạ
```

Đoạn mã minh hoạ đọc ảnh, chạy nhận diện và hiển thị kết quả:

```python
import cv2
from sbd import recognize_sbd, draw_result

img = cv2.imread("samples/sample_sbd.png")
result = recognize_sbd(img)

print("SBD:", result.text)
for m in result.marks:
    print(f"cột {m.col}, hàng {m.row}: ({m.x:.1f}, {m.y:.1f}), score={m.score:.2f}")

cv2.imwrite("demo.png", draw_result(img, result))
```

### B.6. Giao diện đồ hoạ với tkinter (`sbd/gui.py`)

Giao diện dùng **tkinter** — thư viện chuẩn của Python, không cần cài thêm gói pip
nào (riêng phần hiển thị ảnh dùng `tk.PhotoImage` với dữ liệu **PPM** dựng trực tiếp
từ mảng OpenCV, nên không cần Pillow):

```
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
ppm = f"P6\n{w} {h}\n255\n".encode("ascii") + rgb.tobytes()
photo = tk.PhotoImage(data=ppm)        # gắn vào tk.Label(image=photo)
```

Kiến trúc:

- **Tách logic khỏi giao diện**: `recognize_auto`, `result_warnings`,
  `draw_result`, `fit_image`, `to_ppm_bytes`, `run_recognition` là các hàm thuần
  (không phụ thuộc tkinter) nên kiểm thử được không cần màn hình; `SBDApp` chỉ
  dựng widget và hiển thị.
- **Các widget chính**:
  - `tk.Button` "Chọn ảnh..." → `filedialog.askopenfilename` → `read_image`
    (`np.fromfile` + `cv2.imdecode` để đọc được tên tệp tiếng Việt);
  - `tk.Radiobutton` với `tk.StringVar` cho chế độ: `auto` / `sheet` / `crop`;
  - hai `ttk.LabelFrame` chứa `tk.Label` ảnh: ảnh gốc đã khoanh ô và ảnh vùng SBD
    đã cắt (`fit_image` thu/phóng giữ tỉ lệ, `cv2.resize` với `INTER_AREA`/`INTER_CUBIC`);
  - `tk.Label` cỡ chữ lớn (Consolas 46 bold) cho chuỗi số báo danh;
  - `tk.Label` khung cảnh báo (đổi màu nền/chữ theo mức: xanh – cam – đỏ);
  - `ttk.Treeview` (`show="headings"`) cho bảng toạ độ + `ttk.Scrollbar`;
  - `tk.Label` dòng trạng thái (chế độ, vùng cắt, số ô đánh dấu).
- **Luồng xử lý**: `load_image` → `load_array` → `_process` → `run_recognition`
  → `_show_result` (hoặc `_show_error` khi `SBDNotFoundError`,
  `SBDUnreadableError`, `ValueError`). Ảnh gốc và ảnh cắt đều được vẽ lại bằng
  `draw_result(..., offset=..., show_text=False)`; ảnh cắt dùng `offset = (rx, ry)`
  để trừ đi gốc vùng cắt.
- **Tự nhận biết ảnh cả tờ hay vùng đã cắt** (`recognize_auto`): dò lưới một lần,
  so diện tích lưới với diện tích ảnh; nếu lưới chiếm < 50% diện tích ảnh thì coi
  là ảnh cả tờ (`region` được gắn, tự lật 180° nếu cần), ngược lại là vùng đã cắt.

---

## Phần C. Câu hỏi lý thuyết thường gặp

**1. Vì sao OpenCV đọc ảnh màu theo thứ tự BGR?**
Do lịch sử thư viện (tương thích với định dạng ảnh Windows bitmap), OpenCV giữ thứ
tự B, G, R. Khi cần dùng với thư viện khác (PIL, matplotlib) phải đổi lại bằng
`cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`.

**2. Vì sao dùng phép đóng (closing) để ước lượng nền giấy mà không dùng ngưỡng cố định?**
Vì nền giấy trong ảnh chụp có thể sáng tối không đều. Phép đóng với nhân lớn hơn nét
in sẽ "xoá" mực in khỏi nền, để lại bản đồ độ sáng của giấy; lấy hiệu `nền − ảnh`
cho ra mực in với ngưỡng thích nghi theo từng vùng. Nhân phải lớn hơn cả vết tô kín
ô: với ảnh vùng SBD cắt sẵn (nhỏ), nhân 9 px không đủ nên module thử thêm 19, 31 px.

**3. Vì sao dùng phép mở với nhân dài theo chiều dọc để tìm đường kẻ dọc?**
Phép mở loại mọi cấu trúc không chứa trọn nhân. Nhân `(1, 0.3·H)` chỉ nằm vừa trong
các nét liền mạch dài theo chiều dọc (đường kẻ), không nằm vừa trong ô tròn hay chữ
số, nên sau phép mở chỉ còn đường kẻ dọc.

**4. Vì sao phải nắn phẳng phối cảnh trước khi phân tích?**
Sau khi nắn phẳng, các đường kẻ của lưới song song với trục toạ độ và cách đều. Khi
đó phép chiếu profile mới cho đỉnh nhọn tại đúng vị trí đường kẻ, và việc chia ô
theo công thức `MARGIN + k·H/10` mới đúng. Nếu không nắn phẳng, ảnh xoay/nghiêng sẽ
làm đỉnh profile nhòe và lan rộng.

**5. Vì sao loại mực hồng khi chấm ô?**
Nét kẻ, ô tròn và chữ số in sẵn màu hồng cũng "tối" hơn giấy nên nếu chỉ ngưỡng theo
độ xám, ô trống sẽ có mật độ tô giả. Lọc theo quan hệ kênh màu `R−G`, `R−B` loại
được mực in màu, giữ lại vết tô chì/bút đen. Với ảnh xám, thông tin màu không còn
nên mọi ô tròn đều bị tính là "tô"; khi đó tổng số ô vượt 12 và module báo
`SBDUnreadableError` thay vì trả số sai.

**6. Vì sao bỏ 18% viền mỗi ô khi tính mật độ?**
Vùng sát viền chứa đường kẻ ô (và có thể bị lệch 1–2 px do nắn phẳng); bỏ viền giúp
`score` chỉ phản ánh vùng lòng ô nơi chứa ô tròn và vết tô.

**7. Vì sao chỉ nhận lưới đúng 6 cột?**
Trên phiếu mẫu có hai lưới 10 hàng: "7. Số báo danh" (6 cột) và "8. Mã đề thi"
(3 cột). Yêu cầu đúng 6 cột vừa loại lưới "Mã đề thi", vừa tránh trả về chuỗi thiếu
chữ số nếu ảnh bị mất một cột (lưới 5 cột bị loại, module báo `SBDNotFoundError`).

**8. Vì sao dùng `RETR_EXTERNAL` khi tìm contour?**
Chỉ cần đường bao ngoài cùng của thành phần mực in để xấp xỉ tứ giác; bỏ qua các
đường bao bên trong (lòng ô tròn, chữ số) giúp giảm số contour phải xử lý.

**9. `approxPolyDP` hoạt động thế nào?**
Là giải thuật Douglas–Peucker: nối hai điểm đầu–cuối của đoạn contour, tìm điểm xa
đường nối nhất; nếu khoảng cách lớn hơn `epsilon` thì giữ điểm đó và đệ quy cho hai
đoạn con; ngược lại bỏ toàn bộ điểm ở giữa. `epsilon` càng lớn thì càng ít đỉnh.

**10. Vì sao dùng `np.linalg.inv` thay vì tự tính nghịch đảo homography?**
`getPerspectiveTransform` trả về ma trận 3×3; nghịch đảo bằng NumPy ngắn gọn, chính
xác và đã được kiểm chứng. Với điểm ảnh `(x, y)` trong ảnh nắn phẳng, nhân ma trận
nghịch đảo rồi chia cho thành phần thứ ba (`w'`) cho toạ độ trong ảnh gốc.

**11. Vì sao `recognize_sheet` chỉ dò lưới một lần mà không cắt vùng SBD rồi dò lại?**
Cắt vùng SBD cho ra ảnh nhỏ (≈ 130 × 258 px). Trên ảnh nhỏ, nhân đóng mặc định co
còn 9 px, nhỏ hơn vết tô kín ô (≈ 13–21 px): vết tô bị loại khỏi mặt nạ mực in, nét
kẻ quanh ô bị đứt và lưới không còn là một thành phần liên thông → dò lại thất bại
khi ô được tô kín. Dò một lần trên ảnh gốc (nhân 19 px) rồi nhận diện trực tiếp theo
lưới đó tránh hẳn vấn đề; `crop_sbd_region` vẫn dùng để lấy ảnh vùng SBD khi cần.

**12. Khi một cột bị tô nhiều ô thì xử lý thế nào?**
Không dùng `argmax` một cách mù quáng (tô 2 ô vẫn ra 1 số, vết tẩy nhạt có thể thắng
vết tô thật). Module tính thêm `depth` (độ đậm trung bình): nếu một ô đậm hơn hẳn
(gấp ≥ 1.5 lần ô kế tiếp) thì chọn ô đó; nếu các ô tương đương thì cột nhận `'*'`
(mơ hồ) để nơi gọi biết mà xử lý; cột không có ô nào là `'?'`.

**13. Làm sao phát hiện ảnh tờ phiếu bị xoay 180°?**
Dùng dải khung ghi 6 chữ số nằm ngay trên lưới SBD (xem mục A.11): phiếu đúng chiều
có mực ở dải trên và giấy trắng ở dải dưới; ảnh lộn ngược thì ngược lại. Khi phát
hiện, module lật ảnh bằng `cv2.rotate(..., ROTATE_180)`, nhận diện rồi đổi toạ độ về
ảnh gốc bằng `(x, y) → (W−1−x, H−1−y)`.
