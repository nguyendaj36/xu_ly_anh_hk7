# Nhận dạng biển số xe Việt Nam bằng OpenCV và OCR

> Dự án học phần **Xử lý ảnh**: phát hiện vùng biển số trong ảnh hoặc video, nhận dạng chuỗi ký tự và ghi kết quả ra tệp ảnh/video cùng CSV. Bộ xử lý chạy ngoại tuyến trên CPU.

## Mục tiêu và chức năng

- Nhận dạng từ một ảnh hoặc xử lý hàng loạt ảnh trong thư mục.
- Chọn ảnh và video, theo dõi tiến độ và xem kết quả bằng giao diện Windows.
- Đọc video, lấy mẫu khung hình, nối các lần quan sát theo vị trí và gộp dự đoán theo thời gian.
- Xuất ảnh/video đã đánh dấu vùng biển số, chuỗi OCR và điểm tin cậy.
- Phân biệt ảnh chưa phát hiện biển, vùng cần xem lại và chuỗi qua kiểm tra tự động.
- Ghi lượt video qua kiểm tra vào `events.csv`, lượt cần xem lại vào `review_events.csv` và biển duy nhất tự động vào `unique_plates.csv`.
- Đối chiếu ảnh vùng biển ngay trong giao diện và xuất số biển đã đối chiếu riêng.
- Huấn luyện lại bộ định vị và OCR nếu có bộ dữ liệu phù hợp.

## Quy trình nhận dạng

```mermaid
flowchart LR
    A[Ảnh hoặc khung video] --> B[OpenCV tạo vùng ứng viên]
    B --> C[HOG và SVM xếp hạng vùng]
    C --> D[CNN kiểm tra vùng ảnh có biển]
    D --> E[CNN và CTC nhận dạng ký tự]
    E --> F{Đầu vào}
    F -->|Ảnh| G[Ảnh đánh dấu và results.csv]
    F -->|Video| H[Liên kết track và bỏ phiếu]
    H --> I[Lượt đủ bằng chứng]
    H --> K[Lượt cần xem lại]
    I --> J[Gộp theo chuỗi biển số]
    K --> L[Đối chiếu vùng biển từ video gốc]
    I --> L
```

1. **Tạo vùng ứng viên:** OpenCV chuyển ảnh sang xám, tìm biên và vùng có cấu trúc giống biển số bằng ngưỡng, gradient và phép hình thái học.
2. **Định vị:** đặc trưng HOG mô tả hướng gradient trong vùng; SVM tuyến tính xếp hạng vùng ứng viên. Non-maximum suppression loại các khung trùng lặp.
3. **Kiểm tra hình ảnh rồi đọc OCR.** Một CNN nhị phân kiểm tra vùng ứng viên có hình dạng biển số, kể cả vùng rộng quanh biển. Chỉ vùng qua ngưỡng mới được đọc. Chuỗi phải phù hợp mẫu biển hỗ trợ và khớp trên ít nhất hai cách cắt. Hệ thống còn đặt ngưỡng cho ký tự yếu nhất của ít nhất một lần đọc khớp. Với biển hai dòng, OCR riêng đọc ảnh sau khi nối hai hàng theo chiều ngang. Nếu hai bộ OCR cùng có chuỗi ổn định nhưng mâu thuẫn, chương trình đưa vùng đó vào mục cần xem lại.
4. **Chốt lượt video.** Chương trình lấy mẫu mỗi `--stride` khung, nối vùng ở các khung gần nhau bằng IoU và chốt theo toàn bộ lượt. Một lần đọc được bỏ phiếu khi điểm OCR trung bình từ 0,80 và ký tự yếu nhất từ 0,60. Với biển hai dòng, hai bộ OCR còn phải đồng ý trước khi phiếu được tính. Chuỗi thắng phải có ít nhất `--min-hits` phiếu, chiếm ít nhất 80% số phiếu và được ít nhất 25% số khung quan sát trong lượt ủng hộ. Khoảng cách từ lần đọc khớp đầu đến lần cuối phải từ 0,10 giây. Video đầu ra hiển thị chuỗi đã chốt, còn lượt thiếu bằng chứng chỉ hiện ghi chú cần xem lại.

Nếu ảnh toàn cảnh chưa có biển nào đọc được, chương trình thử tìm bốn góc của biển một dòng bị nghiêng và làm phẳng bằng biến đổi phối cảnh OpenCV. Hai cách dò đường bao phải cho vùng trùng nhau và đọc được cùng chuỗi. Cả hai vùng đều phải qua kiểm tra hình ảnh. Nhánh bổ sung này dùng cho chế độ ảnh và thư mục ảnh.

## Cấu trúc dự án

```text
.
├── alpr/
│   ├── data.py          # Đọc ảnh, nhãn và các phép toán khung
│   ├── counting.py      # Gộp các lượt theo biển số
│   ├── detector.py      # Tạo ứng viên, HOG và định vị SVM
│   ├── ocr.py           # CNN-CTC và giải mã ký tự
│   ├── perspective.py   # Tìm bốn góc và làm phẳng biển nghiêng
│   ├── pipeline.py      # Kết hợp định vị, OCR và hậu xử lý
│   ├── verifier.py      # Kiểm tra hình ảnh vùng có biển
│   ├── review.py        # Gộp lượt được người dùng đối chiếu
│   ├── two_row.py       # OCR riêng cho ảnh biển hai dòng
│   └── video.py         # Đọc khung, theo dõi lượt và ghi MP4
├── models/
│   ├── detector.npz     # Trọng số SVM dùng khi suy luận
│   ├── ocr.pt           # Trọng số OCR dùng khi suy luận
│   ├── plate_verifier.pt
│   └── ocr_two_row.pt
├── main.py              # Giao diện dòng lệnh cho ảnh và video
├── gui.py               # Giao diện đồ họa Windows
├── Khoi_chay_giao_dien.bat
├── train_detector.py    # Huấn luyện bộ định vị
├── train_ocr.py         # Huấn luyện OCR
├── train_verifier.py    # Huấn luyện bộ kiểm tra vùng biển
├── train_two_row.py     # Huấn luyện bộ OCR biển hai dòng
├── evaluate.py          # Đánh giá trên tập có nhãn
├── evaluate_video.py    # Đối chiếu lượt nhận dạng trong video với nhãn
├── evaluate_negatives.py # Kiểm tra ảnh không có biển
├── make_demo.py         # Tạo video minh họa từ dữ liệu
├── requirements.txt
└── README.md
```

Thư mục `detection/` chứa dữ liệu huấn luyện và đánh giá. `outputs/` chứa đầu vào minh họa và kết quả chạy. Cả hai được Git bỏ qua. Để chạy bản hiện tại, thư mục `models/` cần có `detector.npz`, `ocr.pt`, `plate_verifier.pt` và `ocr_two_row.pt`.

## Cài đặt trên Windows

Yêu cầu Python 3.10 trở lên. Mở PowerShell tại thư mục vừa tải/clone repository:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Nếu đã có môi trường `.venv`, có thể bỏ lệnh tạo môi trường và chỉ chạy lệnh cài thư viện. Các lệnh dưới đây giả định PowerShell đang ở thư mục gốc dự án.

## Chạy nhận dạng

### Giao diện Windows

Sau khi cài thư viện, nhấp đúp vào `Khoi_chay_giao_dien.bat` trong File Explorer. Bạn cũng có thể mở giao diện từ PowerShell:

```powershell
.\.venv\Scripts\python.exe gui.py
```

1. Chọn **Ảnh**, **Thư mục ảnh** hoặc **Video**, rồi chọn đầu vào và nơi lưu.
2. Bấm **Bắt đầu**. Chương trình hiển thị tiến độ trong lúc xử lý.
3. Với ảnh, chọn một dòng để xem ảnh đã đánh dấu. Nếu không có vùng đạt kiểm tra hình ảnh, ứng dụng báo **Không phát hiện biển số**. Với video, các lượt tự động, biển duy nhất và lượt cần xem lại nằm ở ba thẻ riêng.
4. Để chốt một lượt bằng mắt, chọn dòng trong thẻ **Lượt qua kiểm tra tự động** hoặc **Cần xem lại**, rồi bấm **Đối chiếu lượt**. Xem vùng biển từ video gốc, nhập chuỗi đọc được rồi bấm **Xác nhận biển đã nhập**. Dùng **Không xác nhận lượt** nếu không thấy biển hoặc không thể xác nhận. Hai lượt được đối chiếu cùng biển chỉ tính một lần.

Mỗi lần chạy từ giao diện tạo một thư mục con riêng. Mặc định các thư mục này nằm trong `outputs/gui/`. Giao diện hiển thị tối đa 1.500 dòng mỗi bảng để giữ tốc độ khi tải nhiều ảnh. Tệp CSV lưu toàn bộ kết quả.

### Một ảnh

```powershell
.\.venv\Scripts\python.exe main.py image "C:\duong_dan\anh_bien_so.jpg" --output-dir outputs\anh
```

### Một thư mục ảnh

```powershell
.\.venv\Scripts\python.exe main.py image "C:\duong_dan\thu_muc_anh" --output-dir outputs\anh_hang_loat
```

### Video

```powershell
.\.venv\Scripts\python.exe main.py video "C:\duong_dan\video_giao_thong.mp4" --stride 3 --min-hits 3 --output-dir outputs\video
```

Thay đường dẫn ví dụ bằng vị trí thật của tệp trên máy. Có thể chép ảnh/video vào thư mục dự án rồi dùng tên hoặc đường dẫn tương đối. Đặt đường dẫn trong dấu ngoặc kép nếu có khoảng trắng.

### Tệp kết quả

- Ảnh: `outputs/<tên>/annotated/` lưu ảnh đã vẽ khung và chuỗi nhận dạng; `results.csv` lưu ảnh, trạng thái, biển số, độ tin cậy và tọa độ khung.
- Với ảnh, `no_plate` là **Không phát hiện biển số**, `needs_review` là **Cần xem lại**, `recognized` là chuỗi qua kiểm tra tự động. Các dòng `no_plate` hoặc `needs_review` để trống cột biển số. Điểm ảnh và điểm OCR là hai tín hiệu khác nhau.
- Với video, `annotated.mp4` lưu hình đã đánh dấu. `events.csv` lưu lượt qua kiểm tra tự động, số lần khớp, tỷ lệ đồng thuận và khung bằng chứng. `review_events.csv` lưu lượt bị giữ lại cùng lý do, không ghi chuỗi suy đoán. `video_summary.json` tóm tắt số lượt và số biển duy nhất tự động.
- `unique_plates.csv` gộp các lượt tự động theo chuỗi viết hoa sau khi bỏ dấu phân cách. `review_decisions.csv` lưu quyết định của người xem. `reviewed_unique_plates.csv` chỉ gộp các biển đã được người xem nhập và xác nhận. Biển bị khuất hoặc không phát hiện được chưa thể đưa vào hai số đếm này.
- Thư mục đầu ra được tạo tự động nếu chưa có. Khi chạy lại cùng đường dẫn, tệp có cùng tên có thể được ghi đè.

## Tham số dòng lệnh

| Tham số | Dùng cho | Mặc định | Ý nghĩa |
| --- | --- | ---: | --- |
| `--output-dir` | Ảnh/video | `outputs/<mode>` | Thư mục lưu kết quả |
| `--confidence` | Ảnh/video | `0.70` | Ngưỡng OCR cho ít nhất một lần đọc, lần đọc khớp thứ hai cần cách ngưỡng tối đa 0,05 |
| `--threads` | Ảnh/video | `2` | Số luồng CPU cho PyTorch |
| `--models` | Ảnh/video | `models/` | Thư mục chứa bốn tệp trọng số của bản hiện tại |
| `--stride` | Video | `3` | Nhận dạng mỗi N khung hình; giảm xuống `1` để lấy mẫu dày hơn |
| `--min-hits` | Video | `3` | Số lần đọc khớp tối thiểu, giá trị nhỏ nhất là 2 |
| `--cropped` | Ảnh | Tắt | Bỏ qua bước tìm vùng khi ảnh đã được cắt. Vẫn kiểm tra vùng ảnh và đối chiếu OCR. |

Xem trợ giúp:

```powershell
.\.venv\Scripts\python.exe main.py --help
.\.venv\Scripts\python.exe main.py image --help
.\.venv\Scripts\python.exe main.py video --help
```

## Dữ liệu và huấn luyện lại

Ảnh huấn luyện dùng bộ **VNLP (Vietnamese License Plate)**. Nhóm tác giả công bố bộ dữ liệu gồm khoảng 37.300 ảnh, có nhãn bounding box và ký tự biển số; bản gốc chia thành 19.086 ảnh biển một dòng và 18.211 ảnh biển hai dòng. Bản dữ liệu dùng trong dự án tách nhóm biển hai dòng thành `two_rows/` và `two_rows_label_xe_may/`.

- Trang bộ dữ liệu và thông tin bài báo: [fict-labs/VNLP](https://github.com/fict-labs/VNLP)
- Liên kết tải do trang VNLP cung cấp: [Google Drive](https://drive.google.com/drive/folders/19OnlE0gFXEMPyngxRZ980d4z0fGQ-C7T?usp=sharing)

Khi sử dụng VNLP, vui lòng trích dẫn công trình của nhóm tác giả: Trinh, Pham và Hoang, “Layout-invariant license plate detection and recognition” (MAPR 2022); và Pham, “Effective deep neural networks for license plate detection and recognition” (*The Visual Computer*, 2023). Thông tin thư mục đầy đủ có trong README của bộ dữ liệu.

Ảnh gốc không đi kèm repository này. Để huấn luyện/đánh giá, tải dữ liệu và đặt vào `detection/` theo các nhóm mà `alpr/data.py` quy định. Tên ảnh cần chứa chuỗi biển số và tọa độ khung nhãn `(x1, y1, x2, y2)` theo định dạng VNLP mà bộ đọc dữ liệu hỗ trợ. Chương trình chia train/validation/test theo chuỗi biển số để tránh cùng một chuỗi xuất hiện ở nhiều tập.

```powershell
# Huấn luyện bộ định vị, tạo models/detector.npz
.\.venv\Scripts\python.exe train_detector.py --per-group 500

# Huấn luyện bộ kiểm tra vùng có biển, tạo models/plate_verifier.pt
.\.venv\Scripts\python.exe train_verifier.py

# Huấn luyện OCR ban đầu, tạo models/ocr.pt
.\.venv\Scripts\python.exe train_ocr.py --epochs 18 --limit 11000 --validation-limit 650 --threads 5

# Tinh chỉnh OCR từ trọng số hiện có
.\.venv\Scripts\python.exe train_ocr.py --resume models/ocr.pt --epochs 8 --limit 13200 --balanced --teach-rows --validation-limit 650 --threads 5

# Huấn luyện OCR riêng cho biển hai dòng từ mô hình OCR chung
.\.venv\Scripts\python.exe train_two_row.py --epochs 12

# Đánh giá trên tập test; kết quả được ghi dưới outputs/
.\.venv\Scripts\python.exe evaluate.py --split test --per-group 150
```

Các lệnh huấn luyện cần dữ liệu trong `detection/`. Chỉ chạy nhận dạng bằng trọng số đã có thì không cần bộ dữ liệu huấn luyện.

Bộ kiểm tra vùng học từ biển thật và vùng nền VNLP, ảnh bảng chữ mô phỏng và một nhóm ảnh không có biển được rà soát từ OpenCV. Có thể thêm ảnh âm đã kiểm tra bằng `--negative-train` và `--negative-val`, với hai thư mục riêng. [Ảnh mẫu OpenCV](https://github.com/opencv/opencv/tree/4.x/samples/data)

## Tạo video minh họa

`make_demo.py` tạo video thử nghiệm từ ảnh validation trong bộ dữ liệu; do đó cần có dữ liệu và trọng số trước:

```powershell
.\.venv\Scripts\python.exe make_demo.py
.\.venv\Scripts\python.exe main.py video outputs\demo_input.mp4 --output-dir outputs\demo_video
```

## Đánh giá video thực tế có nhãn

Lệnh `evaluate_video.py` xử lý từng clip, đối chiếu chuỗi biển số theo lượt và lưu `evaluation_video.json` cùng CSV và video của từng clip. Mỗi nhãn chuẩn chỉ được ghép với một lượt dự đoán. Hai lượt được ghép khi chuỗi biển số trùng khớp sau khi chuẩn hóa và khoảng khung có giao nhau.

| Tệp | Các cột bắt buộc |
| --- | --- |
| `clips.csv` | `clip_id,video,split,condition` |
| `labels.csv` | `clip_id,appearance_id,plate,first_frame,last_frame,status` |

Đường dẫn trong cột `video` có thể tương đối với `clips.csv`. `split` nhận `val` hoặc `test`. Khung hình trong nhãn bắt đầu từ 0 và tính cả hai đầu mút. Dùng `readable` khi xác định được toàn bộ chuỗi và `unreadable` với ô `plate` để trống khi chưa xác định được. Nên gán nhãn trước khi xem kết quả OCR và xếp các đoạn cùng nguồn quay vào cùng một tập.

```powershell
.\.venv\Scripts\python.exe evaluate_video.py --manifest outputs/video_benchmark/clips.csv --labels outputs/video_benchmark/labels.csv --split test --output-dir outputs/video_benchmark/test
```

`recall` là tỷ lệ lượt đúng trong số lượt có nhãn đọc được. `precision` là tỷ lệ lượt dự đoán ghép được với nhãn. Khi chỉ gán nhãn các biển kiểm chứng được, lượt chưa ghép có thể là đọc sai, ghi trùng hoặc chưa có nhãn xác nhận. `unique_count_mae` đo sai lệch tuyệt đối trung bình giữa số biển dự đoán và số biển xác nhận được trong mỗi clip.

### Kết quả thực nghiệm cục bộ trước khi bật kiểm tra lại OCR

Bộ đánh giá gồm 12 đoạn cắt từ 8 video quay thực tế. Một nhóm cung cấp cảnh đường phố và xe máy, nhóm còn lại cung cấp cảnh camera ban đêm và xe máy quay gần. Các mốc được ghi trên khung gốc trước khi xem dự đoán. Tệp `clips.csv` lưu video nguồn cùng khung cắt. [Nguồn video đường phố của winter2897](https://github.com/winter2897/Real-time-Auto-License-Plate-Recognition-with-Jetson-Nano/blob/main/doc/dataset.md) · [Video kiểm thử của ddkhoa2605](https://github.com/ddkhoa2605/LicensePlateDetection/tree/main/Video_Test)

Tập chọn cấu hình gồm 3 đoạn. Với cùng ngưỡng OCR 0,67 và yêu cầu 2 lần đọc khớp, `stride=3` và `stride=1` đều đọc đúng 0/5 lượt có nhãn. `stride=3` ghi 7 lượt dự đoán trong khoảng 12,3 giây, `stride=1` ghi 10 lượt trong khoảng 28,8 giây. Vì vậy lần kiểm thử dưới đây dùng `stride=3`.

| Điều kiện | Số đoạn | Lượt có nhãn đọc được | Lượt dự đoán | Lượt đúng |
| --- | ---: | ---: | ---: | ---: |
| Ban ngày | 2 | 2 | 4 | 1 |
| Ban ngày, cảnh có xe di chuyển | 3 | 5 | 10 | 0 |
| Cảnh có vật che khuất | 1 | 1 | 3 | 1 |
| Camera ban đêm | 2 | 6 | 19 | 0 |
| Xe máy quay gần | 1 | 1 | 1 | 0 |
| **Tổng** | **9** | **15** | **37** | **2** |

Chương trình xử lý 1.127 khung trong khoảng 70,3 giây. Có **2/15 lượt đúng (13,3%)**, 13 lượt có nhãn bị bỏ sót và 35 lượt dự đoán chưa khớp nhãn. Tỷ lệ dự đoán ghép được với nhãn là **2/37 (5,4%)**. Có thêm 4 lượt được đánh dấu không đọc rõ. Nhãn chỉ bao phủ những lượt đã rà soát nên các tỷ lệ này mô tả bộ clip nhỏ và các biển kiểm chứng được. Nhóm xe di chuyển được phân loại bằng quan sát và chưa có tốc độ đo làm nhãn.

Trong đoạn có vật che khuất, một biển đúng bị tách thành ba lượt theo thời gian. Bảng gộp đưa ba lượt đó về một biển. Trong đoạn xe máy quay gần, số biển dự đoán bằng số biển xác nhận, nhưng chuỗi biển dự đoán sai. Sai lệch tuyệt đối trung bình của số đếm là 0,89 biển mỗi đoạn so với phần nhãn đã kiểm chứng. Cần đối chiếu chuỗi nhận dạng khi diễn giải chỉ số đếm.

Tệp kết quả gốc nằm ở `outputs/video_benchmark/test/evaluation_video.json`. Các video, nhãn kiểm thử và tệp sinh ra được lưu trong `outputs/`.

### Đối chiếu sau khi bật kiểm tra lại OCR

Ảnh truyện từng bị đọc nhầm từ một ô thoại nay được ghi `no_read`. Trong 36 ảnh chữ mô phỏng không có biển số, số ảnh bị báo nhầm giảm từ 27 xuống 0. Trên 450 ảnh VNLP kiểm thử, tỷ lệ định vị và đọc đúng toàn bộ biển số giảm từ 42,2% xuống 34,0%. Bộ lọc có thể loại cả những biển thật khi chuỗi OCR thay đổi qua các vùng cắt.

Trên cùng 9 đoạn video kiểm thử, cả hai phiên bản đọc đúng 2/15 lượt có nhãn. Số lượt dự đoán chưa ghép được với nhãn giảm từ 35 xuống 21. Kết quả mới nằm ở `outputs/false_positive_review/image_evaluation_after.json` và `outputs/video_benchmark/test_stability/evaluation_video.json`.

### Rà soát bản có bộ kiểm tra vùng độc lập và đối chiếu lượt

- **Ảnh không có biển.** Cả 35 ảnh có sẵn được rà là không phát hiện biển, gồm ảnh truyện đã từng gây lỗi. Với 160 ảnh mô phỏng bảng chữ, 158 ảnh ở trạng thái không phát hiện và 2 ảnh cần xem lại. Không ảnh nào trong cả hai nhóm được ghi thành biển. Đây là kết quả trên các ảnh đã thử.
- **Video không có biển.** Đoạn 300 khung ghép từ ảnh không có biển cho 0 lượt và 0 biển tự động. Hai vùng còn nghi ngờ chỉ hiện trong bảng Cần xem lại.
- **Video xe quay lại.** Đoạn kiểm tra có hai lượt của cùng một biển. Cả bảng tự động và bảng do người dùng đối chiếu đều gộp còn một biển sau khi xác nhận hai lượt.
- **Ảnh có biển.** Trên 450 ảnh VNLP, OCR đúng toàn chuỗi trên vùng biển cắt theo nhãn đạt 56,4%. So với OCR cũ, nhóm xe máy tăng từ 8,7% lên 18,0%. Tỷ lệ cả hệ thống định vị và đọc đúng toàn chuỗi đạt 32,7%, do bộ lọc giữ lại ít dự đoán hơn.
- **Video giao thông thực tế.** Khi chạy lại cùng 9 đoạn và 1.127 khung, chương trình tự động ghi 1 lượt và lượt đó khớp nhãn. Tổng cộng có 15 lượt có nhãn đọc được, nên còn 14 lượt chưa được xác nhận tự động. Có 51 lượt ứng viên trong bảng Cần xem lại. Lượt ứng viên có thể trùng hoặc thuộc vùng nền. Mẫu video nhỏ và đã dùng để rà lỗi trong quá trình sửa, nên số đếm tự động chưa đủ để thống kê đầy đủ phương tiện ngoài thực tế.

Tệp kiểm tra ảnh gồm `outputs/verified_upgrade/negative_test_final.json` và `outputs/verified_upgrade/image_audit.json`. Báo cáo video nằm ở `outputs/verified_upgrade/count_audit/evaluation_video.json`. Chạy kiểm tra quy tắc đếm và đối chiếu bằng lệnh `python -m unittest discover -s tests -v` trong môi trường Python của dự án.

Sau khi bổ sung bước làm phẳng biển nghiêng, tỷ lệ định vị và đọc đúng trên cùng 450 ảnh tăng từ 32,7% lên 33,3%. Chạy lại 195 ảnh không có biển cho 0 trường hợp được ghi thành biển. Kết quả nằm ở `outputs/tilted_plate_review/image_final.json` và `outputs/tilted_plate_review/negative_final.json`.

## Giới hạn

- Đây là nguyên mẫu xử lý ảnh và tệp video ngoại tuyến bằng giao diện Windows hoặc dòng lệnh. Đầu vào video là tệp lưu sẵn.
- Chất lượng phụ thuộc góc nhìn, độ phân giải, ánh sáng, độ nhòe, che khuất và chất lượng nhãn/dữ liệu huấn luyện.
- Với video, `--stride` lớn giúp chạy nhanh hơn nhưng có thể bỏ lỡ phương tiện xuất hiện ngắn. Giảm stride hoặc `--min-hits` khi cần tăng khả năng ghi nhận, đồng thời kết quả có thể kém ổn định hơn.
- Kết quả OCR là dự đoán tự động, cần được kiểm tra trước khi dùng cho quyết định xử phạt hoặc nghiệp vụ.

## Khắc phục lỗi thường gặp

- **Không tìm thấy ảnh/video:** kiểm tra đường dẫn, phần mở rộng và đặt đường dẫn có khoảng trắng trong dấu ngoặc kép.
- **Thiếu mô hình:** kiểm tra `models/detector.npz`, `models/ocr.pt`, `models/plate_verifier.pt` và `models/ocr_two_row.pt`. Chương trình báo lỗi nếu thiếu một tệp cần dùng.
- **Không đọc được video:** thử MP4 dùng codec phổ biến hoặc chuyển video sang định dạng OpenCV hỗ trợ.
- **Kết quả không có biển số:** kiểm tra ảnh đã đánh dấu và bảng Cần xem lại. Nếu biển quá nhỏ, mờ hoặc bị che, một video rõ hơn có thể cung cấp đủ bằng chứng.
