# Nhận dạng biển số xe Việt Nam bằng OpenCV và OCR

> Dự án học phần **Xử lý ảnh**: phát hiện vùng biển số trong ảnh hoặc video, nhận dạng chuỗi ký tự và ghi kết quả ra tệp ảnh/video cùng CSV. Bộ xử lý chạy ngoại tuyến trên CPU.

## Mục tiêu và chức năng

- Nhận dạng từ một ảnh hoặc xử lý hàng loạt ảnh trong thư mục.
- Đọc video, lấy mẫu khung hình, nối các lần quan sát theo vị trí và gộp dự đoán theo thời gian.
- Xuất ảnh/video đã đánh dấu vùng biển số, chuỗi OCR và điểm tin cậy.
- Ghi kết quả ảnh vào `results.csv`, kết quả video vào `events.csv`.
- Huấn luyện lại bộ định vị và OCR nếu có bộ dữ liệu phù hợp.

## Quy trình nhận dạng

```mermaid
flowchart LR
    A[Ảnh hoặc khung video] --> B[OpenCV tạo vùng ứng viên]
    B --> C[HOG và SVM xếp hạng vùng]
    C --> D[Cắt và chuẩn hóa biển số]
    D --> E[CNN và CTC nhận dạng ký tự]
    E --> F{Đầu vào}
    F -->|Ảnh| G[Ảnh đánh dấu và results.csv]
    F -->|Video| H[Liên kết track và bỏ phiếu]
    H --> I[annotated.mp4 và events.csv]
```

1. **Tạo vùng ứng viên:** OpenCV chuyển ảnh sang xám, tìm biên và vùng có cấu trúc giống biển số bằng ngưỡng, gradient và phép hình thái học.
2. **Định vị:** đặc trưng HOG mô tả hướng gradient trong vùng; SVM tuyến tính xếp hạng vùng ứng viên. Non-maximum suppression loại các khung trùng lặp.
3. **Chuẩn hóa và OCR:** vùng biển được đưa về kích thước chuẩn. Mạng CNN dự đoán ký tự theo chiều ngang; CTC cho phép học từ nhãn chuỗi mà không cần gán nhãn từng ký tự.
4. **Xử lý video:** chương trình nhận dạng mỗi `--stride` khung, liên kết vùng giữa các khung bằng IoU và tổng hợp các lần đọc. Một lượt chỉ được ghi khi đạt `--min-hits`.

## Cấu trúc dự án

```text
.
├── alpr/
│   ├── data.py          # Đọc ảnh, nhãn và các phép toán khung
│   ├── detector.py      # Tạo ứng viên, HOG và định vị SVM
│   ├── ocr.py           # CNN-CTC và giải mã ký tự
│   ├── pipeline.py      # Kết hợp định vị, OCR và hậu xử lý
│   └── video.py         # Đọc khung, theo dõi lượt và ghi MP4
├── models/
│   ├── detector.npz     # Trọng số SVM dùng khi suy luận
│   └── ocr.pt           # Trọng số OCR dùng khi suy luận
├── main.py              # Giao diện dòng lệnh cho ảnh và video
├── train_detector.py    # Huấn luyện bộ định vị
├── train_ocr.py         # Huấn luyện OCR
├── evaluate.py          # Đánh giá trên tập có nhãn
├── make_demo.py         # Tạo video minh họa từ dữ liệu
├── requirements.txt
└── README.md
```

Thư mục `detection/` chứa dữ liệu huấn luyện/đánh giá và **không được đưa lên GitHub**. `outputs/` chứa đầu vào minh họa và kết quả chạy; thư mục này cũng được loại trừ. Hai trọng số nhỏ cần thiết để suy luận (`detector.npz`, `ocr.pt`) được giữ trong repository. Mô hình `detector.xml` cũ/không được chương trình hiện tại sử dụng không được đưa lên.

## Cài đặt trên Windows

Yêu cầu Python 3.10 trở lên. Mở PowerShell tại thư mục vừa tải/clone repository:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Nếu đã có môi trường `.venv`, có thể bỏ lệnh tạo môi trường và chỉ chạy lệnh cài thư viện. Các lệnh dưới đây giả định PowerShell đang ở thư mục gốc dự án.

## Chạy nhận dạng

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
.\.venv\Scripts\python.exe main.py video "C:\duong_dan\video_giao_thong.mp4" --stride 3 --min-hits 2 --output-dir outputs\video
```

Thay đường dẫn ví dụ bằng vị trí thật của tệp trên máy. Có thể chép ảnh/video vào thư mục dự án rồi dùng tên hoặc đường dẫn tương đối. Đặt đường dẫn trong dấu ngoặc kép nếu có khoảng trắng.

### Tệp kết quả

- Ảnh: `outputs/<tên>/annotated/` lưu ảnh đã vẽ khung và chuỗi nhận dạng; `results.csv` lưu ảnh, trạng thái, biển số, độ tin cậy và tọa độ khung.
- Video: `outputs/<tên>/annotated.mp4` lưu video đầu ra; `events.csv` lưu mã lượt, chuỗi biển số, khung bắt đầu/kết thúc, thời gian, số lần đọc khớp và độ tin cậy.
- Thư mục đầu ra được tạo tự động nếu chưa có. Khi chạy lại cùng đường dẫn, tệp có cùng tên có thể được ghi đè.

## Tham số dòng lệnh

| Tham số | Dùng cho | Mặc định | Ý nghĩa |
| --- | --- | ---: | --- |
| `--output-dir` | Ảnh/video | `outputs/<mode>` | Thư mục lưu kết quả |
| `--confidence` | Ảnh/video | `0.67` | Ngưỡng tin cậy OCR từ 0 đến 1 |
| `--threads` | Ảnh/video | `2` | Số luồng CPU cho PyTorch |
| `--models` | Ảnh/video | `models/` | Thư mục chứa `detector.npz` và `ocr.pt` |
| `--stride` | Video | `3` | Nhận dạng mỗi N khung hình; giảm xuống `1` để lấy mẫu dày hơn |
| `--min-hits` | Video | `2` | Số lần đọc khớp tối thiểu để ghi nhận một lượt |
| `--cropped` | Ảnh | Tắt | Dùng khi ảnh đầu vào đã chỉ chứa vùng biển số |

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

# Huấn luyện OCR ban đầu, tạo models/ocr.pt
.\.venv\Scripts\python.exe train_ocr.py --epochs 18 --limit 11000 --validation-limit 650 --threads 5

# Tinh chỉnh OCR từ trọng số hiện có
.\.venv\Scripts\python.exe train_ocr.py --resume models/ocr.pt --epochs 8 --limit 13200 --balanced --teach-rows --validation-limit 650 --threads 5

# Đánh giá trên tập test; kết quả được ghi dưới outputs/
.\.venv\Scripts\python.exe evaluate.py --split test --per-group 150
```

Các lệnh huấn luyện cần dữ liệu trong `detection/`. Chỉ chạy nhận dạng bằng trọng số đã có thì không cần bộ dữ liệu huấn luyện.

## Tạo video minh họa

`make_demo.py` tạo video thử nghiệm từ ảnh validation trong bộ dữ liệu; do đó cần có dữ liệu và trọng số trước:

```powershell
.\.venv\Scripts\python.exe make_demo.py
.\.venv\Scripts\python.exe main.py video outputs\demo_input.mp4 --output-dir outputs\demo_video
```

## Giới hạn

- Đây là nguyên mẫu xử lý ảnh/video ngoại tuyến, chạy bằng dòng lệnh; chưa có giao diện đồ họa hay luồng camera trực tiếp.
- Chất lượng phụ thuộc góc nhìn, độ phân giải, ánh sáng, độ nhòe, che khuất và chất lượng nhãn/dữ liệu huấn luyện.
- Với video, `--stride` lớn giúp chạy nhanh hơn nhưng có thể bỏ lỡ phương tiện xuất hiện ngắn. Giảm stride hoặc `--min-hits` khi cần tăng khả năng ghi nhận, đồng thời kết quả có thể kém ổn định hơn.
- Kết quả OCR là dự đoán tự động, cần được kiểm tra trước khi dùng cho quyết định xử phạt hoặc nghiệp vụ.

## Khắc phục lỗi thường gặp

- **Không tìm thấy ảnh/video:** kiểm tra đường dẫn, phần mở rộng và đặt đường dẫn có khoảng trắng trong dấu ngoặc kép.
- **Thiếu mô hình định vị/OCR:** kiểm tra `models/detector.npz` và `models/ocr.pt`; nếu đã xóa, cần khôi phục hoặc huấn luyện lại với dữ liệu.
- **Không đọc được video:** thử MP4 dùng codec phổ biến hoặc chuyển video sang định dạng OpenCV hỗ trợ.
- **Kết quả không có biển số:** xem ảnh/video đã đánh dấu và CSV; thử giảm `--confidence`, đặt ảnh rõ hơn hoặc với video giảm `--stride`.
