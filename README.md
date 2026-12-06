# Phân lớp ảnh bằng Gaussian Naive Bayes và k-NN

Project thực hành môn Xử lý ảnh. Chương trình trích xuất histogram màu HSV từ ảnh, tự cài đặt hai thuật toán phân lớp bằng NumPy và so sánh chúng trên cùng tập kiểm thử.

## 1. Công nghệ sử dụng

- Python
- OpenCV: đọc ảnh, resize và chuyển đổi RGB/HSV
- NumPy: trích xuất đặc trưng, Gaussian Naive Bayes, k-NN và chuẩn hóa dữ liệu
- Streamlit: giao diện chạy trên trình duyệt
- Pandas: hiển thị bảng kết quả

**Lưu ý:** Gaussian Naive Bayes và k-NN được cài đặt trong `src/fruit_classifier/models.py`, không gọi mô hình phân lớp có sẵn của scikit-learn. Các chỉ số Accuracy, Precision, Recall và Confusion Matrix cũng được tính bằng NumPy.

## 2. Cấu trúc thư mục dữ liệu

Đặt ảnh vào từng thư mục con. Tên thư mục chính là nhãn lớp ảnh:

```text
dataset/
├── apple/
│   ├── apple_001.jpg
│   └── apple_002.jpg
├── banana/
│   ├── banana_001.jpg
│   └── banana_002.jpg
└── orange/
    ├── orange_001.jpg
    └── orange_002.jpg
```

- Hỗ trợ JPG, JPEG, PNG, BMP và WEBP.
- Cần ít nhất 2 ảnh hợp lệ cho mỗi lớp; nên có từ 100 ảnh/lớp trở lên để thực nghiệm có ý nghĩa hơn.
- Có thể dùng tên lớp tiếng Việt không dấu hoặc tiếng Anh, miễn là mỗi lớp là một thư mục riêng.
- Nên thu thập ảnh có nhiều góc chụp, ánh sáng, kích thước và nền khác nhau. Tránh để mô hình học màu nền thay vì màu của vật thể.

Project không kèm bộ ảnh trái cây vì dữ liệu ảnh có dung lượng lớn và cần ghi rõ nguồn dữ liệu trong báo cáo. Sinh viên cần bổ sung bộ dữ liệu, ghi nguồn và mô tả số ảnh thực tế.

## 3. Cài đặt trên Windows

Mở PowerShell tại thư mục project, chạy lần lượt:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu PowerShell chặn kích hoạt môi trường ảo, có thể chạy lệnh sau trong cửa sổ PowerShell hiện tại rồi kích hoạt lại:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## 4. Chạy giao diện

```powershell
streamlit run app.py
```

Trình duyệt sẽ mở giao diện. Chọn đường dẫn thư mục dữ liệu, tỷ lệ kiểm thử và k, sau đó nhấn **Huấn luyện và đánh giá**. Có thể tải một ảnh mới lên để xem dự đoán của cả hai thuật toán.

## 5. Chạy bằng dòng lệnh

```powershell
python train_cli.py --data dataset --k 5 --test-size 0.2 --seed 42
```

## 6. Chạy kiểm thử mã nguồn

```powershell
python -m unittest discover -s tests -v
```

## 7. Phương pháp thực hiện

### Tiền xử lý và đặc trưng

1. Đọc ảnh và resize về 128 × 128 pixel.
2. Chuyển ảnh sang không gian màu HSV.
3. Tính histogram 8 bins cho từng kênh H, S và V.
4. Chuẩn hóa histogram theo tổng số pixel của ảnh.
5. Ghép ba histogram thành vector 24 đặc trưng.

### Gaussian Naive Bayes

Tự tính xác suất tiên nghiệm, trung bình và phương sai của từng đặc trưng theo lớp. Khi dự đoán, tính log xác suất Gaussian của các đặc trưng, cộng log xác suất tiên nghiệm và chọn lớp có điểm lớn nhất. Có thêm `var_smoothing` để tránh phương sai bằng 0.

### k-NN

Tự tính khoảng cách Euclidean giữa ảnh kiểm thử và ảnh huấn luyện, lấy k láng giềng gần nhất rồi bỏ phiếu theo lớp. Đặc trưng k-NN được chuẩn hóa bằng trung bình và độ lệch chuẩn chỉ tính trên tập huấn luyện để tránh rò rỉ dữ liệu.

### Đánh giá

- Accuracy = số dự đoán đúng / tổng số ảnh kiểm thử.
- Precision macro = trung bình Precision của các lớp.
- Recall macro = trung bình Recall của các lớp.
- Confusion Matrix: hàng là lớp thực tế, cột là lớp dự đoán.

Cả hai thuật toán dùng cùng một lần chia train/test theo từng lớp. Random state mặc định là 42 để có thể lặp lại thực nghiệm.

## 8. Lưu ý khi viết báo cáo

- Ghi đúng số lượng ảnh, nguồn dữ liệu và cách chia train/test đã thực sự sử dụng.
- Chụp ảnh giao diện, kết quả dự đoán và ma trận nhầm lẫn sau khi chạy với dữ liệu thật.
- Không điền trước Accuracy/Precision/Recall; lấy số liệu thực tế từ chương trình.
- Một lần chia dữ liệu chỉ phản ánh kết quả trên lần thử đó. Có thể thay đổi random state hoặc chạy nhiều lần để đánh giá ổn định hơn.
- Đặc trưng màu phù hợp với bộ dữ liệu mà màu sắc giúp phân biệt lớp. Nếu các lớp có màu tương tự, cần thử thêm đặc trưng hình dạng hoặc kết hợp nhiều loại đặc trưng.
