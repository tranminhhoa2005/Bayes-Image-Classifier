from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

OUT = Path("Bao_cao_Phan_lop_anh_trai_cay_Bayes_KNN.docx")

doc = Document()
sec = doc.sections[0]
sec.top_margin = Inches(0.75); sec.bottom_margin = Inches(0.7)
sec.left_margin = Inches(0.8); sec.right_margin = Inches(0.8)

styles = doc.styles
styles["Normal"].font.name = "Times New Roman"; styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
styles["Normal"].font.size = Pt(11.5)
styles["Normal"].paragraph_format.space_after = Pt(7)
styles["Normal"].paragraph_format.line_spacing = 1.25
for name, size in [("Title", 22), ("Heading 1", 16), ("Heading 2", 13)]:
    st = styles[name]; st.font.name = "Times New Roman"; st._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    st.font.size = Pt(size); st.font.bold = True; st.font.color.rgb = RGBColor(0, 0, 0)

def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr(); shd = OxmlElement("w:shd"); shd.set(qn("w:fill"), fill); tcPr.append(shd)

def border_table(table):
    tblPr = table._tbl.tblPr; borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = OxmlElement(f"w:{edge}"); element.set(qn("w:val"), "single"); element.set(qn("w:sz"), "6"); element.set(qn("w:color"), "D9D9D9"); borders.append(element)
    tblPr.append(borders)

def add_table(headers, rows, widths=None):
    table = doc.add_table(rows=1, cols=len(headers)); table.alignment = WD_TABLE_ALIGNMENT.CENTER; table.style = "Table Grid"; border_table(table)
    for i, h in enumerate(headers):
        c = table.rows[0].cells[i]; c.text = h; shade(c, "1F4E78"); c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for r in c.paragraphs[0].runs: r.font.color.rgb = RGBColor(255,255,255); r.font.bold=True; r.font.size=Pt(10)
    for row_index, values in enumerate(rows):
        cells = table.add_row().cells
        for i, value in enumerate(values):
            cells[i].text = str(value); cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if row_index % 2 == 1: shade(cells[i], "EEF4F8")
            for p in cells[i].paragraphs:
                for r in p.runs: r.font.size=Pt(9.5)
    if widths:
        for row in table.rows:
            for i,w in enumerate(widths): row.cells[i].width = Inches(w)
    doc.add_paragraph()
    return table

def heading(text, level=1): doc.add_paragraph(text, style=f"Heading {level}")
def para(text, bold_lead=None):
    p=doc.add_paragraph()
    if bold_lead and text.startswith(bold_lead):
        r=p.add_run(bold_lead); r.bold=True; p.add_run(text[len(bold_lead):])
    else: p.add_run(text)
    return p
def bullets(items):
    for x in items: doc.add_paragraph(x, style="List Bullet")
def page(): doc.add_page_break()

# Cover
for line, size, bold in [("TRƯỜNG ĐẠI HỌC",14,True),("BÁO CÁO BÀI TẬP LỚN MÔN XỬ LÝ ẢNH",15,True),("",12,False),("PHÂN LỚP ẢNH TRÁI CÂY",24,True),("BẰNG GAUSSIAN NAIVE BAYES VÀ K NEAREST NEIGHBORS",17,True),("",12,False),("Đề tài 36 Phân lớp ảnh bằng phương pháp Bayes",13,False)]:
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; r=p.add_run(line); r.bold=bold; r.font.name="Times New Roman"; r.font.size=Pt(size)
for _ in range(7): doc.add_paragraph()
add_table(["Thành viên", "Nhiệm vụ chính"], [["Trần Minh Hòa", "Cơ sở lý thuyết Bayes, thiết kế giao diện và nội dung báo cáo"],["Đào Xuân Thành", "Xử lý dữ liệu, cài đặt k-NN, kiểm thử và thực nghiệm"]], [2.2,4.2])
p=doc.add_paragraph("Năm 2026"); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
page()

# TOC
heading("Mục lục")
for item in ["Mở đầu", "Chương 1. Cơ sở lý thuyết", "1.1 Phân lớp ảnh và đặc trưng", "1.2 Gaussian Naive Bayes", "1.3 k-NN", "1.4 Chỉ số đánh giá và thư viện", "Chương 2. Xây dựng chương trình", "2.1 Yêu cầu và kiến trúc", "2.2 Xử lý dữ liệu và đặc trưng", "2.3 Huấn luyện, dự đoán và giao diện", "Chương 3. Thực nghiệm", "3.1 Bộ dữ liệu và thiết lập", "3.2 Kết quả và so sánh", "Kết luận", "Tài liệu tham khảo", "Phụ lục"]:
    para(item)
page()

# 1
heading("Mở đầu")
para("Phân lớp ảnh là bài toán gán một nhãn cho ảnh dựa trên các đặc trưng mà máy tính trích xuất được. Trong bài toán này, hệ thống nhận ảnh táo, chuối hoặc cam và so sánh hai cách phân lớp là Gaussian Naive Bayes và k-Nearest Neighbors, viết tắt là k-NN. Mục tiêu không chỉ là đưa ra nhãn dự đoán mà còn giúp người dùng quan sát cách mô hình sử dụng màu sắc, hình dạng, xác suất và láng giềng gần nhất.")
para("Đề tài phù hợp với học phần Xử lý ảnh vì toàn bộ quy trình đều bắt đầu từ dữ liệu ảnh: đọc ảnh, đổi không gian màu, trích xuất histogram và đặc trưng cấu trúc, chuẩn hóa vector đặc trưng, sau đó huấn luyện và đánh giá mô hình. Ứng dụng được phát triển bằng Python và Streamlit để kết quả có thể quan sát trực tiếp qua giao diện web.")
heading("Mục tiêu", 2)
bullets(["Xây dựng chương trình phân lớp ba loại trái cây: apple, banana và orange.", "Giữ nguyên và so sánh công bằng Gaussian Naive Bayes với k-NN trên cùng tập kiểm thử.", "Cho phép người dùng lựa chọn đặc trưng màu HSV, cấu trúc HOG hoặc kết hợp hai loại.", "Giải thích bằng tiếng Việt cách hai mô hình đưa ra kết quả."])
page()

heading("Phạm vi và phân công nhóm")
para("Báo cáo tập trung vào phân lớp toàn ảnh. Hệ thống không thực hiện phân đoạn từng pixel, phát hiện khuyết tật hoặc nhận diện nhiều đối tượng trong một ảnh. Nhãn của ảnh được xác định theo thư mục dữ liệu gốc. Các kết quả thực nghiệm trong báo cáo sử dụng cùng cách chia dữ liệu ngẫu nhiên có kiểm soát để có thể lặp lại.")
add_table(["Thành viên", "Công việc", "Sản phẩm"], [["Trần Minh Hòa", "Nghiên cứu định lý Bayes, Gaussian Naive Bayes; thiết kế nội dung giải thích và giao diện Streamlit.", "Phần lý thuyết, giao diện trực quan, báo cáo."],["Đào Xuân Thành", "Tổ chức dataset, cài đặt trích xuất đặc trưng, k-NN, scaler, metrics và kiểm thử.", "Mã nguồn, số liệu thực nghiệm, kiểm thử chức năng."]], [1.4,3.5,1.5])
para("Việc phân công có thể cập nhật lại trước khi nộp nếu nhóm có thay đổi thực tế. Mỗi chức năng quan trọng đều được kiểm tra sau khi tích hợp để tránh thay đổi một mô hình làm ảnh hưởng mô hình còn lại.")
page()

# Ch1 pages
heading("Chương 1. Cơ sở lý thuyết")
heading("1.1 Phân lớp ảnh và vector đặc trưng", 2)
para("Ảnh số là ma trận pixel. Máy tính không suy luận trực tiếp bằng khái niệm quả táo hay quả chuối, mà cần một vector số mô tả ảnh. Quá trình chuyển ảnh thành vector được gọi là trích xuất đặc trưng. Chất lượng vector này quyết định trực tiếp mức độ phân biệt giữa các lớp.")
para("Trong đề tài, ảnh đầu vào được đưa về kích thước 128 x 128 để mọi ảnh có cùng số pixel. Từ ảnh đã chuẩn hóa, hệ thống trích xuất đặc trưng màu HSV và đặc trưng hình dạng HOG. Người dùng có thể dùng một loại đặc trưng hoặc nối hai vector thành một vector chung.")
add_table(["Khái niệm", "Ý nghĩa trong đề tài"], [["Lớp", "apple, banana, orange"],["Đặc trưng", "Histogram HSV hoặc HOG"],["Huấn luyện", "Ước lượng tham số Bayes hoặc lưu mẫu cho k-NN"],["Dự đoán", "Gán lớp có xác suất cao nhất hoặc nhiều phiếu nhất"]], [2.0,4.4])
page()

heading("1.2 Đặc trưng màu HSV")
para("HSV biểu diễn màu theo Hue, Saturation và Value. Hue là sắc độ như đỏ, vàng hoặc xanh. Saturation mô tả độ bão hòa, tức màu đậm hay nhạt. Value mô tả độ sáng. So với RGB, HSV tách trực quan thành phần màu và độ sáng nên dễ giải thích hơn trong bài toán trái cây.")
para("Mỗi kênh H, S, V được chia thành 8 khoảng và đếm số pixel trong từng khoảng. Histogram của mỗi kênh sau đó được chuẩn hóa để tổng bằng 1. Vì vậy vector màu có 8 x 3 = 24 phần tử. Histogram không phụ thuộc vị trí chính xác của pixel, nhưng có thể bị ảnh hưởng bởi nền, ánh sáng và ảnh xám.")
para("Đặc trưng màu thường có ích để phân biệt quả cam với nền màu khác hoặc quả chuối vàng. Tuy nhiên táo đỏ, táo xanh, chuối chín hoặc ảnh bị đổi ánh sáng có thể làm histogram giữa các lớp gần nhau hơn.")
page()

heading("1.3 Đặc trưng hình dạng HOG")
para("Histogram of Oriented Gradients, viết tắt HOG, mô tả hướng thay đổi cường độ sáng. Trước hết hệ thống đổi ảnh sang thang xám, dùng gradient Sobel theo hai chiều để tìm biên, sau đó gom hướng biên vào histogram cho từng ô ảnh.")
para("Phiên bản trong chương trình chia ảnh 128 x 128 thành lưới 4 x 4. Mỗi ô chứa histogram 9 hướng biên. Vector HOG có 4 x 4 x 9 = 144 phần tử và được chuẩn hóa L2. HOG tập trung vào đường viền, độ cong và bố cục đối tượng, do đó bổ sung cho thông tin màu.")
para("HOG không nhận biết màu đỏ hay vàng, nhưng có thể hỗ trợ khi màu không ổn định. Ngược lại, HOG nhạy với góc chụp, vật thể bị che khuất và nền có nhiều cạnh. Việc cho phép kết hợp HSV và HOG giúp người dùng đánh giá vai trò của từng nhóm đặc trưng.")
page()

heading("1.4 Gaussian Naive Bayes")
para("Định lý Bayes tính xác suất hậu nghiệm của lớp C_i khi đã quan sát vector đặc trưng X: P(C_i | X) tỉ lệ với P(X | C_i) nhân P(C_i). P(C_i) là xác suất tiên nghiệm, phản ánh tỉ lệ lớp trong dữ liệu huấn luyện. P(X | C_i) biểu diễn mức độ phù hợp của đặc trưng với lớp đó.")
para("Gaussian Naive Bayes giả định mỗi đặc trưng liên tục trong từng lớp có phân phối chuẩn. Khi huấn luyện, mô hình tính trung bình và phương sai của từng đặc trưng cho từng lớp. Khi dự đoán, mô hình cộng log-xác suất để tránh số rất nhỏ, chuẩn hóa kết quả và chọn lớp có xác suất hậu nghiệm lớn nhất.")
para("Từ tên Naive, mô hình còn giả sử các đặc trưng độc lập có điều kiện theo lớp. Với ảnh, các bin histogram và các thành phần HOG thường liên quan nhau, nên giả định này không luôn đúng. Vì vậy xác suất Bayes cần được diễn giải là xác suất của mô hình, không phải sự chắc chắn tuyệt đối của thực tế.")
page()

heading("1.5 k Nearest Neighbors")
para("k-NN là phương pháp dựa trên mẫu. Mô hình không ước lượng phân phối xác suất khi huấn luyện mà lưu các vector đặc trưng cùng nhãn. Khi có ảnh mới, k-NN tính khoảng cách Euclid từ ảnh đó đến các ảnh huấn luyện, chọn k ảnh có khoảng cách nhỏ nhất và biểu quyết nhãn.")
para("Khoảng cách Euclid giữa hai vector x và y được tính từ căn bậc hai của tổng bình phương hiệu từng phần tử. Vì khoảng cách nhạy với thang đo, chương trình sử dụng StandardScaler. Scaler chỉ học trung bình và độ lệch chuẩn trên tập huấn luyện rồi áp dụng cho tập kiểm thử và ảnh mới.")
para("k nhỏ làm mô hình nhạy với nhiễu. k lớn tạo quyết định ổn định hơn nhưng có thể bỏ qua các vùng dữ liệu cục bộ. Tỷ lệ phiếu bầu, ví dụ 4 trên 5 láng giềng, mô tả mức đồng thuận của láng giềng chứ không phải xác suất thực tế.")
page()

heading("1.6 Đánh giá và thư viện sử dụng")
para("Accuracy là số dự đoán đúng chia tổng số ảnh kiểm thử. Precision của một lớp đo mức đúng trong các ảnh được dự đoán là lớp đó. Recall đo mức mô hình tìm lại được các ảnh thực sự thuộc lớp đó. F1-score là trung bình điều hòa của Precision và Recall.")
para("Báo cáo dùng chỉ số macro. Mỗi lớp được tính chỉ số riêng rồi lấy trung bình, do đó lớp nhiều ảnh không lấn át lớp ít ảnh. Ma trận nhầm lẫn cho biết số ảnh có nhãn thực tế ở hàng và nhãn dự đoán ở cột.")
add_table(["Thư viện", "Vai trò"], [["NumPy", "Tính toán vector, Gaussian Naive Bayes, k-NN và chuẩn hóa"],["OpenCV", "Đọc ảnh, HSV, Sobel, gradient"],["Pillow", "Kiểm tra và hiển thị ảnh tải lên"],["Pandas", "Bảng so sánh và thống kê"],["Streamlit", "Giao diện web tương tác"]], [1.6,4.8])
page()

# Ch2
heading("Chương 2. Xây dựng chương trình")
heading("2.1 Yêu cầu chức năng", 2)
para("Chương trình phải nhận ảnh trái cây, cho chọn yếu tố phân tích, huấn luyện hai thuật toán trên cùng tập dữ liệu, dự đoán ảnh mới và trình bày phép so sánh. Hệ thống không thay thế một thuật toán bằng thuật toán còn lại, vì mục đích chính là quan sát sự khác nhau giữa hai cơ chế phân lớp.")
bullets(["Tải dữ liệu từ các thư mục con theo nhãn.", "Chọn HSV, HOG hoặc kết hợp HSV và HOG.", "Huấn luyện Gaussian Naive Bayes và k-NN với cùng cách chia train/test.", "Hiển thị xác suất Bayes, k láng giềng, khoảng cách và phiếu bầu.", "Hiển thị Accuracy, Precision, Recall, F1-score, thời gian dự đoán và kết luận tự động."])
page()

heading("2.2 Kiến trúc chương trình")
para("Mã nguồn được chia thành các mô-đun để mỗi nhiệm vụ có trách nhiệm rõ ràng. app.py xây dựng giao diện Streamlit. dataset.py duyệt thư mục lớp, đọc đường dẫn và chia dữ liệu theo nhãn. image_processing.py giải mã ảnh và tạo HSV hoặc HOG. models.py chứa cài đặt Gaussian Naive Bayes, k-NN và StandardScaler bằng NumPy.")
para("pipeline.py điều phối luồng huấn luyện và dự đoán. metrics.py tạo ma trận nhầm lẫn, Accuracy, Precision, Recall và F1-score. Cách phân chia này giúp có thể kiểm thử từng phần, thay đổi đặc trưng mà không phải viết lại giao diện hoặc thuật toán.")
add_table(["Bước", "Dữ liệu vào", "Dữ liệu ra"], [["Nạp dữ liệu", "Ảnh trong dataset/class", "Đường dẫn, nhãn, vector đặc trưng"],["Chia tập", "Nhãn và random state", "Train/test phân tầng"],["Huấn luyện", "X_train, y_train", "Hai mô hình và scaler"],["Đánh giá", "X_test, y_test", "Metrics, ma trận nhầm lẫn"],["Dự đoán", "Ảnh mới", "Nhãn, xác suất, láng giềng"]], [1.3,2.5,2.6])
page()

heading("2.3 Tổ chức dữ liệu và kiểm tra lỗi")
para("Dataset sử dụng cấu trúc dataset/apple, dataset/banana và dataset/orange. Hàm nạp dữ liệu quét đệ quy các ảnh JPG, JPEG, PNG, BMP và WEBP. Nếu không đọc được ảnh hoặc định dạng không hợp lệ, chương trình bỏ qua tệp đó và lưu lý do để hiển thị ở giao diện.")
para("Dữ liệu được thêm gần đây gồm ảnh táo từ nhiều nguồn. Một phần là ảnh PNG xám được chuyển từ CSV pixel 100 x 100. Các ảnh này vẫn có nhãn apple theo thư mục, nhưng chúng có phân bố màu khác ảnh RGB thông thường. Đây là thông tin quan trọng khi giải thích kết quả Bayes trên đặc trưng HSV.")
para("Việc xác định nhãn theo thư mục giúp chương trình đơn giản, nhưng yêu cầu người dùng bảo đảm ảnh trong mỗi thư mục đúng lớp. Tên tệp không được dùng làm nhãn để tránh sai do đổi tên tệp.")
page()

heading("2.4 Quy trình trích xuất và chuẩn hóa")
para("Khi người dùng bật màu sắc, hệ thống giải mã ảnh, đổi RGB sang HSV, tính histogram 8 bin cho H, S và V, rồi chuẩn hóa từng histogram. Khi bật hình dạng, hệ thống chuyển ảnh sang xám, tính gradient Sobel, gom hướng gradient trong 16 ô và chuẩn hóa L2.")
para("Nếu chọn cả hai, vector HSV 24 chiều và HOG 144 chiều được nối thành vector 168 chiều. Cùng một hàm extract_features được gọi khi nạp dữ liệu và khi dự đoán ảnh mới. Nhờ đó mô hình không gặp lỗi khác số chiều hoặc khác thứ tự đặc trưng.")
para("Sau khi chia dữ liệu, StandardScaler chỉ fit trên X_train. X_test và ảnh mới chỉ transform theo scaler đó. Đây là biện pháp tránh rò rỉ dữ liệu: thông tin trung bình hoặc độ lệch chuẩn của ảnh kiểm thử không được đưa vào quá trình huấn luyện.")
page()

heading("2.5 Huấn luyện và dự đoán hai mô hình")
para("Gaussian Naive Bayes nhận X_train đã chuẩn hóa. Mô hình xác định tập lớp, log-prior, trung bình và phương sai của mọi đặc trưng. Khi dự đoán, mô hình trả về cả nhãn và predict_proba để giao diện hiển thị P(C_i | X) của tất cả lớp.")
para("k-NN lưu X_train đã chuẩn hóa và y_train. Khi dự đoán, hàm kneighbors tính khoảng cách Euclid đến mọi mẫu học, sắp xếp tăng dần, lấy k chỉ số đầu và đếm số nhãn. Giao diện trình bày từng láng giềng với nhãn, khoảng cách và tỷ lệ phiếu.")
para("Hai mô hình nhận cùng bộ đặc trưng, cùng tập huấn luyện, cùng tập kiểm thử và cùng scaler. Sự khác nhau trong kết quả vì thế phản ánh cơ chế Bayes và cơ chế láng giềng, không phải do dùng hai bộ dữ liệu khác nhau.")
page()

heading("2.6 Giao diện và khả năng giải thích")
para("Giao diện được chia thành tám khu vực: tổng quan dữ liệu, tải ảnh, phân tích đặc trưng, kết quả Bayes, kết quả k-NN, bảng so sánh, kết luận tự động và kiến thức thuật toán. Các thuật ngữ Hue, Saturation, Value, Histogram, Accuracy, Precision, Recall và F1-score được giải thích bằng tiếng Việt.")
para("Khu vực Bayes hiển thị cả prior P(C_i) và posterior P(C_i | X). Khu vực k-NN hiển thị chứng cứ theo cách khác: các ảnh gần nhất và phiếu bầu. Bảng so sánh nêu rõ posterior Bayes là xác suất mô hình còn tỷ lệ phiếu của k-NN không phải xác suất thực tế.")
para("Thiết kế này giúp người học thấy hai phương pháp có thể cùng hoặc khác kết quả. Khi khác nhau, giao diện không khẳng định một thuật toán luôn tốt hơn mà dùng Accuracy, Precision, Recall, F1-score và thời gian trên tập kiểm thử để kết luận cho lần chạy đó.")
page()

# Ch3
heading("Chương 3. Thực nghiệm")
heading("3.1 Bộ dữ liệu", 2)
para("Thực nghiệm dùng 5.045 ảnh hợp lệ trong ba lớp. Ảnh được nạp từ dataset hiện tại và mỗi lớp có ít nhất hai ảnh nên có thể chia train/test theo phương pháp phân tầng. Nhãn được lấy từ tên thư mục lớp.")
add_table(["Lớp", "Số ảnh", "Tỷ lệ xấp xỉ"], [["apple", "2.193", "43,47%"],["banana", "1.562", "30,96%"],["orange", "1.290", "25,57%"],["Tổng", "5.045", "100%"]], [2.2,2.0,2.2])
para("Số lượng ảnh giữa các lớp không hoàn toàn bằng nhau. Vì vậy báo cáo sử dụng macro Precision, macro Recall và macro F1-score bên cạnh Accuracy. Các chỉ số macro làm giảm ảnh hưởng của lớp apple có nhiều ảnh hơn.")
page()

heading("3.2 Thiết lập thực nghiệm")
para("Tỷ lệ kiểm thử được chọn là 20% và random state là 42. Mỗi lớp đều có ảnh trong train và test. Tập kiểm thử có 1.009 ảnh, gồm xấp xỉ 439 ảnh apple, 312 ảnh banana và 258 ảnh orange. Tập huấn luyện có 4.036 ảnh.")
add_table(["Tham số", "Giá trị", "Lý do"], [["test_size", "20%", "Đủ ảnh để đánh giá, vẫn giữ phần lớn dữ liệu để học"],["random_state", "42", "Có thể lặp lại đúng phép chia dữ liệu"],["k", "5", "Cân bằng giữa nhạy với nhiễu và độ ổn định"],["Đặc trưng đánh giá", "HSV 24 chiều", "Lần chạy có số liệu hoàn chỉnh và phù hợp màu sắc trái cây"],["Chuẩn hóa", "StandardScaler từ train", "Tránh rò rỉ dữ liệu và công bằng cho k-NN"]], [1.5,1.4,3.5])
page()

heading("3.3 Kết quả với HSV Histogram")
para("Bảng sau là kết quả chạy thật trên dataset hiện tại với đặc trưng HSV 24 chiều, test_size 20%, random_state 42 và k = 5. Hai phương pháp dùng cùng tập train/test. Thời gian là thời gian dự đoán toàn bộ 1.009 ảnh test trong lần chạy trên môi trường hiện tại.")
add_table(["Chỉ số", "Gaussian Naive Bayes", "k-NN"], [["Accuracy", "82,76%", "82,26%"],["Precision macro", "80,05%", "79,13%"],["Recall macro", "80,30%", "79,13%"],["F1-score macro", "80,05%", "79,13%"],["Thời gian dự đoán", "0,697 ms", "930,532 ms"]], [2.2,2.1,2.1])
para("Gaussian Naive Bayes đạt Accuracy và các chỉ số macro nhỉnh hơn k-NN trong lần thử nghiệm này. Thời gian dự đoán của Bayes cũng ngắn hơn nhiều vì mô hình chỉ tính xác suất từ các tham số trung bình và phương sai, trong khi k-NN phải đo khoảng cách đến toàn bộ ảnh huấn luyện.")
page()

heading("3.4 So sánh cơ chế quyết định")
add_table(["Khía cạnh", "Gaussian Naive Bayes", "k-NN"], [["Cơ sở", "Xác suất hậu nghiệm lớn nhất", "Đa số phiếu của k ảnh gần nhất"],["Dữ liệu lưu", "Prior, trung bình, phương sai theo lớp", "Toàn bộ vector train và nhãn"],["Kết quả giải thích", "P(C_i), P(C_i | X)", "Khoảng cách, nhãn, tỷ lệ phiếu"],["Điểm mạnh", "Nhanh, mô hình gọn, có xác suất", "Trực quan theo mẫu gần, ít giả định phân phối"],["Giới hạn", "Giả định độc lập và Gaussian", "Dự đoán chậm khi train lớn, nhạy k"]], [1.3,2.6,2.6])
para("Hai thuật toán không trả cùng kiểu độ tin cậy. Posterior của Bayes là xác suất được chuẩn hóa trong mô hình. Tỷ lệ phiếu của k-NN chỉ nói bao nhiêu láng giềng trong k mẫu gần nhất có cùng nhãn. Báo cáo không gọi tỷ lệ phiếu là xác suất.")
page()

heading("3.5 Phân tích kết quả và tình huống dự đoán sai")
para("Kết quả 82% cho thấy đặc trưng HSV có khả năng phân biệt đáng kể ba lớp, nhưng chưa đủ để nhận diện hoàn hảo. Ảnh có nền phức tạp, ánh sáng mạnh, quả bị che khuất hoặc màu sắc gần nhau có thể làm histogram giống lớp khác. Gaussian Naive Bayes còn chịu ảnh hưởng bởi giả định độc lập giữa các bin đặc trưng.")
para("Ví dụ ảnh táo vẫn có thể bị Bayes dự đoán thành banana. Điều này không có nghĩa nhãn thư mục sai, mà chỉ nói vector HSV và HOG của ảnh đó có likelihood cao hơn dưới mô hình banana. Hiện tượng dễ xuất hiện khi dữ liệu táo có cả ảnh RGB và ảnh xám chuyển từ CSV pixel, làm phân bố màu của lớp apple rộng hơn.")
para("Khi Bayes và k-NN bất đồng, cần xem posterior Bayes, danh sách láng giềng, khoảng cách, ảnh gốc và kết quả trên tập test. Không nên kết luận mô hình sai chỉ từ một ảnh lẻ.")
page()

heading("3.6 Kiểm thử chức năng chương trình")
add_table(["Chức năng", "Cách kiểm tra", "Kết quả"], [["Gaussian Naive Bayes", "Unit test dự đoán hai cụm số và tổng probability", "Đạt"],["k-NN", "Unit test với k = 3 sau chuẩn hóa", "Đạt"],["Metrics", "Kiểm tra ma trận nhầm lẫn, Accuracy, Precision, Recall", "Đạt"],["HSV", "Nạp 5.045 ảnh và tạo vector 24 chiều", "Đạt"],["HOG và kết hợp", "Kiểm tra 144 và 168 chiều trên ảnh hợp lệ", "Đạt"],["Ảnh tải lên", "Đọc ảnh, hiện vector, posterior và hàng xóm", "Đạt"],["Khởi động giao diện", "Chạy Streamlit headless", "Đạt"]], [1.7,3.1,1.3])
para("Các kiểm thử cho thấy luồng dữ liệu từ ảnh đến dự đoán hoạt động thống nhất. Mọi phép đánh giá được thực hiện trên tập test tách riêng, không đưa ảnh test vào fit của scaler hay hai mô hình.")
page()

heading("3.7 Đánh giá tổng hợp")
para("Với cấu hình HSV hiện tại, Gaussian Naive Bayes là lựa chọn tốt hơn về Accuracy, Precision, Recall, F1-score và tốc độ dự đoán trong lần thử nghiệm. Kết luận này chỉ áp dụng cho dataset, random state, tỷ lệ test và đặc trưng đã chọn. Không thể suy rộng rằng Bayes luôn tốt hơn k-NN trong mọi bộ ảnh.")
para("k-NN vẫn có giá trị lớn trong ứng dụng vì cho phép người học xem các mẫu gần nhất và hiểu vì sao lớp được chọn. Nếu khoảng cách các láng giềng gần đều lớn hoặc phiếu bị chia đều, người dùng có cơ sở để nghi ngờ dữ liệu đầu vào. Bayes cung cấp một góc nhìn khác qua posterior từng lớp.")
para("Việc đặt hai mô hình trong cùng một giao diện biến kết quả phân lớp thành một quá trình có thể kiểm tra. Đây là điểm quan trọng của đề tài: người dùng không chỉ biết nhãn dự đoán mà còn hiểu mô hình dựa vào loại chứng cứ nào.")
page()

# Conclusion
heading("Kết luận")
heading("Nội dung đã đạt được", 2)
para("Đề tài đã xây dựng ứng dụng Streamlit phân lớp ảnh trái cây với Gaussian Naive Bayes và k-NN tự cài đặt bằng NumPy. Ứng dụng nạp dữ liệu theo thư mục lớp, hỗ trợ HSV, HOG hoặc kết hợp đặc trưng, chuẩn hóa dữ liệu an toàn, dự đoán ảnh mới và đánh giá hai mô hình trên cùng tập kiểm thử.")
para("Phần giải thích đã thể hiện posterior của Bayes, prior, láng giềng gần nhất, khoảng cách, phiếu bầu, bảng so sánh, biểu đồ chỉ số và kết luận tự động bằng tiếng Việt. Thực nghiệm HSV cho thấy Gaussian Naive Bayes đạt Accuracy 82,76% và k-NN đạt 82,26% trên lần chia dữ liệu đã chọn.")
page()

heading("Hướng cải tiến")
bullets(["Cân bằng số ảnh giữa các lớp hoặc dùng trọng số lớp để giảm ảnh hưởng mất cân bằng dữ liệu.", "Tách ảnh xám chuyển từ CSV khỏi thí nghiệm HSV hoặc chuyển đổi dữ liệu sang chiến lược đặc trưng phù hợp hơn.", "Bổ sung phân đoạn đối tượng để giảm ảnh hưởng của nền trước khi tạo histogram và HOG.", "Dùng cross-validation hoặc nhiều random state để kết luận ổn định hơn một lần chia train/test.", "Mở rộng dataset bằng các điều kiện ánh sáng, góc chụp và giống trái cây khác nhau.", "Đưa mã nguồn lên GitHub và ghi URL kho mã vào phụ lục trước khi nộp."])
para("Các hướng trên giúp mô hình tổng quát tốt hơn và giúp kết luận thực nghiệm có độ tin cậy cao hơn. Tuy vậy, phiên bản hiện tại đã đáp ứng mục tiêu minh họa quy trình phân lớp ảnh và so sánh trực quan hai phương pháp.")
page()

heading("Tài liệu tham khảo")
for item in [
    "[1] Bishop, C. M. Pattern Recognition and Machine Learning. Springer, 2006.",
    "[2] Duda, R. O., Hart, P. E., Stork, D. G. Pattern Classification. Wiley, 2001.",
    "[3] OpenCV Documentation. Image Processing and Color Space Conversions. https://docs.opencv.org/",
    "[4] Streamlit Documentation. https://docs.streamlit.io/",
    "[5] NumPy Documentation. https://numpy.org/doc/",
    "[6] Dalal, N., Triggs, B. Histograms of Oriented Gradients for Human Detection. CVPR, 2005.",
]: para(item)
page()

heading("Phụ lục")
heading("A. Cấu trúc mã nguồn", 2)
add_table(["Tệp", "Vai trò"], [["app.py", "Giao diện Streamlit"],["dataset.py", "Nạp dataset và chia train/test"],["image_processing.py", "HSV Histogram và HOG"],["models.py", "Gaussian Naive Bayes, k-NN, StandardScaler"],["pipeline.py", "Huấn luyện, đánh giá, dự đoán"],["metrics.py", "Confusion matrix và các chỉ số"],["tests/test_models.py", "Kiểm thử đơn vị"]], [2.2,4.2])
heading("B. Liên kết mã nguồn", 2)
para("GitHub: bổ sung liên kết kho mã của nhóm trước khi nộp báo cáo.")

# Footer page numbers
for section in doc.sections:
    footer = section.footer.paragraphs[0]; footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run("Báo cáo phân lớp ảnh trái cây bằng Bayes và k-NN")
    run.font.size = Pt(9)

doc.core_properties.title = "Báo cáo phân lớp ảnh trái cây bằng Bayes và k-NN"
doc.core_properties.author = "Nhóm 8"
doc.save(OUT)
print(OUT.resolve())
