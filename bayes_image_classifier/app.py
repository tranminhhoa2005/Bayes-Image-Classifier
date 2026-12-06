from __future__ import annotations

from pathlib import Path
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError
from src.fruit_classifier.pipeline import TrainingResult, train_and_evaluate

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = PROJECT_DIR / "dataset"
st.set_page_config(page_title="Phân lớp trái cây: Bayes và k-NN", page_icon="🍎", layout="wide")
st.title("🍎 Phân lớp ảnh trái cây: Gaussian Naive Bayes và k-NN")
st.caption("Ứng dụng học trực quan: ảnh được đổi thành các con số, sau đó hai thuật toán cùng phân tích.")

with st.sidebar:
    st.header("⚙️ Cấu hình dữ liệu")
    dataset_path = st.text_input("Thư mục dữ liệu", value=str(DEFAULT_DATASET_DIR))
    test_size_percent = st.slider("Tỷ lệ dữ liệu kiểm thử (%)", 10, 40, 20, 5)
    k_value = st.slider("Số láng giềng k của k-NN", 1, 15, 5)
    random_state = st.number_input("Random state", min_value=0, max_value=99999, value=42)
    st.divider(); st.subheader("Lựa chọn yếu tố phân tích")
    use_color = st.checkbox("Màu sắc (HSV Histogram)", value=True)
    use_image = st.checkbox("Hình dạng/cấu trúc (HOG)", value=False)
    st.caption("Chọn một hoặc cả hai. Khi chọn cả hai, các vector đặc trưng được ghép lại.")
    train_button = st.button("🚀 Huấn luyện và đánh giá", type="primary", use_container_width=True)
    st.divider(); st.markdown("**Cấu trúc dữ liệu**"); st.code("dataset/\n  apple/\n  banana/\n  orange/", language="text")

if train_button:
    if not use_color and not use_image:
        st.error("Hãy chọn ít nhất Màu sắc hoặc Hình dạng/cấu trúc trước khi huấn luyện.")
    else:
        with st.spinner("Đang đọc ảnh, trích xuất đặc trưng, chuẩn hoá và chạy hai mô hình..."):
            try:
                result = train_and_evaluate(dataset_path, int(k_value), test_size_percent / 100.0, int(random_state), use_color, use_image)
                st.session_state["training_result"] = result
                st.session_state["training_config"] = (dataset_path, use_color, use_image)
                st.success("Hoàn tất. Hai mô hình dùng cùng dữ liệu chia train/test.")
            except Exception as error:
                st.error(f"Không thể huấn luyện: {error}")

result = st.session_state.get("training_result")
if not isinstance(result, TrainingResult):
    st.info("Chọn yếu tố phân tích, sau đó nhấn **Huấn luyện và đánh giá**. Mỗi lớp cần tối thiểu 2 ảnh.")
    st.stop()
if st.session_state.get("training_config") != (dataset_path, use_color, use_image):
    st.warning("Cấu hình hoặc yếu tố đã đổi. Hãy huấn luyện lại để mô hình khớp lựa chọn mới.")

st.header("1. Tổng quan bộ dữ liệu")
counts = pd.Series(result.dataset.labels).value_counts().sort_index()
columns = st.columns(len(counts) + 1); columns[0].metric("Ảnh hợp lệ", len(result.dataset.labels))
for column, (name, count) in zip(columns[1:], counts.items()): column.metric(name, int(count))
left, right = st.columns(2); left.metric("Ảnh huấn luyện", len(result.train_indices)); right.metric("Ảnh kiểm thử (không dùng để học)", len(result.test_indices))
if result.dataset.skipped_files:
    with st.expander(f"Tệp bị bỏ qua ({len(result.dataset.skipped_files)})"): st.write(result.dataset.skipped_files)

st.header("2. Tải ảnh và lựa chọn yếu tố")
uploaded_file = st.file_uploader("Chọn ảnh JPG, JPEG, PNG, BMP hoặc WEBP", type=["jpg", "jpeg", "png", "bmp", "webp"])

st.header("3. Phân tích đặc trưng")
st.info("**Feature Extraction (trích xuất đặc trưng)** là bước đổi ảnh thành các con số để mô hình có thể phân tích.")
feature_rows = [{"Yếu tố đang dùng": title, "Phương pháp trích xuất": method, "Số đặc trưng": count} for title, method, count in result.selected_features]
st.dataframe(pd.DataFrame(feature_rows), use_container_width=True, hide_index=True)
st.caption("Hue là sắc độ màu (đỏ, vàng, xanh...); Saturation là độ đậm/nhạt; Value là độ sáng. Histogram thống kê màu. HOG mô tả các cạnh, hướng và hình dạng vật thể.")

prediction: dict[str, object] | None = None
if uploaded_file is not None:
    image_bytes = uploaded_file.getvalue()
    try:
        image = Image.open(uploaded_file); image.verify(); uploaded_file.seek(0); image = Image.open(uploaded_file)
        preview, details = st.columns([1, 1.4]); preview.image(image, caption=f"Ảnh đầu vào: {uploaded_file.name}", use_container_width=True)
        prediction = result.predict_image(image_bytes)
        raw_features = prediction["raw_features"]
        details.markdown("**Dữ liệu đưa vào mô hình**")
        details.write(f"Vector có **{len(raw_features)} số**; 12 giá trị đầu: `{[round(float(x), 4) for x in raw_features[:12]]}`")
        details.caption("Chuẩn hoá dùng trung bình và độ lệch chuẩn chỉ tính từ ảnh huấn luyện. Cùng vector chuẩn hoá được gửi cho cả hai mô hình.")
    except (UnidentifiedImageError, ValueError, OSError) as error:
        st.error(f"Ảnh đầu vào không hợp lệ hoặc không đọc được: {error}")

st.header("4. Kết quả Gaussian Naive Bayes")
st.markdown("**Cách quyết định:** tính xác suất hậu nghiệm cho từng lớp rồi chọn lớp lớn nhất: `C* = arg max P(Cᵢ | X)`. Với mỗi lớp, mô hình kết hợp xác suất tiên nghiệm `P(Cᵢ)` và mức độ đặc trưng ảnh phù hợp với lớp đó `P(X | Cᵢ)`.")
st.caption("Gaussian Naive Bayes giả sử các đặc trưng số có phân phối chuẩn và độc lập tương đối. Vì vậy mô hình có thể nhầm khi màu sắc, ánh sáng hoặc đặc trưng giữa các trái cây giống nhau.")
if prediction:
    st.success(f"Dự đoán: **{prediction['bayes']}**")
    probability_df = pd.DataFrame({
        "Xác suất tiên nghiệm P(Cᵢ)": prediction["bayes_priors"],
        "Xác suất hậu nghiệm P(Cᵢ | X)": prediction["bayes_probabilities"],
    }).sort_values("Xác suất hậu nghiệm P(Cᵢ | X)", ascending=False)
    st.dataframe(probability_df.style.format("{:.2%}"), use_container_width=True); st.bar_chart(probability_df)
    st.caption(f"Thời gian dự đoán ảnh này: {float(prediction['bayes_time_seconds']) * 1000:.3f} ms. Cột hậu nghiệm là xác suất cuối cùng đã chuẩn hoá giữa các lớp; đó là căn cứ để Bayes chọn nhãn.")
else: st.info("Tải ảnh để xem xác suất dự đoán của từng lớp.")

st.header("5. Kết quả k-NN")
st.markdown("**Cách quyết định:** đo khoảng cách Euclid từ ảnh đang tải đến mọi ảnh huấn luyện, lấy `k` ảnh gần nhất, rồi chọn nhãn có nhiều phiếu nhất.")
st.caption("k-NN không ước lượng xác suất phân phối. Mỗi láng giềng gần nhất đóng góp một phiếu, vì vậy kết quả phụ thuộc vào các ảnh gần ảnh đầu vào nhất.")
if prediction:
    st.success(f"Dự đoán: **{prediction['knn']}**")
    neighbor_df = pd.DataFrame(prediction["knn_neighbors"]); neighbor_df.index = [f"Láng giềng {i + 1}" for i in range(len(neighbor_df))]
    st.dataframe(neighbor_df.rename(columns={"label": "Nhãn", "distance": "Khoảng cách"}).style.format({"Khoảng cách": "{:.4f}"}), use_container_width=True)
    vote_df = pd.DataFrame.from_dict(prediction["knn_vote_ratios"], orient="index", columns=["Tỷ lệ phiếu bầu"]).sort_values("Tỷ lệ phiếu bầu", ascending=False)
    st.dataframe(vote_df.style.format("{:.2%}"), use_container_width=True)
    st.caption(f"Thời gian dự đoán ảnh này: {float(prediction['knn_time_seconds']) * 1000:.3f} ms. Tỷ lệ phiếu bầu **không phải** xác suất thực tế; đó là số láng giềng cùng nhãn / k.")
else: st.info("Tải ảnh để xem k láng giềng gần nhất và kết quả biểu quyết.")

st.header("6. So sánh hai phương pháp")
bayes, knn = result.bayes, result.knn
method_comparison = pd.DataFrame({
    "Khía cạnh": ["Cơ sở quyết định", "Bằng chứng hiển thị", "Ý nghĩa con số", "Điểm dễ sai"],
    "Gaussian Naive Bayes": [
        "Xác suất hậu nghiệm P(Cᵢ | X) lớn nhất",
        "Xác suất tiên nghiệm và hậu nghiệm của từng lớp",
        "Xác suất mô hình sau khi chuẩn hoá giữa các lớp",
        "Giả định Gaussian và độc lập đặc trưng có thể không phù hợp với ảnh",
    ],
    "k-NN": [
        "Lớp có nhiều phiếu nhất trong k ảnh gần nhất",
        "Nhãn và khoảng cách của từng láng giềng",
        "Tỷ lệ phiếu bầu, không phải xác suất thực tế",
        "Nhạy với k, thang đo đặc trưng và các mẫu gần nhất",
    ],
})
st.subheader("Hai phương pháp khác nhau ở đâu?")
st.dataframe(method_comparison, use_container_width=True, hide_index=True)
st.caption("Hai mô hình nhận cùng một vector đặc trưng đã chuẩn hoá và được đánh giá trên cùng tập kiểm thử. Khác biệt nằm ở cách đưa ra quyết định.")
comparison = pd.DataFrame({"Tiêu chí": ["Kết quả dự đoán", "Độ tin cậy/xác suất", "Thời gian dự đoán trên tập kiểm thử", "Accuracy trên tập kiểm thử", "Precision (macro)", "Recall (macro)", "F1-score (macro)"], "Gaussian Naive Bayes": [prediction["bayes"] if prediction else "Tải ảnh để xem", f"{max(prediction['bayes_probabilities'].values()):.2%}" if prediction else "—", f"{bayes.prediction_time_seconds * 1000:.3f} ms ({len(result.test_indices)} ảnh)", f"{bayes.summary['accuracy']:.2%}", f"{bayes.summary['precision_macro']:.2%}", f"{bayes.summary['recall_macro']:.2%}", f"{bayes.summary['f1_macro']:.2%}"], "k-NN": [prediction["knn"] if prediction else "Tải ảnh để xem", f"{max(prediction['knn_vote_ratios'].values()):.2%} tỷ lệ phiếu" if prediction else "—", f"{knn.prediction_time_seconds * 1000:.3f} ms ({len(result.test_indices)} ảnh)", f"{knn.summary['accuracy']:.2%}", f"{knn.summary['precision_macro']:.2%}", f"{knn.summary['recall_macro']:.2%}", f"{knn.summary['f1_macro']:.2%}"]})
st.dataframe(comparison, use_container_width=True, hide_index=True)
chart_data = pd.DataFrame({"Gaussian Naive Bayes": [bayes.summary[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro")], "k-NN": [knn.summary[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro")]}, index=["Accuracy", "Precision", "Recall", "F1-score"]); st.bar_chart(chart_data)

st.header("7. Kết luận tự động")
metric_labels = {
    "accuracy": "Tỷ lệ dự đoán đúng (Accuracy)",
    "precision_macro": "Độ chính xác theo lớp (Precision)",
    "recall_macro": "Khả năng tìm đúng theo lớp (Recall)",
    "f1_macro": "Điểm cân bằng Precision–Recall (F1-score)",
}; sentences = []
if prediction: sentences.append("Hai thuật toán " + (f"cùng dự đoán ảnh là **{prediction['bayes']}**." if prediction["bayes"] == prediction["knn"] else f"cho kết quả khác nhau: Bayes là **{prediction['bayes']}**, k-NN là **{prediction['knn']}**."))
for key, label in metric_labels.items():
    b, n = bayes.summary[key], knn.summary[key]
    sentences.append(f"{label}: " + (f"hai mô hình bằng nhau ({b:.2%})." if abs(b - n) < 1e-12 else f"**{'Gaussian Naive Bayes' if b > n else 'k-NN'}** cao hơn ({max(b, n):.2%} so với {min(b, n):.2%})."))
sentences.append(f"Trên tập kiểm thử hiện tại, **{'Gaussian Naive Bayes' if bayes.prediction_time_seconds < knn.prediction_time_seconds else 'k-NN'}** dự đoán nhanh hơn.")
st.markdown("\n\n".join(f"- {item}" for item in sentences)); st.caption("Nhận xét chỉ áp dụng cho lần chia dữ liệu và các yếu tố đang chọn; không mặc định thuật toán nào luôn tốt hơn.")

st.header("8. Kiến thức thuật toán")
with st.expander("Giải thích thuật ngữ tiếng Việt"):
    st.markdown("- **Gaussian Naive Bayes:** phân lớp dựa trên xác suất.\n- **k-NN:** phân lớp theo những mẫu gần giống nhất.\n- **Accuracy:** tỷ lệ dự đoán đúng.\n- **Precision:** trong ảnh đoán thuộc một lớp, bao nhiêu ảnh thực sự thuộc lớp đó.\n- **Recall:** trong ảnh thực sự thuộc một lớp, mô hình tìm đúng được bao nhiêu.\n- **F1-score:** chỉ số cân bằng giữa Precision và Recall.")
