import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

# =========================================================
# CẤU HÌNH TRANG
# =========================================================
st.set_page_config(
    page_title="Telecom Churn Analytics",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Giao diện CSS
st.markdown("""
<style>
    .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
    [data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.2);}
    .app-brand {font-size: 1.05rem; font-weight: 750; letter-spacing: .3px;}
    .app-subtitle {font-size: .78rem; color: #8b929d; margin-top: -5px;}
    .metric-card {
        border: 1px solid rgba(128,128,128,.22);
        border-radius: 12px;
        padding: 16px 18px;
        min-height: 112px;
    }
    .metric-label {font-size: .82rem; color: #8b929d; margin-bottom: 8px;}
    .metric-value {font-size: 1.7rem; font-weight: 750;}
    .metric-note {font-size: .76rem; color: #8b929d; margin-top: 4px;}
    .section-note {color: #8b929d; font-size: .88rem;}
    div[data-testid="stDataFrame"] {border: 1px solid rgba(128,128,128,.18); border-radius: 10px;}
    .stButton button {border-radius: 8px;}
</style>
""", unsafe_allow_html=True)


# =========================================================
# HÀM HỖ TRỢ
# =========================================================
def metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def load_uploaded_data():
    uploaded = st.session_state.get("uploaded_file")
    if uploaded is None:
        return None
    try:
        uploaded.seek(0)
        return pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Không thể đọc tệp CSV: {exc}")
        return None


def show_empty_state(title="Chưa có dữ liệu", description="Hãy tải lên tệp CSV tại mục Dữ liệu để bắt đầu."):
    st.info(f"**{title}.** {description}")


# =========================================================
# KHỞI TẠO SESSION STATE
# =========================================================
if "uploaded_file" not in st.session_state:
    st.session_state.uploaded_file = None

if "active_page" not in st.session_state:
    st.session_state.active_page = "Tổng quan"


# =========================================================
# SIDEBAR / ĐIỀU HƯỚNG
# =========================================================
with st.sidebar:
    st.markdown('<div class="app-brand">📡 TELECOM CHURN</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-subtitle">Customer Analytics & Prediction</div>', unsafe_allow_html=True)
    st.divider()

    page = st.radio(
        "ĐIỀU HƯỚNG",
        [
            "Tổng quan",
            "Dữ liệu",
            "Dự đoán khách hàng",
            "Phân tích dữ liệu",
            "Giải thích SHAP",
            "Thông tin mô hình",
        ],
        label_visibility="visible",
        key="active_page",
    )

    st.divider()
    st.markdown("**TRẠNG THÁI HỆ THỐNG**")
    if st.session_state.uploaded_file is not None:
        st.success("Đã tải dữ liệu CSV")
    else:
        st.warning("Chưa có dữ liệu")

    st.caption("Đồ án: Ứng dụng CatBoost và SHAP trong dự báo khách hàng rời bỏ dịch vụ viễn thông.")
    st.caption("Phiên bản giao diện: 0.1.0")


df = load_uploaded_data()


# =========================================================
# HEADER CHUNG
# =========================================================
st.title(page)
st.markdown(
    '<p class="section-note">Hệ thống phân tích dữ liệu và hỗ trợ dự báo nguy cơ khách hàng rời bỏ dịch vụ viễn thông.</p>',
    unsafe_allow_html=True,
)
st.divider()


# =========================================================
# 1. TỔNG QUAN
# =========================================================
if page == "Tổng quan":
    st.subheader("Tổng quan hệ thống")
    st.write(
        "Ứng dụng cung cấp giao diện để tải dữ liệu khách hàng, khám phá dữ liệu, "
        "thực hiện dự báo bằng CatBoost và diễn giải kết quả bằng phương pháp SHAP."
    )

    if df is None:
        c1, c2, c3, c4 = st.columns(4)
        with c1: metric_card("Tổng số khách hàng", "—", "Chưa có dữ liệu")
        with c2: metric_card("Tỷ lệ rời bỏ", "—", "Chưa có dữ liệu")
        with c3: metric_card("Độ chính xác mô hình", "—", "Chưa tích hợp mô hình")
        with c4: metric_card("Số thuộc tính", "—", "Chưa có dữ liệu")

        st.subheader("Bắt đầu sử dụng")
        st.markdown("""
        1. Mở mục **Dữ liệu** ở thanh điều hướng bên trái.
        2. Tải lên bộ dữ liệu khách hàng định dạng CSV.
        3. Kiểm tra cấu trúc và chất lượng dữ liệu.
        4. Sau khi tích hợp mô hình, thực hiện dự báo và xem phần giải thích SHAP.
        """)
        st.info("Giao diện hiện tại là khung ứng dụng. Mô hình CatBoost và phần tính toán SHAP sẽ được tích hợp ở bước tiếp theo.")
    else:
        total_rows, total_cols = df.shape
        c1, c2, c3, c4 = st.columns(4)
        with c1: metric_card("Tổng số bản ghi", f"{total_rows:,}", "Số khách hàng trong tệp")
        with c2: metric_card("Số thuộc tính", f"{total_cols:,}", "Số cột dữ liệu")
        with c3: metric_card("Giá trị thiếu", f"{int(df.isna().sum().sum()):,}", "Tổng ô dữ liệu bị thiếu")
        with c4: metric_card("Dung lượng dữ liệu", f"{df.memory_usage(deep=True).sum()/1024**2:.2f} MB", "Ước tính trong bộ nhớ")

        left, right = st.columns([1.3, 1])
        with left:
            st.subheader("Xem trước dữ liệu")
            st.dataframe(df.head(8), use_container_width=True, hide_index=True)
        with right:
            st.subheader("Tổng quan kiểu dữ liệu")
            dtype_df = df.dtypes.astype(str).value_counts().rename_axis("Kiểu dữ liệu").reset_index(name="Số cột")
            fig = px.pie(dtype_df, names="Kiểu dữ liệu", values="Số cột", hole=.55)
            fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), legend_title_text="")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Tình trạng dữ liệu")
        missing = df.isna().sum().sort_values(ascending=False)
        missing = missing[missing > 0]
        if missing.empty:
            st.success("Không phát hiện giá trị thiếu trong dữ liệu.")
        else:
            missing_df = missing.rename_axis("Thuộc tính").reset_index(name="Số giá trị thiếu")
            fig = px.bar(missing_df, x="Thuộc tính", y="Số giá trị thiếu")
            st.plotly_chart(fig, use_container_width=True)


# =========================================================
# 2. DỮ LIỆU
# =========================================================
elif page == "Dữ liệu":
    st.subheader("Tải lên bộ dữ liệu khách hàng")
    st.write("Chấp nhận tệp dữ liệu dạng CSV. Dữ liệu được sử dụng trong phiên làm việc hiện tại.")

    uploaded = st.file_uploader(
        "Chọn tệp CSV",
        type=["csv"],
        help="Nên sử dụng tệp CSV có hàng đầu tiên là tên các thuộc tính.",
        key="csv_uploader",
    )

    if uploaded is not None:
        st.session_state.uploaded_file = uploaded
        st.success(f"Đã nhận tệp: {uploaded.name}")
        df = load_uploaded_data()

    if df is not None:
        st.divider()
        st.subheader("Thông tin bộ dữ liệu")
        c1, c2, c3 = st.columns(3)
        with c1: metric_card("Số dòng", f"{df.shape[0]:,}")
        with c2: metric_card("Số cột", f"{df.shape[1]:,}")
        with c3: metric_card("Giá trị trùng lặp", f"{int(df.duplicated().sum()):,}")

        tab1, tab2, tab3 = st.tabs(["Dữ liệu", "Kiểu dữ liệu", "Giá trị thiếu"])
        with tab1:
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇ Tải dữ liệu đã nạp",
                data=df.to_csv(index=False).encode("utf-8-sig"),
                file_name="telecom_customer_data.csv",
                mime="text/csv",
            )
        with tab2:
            schema = pd.DataFrame({
                "Thuộc tính": df.columns,
                "Kiểu dữ liệu": [str(x) for x in df.dtypes],
                "Số giá trị khác nhau": [df[col].nunique(dropna=True) for col in df.columns],
            })
            st.dataframe(schema, use_container_width=True, hide_index=True)
        with tab3:
            missing_df = pd.DataFrame({
                "Thuộc tính": df.columns,
                "Số lượng thiếu": df.isna().sum().values,
                "Tỷ lệ thiếu (%)": (df.isna().mean().values * 100).round(2),
            }).sort_values("Tỷ lệ thiếu (%)", ascending=False)
            st.dataframe(missing_df, use_container_width=True, hide_index=True)
    else:
        show_empty_state("Chưa tải dữ liệu", "Sử dụng vùng tải tệp phía trên để nhập bộ dữ liệu khách hàng.")


# =========================================================
# 3. DỰ ĐOÁN KHÁCH HÀNG
# =========================================================
elif page == "Dự đoán khách hàng":
    st.subheader("Dự báo nguy cơ khách hàng rời bỏ")
    st.write("Khu vực giao diện dành cho chức năng dự đoán bằng mô hình CatBoost.")

    mode = st.radio("Phương thức dự đoán", ["Dự đoán từ một khách hàng", "Dự đoán hàng loạt từ CSV"], horizontal=True)

    if mode == "Dự đoán từ một khách hàng":
        st.markdown("#### Thông tin khách hàng")
        st.caption("Các trường bên dưới là ví dụ giao diện. Sẽ được điều chỉnh theo đúng thuộc tính của bộ dữ liệu khi tích hợp mô hình.")
        with st.form("single_prediction_form"):
            a, b, c = st.columns(3)
            with a:
                gender = st.selectbox("Giới tính", ["Female", "Male"])
                senior = st.selectbox("Khách hàng cao tuổi", ["No", "Yes"])
                partner = st.selectbox("Có bạn đời", ["Yes", "No"])
            with b:
                tenure = st.number_input("Thời gian sử dụng (tháng)", min_value=0, max_value=100, value=12)
                phone = st.selectbox("Dịch vụ điện thoại", ["Yes", "No"])
                internet = st.selectbox("Dịch vụ Internet", ["DSL", "Fiber optic", "No"])
            with c:
                contract = st.selectbox("Loại hợp đồng", ["Month-to-month", "One year", "Two year"])
                payment = st.selectbox("Phương thức thanh toán", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])
                monthly = st.number_input("Cước phí hàng tháng", min_value=0.0, value=70.0, step=1.0)
            submitted = st.form_submit_button("Phân tích và dự đoán", type="primary", use_container_width=True)

        if submitted:
            st.warning("Chưa có mô hình CatBoost được nạp. Biểu mẫu đã sẵn sàng về giao diện; kết quả dự đoán sẽ xuất hiện sau khi tích hợp mô hình.")
    else:
        st.markdown("#### Dự đoán hàng loạt")
        st.write("Tải lên tệp CSV chứa nhiều bản ghi khách hàng để thực hiện dự đoán đồng thời.")
        batch_file = st.file_uploader("Chọn tệp CSV cần dự đoán", type=["csv"], key="batch_csv")
        if batch_file is not None:
            try:
                batch_df = pd.read_csv(batch_file)
                st.success(f"Đã tải {len(batch_df):,} bản ghi.")
                st.dataframe(batch_df.head(10), use_container_width=True, hide_index=True)
                st.warning("Chức năng dự đoán hàng loạt sẽ được kích hoạt sau khi tích hợp mô hình CatBoost.")
            except Exception as exc:
                st.error(f"Không thể đọc tệp: {exc}")

    st.divider()
    st.subheader("Kết quả dự đoán")
    c1, c2, c3 = st.columns(3)
    with c1: metric_card("Kết quả", "—", "Chưa thực hiện dự đoán")
    with c2: metric_card("Xác suất rời bỏ", "—", "Chưa có đầu ra mô hình")
    with c3: metric_card("Mức độ rủi ro", "—", "Chưa xác định")

    st.info("Lưu ý: Giao diện chưa đưa ra dự đoán thực tế và không sử dụng dữ liệu giả để hiển thị kết quả.")


# =========================================================
# 4. PHÂN TÍCH DỮ LIỆU
# =========================================================
elif page == "Phân tích dữ liệu":
    st.subheader("Khám phá và trực quan hóa dữ liệu")
    if df is None:
        show_empty_state()
    else:
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        categorical_cols = df.select_dtypes(exclude=np.number).columns.tolist()

        chart_type = st.selectbox(
            "Loại biểu đồ",
            ["Phân bố thuộc tính số", "Tần suất thuộc tính phân loại", "Biểu đồ phân tán", "Ma trận tương quan"],
        )

        if chart_type == "Phân bố thuộc tính số":
            if not numeric_cols:
                st.warning("Không tìm thấy thuộc tính dạng số.")
            else:
                col = st.selectbox("Chọn thuộc tính", numeric_cols)
                fig = px.histogram(df, x=col, marginal="box", title=f"Phân bố của {col}")
                st.plotly_chart(fig, use_container_width=True)

        elif chart_type == "Tần suất thuộc tính phân loại":
            if not categorical_cols:
                st.warning("Không tìm thấy thuộc tính dạng phân loại.")
            else:
                col = st.selectbox("Chọn thuộc tính", categorical_cols)
                top_n = st.slider("Số nhóm hiển thị tối đa", 5, 30, 15)
                counts = df[col].fillna("Missing").astype(str).value_counts().head(top_n).reset_index()
                counts.columns = [col, "Số lượng"]
                fig = px.bar(counts, x=col, y="Số lượng", title=f"Tần suất của {col}")
                st.plotly_chart(fig, use_container_width=True)

        elif chart_type == "Biểu đồ phân tán":
            if len(numeric_cols) < 2:
                st.warning("Cần ít nhất hai thuộc tính dạng số.")
            else:
                x_col = st.selectbox("Trục X", numeric_cols, index=0)
                y_col = st.selectbox("Trục Y", numeric_cols, index=1)
                color_col = st.selectbox("Tô màu theo (không bắt buộc)", ["Không sử dụng"] + categorical_cols)
                fig = px.scatter(
                    df, x=x_col, y=y_col,
                    color=None if color_col == "Không sử dụng" else color_col,
                    title=f"{y_col} theo {x_col}",
                )
                st.plotly_chart(fig, use_container_width=True)

        else:
            if len(numeric_cols) < 2:
                st.warning("Cần ít nhất hai thuộc tính dạng số để tính tương quan.")
            else:
                corr = df[numeric_cols].corr(numeric_only=True)
                fig = px.imshow(corr, text_auto=".2f", aspect="auto", title="Ma trận tương quan")
                st.plotly_chart(fig, use_container_width=True)

        with st.expander("Thống kê mô tả"):
            st.dataframe(df.describe(include="all").transpose(), use_container_width=True)


# =========================================================
# 5. GIẢI THÍCH SHAP
# =========================================================
elif page == "Giải thích SHAP":
    st.subheader("Giải thích kết quả mô hình bằng SHAP")
    st.write(
        "SHAP (SHapley Additive exPlanations) được sử dụng để lượng hóa mức độ "
        "đóng góp của từng thuộc tính vào kết quả dự đoán của mô hình."
    )

    tab1, tab2, tab3 = st.tabs(["Tổng quan SHAP", "Giải thích toàn cục", "Giải thích cá nhân"])
    with tab1:
        st.markdown("""
        **Mục tiêu:** làm rõ những thuộc tính có ảnh hưởng đến dự báo khách hàng rời bỏ dịch vụ.

        - **SHAP Summary:** tổng hợp mức độ và chiều tác động của các thuộc tính trên toàn bộ tập dữ liệu.
        - **SHAP Bar:** xếp hạng thuộc tính theo giá trị SHAP trung bình tuyệt đối.
        - **SHAP Waterfall:** giải thích cách các thuộc tính làm thay đổi dự đoán của một khách hàng cụ thể.
        """)
    with tab2:
        st.info("Biểu đồ SHAP toàn cục sẽ được hiển thị tại đây sau khi huấn luyện và nạp mô hình CatBoost.")
        st.markdown("Khu vực dự kiến: SHAP Summary Plot · SHAP Bar Plot · Mức độ ảnh hưởng của thuộc tính.")
    with tab3:
        st.info("Biểu đồ SHAP cá nhân sẽ được hiển thị tại đây sau khi có kết quả dự đoán cho khách hàng.")
        st.markdown("Khu vực dự kiến: SHAP Waterfall Plot · SHAP Force Plot · Diễn giải các yếu tố tác động.")


# =========================================================
# 6. THÔNG TIN MÔ HÌNH
# =========================================================
elif page == "Thông tin mô hình":
    st.subheader("Thông tin mô hình CatBoost")
    st.write("Trang tổng hợp cấu hình huấn luyện và các chỉ số đánh giá mô hình.")

    c1, c2, c3 = st.columns(3)
    with c1: metric_card("Thuật toán", "CatBoost", "Gradient Boosting trên cây quyết định")
    with c2: metric_card("Loại bài toán", "Phân loại", "Dự báo khách hàng rời bỏ / không rời bỏ")
    with c3: metric_card("Giải thích mô hình", "SHAP", "Phân tích đóng góp của thuộc tính")

    st.markdown("#### Cấu hình huấn luyện")
    config = pd.DataFrame({
        "Tham số": ["iterations", "learning_rate", "depth", "loss_function", "eval_metric"],
        "Giá trị": ["Chưa thiết lập", "Chưa thiết lập", "Chưa thiết lập", "Logloss", "AUC"],
        "Mô tả": [
            "Số vòng boosting",
            "Tốc độ học",
            "Độ sâu cây quyết định",
            "Hàm mất mát cho phân loại nhị phân",
            "Chỉ số đánh giá khả năng phân biệt",
        ],
    })
    st.dataframe(config, use_container_width=True, hide_index=True)

    st.markdown("#### Các chỉ số đánh giá")
    metrics = pd.DataFrame({
        "Chỉ số": ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"],
        "Giá trị": ["—", "—", "—", "—", "—"],
        "Ý nghĩa": [
            "Tỷ lệ dự đoán đúng trên tổng số mẫu",
            "Tỷ lệ dự đoán rời bỏ đúng trong các mẫu được dự đoán rời bỏ",
            "Khả năng phát hiện khách hàng thực sự rời bỏ",
            "Trung bình điều hòa giữa Precision và Recall",
            "Khả năng phân biệt hai lớp của mô hình",
        ],
    })
    st.dataframe(metrics, use_container_width=True, hide_index=True)
    st.caption("Các giá trị sẽ được cập nhật tự động khi tích hợp quy trình huấn luyện và đánh giá CatBoost.")
