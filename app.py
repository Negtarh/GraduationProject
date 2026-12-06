
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# =====================================================
# 1. CẤU HÌNH TRANG
# =====================================================

st.set_page_config(
    page_title="Telecom Churn Analytics",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. CSS GIAO DIỆN
# =====================================================

st.markdown("""
<style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2rem;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(128,128,128,0.2);
    }

    .brand {
        font-size: 23px;
        font-weight: 800;
        letter-spacing: 0.5px;
    }

    .brand-sub {
        font-size: 12px;
        color: #999999;
        margin-top: -5px;
    }

    .metric-card {
        border: 1px solid rgba(128,128,128,0.25);
        border-radius: 12px;
        padding: 18px;
        min-height: 115px;
    }

    .metric-label {
        color: #999999;
        font-size: 13px;
    }

    .metric-value {
        font-size: 27px;
        font-weight: 750;
        margin-top: 8px;
    }

    .metric-note {
        color: #999999;
        font-size: 12px;
        margin-top: 4px;
    }

    .section-note {
        color: #999999;
        font-size: 14px;
    }

    div.stButton > button {
        width: 100%;
        text-align: left;
        border: none;
        border-radius: 8px;
        background: transparent;
        padding: 10px 14px;
        font-weight: 500;
    }

    div.stButton > button:hover {
        background-color: rgba(128,128,128,0.12);
        border: none;
    }

    div[data-testid="stDataFrame"] {
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. HÀM HỖ TRỢ
# =====================================================

def metric_card(label, value, note=""):

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def load_data(file):

    if file is None:
        return None

    try:
        file.seek(0)
        return pd.read_csv(file)

    except Exception as e:
        st.error(f"Lỗi đọc dữ liệu: {e}")
        return None


# =====================================================
# 4. SESSION STATE
# =====================================================

if "page" not in st.session_state:
    st.session_state.page = "Dữ liệu"

if "data" not in st.session_state:
    st.session_state.data = None


# =====================================================
# 5. SIDEBAR - MENU ĐIỀU HƯỚNG
# =====================================================

with st.sidebar:

    st.markdown(
        '<div class="brand">📡 TELECOM CHURN</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="brand-sub">CUSTOMER ANALYTICS</div>',
        unsafe_allow_html=True
    )

    st.divider()

    menu_items = {
        "Dữ liệu": "database",
        "Dự đoán khách hàng": "users",
        "Phân tích dữ liệu": "bar-chart",
        "Giải thích SHAP": "brain-circuit"
    }

    for name, icon in menu_items.items():

        if st.button(
            f"{'● ' if st.session_state.page == name else ''}{name}",
            key=f"menu_{name}",
            use_container_width=True
        ):
            st.session_state.page = name
            st.rerun()

    st.divider()

    if st.session_state.data is not None:
        st.success("Đã tải dữ liệu")
    else:
        st.warning("Chưa có dữ liệu")

    st.caption("Telecom Churn Prediction")
    st.caption("Version 1.0.0")


# =====================================================
# 6. HEADER
# =====================================================

page = st.session_state.page

st.title(page)

st.markdown(
    '<div class="section-note">'
    'Hệ thống phân tích và dự báo khách hàng rời bỏ dịch vụ viễn thông.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# 7. TRANG DỮ LIỆU
# =====================================================

if page == "Dữ liệu":

    st.subheader("Quản lý dữ liệu khách hàng")

    uploaded_file = st.file_uploader(
        "Tải lên bộ dữ liệu CSV",
        type=["csv"],
        help="Chọn tệp CSV chứa thông tin khách hàng."
    )

    if uploaded_file is not None:

        df = load_data(uploaded_file)

        if df is not None:
            st.session_state.data = df
            st.success("Tải dữ liệu thành công!")

    df = st.session_state.data

    if df is not None:

        # Thống kê tổng quan

        st.subheader("Tổng quan dữ liệu")

        total_rows = len(df)
        total_cols = len(df.columns)
        missing_values = int(df.isnull().sum().sum())
        duplicate_values = int(df.duplicated().sum())

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            metric_card(
                "Tổng khách hàng",
                f"{total_rows:,}",
                "Tổng số bản ghi"
            )

        with c2:
            metric_card(
                "Số thuộc tính",
                f"{total_cols:,}",
                "Số lượng cột dữ liệu"
            )

        with c3:
            metric_card(
                "Giá trị thiếu",
                f"{missing_values:,}",
                "Tổng giá trị bị thiếu"
            )

        with c4:
            metric_card(
                "Dữ liệu trùng lặp",
                f"{duplicate_values:,}",
                "Số bản ghi trùng"
            )

        st.divider()

        # Tổng quan kiểu dữ liệu

        left, right = st.columns(2)

        with left:

            st.subheader("Cơ cấu kiểu dữ liệu")

            dtype_df = (
                df.dtypes.astype(str)
                .value_counts()
                .reset_index()
            )

            dtype_df.columns = ["Kiểu dữ liệu", "Số lượng"]

            fig = px.pie(
                dtype_df,
                names="Kiểu dữ liệu",
                values="Số lượng",
                hole=0.5
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with right:

            st.subheader("Giá trị thiếu theo thuộc tính")

            missing_df = pd.DataFrame({
                "Thuộc tính": df.columns,
                "Số lượng thiếu": df.isnull().sum().values
            })

            missing_df = missing_df[
                missing_df["Số lượng thiếu"] > 0
            ]

            if not missing_df.empty:

                fig = px.bar(
                    missing_df,
                    x="Thuộc tính",
                    y="Số lượng thiếu"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:
                st.success("Không có giá trị thiếu.")

        st.divider()

        # Chi tiết dữ liệu

        st.subheader("Chi tiết bộ dữ liệu")

        tab1, tab2, tab3 = st.tabs([
            "Dữ liệu",
            "Kiểu dữ liệu",
            "Giá trị thiếu"
        ])

        with tab1:

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "⬇ Tải dữ liệu CSV",
                data=df.to_csv(
                    index=False
                ).encode("utf-8-sig"),
                file_name="telecom_customer_data.csv",
                mime="text/csv"
            )

        with tab2:

            schema = pd.DataFrame({
                "Thuộc tính": df.columns,
                "Kiểu dữ liệu": df.dtypes.astype(str).values,
                "Số giá trị khác nhau": [
                    df[col].nunique()
                    for col in df.columns
                ]
            })

            st.dataframe(
                schema,
                use_container_width=True,
                hide_index=True
            )

        with tab3:

            missing_detail = pd.DataFrame({
                "Thuộc tính": df.columns,
                "Số lượng thiếu": df.isnull().sum().values,
                "Tỷ lệ thiếu (%)": (
                    df.isnull().mean().values * 100
                ).round(2)
            })

            st.dataframe(
                missing_detail,
                use_container_width=True,
                hide_index=True
            )

        # Thống kê mô tả

        with st.expander("Thống kê mô tả"):

            st.dataframe(
                df.describe(include="all").transpose(),
                use_container_width=True
            )

    else:

        st.info(
            "Chưa có dữ liệu. "
            "Hãy tải lên tệp CSV để bắt đầu phân tích."
        )


# =====================================================
# 8. TRANG DỰ ĐOÁN KHÁCH HÀNG
# =====================================================

elif page == "Dự đoán khách hàng":

    st.subheader("Dự báo khách hàng rời bỏ")

    mode = st.radio(
        "Phương thức dự đoán",
        [
            "Dự đoán một khách hàng",
            "Dự đoán hàng loạt"
        ],
        horizontal=True
    )

    if mode == "Dự đoán một khách hàng":

        st.markdown("#### Thông tin khách hàng")

        with st.form("prediction_form"):

            c1, c2, c3 = st.columns(3)

            with c1:

                gender = st.selectbox(
                    "Giới tính",
                    ["Female", "Male"]
                )

                senior = st.selectbox(
                    "Khách hàng cao tuổi",
                    ["No", "Yes"]
                )

                partner = st.selectbox(
                    "Có bạn đời",
                    ["Yes", "No"]
                )

            with c2:

                tenure = st.number_input(
                    "Thời gian sử dụng (tháng)",
                    min_value=0,
                    max_value=100,
                    value=12
                )

                phone = st.selectbox(
                    "Dịch vụ điện thoại",
                    ["Yes", "No"]
                )

                internet = st.selectbox(
                    "Dịch vụ Internet",
                    ["DSL", "Fiber optic", "No"]
                )

            with c3:

                contract = st.selectbox(
                    "Loại hợp đồng",
                    [
                        "Month-to-month",
                        "One year",
                        "Two year"
                    ]
                )

                payment = st.selectbox(
                    "Phương thức thanh toán",
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer",
                        "Credit card"
                    ]
                )

                monthly = st.number_input(
                    "Cước phí hàng tháng",
                    min_value=0.0,
                    value=70.0
                )

            submitted = st.form_submit_button(
                "Phân tích và dự đoán",
                type="primary",
                use_container_width=True
            )

        if submitted:

            st.warning(
                "Chức năng CatBoost chưa được tích hợp."
            )

    else:

        st.subheader("Dự đoán hàng loạt")

        batch_file = st.file_uploader(
            "Tải lên CSV cần dự đoán",
            type=["csv"],
            key="batch_file"
        )

        if batch_file is not None:

            batch_df = pd.read_csv(batch_file)

            st.dataframe(
                batch_df.head(10),
                use_container_width=True
            )

            st.warning(
                "Chức năng dự đoán hàng loạt "
                "sẽ được tích hợp sau."
            )

    st.divider()

    st.subheader("Kết quả dự đoán")

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card("Kết quả", "—", "Chưa dự đoán")

    with c2:
        metric_card("Xác suất rời bỏ", "—", "Chưa có kết quả")

    with c3:
        metric_card("Mức độ rủi ro", "—", "Chưa xác định")


# =====================================================
# 9. TRANG PHÂN TÍCH DỮ LIỆU
# =====================================================

elif page == "Phân tích dữ liệu":

    st.subheader("Khám phá dữ liệu")

    df = st.session_state.data

    if df is None:

        st.info("Vui lòng tải dữ liệu CSV tại trang Dữ liệu.")

    else:

        numeric_cols = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_cols = df.select_dtypes(
            exclude=np.number
        ).columns.tolist()

        chart_type = st.selectbox(
            "Chọn loại biểu đồ",
            [
                "Phân bố thuộc tính số",
                "Tần suất thuộc tính phân loại",
                "Biểu đồ phân tán",
                "Ma trận tương quan"
            ]
        )

        if chart_type == "Phân bố thuộc tính số":

            if numeric_cols:

                col = st.selectbox(
                    "Thuộc tính",
                    numeric_cols
                )

                fig = px.histogram(
                    df,
                    x=col,
                    marginal="box"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:
                st.warning("Không có thuộc tính số.")

        elif chart_type == "Tần suất thuộc tính phân loại":

            if categorical_cols:

                col = st.selectbox(
                    "Thuộc tính",
                    categorical_cols
                )

                counts = (
                    df[col]
                    .fillna("Missing")
                    .astype(str)
                    .value_counts()
                    .reset_index()
                )

                counts.columns = [
                    col,
                    "Số lượng"
                ]

                fig = px.bar(
                    counts.head(20),
                    x=col,
                    y="Số lượng"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:
                st.warning("Không có thuộc tính phân loại.")

        elif chart_type == "Biểu đồ phân tán":

            if len(numeric_cols) >= 2:

                x = st.selectbox(
                    "Trục X",
                    numeric_cols,
                    index=0
                )

                y = st.selectbox(
                    "Trục Y",
                    numeric_cols,
                    index=1
                )

                fig = px.scatter(
                    df,
                    x=x,
                    y=y
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:
                st.warning("Cần ít nhất hai thuộc tính số.")

        elif chart_type == "Ma trận tương quan":

            if len(numeric_cols) >= 2:

                corr = df[numeric_cols].corr()

                fig = px.imshow(
                    corr,
                    text_auto=".2f",
                    aspect="auto"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:
                st.warning("Không đủ thuộc tính số để tính tương quan.")


# =====================================================
# 10. TRANG GIẢI THÍCH SHAP
# =====================================================

elif page == "Giải thích SHAP":

    st.subheader("Giải thích mô hình bằng SHAP")

    st.write("""
    SHAP (SHapley Additive exPlanations) là phương pháp
    giải thích mô hình học máy, giúp lượng hóa mức độ
    đóng góp của từng thuộc tính vào kết quả dự đoán.
    """)

    tab1, tab2, tab3, tab4 = st.tabs([
        "Tổng quan",
        "SHAP Summary",
        "SHAP Waterfall",
        "Thông tin mô hình"
    ])

    with tab1:

        st.markdown("""
        ### Phân tích SHAP

        **SHAP Global:**
        - Xác định thuộc tính quan trọng trên toàn bộ dữ liệu.
        - Đánh giá mức độ ảnh hưởng của từng thuộc tính.

        **SHAP Local:**
        - Giải thích kết quả dự đoán của từng khách hàng.
        - Xác định yếu tố làm tăng hoặc giảm nguy cơ rời bỏ.
        """)

    with tab2:

        st.info(
            "SHAP Summary Plot sẽ được tích hợp sau khi có mô hình CatBoost."
        )

    with tab3:

        st.info(
            "SHAP Waterfall Plot sẽ được tích hợp sau khi có kết quả dự đoán."
        )

    with tab4:

        st.markdown("### Thông tin mô hình CatBoost")

        config = pd.DataFrame({
            "Tham số": [
                "iterations",
                "learning_rate",
                "depth",
                "loss_function",
                "eval_metric"
            ],
            "Giá trị": [
                "Chưa thiết lập",
                "Chưa thiết lập",
                "Chưa thiết lập",
                "Logloss",
                "AUC"
            ]
        })

        st.dataframe(
            config,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### Các chỉ số đánh giá")

        metrics = pd.DataFrame({
            "Chỉ số": [
                "Accuracy",
                "Precision",
                "Recall",
                "F1-score",
                "ROC-AUC"
            ],
            "Giá trị": ["—", "—", "—", "—", "—"]
        })

        st.dataframe(
            metrics,
            use_container_width=True,
            hide_index=True
        )
