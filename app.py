
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from utils.data_loader import load_default_data, load_uploaded_data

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
    st.session_state.data = load_default_data()

if "data_source" not in st.session_state:
    st.session_state.data_source = "Dữ liệu mặc định"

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


# =====================================================
# 7. TRANG DỮ LIỆU
# =====================================================

if page == "Dữ liệu":

    st.subheader("Nguồn dữ liệu")

    data_option = st.radio(
        "Chọn nguồn dữ liệu:",
        ["Dữ liệu mặc định", "Tải lên tệp CSV"],
        horizontal=True
    )

    if data_option == "Dữ liệu mặc định":
        default_df = load_default_data()

        if default_df is not None:
            st.session_state.data = default_df
            st.session_state.data_source = "Dữ liệu mặc định"
            st.success("Đã tải dữ liệu Telco Customer Churn.")
        else:
            st.error("Không tìm thấy file dữ liệu mặc định.")

    else:
        uploaded_file = st.file_uploader(
            "Chọn tệp dữ liệu CSV",
            type=["csv"]
        )

        if uploaded_file is not None:
            try:
                uploaded_df = load_uploaded_data(uploaded_file)
                st.session_state.data = uploaded_df
                st.session_state.data_source = uploaded_file.name
                st.success("Tải dữ liệu thành công.")
            except Exception as e:
                st.error(f"Không thể đọc tệp dữ liệu: {e}")

    # Lấy dữ liệu hiện tại
    df = st.session_state.data

    if df is not None:
        st.caption(
            f"Nguồn dữ liệu hiện tại: {st.session_state.data_source}"
        )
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

    st.subheader("Khám phá và trực quan hóa dữ liệu")

    st.caption(
        "Phân tích đặc điểm khách hàng, phân phối thuộc tính "
        "và mối quan hệ giữa các thuộc tính với tình trạng rời bỏ."
    )

    df = st.session_state.data

    if df is None:

        st.info("Vui lòng tải dữ liệu CSV tại trang Dữ liệu.")

    else:

        # -------------------------------------------------
        # CHUẨN BỊ DỮ LIỆU
        # -------------------------------------------------

        numeric_cols = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_cols = df.select_dtypes(
            exclude=np.number
        ).columns.tolist()

        # Tự động nhận diện cột Churn
        churn_candidates = [
            col for col in df.columns
            if col.lower() == "churn"
        ]

        st.markdown("### Cấu hình phân tích")

        if churn_candidates:

            default_target = churn_candidates[0]

            target_col = st.selectbox(
                "Thuộc tính mục tiêu (Target)",
                df.columns.tolist(),
                index=df.columns.tolist().index(default_target),
                key="eda_target"
            )

        else:

            target_col = st.selectbox(
                "Chọn thuộc tính mục tiêu (Target)",
                ["Không sử dụng"] + df.columns.tolist(),
                key="eda_target"
            )

            if target_col == "Không sử dụng":
                target_col = None

        if target_col is not None:

            st.info(
                f"Đang sử dụng **{target_col}** "
                "làm thuộc tính mục tiêu."
            )

        st.divider()

        # -------------------------------------------------
        # SECTION 1: PHÂN TÍCH BIẾN MỤC TIÊU
        # -------------------------------------------------

        st.header("01. Phân tích biến mục tiêu")

        if target_col is not None:

            target_data = df[target_col].fillna("Missing").astype(str)

            target_counts = (
                target_data.value_counts()
                .rename_axis(target_col)
                .reset_index(name="Số lượng")
            )

            target_counts["Tỷ lệ (%)"] = (
                target_counts["Số lượng"]
                / len(df) * 100
            ).round(2)

            c1, c2 = st.columns(2)

            with c1:

                st.markdown("#### Phân bố khách hàng")

                fig = px.pie(
                    target_counts,
                    names=target_col,
                    values="Số lượng",
                    hole=0.5,
                    title="Tỷ lệ các nhóm khách hàng"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            with c2:

                st.markdown("#### Số lượng khách hàng")

                fig = px.bar(
                    target_counts,
                    x=target_col,
                    y="Số lượng",
                    text="Số lượng",
                    color=target_col,
                    title="Số lượng theo nhóm"
                )

                fig.update_traces(
                    textposition="outside"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.dataframe(
                target_counts,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info("Chưa chọn thuộc tính mục tiêu.")

        st.divider()

        # -------------------------------------------------
        # SECTION 2: PHÂN PHỐI THUỘC TÍNH SỐ
        # -------------------------------------------------

        st.header("02. Phân tích phân phối thuộc tính số")

        if numeric_cols:

            # HISTOGRAM

            st.markdown("#### 2.1 Histogram - Biểu đồ phân phối")

            col1, col2 = st.columns([2, 1])

            with col1:

                hist_col = st.selectbox(
                    "Chọn thuộc tính",
                    numeric_cols,
                    key="hist_col"
                )

            with col2:

                hist_bins = st.slider(
                    "Số khoảng chia (Bins)",
                    min_value=5,
                    max_value=100,
                    value=30,
                    key="hist_bins"
                )

            hist_color = None

            if target_col is not None:

                hist_color = st.checkbox(
                    "Phân biệt theo Churn",
                    value=True,
                    key="hist_color"
                )

            fig = px.histogram(
                df,
                x=hist_col,
                color=target_col if hist_color else None,
                nbins=hist_bins,
                marginal="rug",
                opacity=0.7,
                barmode="overlay",
                title=f"Phân phối của {hist_col}"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.divider()

            # BOXPLOT

            st.markdown("#### 2.2 Boxplot - Biểu đồ hộp")

            box_col = st.selectbox(
                "Chọn thuộc tính số",
                numeric_cols,
                key="box_col"
            )

            box_group = st.checkbox(
                "So sánh theo Churn",
                value=target_col is not None,
                key="box_group"
            )

            fig = px.box(
                df,
                x=target_col if box_group and target_col else None,
                y=box_col,
                color=target_col if box_group and target_col else None,
                points="outliers",
                title=f"Boxplot - {box_col}"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "Boxplot thể hiện trung vị, các tứ phân vị, "
                "độ phân tán và những giá trị ngoại lệ."
            )

            st.divider()

            # VIOLIN PLOT

            st.markdown("#### 2.3 Violin Plot - Biểu đồ violin")

            violin_col = st.selectbox(
                "Chọn thuộc tính số",
                numeric_cols,
                key="violin_col"
            )

            violin_group = st.checkbox(
                "So sánh theo Churn",
                value=target_col is not None,
                key="violin_group"
            )

            fig = px.violin(
                df,
                x=target_col if violin_group and target_col else None,
                y=violin_col,
                color=target_col if violin_group and target_col else None,
                box=True,
                points="outliers",
                title=f"Violin Plot - {violin_col}"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "Violin Plot thể hiện hình dạng phân phối "
                "và mật độ xác suất của thuộc tính."
            )

        else:

            st.warning("Không tìm thấy thuộc tính dạng số.")

        st.divider()

        # -------------------------------------------------
        # SECTION 3: PHÂN TÍCH THUỘC TÍNH THEO CHURN
        # -------------------------------------------------

        st.header("03. Phân tích thuộc tính theo Churn")

        if target_col is not None:

            # BAR CHART

            st.markdown(
                "#### 3.1 Biểu đồ cột - Thuộc tính phân loại theo Churn"
            )

            if categorical_cols:

                available_cat = [
                    col for col in categorical_cols
                    if col != target_col
                ]

                if available_cat:

                    cat_col = st.selectbox(
                        "Chọn thuộc tính phân loại",
                        available_cat,
                        key="cat_churn_col"
                    )

                    bar_mode = st.selectbox(
                        "Kiểu biểu đồ",
                        [
                            "Grouped - Cột nhóm",
                            "Stacked - Cột chồng",
                            "100% Stacked - Tỷ lệ phần trăm"
                        ],
                        key="bar_mode"
                    )

                    # Tổng hợp số lượng
                    plot_data = df.copy()

                    plot_data[cat_col] = (
                        plot_data[cat_col]
                        .fillna("Missing")
                        .astype(str)
                    )

                    plot_data[target_col] = (
                        plot_data[target_col]
                        .fillna("Missing")
                        .astype(str)
                    )

                    counts = (
                        plot_data
                        .groupby(
                            [cat_col, target_col],
                            observed=False
                        )
                        .size()
                        .reset_index(name="Số lượng")
                    )

                    if bar_mode == "Grouped - Cột nhóm":

                        fig = px.bar(
                            counts,
                            x=cat_col,
                            y="Số lượng",
                            color=target_col,
                            barmode="group",
                            title=f"{cat_col} theo {target_col}"
                        )

                    elif bar_mode == "Stacked - Cột chồng":

                        fig = px.bar(
                            counts,
                            x=cat_col,
                            y="Số lượng",
                            color=target_col,
                            barmode="stack",
                            title=f"{cat_col} theo {target_col}"
                        )

                    else:

                        fig = px.bar(
                            counts,
                            x=cat_col,
                            y="Số lượng",
                            color=target_col,
                            barmode="stack",
                            barnorm="percent",
                            title=f"Tỷ lệ {target_col} theo {cat_col}"
                        )

                        fig.update_layout(
                            yaxis_title="Tỷ lệ (%)"
                        )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                else:

                    st.warning(
                        "Không có thuộc tính phân loại phù hợp."
                    )

            else:

                st.warning(
                    "Không tìm thấy thuộc tính phân loại."
                )

            st.divider()

            # NUMERIC BY CHURN

            st.markdown(
                "#### 3.2 So sánh thuộc tính số giữa các nhóm Churn"
            )

            if numeric_cols:

                numeric_churn_col = st.selectbox(
                    "Chọn thuộc tính số",
                    numeric_cols,
                    key="numeric_churn_col"
                )

                compare_type = st.selectbox(
                    "Loại biểu đồ so sánh",
                    [
                        "Boxplot",
                        "Violin Plot"
                    ],
                    key="compare_type"
                )

                if compare_type == "Boxplot":

                    fig = px.box(
                        df,
                        x=target_col,
                        y=numeric_churn_col,
                        color=target_col,
                        points="outliers",
                        title=f"{numeric_churn_col} theo {target_col}"
                    )

                else:

                    fig = px.violin(
                        df,
                        x=target_col,
                        y=numeric_churn_col,
                        color=target_col,
                        box=True,
                        points="outliers",
                        title=f"{numeric_churn_col} theo {target_col}"
                    )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:

                st.warning("Không có thuộc tính số.")

        else:

            st.info(
                "Hãy chọn thuộc tính mục tiêu ở đầu trang "
                "để sử dụng chức năng phân tích theo Churn."
            )

        st.divider()

        # -------------------------------------------------
        # SECTION 4: PHÂN TÍCH TƯƠNG QUAN
        # -------------------------------------------------

        st.header("04. Phân tích mối tương quan")

        if len(numeric_cols) >= 2:

            # SCATTER

            st.markdown("#### 4.1 Scatter Plot - Biểu đồ phân tán")

            c1, c2 = st.columns(2)

            with c1:

                scatter_x = st.selectbox(
                    "Trục X",
                    numeric_cols,
                    index=0,
                    key="scatter_x"
                )

            with c2:

                scatter_y = st.selectbox(
                    "Trục Y",
                    numeric_cols,
                    index=1,
                    key="scatter_y"
                )

            fig = px.scatter(
                df,
                x=scatter_x,
                y=scatter_y,
                color=target_col if target_col else None,
                opacity=0.7,
                title=f"{scatter_y} theo {scatter_x}"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.divider()

            # CORRELATION HEATMAP

            st.markdown(
                "#### 4.2 Correlation Heatmap - Ma trận tương quan"
            )

            corr = df[numeric_cols].corr()

            fig = px.imshow(
                corr,
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Ma trận tương quan Pearson"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.warning(
                "Cần ít nhất hai thuộc tính số để phân tích tương quan."
            )

        st.divider()

        # -------------------------------------------------
        # SECTION 5: THỐNG KÊ MÔ TẢ
        # -------------------------------------------------

        st.header("05. Thống kê mô tả")

        tab1, tab2 = st.tabs([
            "Thuộc tính số",
            "Thuộc tính phân loại"
        ])

        with tab1:

            if numeric_cols:

                st.dataframe(
                    df[numeric_cols].describe().T,
                    use_container_width=True
                )

            else:

                st.info("Không có thuộc tính số.")

        with tab2:

            if categorical_cols:

                cat_stats = pd.DataFrame({
                    "Thuộc tính": categorical_cols,
                    "Số giá trị khác nhau": [
                        df[col].nunique()
                        for col in categorical_cols
                    ],
                    "Giá trị phổ biến nhất": [
                        df[col].mode().iloc[0]
                        if not df[col].mode().empty
                        else None
                        for col in categorical_cols
                    ],
                    "Số giá trị thiếu": [
                        df[col].isnull().sum()
                        for col in categorical_cols
                    ]
                })

                st.dataframe(
                    cat_stats,
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info("Không có thuộc tính phân loại.")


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
