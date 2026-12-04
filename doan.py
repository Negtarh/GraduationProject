!pip install catboost shap
!pip install pandas numpy
!pip install scikit-learn
!pip install matplotlib seaborn
!pip install plotly streamlit


import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import os

from catboost import CatBoostClassifier

# ==========================================
# 1. CẤU HÌNH TRANG WEB
# ==========================================

st.set_page_config(
    page_title="Telecom Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Telecom Customer Churn Prediction")
st.caption(
    "Hệ thống phân tích dữ liệu và dự báo "
    "khách hàng rời bỏ dịch vụ viễn thông bằng CatBoost"
)

st.divider()

# ==========================================
# 2. TẢI MÔ HÌNH CATBOOST
# ==========================================

MODEL_PATH = "models/catboost_model.cbm"

@st.cache_resource
def load_model():
    model = CatBoostClassifier()
    model.load_model(MODEL_PATH)
    return model

model = None

if os.path.exists(MODEL_PATH):
    try:
        model = load_model()
        st.sidebar.success("Đã tải mô hình CatBoost")
    except Exception as e:
        st.sidebar.error(f"Lỗi tải mô hình: {e}")
else:
    st.sidebar.warning(
        "Chưa tìm thấy mô hình CatBoost. "
        "Hãy huấn luyện và lưu mô hình trước."
    )

# ==========================================
# 3. THANH ĐIỀU HƯỚNG
# ==========================================

st.sidebar.title("MENU")

menu = st.sidebar.radio(
    "Chọn chức năng",
    [
        "Tổng quan",
        "Import dữ liệu CSV",
        "Dự đoán khách hàng",
        "Trực quan hóa kết quả"
    ]
)

# ==========================================
# 4. IMPORT DỮ LIỆU CSV
# ==========================================

if "data" not in st.session_state:
    st.session_state.data = None

if "results" not in st.session_state:
    st.session_state.results = None

if menu == "Import dữ liệu CSV":

    st.header("📁 Import dữ liệu khách hàng")

    uploaded_file = st.file_uploader(
        "Chọn tệp CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            df = pd.read_csv(uploaded_file)

            st.session_state.data = df
            st.session_state.results = None

            st.success("Tải dữ liệu thành công!")

            # Thống kê cơ bản
            col1, col2, col3 = st.columns(3)

            col1.metric("Số lượng khách hàng", len(df))
            col2.metric("Số thuộc tính", len(df.columns))
            col3.metric(
                "Giá trị thiếu",
                int(df.isnull().sum().sum())
            )

            st.subheader("Xem trước dữ liệu")
            st.dataframe(
                df.head(20),
                use_container_width=True
            )

            st.subheader("Thông tin dữ liệu")

            info_df = pd.DataFrame({
                "Tên thuộc tính": df.columns,
                "Kiểu dữ liệu": [
                    str(dtype) for dtype in df.dtypes
                ],
                "Giá trị thiếu": df.isnull().sum().values,
                "Số giá trị duy nhất": df.nunique().values
            })

            st.dataframe(
                info_df,
                use_container_width=True
            )

        except Exception as e:
            st.error(f"Không thể đọc file CSV: {e}")

# ==========================================
# 5. DỰ ĐOÁN KHÁCH HÀNG
# ==========================================

elif menu == "Dự đoán khách hàng":

    st.header("🔍 Dự đoán khách hàng rời bỏ")

    df = st.session_state.data

    if df is None:
        st.warning("Vui lòng import dữ liệu CSV trước.")

    elif model is None:
        st.error(
            "Chưa có mô hình CatBoost. "
            "Hãy huấn luyện mô hình trên Google Colab "
            "và đặt file .cbm vào thư mục models."
        )

    else:

        # Chọn cột nhãn thực tế nếu file có chứa
        target_options = ["Không có"] + list(df.columns)

        target_col = st.selectbox(
            "Cột nhãn thực tế (nếu dữ liệu có sẵn)",
            target_options
        )

        feature_columns = list(model.feature_names_)

        if not feature_columns:
            st.error(
                "Mô hình không lưu tên thuộc tính. "
                "Cần kiểm tra lại mô hình huấn luyện."
            )
        else:

            # Kiểm tra các thuộc tính đầu vào
            missing_columns = [
                col for col in feature_columns
                if col not in df.columns
            ]

            if missing_columns:

                st.error(
                    "Dữ liệu CSV thiếu các thuộc tính "
                    "mà mô hình yêu cầu:"
                )

                st.write(missing_columns)

            else:

                # Chỉ lấy các thuộc tính được sử dụng khi huấn luyện
                X = df[feature_columns].copy()

                st.info(
                    f"Mô hình sử dụng {len(feature_columns)} "
                    "thuộc tính để dự đoán."
                )

                if st.button(
                    "🚀 Bắt đầu dự đoán",
                    type="primary",
                    use_container_width=True
                ):

                    try:
                        probabilities = model.predict_proba(X)
                        predictions = model.predict(X).ravel()

                        # Xác định cột xác suất của lớp rời bỏ
                        classes = list(model.classes_)

                        if 1 not in classes:
                            st.error(
                                "Không tìm thấy lớp 1 trong mô hình. "
                                "Hãy kiểm tra cách mã hóa nhãn."
                            )
                            st.stop()

                        churn_index = classes.index(1)

                        churn_probability = probabilities[
                            :, churn_index
                        ]

                        results = df.copy()

                        results["Prediction"] = predictions
                        results["Churn_Probability"] = (
                            churn_probability
                        )

                        results["Prediction_Label"] = np.where(
                            predictions == 1,
                            "Churn",
                            "Not Churn"
                        )

                        st.session_state.results = results

                        st.success("Dự đoán hoàn tất!")

                    except Exception as e:
                        st.error(
                            f"Lỗi trong quá trình dự đoán: {e}"
                        )

                # Hiển thị kết quả nếu đã dự đoán
                results = st.session_state.results

                if results is not None:

                    churn_count = int(
                        (results["Prediction"] == 1).sum()
                    )

                    retained_count = len(results) - churn_count

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Tổng khách hàng",
                        len(results)
                    )

                    col2.metric(
                        "Dự báo rời bỏ",
                        churn_count
                    )

                    col3.metric(
                        "Dự báo duy trì",
                        retained_count
                    )

                    st.subheader("Kết quả dự đoán")

                    st.dataframe(
                        results,
                        use_container_width=True
                    )

                    csv = results.to_csv(
                        index=False
                    ).encode("utf-8-sig")

                    st.download_button(
                        "📥 Tải kết quả dự đoán CSV",
                        data=csv,
                        file_name="churn_predictions.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

# ==========================================
# 6. TRỰC QUAN HÓA KẾT QUẢ
# ==========================================

elif menu == "Trực quan hóa kết quả":

    st.header("📈 Trực quan hóa dữ liệu")

    df = st.session_state.data
    results = st.session_state.results

    if df is None:
        st.warning("Vui lòng import dữ liệu CSV trước.")

    else:

        # Biểu đồ phân bố nhãn thực tế
        if "Churn" in df.columns:

            st.subheader("Tỷ lệ khách hàng rời bỏ thực tế")

            churn_counts = (
                df["Churn"]
                .astype(str)
                .value_counts()
                .reset_index()
            )

            churn_counts.columns = [
                "Trạng thái",
                "Số lượng"
            ]

            fig = px.pie(
                churn_counts,
                names="Trạng thái",
                values="Số lượng",
                hole=0.4,
                title="Customer Churn Distribution"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # Biểu đồ kết quả dự đoán
        if results is not None:

            st.divider()

            st.subheader("Phân bố kết quả dự đoán")

            prediction_counts = (
                results["Prediction_Label"]
                .value_counts()
                .reset_index()
            )

            prediction_counts.columns = [
                "Trạng thái",
                "Số lượng"
            ]

            fig = px.bar(
                prediction_counts,
                x="Trạng thái",
                y="Số lượng",
                color="Trạng thái",
                title="Predicted Customer Churn",
                text="Số lượng"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader("Phân bố xác suất rời bỏ")

            fig = px.histogram(
                results,
                x="Churn_Probability",
                nbins=20,
                title="Churn Probability Distribution",
                labels={
                    "Churn_Probability": "Churn Probability"
                }
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader("Phân nhóm khách hàng theo xác suất")

            # Ngưỡng phân nhóm chỉ mang tính minh họa
            results["Risk_Level"] = pd.cut(
                results["Churn_Probability"],
                bins=[-0.001, 0.3, 0.7, 1.0],
                labels=[
                    "Low Risk",
                    "Medium Risk",
                    "High Risk"
                ]
            )

            risk_counts = (
                results["Risk_Level"]
                .value_counts()
                .reindex(
                    ["Low Risk", "Medium Risk", "High Risk"],
                    fill_value=0
                )
                .reset_index()
            )

            risk_counts.columns = [
                "Mức độ rủi ro",
                "Số lượng"
            ]

            fig = px.bar(
                risk_counts,
                x="Mức độ rủi ro",
                y="Số lượng",
                color="Mức độ rủi ro",
                title="Customer Churn Risk Analysis",
                text="Số lượng"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.info(
                "Hãy thực hiện dự đoán để xem các biểu đồ kết quả."
            )

# ==========================================
# 7. TRANG TỔNG QUAN
# ==========================================

elif menu == "Tổng quan":

    st.header("Tổng quan hệ thống")

    st.markdown("""
    Hệ thống ứng dụng thuật toán **CatBoost** để dự báo
    khách hàng có khả năng rời bỏ dịch vụ viễn thông.

    Các chức năng chính:

    - Import dữ liệu khách hàng từ CSV.
    - Phân tích và thống kê dữ liệu.
    - Dự báo khách hàng rời bỏ bằng CatBoost.
    - Trực quan hóa kết quả dự báo.
    - Xuất kết quả dưới dạng CSV.
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.info("**Machine Learning**\n\nCatBoost Classification")

    with col2:
        st.info("**Data Visualization**\n\nPlotly Interactive Charts")

    st.caption(
        "Graduation Project | Telecom Customer Churn Prediction"
    )