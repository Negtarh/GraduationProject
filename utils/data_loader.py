import pandas as pd
import streamlit as st
from pathlib import Path

# Đường dẫn đến dữ liệu mặc định
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


@st.cache_data
def load_default_data():
    """Đọc dữ liệu mặc định từ thư mục data."""
    if not DATA_PATH.exists():
        return None

    return pd.read_csv(DATA_PATH)


def load_uploaded_data(uploaded_file):
    """Đọc dữ liệu do người dùng tải lên."""
    if uploaded_file is None:
        return None

    return pd.read_csv(uploaded_file)
