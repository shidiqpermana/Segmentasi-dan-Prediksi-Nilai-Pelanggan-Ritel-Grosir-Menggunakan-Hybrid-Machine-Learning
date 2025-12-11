import streamlit as st
import pandas as pd
from ann_model import run_ann
from knn_model import run_knn
from kmeans_model import run_kmeans

st.set_page_config(
    page_title="Wholesale Customers ML Analysis",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Wholesale Customers Data Analysis")
st.markdown("---")

# Sidebar for model selection
st.sidebar.title("Model Selection")
model_choice = st.sidebar.radio(
    "Choose a model to run:",
    ["ANN (Artificial Neural Network)", "KNN (K-Nearest Neighbors)", "K-Means Clustering"]
)

# Load dataset
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("Wholesale customers data.csv")
        return df
    except FileNotFoundError:
        st.error("Dataset 'Wholesale customers data.csv' not found!")
        st.stop()

df = load_data()

# Display dataset info
with st.expander("📋 Dataset Overview", expanded=False):
    st.write(f"**Shape:** {df.shape[0]} rows × {df.shape[1]} columns")
    st.write("**Columns:**", ", ".join(df.columns.tolist()))
    st.dataframe(df.head(10))

st.markdown("---")

# Run selected model
if model_choice == "ANN (Artificial Neural Network)":
    run_ann(df)
elif model_choice == "KNN (K-Nearest Neighbors)":
    run_knn(df)
elif model_choice == "K-Means Clustering":
    run_kmeans(df)

