import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Page Configuration
st.set_page_config(
    page_title="Retail Inventory Anomaly Detection",
    page_icon="📦",
    layout="wide"
)

# Dashboard Title
st.title("📦 Retail Inventory Anomaly Detection Dashboard")

st.write(
    "This dashboard identifies unusual inventory patterns "
    "using Isolation Forest and DBSCAN."
)

# Load Dataset
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR,
    "outputs",
    "anomaly_results.csv"
)

if os.path.exists(DATA_PATH):

    df = pd.read_csv(DATA_PATH)

    st.success("Dataset Loaded Successfully!")

    # Dataset Overview
    st.header("1. Inventory Dataset Overview")

    st.write("Dataset Shape:", df.shape)

    st.dataframe(df.head())

    # Anomaly Summary
    st.header("2. Anomaly Detection Summary")

    total_records = len(df)

    anomaly_count = (df["Anomaly_Status"] == "Anomaly").sum()

    normal_count = (df["Anomaly_Status"] == "Normal").sum()

    anomaly_percentage = (
        anomaly_count / total_records * 100
        if total_records > 0 else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", total_records)

    col2.metric("Anomaly Records", anomaly_count)

    col3.metric("Normal Records", normal_count)

    col4.metric("Anomaly Percentage", f"{anomaly_percentage:.2f}%")

    # Anomaly Distribution
    st.header("3. Anomaly Distribution")

    fig, ax = plt.subplots()

    sns.countplot(
        data=df,
        x="Anomaly_Status",
        ax=ax
    )

    ax.set_title("Normal vs Anomaly Records")

    st.pyplot(fig)

    # Inventory Analysis
    st.header("4. Inventory Level Analysis")

    if "Inventory Level" in df.columns:

        fig, ax = plt.subplots()

        sns.histplot(
            data=df,
            x="Inventory Level",
            kde=True,
            ax=ax
        )

        ax.set_title("Inventory Level Distribution")

        st.pyplot(fig)

    # Sales Analysis
    st.header("5. Sales Analysis")

    if "Units Sold" in df.columns:

        fig, ax = plt.subplots()

        sns.histplot(
            data=df,
            x="Units Sold",
            kde=True,
            ax=ax
        )

        ax.set_title("Units Sold Distribution")

        st.pyplot(fig)

    # Anomaly Records
    st.header("6. Identified Inventory Anomalies")

    anomaly_data = df[
        df["Anomaly_Status"] == "Anomaly"
    ]

    st.dataframe(anomaly_data)

    # Model Comparison
    st.header("7. Model Comparison")

    if (
        "Isolation_Forest_Anomaly" in df.columns
        and "DBSCAN_Anomaly" in df.columns
    ):

        comparison = pd.DataFrame({
            "Model": ["Isolation Forest", "DBSCAN"],
            "Anomalies": [
                df["Isolation_Forest_Anomaly"].sum(),
                df["DBSCAN_Anomaly"].sum()
            ]
        })

        st.dataframe(comparison)

        fig, ax = plt.subplots()

        sns.barplot(
            data=comparison,
            x="Model",
            y="Anomalies",
            ax=ax
        )

        ax.set_title("Anomaly Detection Model Comparison")

        st.pyplot(fig)

    # Download Results
    st.header("8. Download Anomaly Results")

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Anomaly Results CSV",
        data=csv,
        file_name="anomaly_results.csv",
        mime="text/csv"
    )

    st.success("Dashboard Loaded Successfully!")

else:

    st.error(
        "anomaly_results.csv not found. "
        "Please run Module 6 first."
    )