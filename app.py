import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# -------------------------------------------------
# Page Configuration
# -------------------------------------------------

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide"
)

# -------------------------------------------------
# Load Dataset
# -------------------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("dataset/Mall_Customers.csv")
df = pd.read_csv("dataset/Mall_Customers.csv")
df = load_data()

# -------------------------------------------------
# Feature Selection
# -------------------------------------------------

X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# -------------------------------------------------
# Feature Scaling
# -------------------------------------------------

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------------------------------------------------
# Train Model
# -------------------------------------------------

kmeans = KMeans(n_clusters=5, random_state=42)

df["Cluster"] = kmeans.fit_predict(X_scaled)

# -------------------------------------------------
# Sidebar
# -------------------------------------------------

st.sidebar.title("📊 Customer Segmentation")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Dataset",
        "Prediction",
        "About"
    ]
)

# =================================================
# DASHBOARD
# =================================================

if page == "Dashboard":

    st.title("📊 Customer Segmentation Dashboard")

    st.write(
        "Segment customers based on Annual Income and Spending Score using K-Means Clustering."
    )

    # Dashboard Metrics

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Customers", len(df))

    col2.metric("Clusters", 5)

    col3.metric(
        "Average Income",
        round(df["Annual Income (k$)"].mean(), 2)
    )

    st.divider()

    # Scatter Plot

    st.subheader("Customer Segments")

    fig = px.scatter(
        df,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        color=df["Cluster"].astype(str),
        title="Customer Segmentation",
        color_discrete_sequence=px.colors.qualitative.Set2,
        hover_data=["Age", "Gender"]
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Customers per Cluster

    st.subheader("Customers in Each Cluster")

    cluster_count = df["Cluster"].value_counts().sort_index()

    fig2 = px.bar(
        x=cluster_count.index,
        y=cluster_count.values,
        labels={
            "x": "Cluster",
            "y": "Number of Customers"
        },
        title="Cluster Distribution"
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # Pie Chart

    st.subheader("Customer Distribution")

    fig3 = px.pie(
        df,
        names="Cluster",
        title="Percentage of Customers in Each Cluster"
    )

    st.plotly_chart(fig3, use_container_width=True)

# =================================================
# DATASET
# =================================================

elif page == "Dataset":

    st.title("📄 Dataset")

    st.dataframe(df)

    csv = df.to_csv(index=False)

    st.download_button(
        label="⬇ Download Clustered Dataset",
        data=csv,
        file_name="customer_segments.csv",
        mime="text/csv"
    )

# =================================================
# PREDICTION
# =================================================

elif page == "Prediction":

    st.title("🔍 Customer Cluster Prediction")

    st.write(
        "Enter Annual Income and Spending Score to predict the customer segment."
    )

    income = st.number_input(
        "Annual Income (k$)",
        min_value=0,
        max_value=150,
        value=50
    )

    spending = st.number_input(
        "Spending Score (1-100)",
        min_value=0,
        max_value=100,
        value=50
    )

    if st.button("Predict Cluster"):

        sample = scaler.transform([[income, spending]])

        cluster = kmeans.predict(sample)

        st.success(
            f"Predicted Customer Cluster: {cluster[0]}"
        )

        if cluster[0] == 0:
            st.info("Average Income - Average Spending Customer")

        elif cluster[0] == 1:
            st.info("High Income - High Spending Customer")

        elif cluster[0] == 2:
            st.info("Low Income - High Spending Customer")

        elif cluster[0] == 3:
            st.info("High Income - Low Spending Customer")

        else:
            st.info("Low Income - Low Spending Customer")

# =================================================
# ABOUT
# =================================================

else:

    st.title("ℹ About Project")

    st.markdown("""
## Customer Segmentation Using Machine Learning

### Objective

Customer Segmentation is the process of dividing customers into different groups based on their purchasing behavior.

### Algorithm Used

- K-Means Clustering

### Features Used

- Annual Income (k$)
- Spending Score (1-100)

### Technologies

- Python
- Pandas
- Scikit-Learn
- Streamlit
- Plotly

### Applications

- Personalized Marketing
- Customer Targeting
- Business Analytics
- Product Recommendation
- Customer Retention

### Developed By

BE CSE Student Project
""")