import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from scipy import stats
from sklearn.preprocessing import MinMaxScaler

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(page_title="Amazon Analytics Dashboard", layout="wide")

# Amazon theme styling
st.markdown("""
<style>
.main {background-color: #F3F3F3;}
h1, h2, h3 {color: #232F3E;}
.stMetric {background-color: white; padding: 10px; border-radius: 10px;}
</style>
""", unsafe_allow_html=True)

st.image("https://upload.wikimedia.org/wikipedia/commons/a/a9/Amazon_logo.svg", width=200)

st.title("📦 Amazon Order Fulfillment & Customer Satisfaction Analytics")

# ---------------------------------------------------
# 1️⃣ GENERATE DETAILED DATASET (1000 rows)
# ---------------------------------------------------

def generate_amazon_data():
    np.random.seed(42)

    categories = ["Electronics", "Fashion", "Home", "Books", "Beauty", "Sports"]
    regions = ["North", "South", "East", "West"]
    shipping_types = ["Standard", "Prime", "Same-Day"]

    dates = pd.date_range("2023-01-01", periods=1000, freq="D")

    df = pd.DataFrame({
        "order_id": range(1, 1001),
        "product_name": ["Product_" + str(i) for i in range(1, 1001)],
        "category": np.random.choice(categories, 1000),
        "region": np.random.choice(regions, 1000),
        "order_date": np.random.choice(dates, 1000),
        "shipping_type": np.random.choice(shipping_types, 1000, p=[0.4, 0.4, 0.2]),
        "price": np.random.uniform(10, 2000, 1000),
        "quantity": np.random.randint(1, 5, 1000),
        "delivery_days": np.random.randint(1, 10, 1000),
        "customer_rating": np.random.uniform(1, 5, 1000),
        "customer_id_code": ["CUST-" + str(np.random.randint(10000,99999)) for _ in range(1000)]
    })

    df["total_revenue"] = df["price"] * df["quantity"]

    return df

uploaded_file = st.file_uploader("Upload Amazon Dataset or use generated")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
else:
    df = generate_amazon_data()

# ---------------------------------------------------
# CLEANING
# ---------------------------------------------------

df.drop_duplicates(inplace=True)
df.dropna(inplace=True)
df["order_date"] = pd.to_datetime(df["order_date"])

# ---------------------------------------------------
# REGEX: Extract Customer ID Number
# ---------------------------------------------------

df["customer_id"] = df["customer_id_code"].apply(lambda x: int(re.findall(r"\d+", x)[0]))

# ---------------------------------------------------
# FEATURE ENGINEERING
# ---------------------------------------------------

df["order_month"] = df["order_date"].dt.month
df["is_fast_delivery"] = np.where(df["delivery_days"] <= 2, "Fast", "Slow")
df["satisfaction_flag"] = np.where(df["customer_rating"] >= 4, "High", "Low")
df["revenue_per_day"] = df["total_revenue"] / df["delivery_days"]

# ---------------------------------------------------
# NORMALIZATION
# ---------------------------------------------------

scaler = MinMaxScaler()
df[["revenue_norm"]] = scaler.fit_transform(df[["total_revenue"]])

# ---------------------------------------------------
# SIDEBAR FILTERS
# ---------------------------------------------------

st.sidebar.header("Filters")

category_filter = st.sidebar.multiselect("Category", df["category"].unique(), default=df["category"].unique())
region_filter = st.sidebar.multiselect("Region", df["region"].unique(), default=df["region"].unique())
shipping_filter = st.sidebar.multiselect("Shipping Type", df["shipping_type"].unique(), default=df["shipping_type"].unique())

df = df[
    (df["category"].isin(category_filter)) &
    (df["region"].isin(region_filter)) &
    (df["shipping_type"].isin(shipping_filter))
]

# ---------------------------------------------------
# TABS
# ---------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs([
    "📘 Introduction",
    "📊 Sales Analytics",
    "🚚 Fulfillment & Operations",
    "😊 Customer Insights"
])

# ---------------------------------------------------
# TAB 1 - INTRODUCTION
# ---------------------------------------------------

with tab1:
    st.header("Executive Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Orders", len(df))
    col2.metric("Total Revenue ($M)", round(df["total_revenue"].sum()/1e6,2))
    col3.metric("Avg Order Value", round(df["total_revenue"].mean(),2))
    col4.metric("Avg Customer Rating", round(df["customer_rating"].mean(),2))

    st.markdown("""
    ### Strategic Focus
    - Improve delivery efficiency
    - Increase high rating orders
    - Optimize shipping mix
    - Maximize category revenue contribution
    """)

# ---------------------------------------------------
# TAB 2 - SALES ANALYTICS
# ---------------------------------------------------

with tab2:
    st.subheader("💰 Revenue by Category")

    cat_rev = df.groupby("category")["total_revenue"].sum().sort_values(ascending=False)
    fig1, ax1 = plt.subplots()
    cat_rev.plot(kind="bar", ax=ax1, color="#FF9900")
    st.pyplot(fig1)

    st.subheader("📅 Monthly Revenue Trend")

    month_rev = df.groupby("order_month")["total_revenue"].sum()
    fig2, ax2 = plt.subplots()
    month_rev.plot(ax=ax2, color="darkorange")
    st.pyplot(fig2)

    st.subheader("📦 Quantity vs Revenue Correlation")

    corr = df["quantity"].corr(df["total_revenue"])
    st.write("Correlation:", round(corr,2))

# ---------------------------------------------------
# TAB 3 - FULFILLMENT & OPERATIONS
# ---------------------------------------------------

with tab3:
    st.subheader("🚚 Delivery Speed Impact on Rating")

    fig3, ax3 = plt.subplots()
    sns.boxplot(data=df, x="is_fast_delivery", y="customer_rating", ax=ax3)
    st.pyplot(fig3)

    st.subheader("🧪 Hypothesis Test: Fast vs Slow Delivery Ratings")

    fast = df[df["is_fast_delivery"]=="Fast"]["customer_rating"]
    slow = df[df["is_fast_delivery"]=="Slow"]["customer_rating"]

    t_stat, p_value = stats.ttest_ind(fast, slow)

    st.write("P-Value:", round(p_value,4))

    if p_value < 0.05:
        st.success("Fast delivery significantly improves ratings.")
    else:
        st.info("No significant rating difference.")

    st.subheader("📊 Shipping Type Distribution")

    ship_dist = df["shipping_type"].value_counts()
    fig4, ax4 = plt.subplots()
    ship_dist.plot(kind="bar", ax=ax4, color="orange")
    st.pyplot(fig4)

# ---------------------------------------------------
# TAB 4 - CUSTOMER INSIGHTS
# ---------------------------------------------------

with tab4:
    st.subheader("⭐ Rating Distribution")

    fig5, ax5 = plt.subplots()
    sns.histplot(df["customer_rating"], bins=10, ax=ax5, color="gold")
    st.pyplot(fig5)

    st.subheader("🌍 Region Satisfaction Comparison")

    region_sat = df.groupby("region")["customer_rating"].mean()
    fig6, ax6 = plt.subplots()
    region_sat.plot(kind="bar", ax=ax6, color="#232F3E")
    st.pyplot(fig6)

    st.subheader("🔥 High Value Customers")

    top_customers = df.sort_values("total_revenue", ascending=False).head(10)
    st.dataframe(top_customers[["customer_id","category","total_revenue","customer_rating"]])
