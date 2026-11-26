import os
import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score

st.set_page_config(page_title="Customer Churn AI", page_icon="📊", layout="wide")

st.markdown("""
<style>
.stApp { background: #f6f8fc; }
.block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
h1, h2, h3 { color: #17345c; }
.upload-box { background: white; padding: 18px; border-radius: 14px; border: 1px solid #dce5f1; }
div[data-testid="stMetric"] { background: white; border: 1px solid #e2e8f0; padding: 14px; border-radius: 12px; }
</style>
""", unsafe_allow_html=True)

st.title("📊 Customer Churn Prediction & Retention AI")
st.write("Upload customer data, train a machine learning model, and predict which customers may leave.")

# Upload is intentionally the first main-page action, directly under the title.
st.markdown("## 📤 Upload customer CSV file")
st.info("First download the Telco Customer Churn CSV dataset. Then upload it here.")
uploaded = st.file_uploader(
    "Choose CSV file",
    type=["csv"],
    help="Upload the Telco Customer Churn CSV file. The file should contain a column named Churn."
)

if uploaded is not None:
    try:
        raw_df = pd.read_csv(uploaded)
        st.success(f"File uploaded successfully: {uploaded.name}")
    except Exception as e:
        st.error(f"CSV file could not be read: {e}")
        st.stop()
else:
    local_csv = os.path.join("data", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    if os.path.exists(local_csv):
        raw_df = pd.read_csv(local_csv)
        st.success("Dataset found in the data folder.")
    else:
        st.warning("No file uploaded yet. Upload your CSV above to start.")
        st.markdown(
            "[Download the Telco Customer Churn dataset from Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)"
        )
        st.markdown("""
        **After downloading:**
        1. Extract the downloaded ZIP file.
        2. Find `WA_Fn-UseC_-Telco-Customer-Churn.csv`.
        3. Upload that CSV using the box above.
        """)
        st.stop()

if "Churn" not in raw_df.columns:
    st.error("This CSV does not have a 'Churn' column. Please upload the Telco Customer Churn dataset.")
    st.stop()

df = raw_df.drop_duplicates().copy()
if "customerID" in df.columns:
    df.drop(columns=["customerID"], inplace=True)

if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

df["Churn"] = df["Churn"].astype(str).str.strip().str.lower().map(
    {"yes": 1, "no": 0, "1": 1, "0": 0}
)
df.dropna(subset=["Churn"], inplace=True)
df["Churn"] = df["Churn"].astype(int)

st.divider()
st.header("🏠 Customer Overview")
k1, k2, k3 = st.columns(3)
k1.metric("Total Customers", f"{len(df):,}")
k2.metric("Customers Churned", f"{int(df['Churn'].sum()):,}")
k3.metric("Overall Churn Rate", f"{df['Churn'].mean() * 100:.1f}%")

with st.expander("👀 View first 10 rows of your dataset"):
    st.dataframe(df.head(10), use_container_width=True)

X = df.drop(columns=["Churn"])
y = df["Churn"]
constant_cols = [col for col in X.columns if X[col].nunique(dropna=False) <= 1]
X.drop(columns=constant_cols, inplace=True)

if X.empty or y.nunique() < 2:
    st.error("Dataset needs customer details and both Churn values: Yes and No.")
    st.stop()

numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
categorical_cols = [col for col in X.columns if col not in numeric_cols]

numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocess = ColumnTransformer([
    ("numeric", numeric_pipe, numeric_cols),
    ("categorical", categorical_pipe, categorical_cols)
])

model = Pipeline([
    ("preprocess", preprocess),
    ("classifier", RandomForestClassifier(
        n_estimators=150, random_state=42, class_weight="balanced"
    ))
])

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
except Exception as e:
    st.error(f"Model could not be trained. Please check your dataset. Error: {e}")
    st.stop()

st.header("🤖 Machine Learning Model Performance")
p1, p2, p3 = st.columns(3)
p1.metric("Accuracy", f"{accuracy_score(y_test, y_pred) * 100:.1f}%")
p2.metric("Precision", f"{precision_score(y_test, y_pred, zero_division=0) * 100:.1f}%")
p3.metric("Recall", f"{recall_score(y_test, y_pred, zero_division=0) * 100:.1f}%")

st.header("📈 Customer Analytics")
left, right = st.columns(2)
with left:
    counts = df["Churn"].map({0: "Stayed", 1: "Churned"}).value_counts().rename_axis("Status").reset_index(name="Customers")
    fig = px.pie(counts, names="Status", values="Customers", hole=0.45, title="Stayed vs Churned Customers")
    st.plotly_chart(fig, use_container_width=True)
with right:
    if "Contract" in df.columns:
        contract_data = df.groupby(["Contract", "Churn"]).size().reset_index(name="Customers")
        contract_data["Status"] = contract_data["Churn"].map({0: "Stayed", 1: "Churned"})
        fig2 = px.bar(contract_data, x="Contract", y="Customers", color="Status",
                      barmode="group", title="Churn by Contract Type")
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Contract column is not available in this dataset.")

st.header("🔍 Predict Churn for One Customer")
st.write("Enter customer details below. The model will estimate the customer's churn risk.")

with st.form("customer_prediction"):
    values = {}
    cols = st.columns(2)
    for i, col in enumerate(X.columns):
        series = X[col]
        with cols[i % 2]:
            if col in categorical_cols:
                options = sorted(series.dropna().astype(str).unique().tolist())
                values[col] = st.selectbox(col, options if options else ["Unknown"])
            else:
                numeric_values = pd.to_numeric(series, errors="coerce").dropna()
                default = float(numeric_values.median()) if len(numeric_values) else 0.0
                low = float(numeric_values.min()) if len(numeric_values) else 0.0
                high = float(numeric_values.max()) if len(numeric_values) else max(default + 1, 1)
                if low == high:
                    values[col] = st.number_input(col, value=default)
                else:
                    values[col] = st.number_input(col, min_value=low, max_value=high,
                                                  value=min(max(default, low), high))
    predict = st.form_submit_button("🚀 Predict Customer Churn", use_container_width=True)

if predict:
    customer = pd.DataFrame([values], columns=X.columns)
    for col in categorical_cols:
        customer[col] = customer[col].astype(str)
    chance = float(model.predict_proba(customer)[0][1])
    pct = chance * 100

    st.subheader("Prediction Result")
    st.metric("Chance of customer leaving", f"{pct:.1f}%")
    st.progress(chance)

    if pct >= 70:
        st.error("HIGH RISK")
        advice = "Contact the customer soon. Ask about service problems and offer a suitable plan or retention discount."
    elif pct >= 40:
        st.warning("MEDIUM RISK")
        advice = "Check customer satisfaction, explain plan benefits, and offer helpful support before renewal."
    else:
        st.success("LOW RISK")
        advice = "The customer appears less likely to leave. Continue good service and share relevant benefits."

    st.info(f"💡 **Retention recommendation:** {advice}")

st.divider()
st.caption("Educational portfolio project. Predictions are estimates and should not be treated as guaranteed business decisions.")
