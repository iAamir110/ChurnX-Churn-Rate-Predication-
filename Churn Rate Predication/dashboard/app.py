

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


st.set_page_config(
    page_title="ChurnX | Customer Churn Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_data.csv"

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    hex_color = hex_color.lstrip("#")
    r, g, b = tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def train_model(df: pd.DataFrame):
   
    y = df["Churn"].map({"Yes": 1, "No": 0})
    X_raw = df.drop(columns=["Churn"])
    categorical_cols = [c for c in X_raw.columns if c not in NUMERIC_COLS]
    X = pd.get_dummies(X_raw, columns=categorical_cols, drop_first=True)
    for col in NUMERIC_COLS:
        X[col] = X_raw[col].astype(float)

    feature_columns = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    scaler.fit(X_train)

    model = LogisticRegression(max_iter=2000, random_state=42)
    model.fit(scaler.transform(X_train), y_train)

    y_pred = model.predict(scaler.transform(X_test))
    y_proba = model.predict_proba(scaler.transform(X_test))[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }

    importances = np.abs(model.coef_[0])
    importance_df = (
        pd.DataFrame({"feature": feature_columns, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    model_info = {
        "best_model": "Logistic Regression",
        "metrics": metrics,
        "trained_rows": int(len(df)),
    }
    return model, scaler, feature_columns, model_info, importance_df


df = load_data()
model, scaler, feature_columns, model_info, importance_df = train_model(df)

# --------------------------------------------------------------------------
# Theme handling
# --------------------------------------------------------------------------
if "theme" not in st.session_state:
    st.session_state.theme = "Dark"

DARK = {
    "bg": "#0b0e1f",
    "panel": "#131736",
    "panel_alt": "#161a3d",
    "border": "#242952",
    "text": "#f5f6fb",
    "muted": "#9aa0c3",
    "accent1": "#6c5ce7",
    "accent2": "#5f5fff",
    "green": "#2ecc71",
    "red": "#ef5477",
    "blue": "#3f8cff",
    "orange": "#f5a623",
    "plot_bg": "rgba(0,0,0,0)",
    "input_bg": "#1a1e42",
    "hover_bg": "#242952",
}

LIGHT = {
    "bg": "#f4f5fb",
    "panel": "#ffffff",
    "panel_alt": "#f9f9ff",
    "border": "#e3e5f5",
    "text": "#1b1e34",
    "muted": "#666c8f",
    "accent1": "#6c5ce7",
    "accent2": "#4f6df5",
    "green": "#1fa463",
    "red": "#e14361",
    "blue": "#2f6fed",
    "orange": "#e08e0b",
    "plot_bg": "rgba(0,0,0,0)",
    "input_bg": "#ffffff",
    "hover_bg": "#f0f1fb",
}

T = DARK if st.session_state.theme == "Dark" else LIGHT


CUSTOM_CSS = f"""
<style>
/* Blanket rule first: force every piece of text in the app to the theme
   text color with !important. Streamlit's own built-in stylesheet uses
   high-specificity, data-testid based selectors (e.g.
   [data-testid="stMarkdownContainer"] p) that otherwise beat simple
   element selectors like `p` or `div`, which is what was leaving random
   words / whole sections stuck at Streamlit's default black-ish or
   white-ish text regardless of the theme picked here. Universal `*` has
   LOWER specificity than any class/attribute selector, so the more
   specific rules further down (muted captions, white button text,
   red/green result text, etc.) still correctly win over this. */
.stApp, .stApp * {{
    color: {T['text']} !important;
}}
.stApp {{
    background-color: {T['bg']};
}}
section[data-testid="stSidebar"] {{
    background-color: {T['panel']};
    border-right: 1px solid {T['border']};
}}
[data-testid="stMetric"] {{
    background-color: {T['panel']};
    border: 1px solid {T['border']};
    padding: 10px 12px;
    border-radius: 14px;
}}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {{ color: {T['muted']} !important; }}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {{ color: {T['text']} !important; font-size: 20px; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {{ color: {T['muted']} !important; }}
.card {{
    background-color: {T['panel']};
    border: 1px solid {T['border']};
    border-radius: 16px;
    padding: 16px 18px;
    margin-bottom: 14px;
}}
.card h4 {{
    margin-top: 0;
    margin-bottom: 10px;
    font-size: 15px;
}}
.kpi-title, .kpi-title * {{ color: {T['muted']} !important; font-size: 13px; margin-bottom: 2px;}}
.kpi-value {{ font-size: 24px; font-weight: 700; }}
.kpi-sub, .kpi-sub * {{ font-size: 12px; color: {T['muted']} !important; }}
.result-yes, .result-yes * {{ color: {T['red']} !important; font-weight: 800; font-size: 24px; }}
.result-no, .result-no * {{ color: {T['green']} !important; font-weight: 800; font-size: 24px; }}
.stButton>button, .stButton>button *,
[data-testid="stFormSubmitButton"] button, [data-testid="stFormSubmitButton"] button * {{
    background: linear-gradient(90deg, {T['accent1']}, {T['accent2']});
    color: #ffffff !important;
    border: none;
    border-radius: 8px;
    padding: 6px 14px;
    font-size: 13px;
    font-weight: 600;
    width: 100%;
    min-height: 34px;
}}
.badge-tip, .badge-tip * {{
    background-color: rgba(108,92,231,0.12);
    border: 1px solid {T['accent1']};
    border-radius: 12px;
    padding: 10px 12px;
    font-size: 13px;
    color: {T['text']} !important;
}}
hr {{ border-color: {T['border']}; }}

/* ---------------- Compact widgets ---------------- */
.stSelectbox label, .stNumberInput label, .stTextInput label, .stRadio label,
div[data-testid="stWidgetLabel"], div[data-testid="stWidgetLabel"] * {{
    font-size: 12.5px !important;
    margin-bottom: 2px !important;
    color: {T['muted']} !important;
}}
div[data-testid="stVerticalBlock"] > div {{ gap: 0.4rem; }}
.stSelectbox, .stNumberInput, .stTextInput {{ margin-bottom: 2px; }}

/* ---------------- Inputs: text + number (unscoped so it also reaches
   any teleported/portal markup) ---------------- */
[data-baseweb="input"] {{
    background-color: {T['input_bg']} !important;
    border-radius: 8px !important;
    min-height: 34px !important;
}}
[data-baseweb="input"] input {{
    color: {T['text']} !important;
    background-color: transparent !important;
    font-size: 13px !important;
    padding: 6px 8px !important;
    height: 20px !important;
}}
[data-baseweb="base-input"] {{
    background-color: {T['input_bg']} !important;
}}

/* Number input +/- step buttons */
button[data-testid="stNumberInputStepUp"],
button[data-testid="stNumberInputStepDown"] {{
    background-color: {T['input_bg']} !important;
    color: {T['text']} !important;
}}

/* ---------------- Select box (closed state) ---------------- */
[data-baseweb="select"] > div {{
    background-color: {T['input_bg']} !important;
    border-color: {T['border']} !important;
    color: {T['text']} !important;
    min-height: 34px !important;
    font-size: 13px !important;
}}
[data-baseweb="select"] span {{
    color: {T['text']} !important;
    font-size: 13px !important;
}}
[data-baseweb="select"] svg {{ fill: {T['muted']} !important; }}

/* ---------------- Dropdown menu portal (this is the piece that caused
   unreadable text — it lives OUTSIDE .stApp, so it needs its own
   unscoped, explicit background/text colors for both themes) --------- */
div[data-baseweb="popover"] {{
    background-color: transparent !important;
}}
div[data-baseweb="popover"] ul,
div[data-baseweb="popover"] div[role="listbox"] {{
    background-color: {T['panel']} !important;
    border: 1px solid {T['border']} !important;
    border-radius: 8px !important;
}}
div[data-baseweb="popover"] li,
div[data-baseweb="popover"] li[role="option"] {{
    background-color: {T['panel']} !important;
    color: {T['text']} !important;
    font-size: 13px !important;
}}
div[data-baseweb="popover"] li:hover,
div[data-baseweb="popover"] li[aria-selected="true"] {{
    background-color: {T['hover_bg']} !important;
    color: {T['text']} !important;
}}

/* ---------------- Radio buttons (page nav) ---------------- */
.stRadio > div {{ gap: 4px; }}
.stRadio label p {{ font-size: 13px !important; color: {T['text']} !important; }}

/* ---------------- Form submit spacing ---------------- */
div[data-testid="stForm"] {{ border: none; padding: 0; }}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def plotly_theme(fig, height=300):
    fig.update_layout(
        paper_bgcolor=T["plot_bg"],
        plot_bgcolor=T["plot_bg"],
        font_color=T["text"],
        margin=dict(l=10, r=10, t=30, b=10),
        height=height,
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor=T["border"], zerolinecolor=T["border"])
    fig.update_yaxes(gridcolor=T["border"], zerolinecolor=T["border"])
    return fig


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ChurnX")
    st.caption("Customer Churn Prediction")
    st.write("")
    page = st.radio(
        "Navigate",
        ["Overview", "Data Dictionary", "About Project"],
        label_visibility="collapsed",
    )
    st.write("")
    st.session_state.theme = st.selectbox(
        "Theme", ["Dark", "Light"], index=0 if st.session_state.theme == "Dark" else 1
    )
  

# --------------------------------------------------------------------------
# Overview Page
# --------------------------------------------------------------------------
if page == "Overview":
    st.markdown("# Customer Churn **Analytics**")
    st.caption("Understand customer behavior and predict churn with confidence")

    total = len(df)
    churned = int((df["Churn"] == "Yes").sum())
    retained = total - churned
    churn_rate = churned / total * 100
    avg_monthly = df["MonthlyCharges"].mean()
    avg_tenure = df["tenure"].mean()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Customers", f"{total:,}", "100% of total")
    c2.metric("Churned Customers", f"{churned:,}", f"{churn_rate:.2f}% of total")
    c3.metric("Retained Customers", f"{retained:,}", f"{100 - churn_rate:.2f}% of total")
    c4.metric("Avg. Monthly Charges", f"${avg_monthly:.2f}", "Per customer")
    c5.metric("Avg. Tenure", f"{avg_tenure:.1f}", "Months")

    st.write("")
    left, mid, right = st.columns([1, 1, 1.1])

    with left:
        st.markdown('<div class="card"><h4>Churn Distribution</h4>', unsafe_allow_html=True)
        churn_counts = df["Churn"].value_counts()
        fig = go.Figure(
            data=[
                go.Pie(
                    labels=["Not Churned", "Churned"],
                    values=[churn_counts.get("No", 0), churn_counts.get("Yes", 0)],
                    hole=0.65,
                    marker=dict(colors=[T["green"], T["red"]]),
                    textinfo="none",
                )
            ]
        )
        fig.add_annotation(
            text=f"<b>{churn_rate:.2f}%</b><br><span style='font-size:11px'>Churn Rate</span>",
            showarrow=False,
            font=dict(size=20, color=T["text"]),
        )
        st.plotly_chart(plotly_theme(fig, 260), use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    with mid:
        st.markdown('<div class="card"><h4>Churn by Contract Type</h4>', unsafe_allow_html=True)
        contract_churn = (
            df.groupby("Contract")["Churn"].apply(lambda s: (s == "Yes").mean() * 100).reindex(
                ["Month-to-month", "One year", "Two year"]
            )
        )
        fig = px.bar(
            x=contract_churn.index,
            y=contract_churn.values,
            text=[f"{v:.1f}%" for v in contract_churn.values],
            color=contract_churn.index,
            color_discrete_sequence=[T["red"], T["orange"], T["green"]],
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title="Churn Rate (%)")
        st.plotly_chart(plotly_theme(fig, 260), use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="card"><h4>Predict Customer Churn</h4>', unsafe_allow_html=True)
        st.caption("Enter customer details to predict churn probability")

        with st.form("predict_form"):
            fc1, fc2 = st.columns(2)
            gender = fc1.selectbox("Gender", ["Male", "Female"])
            senior = fc2.selectbox("Senior Citizen", ["No", "Yes"])
            partner = fc1.selectbox("Partner", ["No", "Yes"])
            dependents = fc2.selectbox("Dependents", ["No", "Yes"])
            tenure = fc1.number_input("Tenure (Months)", 0, 72, 12)
            phone_service = fc2.selectbox("Phone Service", ["Yes", "No"])
            internet_service = fc1.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            online_security = fc2.selectbox("Online Security", ["No", "Yes", "No internet service"])
            contract = fc1.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            payment_method = fc2.selectbox(
                "Payment Method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            )
            monthly_charges = fc1.number_input("Monthly Charges ($)", 0.0, 200.0, 70.35)
            total_charges = fc2.number_input("Total Charges ($)", 0.0, 10000.0, 843.60)

            submitted = st.form_submit_button("Predict Churn →")

        if submitted:
            input_data = {
                "gender": gender,
                "SeniorCitizen": senior,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": "No",
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": contract,
                "PaperlessBilling": "Yes",
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
            }
            input_df = pd.DataFrame([input_data])
            categorical_cols = [c for c in input_df.columns if c not in NUMERIC_COLS]
            # drop_first=True to match the training-time encoding exactly
            encoded = pd.get_dummies(input_df, columns=categorical_cols, drop_first=True)
            encoded = encoded.reindex(columns=feature_columns, fill_value=0)
            for col in NUMERIC_COLS:
                encoded[col] = input_df[col].astype(float)

            proba = model.predict_proba(scaler.transform(encoded))[0][1]
            st.session_state["last_prediction"] = proba

        st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    left2, mid2 = st.columns([1, 1.2])

    with left2:
        st.markdown('<div class="card"><h4>Churn by Internet Service</h4>', unsafe_allow_html=True)
        net_churn = (
            df.groupby("InternetService")["Churn"].apply(lambda s: (s == "Yes").mean() * 100)
            .sort_values(ascending=True)
        )
        fig = px.bar(
            x=net_churn.values,
            y=net_churn.index,
            orientation="h",
            text=[f"{v:.1f}%" for v in net_churn.values],
            color=net_churn.index,
            color_discrete_map={"Fiber optic": T["red"], "DSL": T["blue"], "No": T["green"]},
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False, xaxis_title="Churn Rate (%)", yaxis_title=None)
        st.plotly_chart(plotly_theme(fig, 260), use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    with mid2:
        # Monthly Charges distribution rendered as a single smooth line
        # (instead of a bar histogram) — counts of customers per charge
        # bucket, plotted as one continuous line with a filled area
        # underneath, like a running score line.
        st.markdown('<div class="card"><h4>Monthly Charges Distribution</h4>', unsafe_allow_html=True)
        counts, bin_edges = np.histogram(df["MonthlyCharges"], bins=30)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=bin_centers,
                y=counts,
                mode="lines",
                line=dict(color=T["accent1"], width=3, shape="spline"),
                fill="tozeroy",
                fillcolor=hex_to_rgba(T["accent1"], 0.18),
                name="Customers",
            )
        )
        fig.update_layout(
            xaxis_title="Monthly Charges ($)",
            yaxis_title="Count",
            showlegend=False,
        )
        st.plotly_chart(plotly_theme(fig, 280), use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    bottom_left, bottom_right = st.columns([1.4, 1])

    with bottom_left:
        st.markdown('<div class="card"><h4>Top 5 Important Features</h4>', unsafe_allow_html=True)
        top5 = importance_df.head(5).sort_values("importance")
        fig = px.bar(
            top5,
            x="importance",
            y="feature",
            orientation="h",
            text=[f"{v:.3f}" for v in top5["importance"]],
            color_discrete_sequence=[T["accent1"]],
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title=None)
        st.plotly_chart(plotly_theme(fig, 240), use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    with bottom_right:
        st.markdown('<div class="card"><h4>Prediction Result</h4>', unsafe_allow_html=True)
        if "last_prediction" in st.session_state:
            proba = st.session_state["last_prediction"]
            label = "Yes" if proba >= 0.5 else "No"
            css_class = "result-yes" if label == "Yes" else "result-no"
            st.markdown(
                f"""
                <p class='kpi-title'>Churn Probability</p>
                <p class='{css_class}'>{label}</p>
                <p class='kpi-sub'>Confidence Score: {proba*100:.2f}%</p>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(max(proba, 0.0), 1.0))
            if label == "Yes":
                st.markdown(
                    "<div class='badge-tip'>💡 This customer is likely to churn. "
                    "Consider offering retention strategies.</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    "<div class='badge-tip'>✅ This customer is likely to stay. "
                    "Continue standard engagement.</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("Fill in the form and click **Predict Churn** to see a result here.")
        st.markdown("</div>", unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Data Dictionary Page
# --------------------------------------------------------------------------
elif page == "Data Dictionary":
    st.markdown("# Data Dictionary")
    st.caption("Description of every column in the Telco Customer Churn dataset")

    dictionary = [
        ("gender", "Categorical", "Customer's gender (Male / Female)"),
        ("SeniorCitizen", "Categorical", "Whether the customer is a senior citizen (Yes / No)"),
        ("Partner", "Categorical", "Whether the customer has a partner"),
        ("Dependents", "Categorical", "Whether the customer has dependents"),
        ("tenure", "Numeric", "Number of months the customer has stayed with the company"),
        ("PhoneService", "Categorical", "Whether the customer has phone service"),
        ("MultipleLines", "Categorical", "Whether the customer has multiple phone lines"),
        ("InternetService", "Categorical", "Type of internet service: DSL, Fiber optic, or No"),
        ("OnlineSecurity", "Categorical", "Whether the customer has online security add-on"),
        ("OnlineBackup", "Categorical", "Whether the customer has online backup add-on"),
        ("DeviceProtection", "Categorical", "Whether the customer has device protection add-on"),
        ("TechSupport", "Categorical", "Whether the customer has tech support add-on"),
        ("StreamingTV", "Categorical", "Whether the customer streams TV"),
        ("StreamingMovies", "Categorical", "Whether the customer streams movies"),
        ("Contract", "Categorical", "Contract term: Month-to-month, One year, Two year"),
        ("PaperlessBilling", "Categorical", "Whether the customer uses paperless billing"),
        ("PaymentMethod", "Categorical", "Customer's payment method"),
        ("MonthlyCharges", "Numeric", "Amount charged to the customer monthly"),
        ("TotalCharges", "Numeric", "Total amount charged over the customer's lifetime"),
        ("Churn", "Target", "Whether the customer churned (Yes / No)"),
    ]
    dict_df = pd.DataFrame(dictionary, columns=["Column", "Type", "Description"])
    st.dataframe(dict_df, use_container_width=True, hide_index=True)


else:
    st.markdown("# About This Project")
    st.markdown(
        f"""
        <div class="card">
        <h4>ChurnX — Customer Churn Prediction</h4>
        <p>This project analyzes the Telco Customer Churn dataset to understand why customers leave
        and to predict churn risk for individual customers.</p>
        <p><b>Best model:</b> {model_info['best_model']}<br>
        <b>Accuracy:</b> {model_info['metrics']['accuracy']*100:.1f}%<br>
        <b>ROC-AUC:</b> {model_info['metrics']['roc_auc']:.3f}<br>
        <b>Training rows (after cleaning):</b> {model_info['trained_rows']:,}</p>
        <p><b>Pipeline:</b> data cleaning → EDA → feature engineering (one-hot encoding + scaling)
        → model comparison (Logistic Regression, Decision Tree, Random Forest) → best model
        selection → Streamlit dashboard.</p>
        <p><b>Tech stack:</b> Python, Pandas, NumPy, Scikit-learn, Plotly, Streamlit.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
 