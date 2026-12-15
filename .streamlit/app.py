import pickle
from pathlib import Path

import pandas as pd
import streamlit as st
from scipy import sparse

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="CreditWise | Loan Approval Prediction System",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------
# HELPER: INDIAN CURRENCY FORMATTER
# ---------------------------------------------------------
def format_inr(amount: float) -> str:
    amount_int = int(round(amount))
    s = str(abs(amount_int))
    if len(s) <= 3:
        formatted = s
    else:
        last_three = s[-3:]
        rest = s[:-3]
        parts = []
        while len(rest) > 2:
            parts.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            parts.append(rest)
        formatted = ",".join(reversed(parts)) + "," + last_three
    prefix = "-₹" if amount_int < 0 else "₹"
    return f"{prefix}{formatted}"


# ---------------------------------------------------------
# LOAD TRAINED MODEL ARTIFACTS
# ---------------------------------------------------------
@st.cache_resource
def load_artifacts():
    artifact_path = Path(__file__).parent / "loan_artifacts.pkl"
    with artifact_path.open("rb") as file:
        return pickle.load(file)


try:
    artifacts = load_artifacts()
    model = artifacts["model"]
    scaler = artifacts["scaler"]
    ohe = artifacts["encoder"]
    education_encoder = artifacts["education_encoder"]
    target_encoder = artifacts["target_encoder"]
    feature_columns = artifacts["feature_columns"]
except Exception as exc:
    st.error("Unable to load loan_artifacts.pkl.")
    st.caption("Please ensure loan_artifacts.pkl is placed in the same folder as app.py.")
    st.exception(exc)
    st.stop()


# ---------------------------------------------------------
# CUSTOM CSS (CORPORATE BANKING LIGHT THEME)
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }

    /* Main Background */
    .stApp, [data-testid="stAppViewContainer"] {
        background-color: #f4f7fb !important;
        color: #1e293b !important;
    }

    [data-testid="stHeader"] {
        background-color: #ffffff !important;
        border-bottom: 1px solid #e2e8f0;
    }

    .block-container {
        max-width: 1120px;
        padding-top: 1.8rem;
        padding-bottom: 3rem;
    }

    /* Top Header Banner */
    .cw-header-card {
        background: #ffffff;
        border: 1px solid #dbe4f0;
        border-left: 5px solid #1769aa;
        border-radius: 10px;
        padding: 1.25rem 1.5rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        margin-bottom: 1.4rem;
    }

    .cw-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #163a63;
        letter-spacing: -0.02em;
        margin: 0;
    }

    .cw-subtitle {
        font-size: 0.88rem;
        color: #475569;
        margin-top: 0.2rem;
    }

    .cw-badge {
        background: #e0f2fe;
        color: #0369a1;
        font-size: 0.76rem;
        font-weight: 700;
        padding: 0.35rem 0.8rem;
        border-radius: 6px;
        letter-spacing: 0.04em;
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        font-weight: 600 !important;
        font-size: 0.94rem !important;
        color: #475569 !important;
        padding: 0.7rem 1.3rem !important;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: #1769aa !important;
        border-bottom-color: #1769aa !important;
    }

    /* Section Headers */
    .cw-section-hdr {
        font-size: 1.05rem;
        font-weight: 700;
        color: #163a63;
        border-bottom: 2px solid #e2e8f0;
        padding-bottom: 0.4rem;
        margin: 0.6rem 0 1rem 0;
    }

    /* Input Fields */
    label p {
        color: #1e293b !important;
        font-weight: 600 !important;
        font-size: 0.84rem !important;
    }

    .stNumberInput input,
    .stTextInput input {
        background-color: #ffffff !important;
        color: #1e293b !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 7px !important;
    }

    .stNumberInput input:focus,
    .stTextInput input:focus {
        border-color: #1769aa !important;
        box-shadow: 0 0 0 2px rgba(23, 105, 170, 0.18) !important;
    }

    /* Strictly Hide All Plus and Minus Stepper Buttons */
    div[data-testid="stNumberInput"] button,
    [data-testid="stNumberInputStepDown"],
    [data-testid="stNumberInputStepUp"],
    .stNumberInput button {
        display: none !important;
        visibility: hidden !important;
        width: 0 !important;
        padding: 0 !important;
    }

    /* Hide browser native spin buttons on number inputs */
    input[type=number]::-webkit-inner-spin-button,
    input[type=number]::-webkit-outer-spin-button {
        -webkit-appearance: none !important;
        margin: 0 !important;
    }
    input[type=number] {
        -moz-appearance: textfield !important;
    }

    /* Select Boxes */
    .stSelectbox div[data-baseweb="select"] > div {
        background-color: #ffffff !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 7px !important;
    }

    .stSelectbox div[data-baseweb="select"] * {
        color: #1e293b !important;
    }

    /* Dropdown Menu */
    [data-baseweb="popover"],
    [data-baseweb="popover"] ul,
    [data-baseweb="menu"] {
        background-color: #ffffff !important;
    }

    [data-baseweb="popover"] * {
        color: #1e293b !important;
    }

    /* Primary Button */
    div.stButton > button[kind="primary"] {
        background-color: #1769aa !important;
        color: #ffffff !important;
        border-radius: 8px !important;
        height: 48px !important;
        width: 100% !important;
        font-weight: 700 !important;
        font-size: 0.96rem !important;
        border: none !important;
        box-shadow: 0 3px 10px rgba(23, 105, 170, 0.25) !important;
    }

    div.stButton > button[kind="primary"]:hover {
        background-color: #125488 !important;
    }

    div.stButton > button[kind="primary"] p {
        color: #ffffff !important;
    }

    /* Review Summary Grid */
    .cw-review-grid {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 0.85rem;
        background: #ffffff;
        border: 1px solid #dbe4f0;
        padding: 1.25rem;
        border-radius: 10px;
        margin-bottom: 1.25rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    }

    .cw-review-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.85rem 1rem;
    }

    .cw-review-label {
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748b;
    }

    .cw-review-val {
        font-size: 0.96rem;
        font-weight: 600;
        color: #163a63;
        margin-top: 0.2rem;
    }

    /* Result Cards */
    .cw-verdict-yes {
        background: #f0fdf4;
        border: 1px solid #86efac;
        border-left: 6px solid #16a34a;
        border-radius: 10px;
        padding: 1.4rem;
        margin-top: 1.2rem;
    }

    .cw-verdict-no {
        background: #fef2f2;
        border: 1px solid #fecaca;
        border-left: 6px solid #dc2626;
        border-radius: 10px;
        padding: 1.4rem;
        margin-top: 1.2rem;
    }

    /* Footer */
    .cw-footer {
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid #cbd5e1;
        text-align: center;
        color: #475569;
        font-size: 0.82rem;
    }

    #MainMenu, footer {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
st.markdown(
    """
    <div class="cw-header-card">
        <div>
            <div class="cw-title">🏦 CreditWise</div>
            <div class="cw-subtitle">Loan Approval Prediction System</div>
        </div>
        <div class="cw-badge">ML UNDERWRITING PORTAL</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 2-PAGE WIZARD: PAGE 1 (DATA ENTRY) | PAGE 2 (REVIEW & RESULT)
# ---------------------------------------------------------
page1, page2 = st.tabs([
    "1. Applicant Data Entry",
    "2. Review & Prediction Result",
])

# =========================================================
# PAGE 1: DATA ENTRY
# =========================================================
with page1:
    col1, col2 = st.columns(2, gap="large")

    # PERSONAL DETAILS
    with col1:
        st.markdown('<div class="cw-section-hdr">Personal Details</div>', unsafe_allow_html=True)

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=25,
            step=1,
            format="%d",
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"],
        )

        marital_status = st.selectbox(
            "Marital Status",
            ["Married", "Single"],
        )

        education = st.selectbox(
            "Education Level",
            education_encoder.classes_.tolist(),
        )

        dependents = st.number_input(
            "Number of Dependents",
            min_value=0,
            max_value=20,
            value=0,
            step=1,
            format="%d",
        )

    # EMPLOYMENT DETAILS
    with col2:
        st.markdown('<div class="cw-section-hdr">Employment Details</div>', unsafe_allow_html=True)

        employment = st.selectbox(
            "Employment Status",
            ["Contract", "Salaried", "Self-employed", "Unemployed"],
        )

        employer = st.selectbox(
            "Employer Category",
            ["Business", "Government", "MNC", "Private", "Unemployed"],
        )

        applicant_income = st.number_input(
            "Applicant Income (₹)",
            min_value=0,
            value=30000,
            step=1000,
            format="%d",
        )

        coapplicant_income = st.number_input(
            "Coapplicant Income (₹)",
            min_value=0,
            value=0,
            step=1000,
            format="%d",
        )

        property_area = st.selectbox(
            "Property Area",
            ["Rural", "Semiurban", "Urban"],
        )

    st.markdown('<div class="cw-section-hdr" style="margin-top:1.4rem;">Financial & Loan Information</div>', unsafe_allow_html=True)

    col3, col4 = st.columns(2, gap="large")

    with col3:
        credit_score = st.number_input(
            "Credit Score",
            min_value=300,
            max_value=900,
            value=700,
            step=1,
            format="%d",
        )

        existing_loans = st.number_input(
            "Existing Loans",
            min_value=0,
            max_value=50,
            value=0,
            step=1,
            format="%d",
        )

        savings = st.number_input(
            "Savings (₹)",
            min_value=0,
            value=50000,
            step=5000,
            format="%d",
        )

        collateral = st.number_input(
            "Collateral Value (₹)",
            min_value=0,
            value=100000,
            step=5000,
            format="%d",
        )

    with col4:
        dti_ratio = st.number_input(
            "DTI Ratio (0 to 1)",
            min_value=0.0,
            max_value=1.0,
            value=0.3,
            step=0.01,
            format="%.2g",
            help="Monthly debt obligations divided by gross monthly income (e.g. 0.3).",
        )

        loan_amount = st.number_input(
            "Loan Amount (₹)",
            min_value=1,
            value=200000,
            step=10000,
            format="%d",
        )

        loan_term = st.number_input(
            "Loan Term (Months)",
            min_value=1,
            value=120,
            step=6,
            format="%d",
        )

        loan_purpose = st.selectbox(
            "Loan Purpose",
            ["Business", "Car", "Education", "Home", "Personal"],
        )

    st.info("Next: Click **2. Review & Prediction Result** at the top to verify your details and run the prediction.")


# =========================================================
# PAGE 2: REVIEW & PREDICTION RESULT
# =========================================================
with page2:
    total_income = applicant_income + coapplicant_income
    coverage_ratio = (collateral / loan_amount * 100) if loan_amount > 0 else 0.0

    st.markdown('<div class="cw-section-hdr">Applicant Information Summary</div>', unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="cw-review-grid">
            <div class="cw-review-card">
                <div class="cw-review-label">Personal Profile</div>
                <div class="cw-review-val">{age} yrs • {gender} • {marital_status} ({dependents} Dependents)</div>
            </div>
            <div class="cw-review-card">
                <div class="cw-review-label">Education & Property</div>
                <div class="cw-review-val">{education} • {property_area} Area</div>
            </div>
            <div class="cw-review-card">
                <div class="cw-review-label">Employment Details</div>
                <div class="cw-review-val">{employment} ({employer})</div>
            </div>
            <div class="cw-review-card">
                <div class="cw-review-label">Combined Monthly Income</div>
                <div class="cw-review-val">{format_inr(total_income)} / month</div>
            </div>
            <div class="cw-review-card">
                <div class="cw-review-label">Credit & Debt Standing</div>
                <div class="cw-review-val">Credit Score: {credit_score} • DTI: {dti_ratio:.2g} • {existing_loans} Active Loans</div>
            </div>
            <div class="cw-review-card">
                <div class="cw-review-label">Savings & Collateral</div>
                <div class="cw-review-val">Savings: {format_inr(savings)} • Collateral: {format_inr(collateral)} ({coverage_ratio:.0f}%)</div>
            </div>
            <div class="cw-review-card" style="grid-column: span 2;">
                <div class="cw-review-label">Requested Loan Facility</div>
                <div class="cw-review-val">{format_inr(loan_amount)} for {loan_term} Months — Purpose: {loan_purpose}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    predict_button = st.button("Predict Loan Approval", type="primary")

    if predict_button:
        if total_income == 0:
            st.warning("Both Applicant Income and Coapplicant Income are ₹0. Please confirm this is intentional.")

        try:
            # CREATE INPUT DATAFRAME
            input_data = pd.DataFrame([{
                "Applicant_Income": float(applicant_income),
                "Coapplicant_Income": float(coapplicant_income),
                "Age": int(age),
                "Dependents": int(dependents),
                "Existing_Loans": int(existing_loans),
                "Credit_Score": int(credit_score),
                "DTI_Ratio": float(dti_ratio),
                "Savings": float(savings),
                "Collateral_Value": float(collateral),
                "Loan_Amount": float(loan_amount),
                "Loan_Term": int(loan_term),
                "Education_Level": education_encoder.transform([education])[0],
                "Loan_Purpose": loan_purpose,
                "Marital_Status": marital_status,
                "Employment_Status": employment,
                "Employer_Category": employer,
                "Property_Area": property_area,
                "Gender": gender,
            }])

            # ONE HOT ENCODING
            categorical_cols = [
                "Loan_Purpose",
                "Marital_Status",
                "Employment_Status",
                "Employer_Category",
                "Property_Area",
                "Gender",
            ]

            encoded = ohe.transform(input_data[categorical_cols])
            if sparse.issparse(encoded):
                encoded = encoded.toarray()

            encoded_df = pd.DataFrame(
                encoded,
                columns=ohe.get_feature_names_out(categorical_cols),
                index=input_data.index,
            )

            input_data = pd.concat(
                [input_data.drop(columns=categorical_cols), encoded_df],
                axis=1,
            )

            # FEATURE ENGINEERING
            input_data["Credit_Score_sq"] = input_data["Credit_Score"] ** 2
            input_data["DTI_Ratio_sq"] = input_data["DTI_Ratio"] ** 2

            # REMOVE ORIGINAL COLUMNS
            input_data.drop(columns=["Credit_Score", "DTI_Ratio"], inplace=True)

            # ARRANGE COLUMNS
            input_data = input_data.reindex(columns=feature_columns, fill_value=0)

            # SCALING
            input_scaled = scaler.transform(input_data)

            # PREDICTION
            prediction = model.predict(input_scaled)
            result = target_encoder.inverse_transform(prediction)[0]

            # MODEL CONFIDENCE
            confidence_text = ""
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(input_scaled)[0]
                pred_idx = list(model.classes_).index(prediction[0])
                confidence_text = f" (Confidence: {probs[pred_idx] * 100:.1f}%)"

            # DISPLAY RESULT
            if result == "Yes":
                st.markdown(
                    f"""
                    <div class="cw-verdict-yes">
                        <div style="font-size:1.35rem;font-weight:700;color:#166534;">
                            ✓ Congratulations! Loan Approved{confidence_text}
                        </div>
                        <div style="font-size:0.95rem;color:#15803d;margin-top:0.35rem;">
                            Your application for <strong>{format_inr(loan_amount)}</strong> ({loan_purpose}) is predicted to be <strong>APPROVED</strong>.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="cw-verdict-no">
                        <div style="font-size:1.35rem;font-weight:700;color:#991b1b;">
                            ✕ Loan Rejected{confidence_text}
                        </div>
                        <div style="font-size:0.95rem;color:#b91c1c;margin-top:0.35rem;">
                            Your application for <strong>{format_inr(loan_amount)}</strong> ({loan_purpose}) is predicted to be <strong>REJECTED</strong>.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.write("")
            st.caption("Prediction generated using the trained Logistic Regression model.")
            st.warning("This is a machine learning prediction, not an actual bank loan approval.")

        except Exception as e:
            st.error(f"Prediction Error: {e}")


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.markdown(
    """
    <div class="cw-footer">
        <strong>CreditWise</strong> &nbsp;|&nbsp; BCA Minor Project &nbsp;|&nbsp; Machine Learning Based Loan Approval Prediction
    </div>
    """,
    unsafe_allow_html=True,
)
