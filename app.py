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
    page_icon="CW",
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
# PERSISTENT FORM DATA IN SESSION STATE (NEVER WIPED ON PAGE SWITCH)
# ---------------------------------------------------------
if "current_page" not in st.session_state:
    st.session_state.current_page = 1

if "form_data" not in st.session_state:
    st.session_state.form_data = {
        "age": 25,
        "gender": "Male",
        "marital_status": "Married",
        "education": education_encoder.classes_.tolist()[0],
        "dependents": 0,
        "employment": "Salaried",
        "employer": "Private",
        "applicant_income": 30000,
        "coapplicant_income": 0,
        "property_area": "Urban",
        "credit_score": 700,
        "existing_loans": 0,
        "savings": 50000,
        "collateral": 100000,
        "dti_ratio": 0.3,
        "loan_amount": 200000,
        "loan_term": 120,
        "loan_purpose": "Home",
    }


def save_and_go_to_page_2():
    st.session_state.form_data = {
        "age": st.session_state.w_age,
        "gender": st.session_state.w_gender,
        "marital_status": st.session_state.w_marital_status,
        "education": st.session_state.w_education,
        "dependents": st.session_state.w_dependents,
        "employment": st.session_state.w_employment,
        "employer": st.session_state.w_employer,
        "applicant_income": st.session_state.w_applicant_income,
        "coapplicant_income": st.session_state.w_coapplicant_income,
        "property_area": st.session_state.w_property_area,
        "credit_score": st.session_state.w_credit_score,
        "existing_loans": st.session_state.w_existing_loans,
        "savings": st.session_state.w_savings,
        "collateral": st.session_state.w_collateral,
        "dti_ratio": st.session_state.w_dti_ratio,
        "loan_amount": st.session_state.w_loan_amount,
        "loan_term": st.session_state.w_loan_term,
        "loan_purpose": st.session_state.w_loan_purpose,
    }
    st.session_state.current_page = 2


def go_to_page_1():
    st.session_state.current_page = 1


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

    /* Step Indicator Pills */
    .cw-step-bar {
        display: flex;
        gap: 0.75rem;
        margin-bottom: 1.4rem;
    }

    .cw-step-pill-active {
        flex: 1;
        background: #1769aa;
        color: #ffffff;
        padding: 0.65rem 1rem;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.9rem;
        text-align: center;
    }

    .cw-step-pill-inactive {
        flex: 1;
        background: #ffffff;
        color: #64748b;
        border: 1px solid #cbd5e1;
        padding: 0.65rem 1rem;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.9rem;
        text-align: center;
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

    /* Hide "Press Enter to apply" helper tooltip inside inputs */
    [data-testid="InputInstructions"] {
        display: none !important;
        visibility: hidden !important;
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

    /* Secondary Button (Back) */
    div.stButton > button[kind="secondary"] {
        background-color: #ffffff !important;
        color: #163a63 !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 8px !important;
        height: 48px !important;
        width: 100% !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }

    div.stButton > button[kind="secondary"]:hover {
        background-color: #f1f5f9 !important;
        border-color: #94a3b8 !important;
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
            <div class="cw-title">CreditWise</div>
            <div class="cw-subtitle">Loan Approval Prediction System</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Step Progress Bar
p1_class = "cw-step-pill-active" if st.session_state.current_page == 1 else "cw-step-pill-inactive"
p2_class = "cw-step-pill-active" if st.session_state.current_page == 2 else "cw-step-pill-inactive"
st.markdown(
    f"""
    <div class="cw-step-bar">
        <div class="{p1_class}">Step 1: Applicant Data Entry</div>
        <div class="{p2_class}">Step 2: Review & Prediction Result</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# PAGE 1: DATA ENTRY + NEXT BUTTON
# =========================================================
if st.session_state.current_page == 1:
    fd = st.session_state.form_data
    edu_options = education_encoder.classes_.tolist()
    gender_options = ["Male", "Female"]
    marital_options = ["Married", "Single"]
    emp_options = ["Contract", "Salaried", "Self-employed", "Unemployed"]
    employer_options = ["Business", "Government", "MNC", "Private", "Unemployed"]
    area_options = ["Rural", "Semiurban", "Urban"]
    purpose_options = ["Business", "Car", "Education", "Home", "Personal"]

    col1, col2 = st.columns(2, gap="large")

    # PERSONAL DETAILS
    with col1:
        st.markdown('<div class="cw-section-hdr">Personal Details</div>', unsafe_allow_html=True)

        st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=int(fd["age"]),
            step=1,
            format="%d",
            key="w_age",
        )

        st.selectbox(
            "Gender",
            gender_options,
            index=gender_options.index(fd["gender"]),
            key="w_gender",
        )

        st.selectbox(
            "Marital Status",
            marital_options,
            index=marital_options.index(fd["marital_status"]),
            key="w_marital_status",
        )

        st.selectbox(
            "Education Level",
            edu_options,
            index=edu_options.index(fd["education"]),
            key="w_education",
        )

        st.number_input(
            "Number of Dependents",
            min_value=0,
            max_value=20,
            value=int(fd["dependents"]),
            step=1,
            format="%d",
            key="w_dependents",
        )

    # EMPLOYMENT DETAILS
    with col2:
        st.markdown('<div class="cw-section-hdr">Employment Details</div>', unsafe_allow_html=True)

        st.selectbox(
            "Employment Status",
            emp_options,
            index=emp_options.index(fd["employment"]),
            key="w_employment",
        )

        st.selectbox(
            "Employer Category",
            employer_options,
            index=employer_options.index(fd["employer"]),
            key="w_employer",
        )

        st.number_input(
            "Applicant Income (₹)",
            min_value=0,
            value=int(fd["applicant_income"]),
            step=1000,
            format="%d",
            key="w_applicant_income",
        )

        st.number_input(
            "Coapplicant Income (₹)",
            min_value=0,
            value=int(fd["coapplicant_income"]),
            step=1000,
            format="%d",
            key="w_coapplicant_income",
        )

        st.selectbox(
            "Property Area",
            area_options,
            index=area_options.index(fd["property_area"]),
            key="w_property_area",
        )

    st.markdown('<div class="cw-section-hdr" style="margin-top:1.4rem;">Financial & Loan Information</div>', unsafe_allow_html=True)

    col3, col4 = st.columns(2, gap="large")

    with col3:
        st.number_input(
            "Credit Score",
            min_value=300,
            max_value=900,
            value=int(fd["credit_score"]),
            step=1,
            format="%d",
            key="w_credit_score",
        )

        st.number_input(
            "Existing Loans",
            min_value=0,
            max_value=50,
            value=int(fd["existing_loans"]),
            step=1,
            format="%d",
            key="w_existing_loans",
        )

        st.number_input(
            "Savings (₹)",
            min_value=0,
            value=int(fd["savings"]),
            step=5000,
            format="%d",
            key="w_savings",
        )

        st.number_input(
            "Collateral Value (₹)",
            min_value=0,
            value=int(fd["collateral"]),
            step=5000,
            format="%d",
            key="w_collateral",
        )

    with col4:
        st.number_input(
            "DTI Ratio (0 to 1)",
            min_value=0.0,
            max_value=1.0,
            value=float(fd["dti_ratio"]),
            step=0.01,
            format="%.2g",
            key="w_dti_ratio",
            help="Monthly debt obligations divided by gross monthly income (e.g. 0.3).",
        )

        st.number_input(
            "Loan Amount (₹)",
            min_value=1,
            value=int(fd["loan_amount"]),
            step=10000,
            format="%d",
            key="w_loan_amount",
        )

        st.number_input(
            "Loan Term (Months)",
            min_value=1,
            value=int(fd["loan_term"]),
            step=6,
            format="%d",
            key="w_loan_term",
        )

        st.selectbox(
            "Loan Purpose",
            purpose_options,
            index=purpose_options.index(fd["loan_purpose"]),
            key="w_loan_purpose",
        )

    st.write("")
    st.button(
        "Next: Review & Prediction Result →",
        type="primary",
        on_click=save_and_go_to_page_2,
    )


# =========================================================
# PAGE 2: REVIEW & PREDICTION RESULT
# =========================================================
elif st.session_state.current_page == 2:
    fd = st.session_state.form_data

    age = fd["age"]
    gender = fd["gender"]
    marital_status = fd["marital_status"]
    education = fd["education"]
    dependents = fd["dependents"]
    employment = fd["employment"]
    employer = fd["employer"]
    applicant_income = fd["applicant_income"]
    coapplicant_income = fd["coapplicant_income"]
    property_area = fd["property_area"]
    credit_score = fd["credit_score"]
    existing_loans = fd["existing_loans"]
    savings = fd["savings"]
    collateral = fd["collateral"]
    dti_ratio = fd["dti_ratio"]
    loan_amount = fd["loan_amount"]
    loan_term = fd["loan_term"]
    loan_purpose = fd["loan_purpose"]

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

    nav_left, nav_right = st.columns([1, 2], gap="medium")
    with nav_left:
        st.button(
            "← Back to Edit Details",
            type="secondary",
            on_click=go_to_page_1,
        )
    with nav_right:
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
        <strong>CreditWise</strong> &nbsp;|&nbsp; Machine Learning Based Loan Approval Prediction
    </div>
    """,
    unsafe_allow_html=True,
)
