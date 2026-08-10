"""
main.py
-------
Diabetes Risk Predictor — Streamlit dashboard

Loads the model you trained and saved on Kaggle (diabetes_model.pkl) and
lets a user enter their own lifestyle/health info to get a live risk
prediction, using the same 0.3 decision threshold you tuned in the notebook.

Run with:
    streamlit run main.py
"""

import io
from datetime import datetime

import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import joblib

# =================================================================
# PAGE CONFIG
# =================================================================
st.set_page_config(page_title="Diabetes Risk Predictor", page_icon="🩺", layout="wide")

# =================================================================
# LOAD THE TRAINED MODEL (from your Kaggle notebook)
# =================================================================
@st.cache_resource
def load_model():
    return joblib.load("diabetes_model.pkl")

model = load_model()

# The exact column order the model was trained on — must match your
# notebook's X = df.drop(columns=["Diabetes_binary"]) exactly.
FEATURE_ORDER = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
    "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]

# Decision threshold from the notebook. Final model uses class_weight="balanced"
# during training, which already compensates for the 86/14 class imbalance —
# so the default 0.5 threshold is used here (no further manual lowering needed).
THRESHOLD = 0.5

AGE_LABELS = {
    1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44", 6: "45-49",
    7: "50-54", 8: "55-59", 9: "60-64", 10: "65-69", 11: "70-74", 12: "75-79", 13: "80+",
}

# =================================================================
# SIDEBAR: PATIENT INPUT
# =================================================================
st.sidebar.title("🩺 Patient Information")


def yes_no(label, key):
    choice = st.sidebar.selectbox(label, ["No", "Yes"], key=key)
    return 1 if choice == "Yes" else 0


with st.sidebar.expander("Health conditions", expanded=True):
    high_bp = yes_no("High Blood Pressure?", "high_bp")
    high_chol = yes_no("High Cholesterol?", "high_chol")
    chol_check = yes_no("Cholesterol checked in last 5 years?", "chol_check")
    stroke = yes_no("Ever had a stroke?", "stroke")
    heart_disease = yes_no("Heart disease or heart attack history?", "heart_disease")
    diff_walk = yes_no("Serious difficulty walking/climbing stairs?", "diff_walk")

with st.sidebar.expander("Lifestyle", expanded=True):
    smoker = yes_no("Smoked at least 100 cigarettes in your life?", "smoker")
    phys_activity = yes_no("Physical activity in last 30 days (not job-related)?", "phys_activity")
    fruits = yes_no("Eat fruit at least once a day?", "fruits")
    veggies = yes_no("Eat vegetables at least once a day?", "veggies")
    hvy_alcohol = yes_no("Heavy alcohol consumption?", "hvy_alcohol")

with st.sidebar.expander("Healthcare access", expanded=True):
    any_healthcare = yes_no("Have any healthcare coverage?", "any_healthcare")
    no_doc_cost = yes_no("Skipped a doctor visit due to cost in last year?", "no_doc_cost")

with st.sidebar.expander("General wellbeing", expanded=True):
    gen_hlth = st.slider("General health (1=Excellent, 5=Poor)", 1, 5, 3, key="gen_hlth")
    ment_hlth = st.slider("Poor mental health days (last 30 days)", 0, 30, 0, key="ment_hlth")
    phys_hlth = st.slider("Poor physical health days (last 30 days)", 0, 30, 0, key="phys_hlth")

with st.sidebar.expander("Demographics", expanded=True):
    sex = st.sidebar.selectbox("Sex", ["Female", "Male"], key="sex")
    sex = 1 if sex == "Male" else 0
    age_bracket = st.sidebar.selectbox(
        "Age group", options=list(AGE_LABELS.keys()),
        format_func=lambda k: AGE_LABELS[k], key="age"
    )
    education = st.sidebar.slider("Education level (1=Never attended, 6=College grad+)", 1, 6, 4, key="education")
    income = st.sidebar.slider("Income level (1=Lowest, 8=Highest)", 1, 8, 4, key="income")
    bmi = st.sidebar.slider("BMI", 12.0, 50.0, 25.0, key="bmi")

predict_btn = st.sidebar.button("🔍 Predict Diabetes Risk", use_container_width=True)

# =================================================================
# MAIN PANEL
# =================================================================
st.title("Diabetes Risk Predictor")
st.caption(
    "Trained on 253,680 real CDC health survey responses (BRFSS 2015). "
    "Decision threshold tuned to 0.3 to prioritize catching real diabetes "
    "risk over raw accuracy — see the notebook for why."
)

if predict_btn:
    input_data = pd.DataFrame([{
        "HighBP": high_bp, "HighChol": high_chol, "CholCheck": chol_check,
        "BMI": bmi, "Smoker": smoker, "Stroke": stroke,
        "HeartDiseaseorAttack": heart_disease, "PhysActivity": phys_activity,
        "Fruits": fruits, "Veggies": veggies, "HvyAlcoholConsump": hvy_alcohol,
        "AnyHealthcare": any_healthcare, "NoDocbcCost": no_doc_cost,
        "GenHlth": gen_hlth, "MentHlth": ment_hlth, "PhysHlth": phys_hlth,
        "DiffWalk": diff_walk, "Sex": sex, "Age": age_bracket,
        "Education": education, "Income": income,
    }])[FEATURE_ORDER]

    probability = model.predict_proba(input_data)[:, 1][0]
    is_risk = probability >= THRESHOLD

    col1, col2 = st.columns([1, 1])

    with col1:
        if is_risk:
            st.error("### Result: Elevated Diabetes Risk")
        else:
            st.success("### Result: Lower Diabetes Risk")
        st.metric("Model Risk Probability", f"{probability:.1%}")
        st.caption(f"Flagged as risk if probability ≥ {THRESHOLD:.0%} (tuned threshold, not the default 50%)")

        st.write("**Interpretation:**")
        if is_risk:
            st.write(
                "This profile shares characteristics with people who have diabetes "
                "in the training data. This is a screening signal only, not a "
                "diagnosis — please consult a doctor for an actual blood test "
                "(HbA1c or fasting glucose)."
            )
        else:
            st.write(
                "This profile shares more characteristics with people who don't "
                "have diabetes in the training data. This doesn't rule diabetes "
                "out — routine checkups are still worthwhile, especially with "
                "any risk factors present above."
            )

    with col2:
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.barh(["Risk"], [probability], color="#d62728" if is_risk else "#2ca02c")
        ax.axvline(THRESHOLD, color="black", linestyle="--", label="Decision threshold")
        ax.set_xlim(0, 1)
        ax.set_xlabel("Probability")
        ax.legend()
        st.pyplot(fig)

    # Downloadable report
    report = io.StringIO()
    report.write("DIABETES RISK PREDICTION REPORT\n")
    report.write("=" * 40 + "\n")
    report.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
    report.write(f"Risk probability: {probability:.1%}\n")
    report.write(f"Result: {'Elevated Risk' if is_risk else 'Lower Risk'}\n\n")
    report.write("Input data:\n")
    for col in FEATURE_ORDER:
        report.write(f"  {col}: {input_data[col].values[0]}\n")
    report.write("\nNOTE: Screening demo only, not a medical diagnosis.\n")

    st.download_button(
        "⬇️ Download Report (.txt)",
        data=report.getvalue(),
        file_name="diabetes_risk_report.txt",
        mime="text/plain",
    )
else:
    st.info("Fill in the sidebar and click **Predict Diabetes Risk** to see a result.")

st.divider()
st.caption(
    "Built for academic demonstration — Biomedical Engineering + AI/ML project. "
    "Not a substitute for professional medical advice or diagnosis."
)
