# app.py
import streamlit as st
import pickle
import pandas as pd
import numpy as np

# ── Load artifacts ──────────────────────────────────────────────
los_model     = pickle.load(open('los_model.pkl',        'rb'))
billing_model = pickle.load(open('billing_model.pkl',    'rb'))
le            = pickle.load(open('los_encoder.pkl',      'rb'))
# feat_cols     = pickle.load(open('feature_columns.pkl',  'rb'))
# Load both column sets
feat_cols_los     = pickle.load(open('los_feature_columns.pkl', 'rb'))
feat_cols_billing = pickle.load(open('feature_columns.pkl', 'rb'))  # X_train_billing cols

# ── Page config ─────────────────────────────────────────────────
st.set_page_config(page_title="Healthcare Predictor", page_icon="🏥", layout="centered")
st.title("🏥 Patient LOS & Billing Predictor")
st.markdown("Fill in patient details to predict **Length of Stay** and **Billing Amount**.")

# ── Input form ──────────────────────────────────────────────────
with st.form("patient_form"):
    col1, col2 = st.columns(2)

    with col1:
        age            = st.slider("Age", 1, 100, 40)
        gender         = st.selectbox("Gender", ['Male', 'Female'])
        blood_type     = st.selectbox("Blood Type", ['A+','A-','B+','B-','AB+','AB-','O+','O-'])
        condition      = st.selectbox("Medical Condition", ['Cancer','Diabetes','Arthritis','Hypertension','Asthma','Obesity'])
        admission_type = st.selectbox("Admission Type", ['Emergency','Elective','Urgent'])

    with col2:
        medication         = st.selectbox("Medication", ['Aspirin','Ibuprofen','Paracetamol','Penicillin','Lipitor'])
        insurance          = st.selectbox("Insurance Provider", ['Aetna','Blue Cross','Cigna','Medicare','UnitedHealthcare'])
        test_results       = st.selectbox("Test Results", ['Normal','Abnormal','Inconclusive'])
        admission_month    = st.slider("Admission Month", 1, 12, 6)
        admission_quarter  = st.selectbox("Admission Quarter", [1, 2, 3, 4])
        admission_dow      = st.slider("Admission Day of Week (0=Mon)", 0, 6, 2)
        is_weekend         = st.selectbox("Weekend Admission?", [0, 1])

    submitted = st.form_submit_button("🔍 Predict")

# ── Preprocessing ───────────────────────────────────────────────
def preprocess(input_dict,cols):
    # Risk score
    condition_risk = {'Cancer':3,'Diabetes':2,'Arthritis':2,
                      'Hypertension':2,'Asthma':1,'Obesity':1}
    test_risk      = {'Abnormal':2,'Inconclusive':1,'Normal':0}

    input_dict['Risk_Score']  = condition_risk[input_dict['Medical Condition']] + \
                                 test_risk[input_dict['Test Results']]

    # Age group
    age = input_dict['Age']
    if age <= 18:   input_dict['Age_Group'] = 'Child'
    elif age <= 35: input_dict['Age_Group'] = 'Young'
    elif age <= 60: input_dict['Age_Group'] = 'Adult'
    else:           input_dict['Age_Group'] = 'Senior'

    df_input = pd.DataFrame([input_dict])

    # Label encode
    from sklearn.preprocessing import LabelEncoder
    le_enc = LabelEncoder()
    for col in ['Gender', 'Blood Type', 'Age_Group', 'Test Results']:
        df_input[col] = le_enc.fit_transform(df_input[col])

    # One-hot encode
    df_input = pd.get_dummies(df_input, columns=['Medical Condition', 'Admission Type',
                                                   'Medication', 'Insurance Provider'])

    # Align with training columns
    df_input = df_input.reindex(columns=cols, fill_value=0)

    return df_input

# ── Prediction ──────────────────────────────────────────────────
if submitted:
    input_dict = {
        'Age'                : age,
        'Gender'             : gender,
        'Blood Type'         : blood_type,
        'Medical Condition'  : condition,
        'Admission Type'     : admission_type,
        'Medication'         : medication,
        'Insurance Provider' : insurance,
        'Test Results'       : test_results,
        'Admission_Month'    : admission_month,
        'Admission_Quarter'  : admission_quarter,
        'Admission_DayOfWeek': admission_dow,
        'Is_Weekend_Admission': is_weekend
    }

    # Model 1 — LOS (use los feature columns)
    X_input = preprocess(input_dict, feat_cols_los)
    los_pred_enc   = los_model.predict(X_input)
    los_pred_label = le.inverse_transform(los_pred_enc)[0]

    # Model 2 — Billing (add predicted LOS then use billing feature columns)
    input_dict_billing = input_dict.copy()
    X_input_billing = preprocess(input_dict_billing, feat_cols_billing)
    X_input_billing['Predicted_LOS_Cat'] = los_pred_enc[0]
    X_input_billing = X_input_billing.reindex(columns=feat_cols_billing, fill_value=0)

    billing_pred = billing_model.predict(X_input_billing)[0]

    # ── Display results ─────────────────────────────────────────
    st.markdown("---")
    st.subheader("📊 Prediction Results")

    r1, r2 = st.columns(2)
    with r1:
        st.metric("🛏️ Predicted LOS Category", los_pred_label)
    with r2:
        st.metric("💰 Estimated Billing Amount", f"${billing_pred:,.2f}")

    st.info("⚠️ Predictions are based on a synthetic dataset and are for demonstration purposes only.")