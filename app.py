import streamlit as st 
import pandas as pd 
import joblib
model = joblib.load("model.pkl")
columns = joblib.load("columns.pkl")

st.title("SpendGuard: Fraud Detector")
st.write("Enter transaction details to check if it looks fraudulent.")

amount = st.number_input("Amount", min_value=0.0, value=1000.0)
tx_type = st.selectbox("Type", ["CASH_OUT", "TRANSFER", "PAYMENT", "CASH_IN", "DEBIT"])
oldbalanceOrg = st.number_input("Sender balance before", min_value=0.0, value=1000.0)
newbalanceOrig = st.number_input("Sender balance after", min_value=0.0, value=0.0)
oldbalanceDest = st.number_input("Receiver balance before", min_value=0.0, value=0.0)
newbalanceDest = st.number_input("Receiver balance after", min_value=0.0, value=1000.0)

if st.button("Check"):
    row = {c: 0 for c in  columns}
    row["step"] = 1
    row["amount"] = amount
    row["oldbalanceOrg"] = oldbalanceOrg
    row["newbalanceOrig"] = newbalanceOrig
    row["oldbalanceDest"] = oldbalanceDest
    row["newbalanceDest"] = newbalanceDest

    if "type_" + tx_type in row:
        row["type_" + tx_type] = 1
    X_new = pd.DataFrame([row])[columns]
    prob = model.predict_proba(X_new)[0][1]

    if prob > 0.3:
        st.error(f"Possible fraud detected (risk score: {prob:.0%})")
    else:
        st.success(f"Looks like a ormal transaction (risk score: {prob:.0%})")