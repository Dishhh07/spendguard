# SpendGuard: Fraud Detection

A machine learning app that flags fraudulent financial transactions.

- Random Forest model on 850,000+ transactions (PaySim dataset), only 0.05% fraud
- Class imbalance handled with class weights and threshold tuning
- Fraud class results: 81% precision, 72% recall, 0.76 F1
- Streamlit app to check a transaction and see its fraud risk score

Key insight: fraud occurs only in TRANSFER and CASH_OUT transactions.

Tech stack: Python, Pandas, Scikit-learn, Streamlit

Run locally:
pip install -r requirements.txt
streamlit run app.py