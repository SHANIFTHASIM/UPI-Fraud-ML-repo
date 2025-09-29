import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE  # For handling imbalance
import joblib

# Load Data Function
def load_data():
    df = pd.read_csv("PS_20174392719_1491204439457_log.csv")
    df['status'] = df['isFraud'].apply(lambda x: 'Fraud' if x == 1 else 'Correct')
    return df

df = load_data()

# Title
st.title("UPI Fraud Detection Dashboard")

# Display Raw Data
if st.checkbox('Show raw data'):
    st.subheader('Raw Dataset')
    st.write(df.head())

# Fraud Count by Type (from Notebook)
st.subheader("Fraudulent Transactions by Type (Table)")
fraud = df.groupby('type')['isFraud'].sum().sort_values(ascending=False)
fraud_df = pd.DataFrame(fraud).reset_index()
fraud_df.columns = ['Transaction Type', 'Fraudulent Transactions']
st.table(fraud_df)

# Visualizations
st.subheader("Number of Fraudulent Transactions by Transaction Type")
fraud_by_type = df.groupby('type')['isFraud'].sum().reset_index()
fig, ax = plt.subplots()
sns.barplot(x='type', y='isFraud', data=fraud_by_type, palette='Blues_d', ax=ax)
ax.set_xlabel('Transaction Type')
ax.set_ylabel('Number of Fraudulent Transactions')
ax.set_title('Fraudulent Transactions by Type')
st.pyplot(fig)

st.subheader("Percentage of Fraudulent Transactions by Transaction Type")
fraud_percentage = df.groupby('type')['isFraud'].mean() * 100
fig2, ax2 = plt.subplots()
sns.barplot(x=fraud_percentage.index, y=fraud_percentage.values, palette='coolwarm', ax=ax2)
ax2.set_xlabel('Transaction Type')
ax2.set_ylabel('Percentage of Fraudulent Transactions (%)')
ax2.set_title('Percentage of Fraudulent Transactions by Type')
st.pyplot(fig2)

st.subheader("Transaction Amount Distribution")
fig3, ax3 = plt.subplots()
sns.histplot(df['amount'], bins=100, kde=True, color='green', ax=ax3)
ax3.set_xscale('log')
ax3.set_xlabel('Transaction Amount (Log Scale)')
ax3.set_ylabel('Frequency')
ax3.set_title('Transaction Amount Distribution')
st.pyplot(fig3)

st.subheader("Fraudulent Transactions Over Time (Step)")
fraud_by_step = df.groupby('step')['isFraud'].sum().reset_index()
fig4, ax4 = plt.subplots()
sns.lineplot(x='step', y='isFraud', data=fraud_by_step, color='red', ax=ax4)
ax4.set_xlabel('Step (Time)')
ax4.set_ylabel('Number of Fraudulent Transactions')
ax4.set_title('Fraudulent Transactions Over Time')
st.pyplot(fig4)

st.subheader("Correlation Heatmap of Features")
numeric_df = df.select_dtypes(include=['float64', 'int64'])
if not numeric_df.empty:
    fig5, ax5 = plt.subplots(figsize=(10,6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', ax=ax5)
    ax5.set_title('Correlation Matrix of Numeric Features')
    st.pyplot(fig5)
else:
    st.write("No numeric columns found for correlation heatmap.")

# Sidebar: Filter by Transaction Type
st.sidebar.subheader("Filter Data by Transaction Type")
transaction_types = df['type'].dropna().unique()
selected_type = st.sidebar.selectbox("Select a Transaction Type", transaction_types)
filtered_df = df[df['type'] == selected_type]

# Display Filtered Data
st.subheader(f"Filtered Data for Transaction Type: {selected_type}")
st.write(filtered_df.head())

# Fraud Distribution for Selected Type
st.subheader(f"Fraud Distribution for {selected_type}")
fraud_dist = filtered_df['isFraud'].value_counts(normalize=True) * 100
fig6, ax6 = plt.subplots()
sns.barplot(x=fraud_dist.index, y=fraud_dist.values, ax=ax6, palette='Set1')
ax6.set_xticklabels(['Non-Fraud', 'Fraud'])
ax6.set_ylabel('Percentage (%)')
ax6.set_title(f'Fraud Distribution for {selected_type}')
st.pyplot(fig6)

# Machine Learning: Train and Predict
st.subheader("Fraud Prediction with Random Forest")

# Preprocess for ML
def preprocess_df(df):
    ml_df = df.drop(['nameOrig', 'nameDest', 'status'], axis=1, errors='ignore')
    le = LabelEncoder()
    ml_df['type'] = le.fit_transform(ml_df['type'])
    return ml_df, le

ml_df, le = preprocess_df(df)
X = ml_df.drop(['isFraud', 'isFlaggedFraud'], axis=1)
y = ml_df['isFraud']

# Train Model with SMOTE (or Load Pre-trained)
try:
    model = joblib.load('fraud_model.pkl')
    le = joblib.load('label_encoder.pkl')
except:
    model = None
    st.warning("Training model with SMOTE... This may take a moment.")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    # Apply SMOTE to handle imbalance
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_res, y_train_res)
    joblib.dump(model, 'fraud_model.pkl')
    joblib.dump(le, 'label_encoder.pkl')
    st.success("Model trained and saved!")
    # Show feature importance
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': model.feature_importances_
    }).sort_values(by='Importance', ascending=False)
    st.subheader("Feature Importance")
    st.write(feature_importance)

# Predict on Filtered Data (Limit to 10,000 Rows)
st.subheader(f"Fraud Predictions for {selected_type} Transactions")
filtered_ml, _ = preprocess_df(filtered_df)
filtered_X = filtered_ml.drop(['isFraud', 'isFlaggedFraud'], axis=1, errors='ignore')
preds = model.predict(filtered_X)
filtered_df['predicted_status'] = ['Fraud' if p == 1 else 'Correct' for p in preds]

# Limit Display
display_df = filtered_df[['step', 'type', 'amount', 'status', 'predicted_status']].head(10000)
st.write(f"Showing up to 10,000 rows (out of {len(filtered_df)} total) to avoid performance issues.")
def color_status(val):
    return 'color: red' if val == 'Fraud' else 'color: green'
st.dataframe(display_df.style.applymap(color_status, subset=['predicted_status']))

# Stats for Filtered Data
fraud_count = filtered_df[filtered_df['predicted_status'] == 'Fraud'].shape[0]
correct_count = filtered_df[filtered_df['predicted_status'] == 'Correct'].shape[0]
st.write(f"Fraud Payments: {fraud_count} ({fraud_count/len(filtered_df)*100:.1f}%)")
st.write(f"Correct Payments: {correct_count} ({correct_count/len(filtered_df)*100:.1f}%)")

# Predict on New Payment
st.subheader("Check a New Payment for Fraud")
with st.form("payment_form"):
    step = st.number_input("Step (Time, e.g., 1)", min_value=1, value=1)
    type_input = st.selectbox("Transaction Type", ['PAYMENT', 'TRANSFER', 'CASH_OUT', 'DEBIT', 'CASH_IN'])
    amount = st.number_input("Amount (e.g., 9839.64)", min_value=0.0, value=1000.0)
    oldbalanceOrg = st.number_input("Sender's Balance Before (e.g., 170136)", min_value=0.0, value=10000.0)
    newbalanceOrig = st.number_input("Sender's Balance After (e.g., 160296.36)", min_value=0.0, value=9000.0)
    oldbalanceDest = st.number_input("Recipient's Balance Before (e.g., 0)", min_value=0.0, value=0.0)
    newbalanceDest = st.number_input("Recipient's Balance After (e.g., 0)", min_value=0.0, value=0.0)
    submitted = st.form_submit_button("Check Payment")

    if submitted:
        input_data = pd.DataFrame({
            'step': [step],
            'type': [le.transform([type_input])[0]],
            'amount': [amount],
            'oldbalanceOrg': [oldbalanceOrg],
            'newbalanceOrig': [newbalanceOrig],
            'oldbalanceDest': [oldbalanceDest],
            'newbalanceDest': [newbalanceDest]
        })
        pred = model.predict(input_data)[0]
        prob = model.predict_proba(input_data)[0][1]
        if pred == 1:
            st.error(f"🚨 FRAUD DETECTED! (Likelihood: {prob:.1%})")
        else:
            st.success(f"✅ CORRECT PAYMENT (Fraud Likelihood: {prob:.1%})")