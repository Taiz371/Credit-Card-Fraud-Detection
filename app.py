import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")

st.title(" Credit Card Fraud Detection App")

# =========================
# Load and Train Model
# =========================

@st.cache_resource
def load_model():
    data = pd.read_csv("creditcard.csv")

    # Separate legit and fraud
    legit = data[data.Class == 0]
    fraud = data[data.Class == 1]

    # Undersample legitimate transactions
    legit_sample = legit.sample(n=len(fraud), random_state=2)

    balanced_data = pd.concat([legit_sample, fraud], axis=0)

    X = balanced_data.drop(columns="Class", axis=1)
    y = balanced_data["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=2
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    train_acc = accuracy_score(model.predict(X_train), y_train)
    test_acc = accuracy_score(model.predict(X_test), y_test)

    return model, X.columns, train_acc, test_acc


model, feature_columns, train_acc, test_acc = load_model()

# =========================
# Show Accuracy
# =========================

st.subheader(" Model Performance")
col1, col2 = st.columns(2)

with col1:
    st.metric("Training Accuracy", f"{train_acc * 100:.2f}%")

with col2:
    st.metric("Testing Accuracy", f"{test_acc * 100:.2f}%")

st.divider()

# =========================
# User Input Section
# =========================

st.subheader(" Enter Transaction Details")

input_values = []

col1, col2, col3 = st.columns(3)

for i, col in enumerate(feature_columns):
    if i % 3 == 0:
        with col1:
            val = st.number_input(col, value=0.0)
    elif i % 3 == 1:
        with col2:
            val = st.number_input(col, value=0.0)
    else:
        with col3:
            val = st.number_input(col, value=0.0)

    input_values.append(val)

st.divider()

# =========================
# Prediction
# =========================

if st.button(" Predict Transaction"):
    input_array = np.asarray(input_values).reshape(1, -1)

    prediction = model.predict(input_array)
    probability = model.predict_proba(input_array)

    fraud_prob = probability[0][1] * 100

    if prediction[0] == 0:
        st.success(" The transaction is LEGITIMATE")
    else:
        st.error(" The transaction is FRAUDULENT")

    st.info(f"Fraud Probability: {fraud_prob:.2f}%")