import streamlit as st
# import numpy as np
import pandas as pd
import pickle
import tensorflow as tf

# Load model and preprocessors
model = tf.keras.models.load_model('model.h5')

with open('label_encoder_gender.pkl', 'rb') as file:
    label_encoder_gender = pickle.load(file)

with open('onehot_encoder_geo.pkl', 'rb') as file:
    onehot_encoder_geo = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)


st.title("Customer Churn Prediction")

# ---------------- USER INPUTS ----------------
credit_score = st.number_input('Credit Score')
gender = st.selectbox('Gender', label_encoder_gender.classes_)
geography = st.selectbox('Geography', onehot_encoder_geo.categories_[0])
age = st.slider('Age', 18, 95)
tenure = st.slider('Tenure', 0, 10)
balance = st.number_input('Balance')
num_of_products = st.slider('Number of Products', 1, 4)
has_cr_card = st.selectbox('Has Credit Card', [0, 1])
is_active_member = st.selectbox('Is Active Member', [0, 1])
estimated_salary = st.number_input('Estimated Salary')

# ---------------- ENCODING ----------------
gender_encoded = label_encoder_gender.transform([gender])[0]

input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [gender_encoded],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
})

# One-hot encode Geography
geo_encoded = onehot_encoder_geo.transform([[geography]]).toarray()

geo_encoded_df = pd.DataFrame(
    geo_encoded,
    columns=onehot_encoder_geo.get_feature_names_out(['Geography'])
)

# Combine all features
input_data = pd.concat([
    input_data.reset_index(drop=True), geo_encoded_df], axis=1)

# Scale features
input_data_scaled = scaler.transform(input_data)

# ---------------- PREDICTION ----------------
if st.button("Predict Churn"):

    prediction = model.predict(input_data_scaled)
    prediction_prob = prediction[0][0]

    st.write("Churn Probability:", round(prediction_prob, ))

    if prediction_prob > 0.5:
        st.error("Customer is likely to CHURN")
    else:
        st.success("Customer is likely to STAY")
