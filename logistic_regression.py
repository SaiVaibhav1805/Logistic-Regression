import streamlit as st
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load Dataset
data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create Model
model = LogisticRegression(max_iter=5000)

# Train Model
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# Streamlit Title
st.title("Breast Cancer Prediction using Logistic Regression")

st.write("### Model Accuracy")
st.success(f"Accuracy : {accuracy:.2f}")

st.write("## Enter Feature Values")

# User Inputs
mean_radius = st.number_input("Mean Radius", value=14.0)
mean_texture = st.number_input("Mean Texture", value=20.0)
mean_perimeter = st.number_input("Mean Perimeter", value=90.0)
mean_area = st.number_input("Mean Area", value=600.0)

# Create Input DataFrame
input_data = pd.DataFrame({
    'mean radius': [mean_radius],
    'mean texture': [mean_texture],
    'mean perimeter': [mean_perimeter],
    'mean area': [mean_area]
})

# Add Remaining Columns as 0
for col in X.columns:
    if col not in input_data.columns:
        input_data[col] = 0

# Reorder Columns
input_data = input_data[X.columns]

# Prediction
if st.button("Predict"):

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("Result : Benign Cancer")
    else:
        st.error("Result : Malignant Cancer")