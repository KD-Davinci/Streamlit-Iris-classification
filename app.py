import streamlit as st
import numpy as np
import pickle

# Load the model and scaler
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

# Set up the Streamlit app
st.title("Iris Flower Classification")
# Create input fields for the features
sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, max_value=10.0, step=0.1)
sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, max_value=10.0, step=0.1)
petal_length = st.number_input("Petal Length (cm)", min_value=0.0, max_value=10.0, step=0.1)
petal_width = st.number_input("Petal Width (cm)", min_value=0.0, max_value=10.0, step=0.1)  

# Create a button to make the prediction
if st.button("Predict"):
    data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    data_scaled = scaler.transform(data)
    prediction = model.predict(data_scaled)
    if prediction[0] == 0:
        st.write("The predicted class is: Setosa")  
    elif prediction[0] == 1:
        st.write("The predicted class is: Versicolor")
    else:        st.write("The predicted class is: Virginica")  
    