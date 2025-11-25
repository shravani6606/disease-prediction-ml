import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("symptoms_dataset.csv")

# Convert disease labels to numbers
df["disease"] = df["disease"].astype("category")
df["label"] = df["disease"].cat.codes

# List of symptoms (must match CSV)
symptoms = [
    "fever","cough","headache","fatigue","nausea","sore_throat",
    "runny_nose","body_pain","diarrhea","chills","breath_shortness",
    "loss_of_smell","loss_of_taste","skin_rash","red_eyes","vomiting",
    "joint_pain","stomach_pain","chest_pain","dizziness"
]

X = df[symptoms]
y = df["label"]

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# UI
st.title("Advanced Disease Prediction System")
st.write("Select all symptoms you are experiencing:")

# Create checkboxes dynamically
user_input = []
for symptom in symptoms:
    user_input.append(1 if st.checkbox(symptom.replace("_", " ").title()) else 0)

if st.button("Predict Disease"):
    prediction = model.predict([user_input])[0]
    disease_name = df["disease"].cat.categories[prediction]
    st.success(f"🩺 Predicted Disease: **{disease_name}**")
