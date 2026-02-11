import streamlit as st
import pickle
import re
import numpy as np

# Load model
model = pickle.load(open("logistic_model.pkl", "rb"))
vectorizer = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

# DBpedia labels (14 classes)
labels = [
    "Company", "EducationalInstitution", "Artist", "Athlete",
    "OfficeHolder", "MeanOfTransportation", "Building", "NaturalPlace",
    "Village", "Animal", "Plant", "Album",
    "Film", "WrittenWork"
]

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text


# Page Configuration


st.set_page_config(
    page_title="Ardentix AI/ML Internship Project",
    layout="centered"
)


# Custom Professional Styling Yea, bcoz why Not make it look Cool innit


st.markdown("""
<style>
    .main {
        background-color: #0E1117;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    h1 {
        font-size: 34px !important;
        font-weight: 700 !important;
    }
    h2 {
        font-size: 22px !important;
        font-weight: 600 !important;
    }
    .stTextArea textarea {
        font-size: 16px;
        border-radius: 8px;
    }
    .stButton>button {
        border-radius: 8px;
        font-weight: 600;
        padding: 0.5rem 1rem;
    }
</style>
""", unsafe_allow_html=True)


# Header


st.title("Ardentix AI/ML Internship Project")
st.subheader("Multi-Class Text Classification System")

st.write(
    "This application classifies input text into one of fourteen structured DBpedia "
    "categories using TF-IDF feature extraction and Logistic Regression."
)

st.markdown("---")


# Input Section


st.markdown("### Input Text")

user_input = st.text_area(
    "Enter text to classify",
    height=150
)


# Prediction Section or Classification section


if st.button("Run Classification"):
    if user_input.strip() == "":
        st.warning("Input text is required before running classification.")
    else:
        cleaned = clean_text(user_input)
        vector = vectorizer.transform([cleaned])
        
        probabilities = model.predict_proba(vector)[0]
        top_indices = np.argsort(probabilities)[::-1][:3]

        st.markdown("---")
        st.markdown("### Prediction Result")

        predicted_label = labels[top_indices[0]]
        confidence = round(probabilities[top_indices[0]] * 100, 2)

        st.success(f"Predicted Category: {predicted_label}")
        st.write(f"Confidence Score: {confidence}%")

        st.markdown("### Top Ranked Categories")

        for i in top_indices:
            label_name = labels[i]
            score = round(probabilities[i] * 100, 2)
            st.progress(float(probabilities[i]))
            st.write(f"{label_name} — {score}%")

# Footer


st.markdown("---")
st.caption("Developed by Pudathu Rama Krishna for AI/ML Engineer Internship Evaluation | Ardentix")
