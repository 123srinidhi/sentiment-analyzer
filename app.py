import streamlit as st
import joblib
import tensorflow as tf
from nltk.stem import PorterStemmer

# Load models
nb_model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
nn_model = tf.keras.models.load_model("nn_model.h5")

stemmer = PorterStemmer()

def preprocess(text):
    words = text.lower().split()
    words = [stemmer.stem(w) for w in words]
    return " ".join(words)

# UI
st.title("🛒 Smart Sentiment Analyzer")

text = st.text_area("Enter product review:")

if st.button("Analyze"):
    text = preprocess(text)
    vec = vectorizer.transform([text])

    nb = nb_model.predict(vec)[0]
    nn = nn_model.predict(vec.toarray())[0][0]

    st.subheader("Results:")
    st.write("Naive Bayes:", "Positive" if nb==1 else "Negative")
    st.write("Neural Network:", "Positive" if nn>0.5 else "Negative")

st.image("accuracy.png", caption="Model Accuracy Comparison")