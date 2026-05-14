import streamlit as st
import pandas as pd
import joblib
import re

# Load model
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Load dataset
df = pd.read_csv("Reviews.csv")

# Take 500 reviews
df = df[['Text', 'Score']].dropna().sample(500, random_state=42)

# Convert rating → sentiment
df = df[df['Score'] != 3]
df['sentiment'] = df['Score'].apply(lambda x: 1 if x >= 4 else 0)

# Preprocess
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

df['clean'] = df['Text'].apply(preprocess)

# Predictions
X = vectorizer.transform(df['clean'])
y_true = df['sentiment']
y_pred = model.predict(X)

# Accuracy
df['correct'] = (y_true == y_pred).astype(int)
accuracy = df['correct'].mean() * 100

# ---------------- UI ---------------- #

st.title("📊 Naive Bayes Dashboard")

# ---------------- DATASET ANALYSIS ---------------- #

st.header("🔹 Dataset Analysis (500 Reviews)")

st.write("Average Accuracy:", round(accuracy, 2), "%")

correct = df['correct'].sum()
wrong = len(df) - correct

st.bar_chart({
    "Correct": correct,
    "Wrong": wrong
})

# ---------------- SAMPLE ---------------- #

st.subheader("📋 Sample Reviews")

sample = pd.DataFrame({
    "Review": df['Text'].head(10),
    "Actual": y_true.head(10).map({1:"Positive",0:"Negative"}),
    "Predicted": y_pred[:10]
})

sample['Predicted'] = sample['Predicted'].map({1:"Positive",0:"Negative"})

st.dataframe(sample)

# ---------------- USER INPUT ---------------- #

st.header("🧠 Try Your Own Review")

user_text = st.text_input("Enter review:")

if user_text:
    clean = preprocess(user_text)
    vec = vectorizer.transform([clean])
    pred = model.predict(vec)[0]

    st.write("Prediction:", "Positive" if pred == 1 else "Negative")
