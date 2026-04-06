import joblib
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# -----------------------------
# Load dataset (SAFE)
# -----------------------------
data = fetch_20newsgroups(subset='train')

X = data.data[:2000]   # small for speed
y = data.target[:2000]

# Convert to binary
y = [i % 2 for i in y]

# -----------------------------
# TF-IDF
# -----------------------------
vectorizer = TfidfVectorizer(stop_words='english', max_features=3000)
X_vectorized = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized, y, test_size=0.2, random_state=42
)

# -----------------------------
# Naive Bayes
# -----------------------------
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)

nb_acc = accuracy_score(y_test, nb_model.predict(X_test))
print("Naive Bayes Accuracy:", nb_acc)

# -----------------------------
# Neural Network
# -----------------------------
import numpy as np

X_train_dense = X_train.toarray()
X_test_dense = X_test.toarray()

y_train = np.array(y_train)
y_test = np.array(y_test)

print("Shapes check:")
print(X_train_dense.shape)
print(y_train.shape)

model = Sequential([
    Dense(8, activation='relu', input_shape=(X_train_dense.shape[1],)),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X_train_dense, y_train, epochs=3, verbose=1)

loss, nn_acc = model.evaluate(X_test_dense, y_test)
print("Neural Network Accuracy:", nn_acc)

# -----------------------------
# Save models
# -----------------------------
joblib.dump(nb_model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
model.save("nn_model.h5")

print("✅ Models saved successfully!")

# -----------------------------
# Graph
# -----------------------------
plt.bar(["Naive Bayes", "Neural Net"], [nb_acc, nn_acc])
plt.savefig("accuracy.png")
plt.show()