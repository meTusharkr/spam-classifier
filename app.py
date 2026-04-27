import pickle

# Load model and vectorizer
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tfidf.pkl", "rb") as f:
    tfidf = pickle.load(f)

print("=== Spam Classifier ===")

while True:
    text = input("\nEnter a message (or type 'exit' to quit): ")

    if text.lower() == "exit":
        print("Exiting...")
        break

    # Transform input
    vector = tfidf.transform([text])

    # Predict
    result = model.predict(vector)[0]

    if result == 1:
        print("Prediction: Spam 🚫")
    else:
        print("Prediction: Not Spam ✅")