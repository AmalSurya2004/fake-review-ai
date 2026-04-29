from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle

app = Flask(__name__)
CORS(app)

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    review = data["review"]

    review_vec = vectorizer.transform([review])
    prediction = model.predict(review_vec)[0]

    result = "Real Review ✅" if prediction == 1 else "Fake Review ❌"
    return jsonify({"prediction": result})

if __name__ == "__main__":
    app.run(debug=True)