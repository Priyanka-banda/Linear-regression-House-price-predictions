from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    area = float(request.form["area"])
    bedrooms = int(request.form["bedrooms"])
    bathrooms = int(request.form["bathrooms"])
    stories = int(request.form["stories"])
    parking = int(request.form["parking"])

    features = np.array([[area, bedrooms, bathrooms, stories, parking]])
    prediction = model.predict(features)

    return render_template("index.html", prediction_text="Predicted Price: ₹ {}".format(prediction[0]))

if __name__ == "__main__":
    app.run(debug=True)