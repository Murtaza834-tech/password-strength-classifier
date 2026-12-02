"""Backend (Flask): trained model load karta hai aur web page ko jawab deta hai.

Chalane ka tareeqa:   python app.py      ->   http://127.0.0.1:5000
"""
import os
import re
import warnings

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from features import FEATURE_COLS, extract_features

warnings.filterwarnings("ignore")
app = Flask(__name__)
app.json.sort_keys = False                      # Weak, Medium, Strong ki tarteeb barqarar rakho

bundle = joblib.load("model/password_model.joblib")
clf, NAMES = bundle["model"], bundle["classes"]
assert bundle["features"] == FEATURE_COLS, "model aur features match nahi karte: train.py dobara chalayen"

MAX_LEN = 128
ALLOWED = re.compile(r"[\x21-\x7E]+")           # printable ASCII, bagair space (training data jaisa)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    return jsonify(status="ok", model=bundle["name"])


@app.post("/predict")
def predict():
    body = request.get_json(silent=True) or {}
    pwd = body.get("password")
    if not isinstance(pwd, str) or not pwd:
        return jsonify(error="Please enter a password."), 400
    if len(pwd) > MAX_LEN:
        return jsonify(error=f"Password is too long (max {MAX_LEN} characters)."), 400
    if not ALLOWED.fullmatch(pwd):
        return jsonify(error="Use printable English characters only, without spaces."), 400

    feats = extract_features(pwd)                              # wahi function jo training mein tha
    frame = pd.DataFrame([feats], columns=FEATURE_COLS)
    label = int(clf.predict(frame)[0])
    probs = clf.predict_proba(frame)[0]
    f = dict(zip(FEATURE_COLS, feats))
    return jsonify(
        length=f["length"],
        label=label,
        strength=NAMES[label],
        confidence=round(float(probs.max()) * 100, 1),
        probabilities={NAMES[int(c)]: round(float(p) * 100, 1) for c, p in zip(clf.classes_, probs)},
        features={"uppercase": f["n_upper"], "lowercase": f["n_lower"],
                  "numeric": f["n_digit"], "special": f["n_special"]},
    )


if __name__ == "__main__":
    app.run(port=int(os.environ.get("PORT", 5000)), debug=False)
