# Password Strength Classifier

Predicts whether a password is **Weak / Medium / Strong** using machine learning.

* **Preprocessing:** removes NaN / empty values and garbage (corrupted characters, spaces, e-mail/IP rows,
  duplicates, outliers). `train.py` prints and saves how many rows each rule removed.
* **Feature extraction:** length, **uppercase**, **lowercase**, **numeric** and **special-character** counts,
  plus a yes/no flag for each (`features.py`).
* **Model selection:** Logistic Regression, Random Forest, Gradient Boosting and Decision Tree are compared on a
  normal test set **and** on a stress test of unusual passwords. The best one is trained and saved.
* **Web app:** Flask backend (`app.py`) + HTML/CSS/JS front end (`templates/`, `static/`).

## Run

```bash
pip install -r requirements.txt
python train.py            # clean data, extract features, compare models, train, save model
python -m pytest -v        # tests
python app.py              # open http://127.0.0.1:5000
```

## Files

```
features.py               feature extraction (shared by training and the web app)
train.py                  cleaning -> features -> model comparison -> training -> evaluation
app.py                    Flask backend (POST /predict, GET /health)
test_model.py             tests (features, model, stress test, API)
data/passwords.csv        dataset
model/                    saved model, summary.json (all numbers), confusion matrix, feature importance
templates/index.html      page          static/{style.css,app.js}   styling + JavaScript
```

## Important note

In this dataset the label depends only on password length (<=7 Weak, 8-13 Medium, >=14 Strong), so the
model learns that rule; it is not a measure of real-world password security.
