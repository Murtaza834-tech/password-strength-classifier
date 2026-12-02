"""Password strength classifier: cleaning -> feature extraction -> model selection -> training.

Chalane ka tareeqa:   python train.py
Output:               model/password_model.joblib, model/summary.json, model/*.png, data/features_clean.csv
"""
import json
import random
import re
import string

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import FEATURE_COLS, features_frame

NAMES = ["Weak", "Medium", "Strong"]
summary = {}

# =====================================================================
# 1) DATA LOAD
# Kuch passwords mein comma hota hai. Normal CSV reader unhe tor deta hai,
# is liye har line ko AAKHRI comma se do hisson mein todte hain: (password, label).
# =====================================================================
records = []
with open("data/passwords.csv", encoding="utf-8", errors="replace", newline="") as fh:
    next(fh)                                           # header skip
    for line in fh:
        text, sep, label = line.rstrip("\r\n").rpartition(",")
        if sep:
            records.append((text, label.strip()))
data = pd.DataFrame(records, columns=["password", "label"])
print("Rows loaded:", len(data))

# =====================================================================
# 2) CLEANING: NaN aur garbage values nikalna (har rule ka count save hota hai)
# =====================================================================
cleaning = {"rows_loaded": len(data)}


def remove(mask, reason):
    """mask jahan True ho woh rows hata do, aur kitni hatin yeh yaad rakho."""
    global data
    cleaning[reason] = int(mask.sum())
    print(f"  removed {int(mask.sum()):>6}  {reason}")
    data = data[~mask].copy()


print("Cleaning:")
# (a) NaN / khali / "nan", "null", "none" jaisa text
remove(data["password"].str.strip().str.lower().isin(["", "nan", "null", "none", "na", "n/a"]),
       "nan_or_empty_password")
# (b) label sirf 0, 1 ya 2 ho sakta hai
remove(~data["label"].isin(["0", "1", "2"]), "invalid_label")
data["label"] = data["label"].astype(int)
# (c) garbage: non-ASCII / kharab characters / spaces / control characters
remove(~data["password"].str.fullmatch(r"[\x21-\x7E]+"), "garbage_non_ascii_or_spaces")
# (d) garbage: email addresses aur IP addresses (yeh passwords nahi hain)
email = r"[\w.+-]+@[\w-]+\.[\w.-]+"
ip = r"\b\d{1,3}(?:\.\d{1,3}){3}\b"
remove(data["password"].str.contains(email) | data["password"].str.contains(ip), "garbage_email_or_ip")
# (e) duplicate rows aur ek password ke do alag labels
remove(data.duplicated(), "duplicate_rows")
remove(data.duplicated("password", keep=False), "conflicting_labels")
# (f) bohat lambay outliers
remove(data["password"].str.len() > 64, "length_over_64")

data = data.reset_index(drop=True)
cleaning["rows_after_cleaning"] = len(data)
cleaning["class_counts"] = {NAMES[k]: int(v) for k, v in data["label"].value_counts().sort_index().items()}
summary["cleaning"] = cleaning
print("Rows after cleaning:", len(data), cleaning["class_counts"])

# =====================================================================
# 3) FEATURE EXTRACTION: length, uppercase, lowercase, numeric, special characters
# =====================================================================
X = features_frame(data["password"])
y = data["label"]
assert not X.isna().any().any(), "features mein NaN reh gaya"
pd.concat([data["password"], X, y.rename("target")], axis=1).to_csv("data/features_clean.csv", index=False)

# =====================================================================
# 4) SPLIT: 80% training, 20% test (class ratio dono mein barabar)
# =====================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
summary["n_train"], summary["n_test"] = len(X_train), len(X_test)

# Stress test: nayi, mukhtalif qism ke passwords (alag lambai aur characters).
# Normal test set training jaisa hi hota hai, is liye sab models wahan 100% dete hain.
# Yeh set batata hai ke model asal rule seekha hai ya sirf shortcut.
POOLS = [string.ascii_lowercase, string.ascii_letters, string.digits,
         string.ascii_lowercase + string.digits, string.ascii_letters + string.digits,
         string.ascii_letters + string.digits + string.punctuation,
         string.ascii_lowercase + string.punctuation]


def rule(n):                      # dataset mein labels isi rule se bane hain (tree_rules neeche dekhein)
    return 0 if n <= 7 else (1 if n <= 13 else 2)


rng = random.Random(1)
stress_pw = ["".join(rng.choice(p) for _ in range(rng.randint(1, 40)))
             for p in (rng.choice(POOLS) for _ in range(6000))]
stress_y = [rule(len(p)) for p in stress_pw]
X_stress = features_frame(stress_pw)

# =====================================================================
# 5) MODELS: 4 models ka muqabla
# =====================================================================
candidates = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=14, n_jobs=-1, random_state=42),
    "Gradient Boosting": HistGradientBoostingClassifier(random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=12, random_state=42),
}
results = {}
print("\nModel comparison:")
for name, model in candidates.items():
    model.fit(X_train, y_train)
    results[name] = {
        "test_accuracy": round(accuracy_score(y_test, model.predict(X_test)), 5),
        "test_macro_f1": round(f1_score(y_test, model.predict(X_test), average="macro"), 5),
        "stress_accuracy": round(accuracy_score(stress_y, model.predict(X_stress)), 5),
    }
    print(f"  {name:20} test acc {results[name]['test_accuracy']:.4f} | "
          f"macro-F1 {results[name]['test_macro_f1']:.4f} | stress acc {results[name]['stress_accuracy']:.4f}")
summary["model_comparison"] = results

# Selection rule: sab se achha stress accuracy, phir test macro-F1. Barabari par list ki tarteeb.
chosen = max(results, key=lambda k: (results[k]["stress_accuracy"], results[k]["test_macro_f1"]))
model = candidates[chosen]
summary["chosen_model"] = chosen
print("\nChosen model:", chosen)

# =====================================================================
# 6) EVALUATION: chune hue model ka final test
# =====================================================================
pred = model.predict(X_test)
print(classification_report(y_test, pred, target_names=NAMES, digits=4))
report = classification_report(y_test, pred, target_names=NAMES, output_dict=True)
summary["test_accuracy"] = round(accuracy_score(y_test, pred), 5)
summary["classification_report"] = report

ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=NAMES, cmap="Greens")
plt.title(f"Confusion matrix - {chosen}")
plt.savefig("model/confusion_matrix.png", dpi=130, bbox_inches="tight")
plt.close()

# Kaun sa feature model ke liye kitna zaroori hai? (feature shuffle karke accuracy girna dekhte hain)
sample = X_test.sample(20000, random_state=0)
imp = permutation_importance(model, sample, y_test.loc[sample.index], scoring="f1_macro", n_repeats=3, random_state=0)
imp = pd.Series(imp.importances_mean, index=FEATURE_COLS).sort_values(ascending=False)
summary["feature_importance"] = {k: round(float(v), 5) for k, v in imp.items()}
print("Feature importance:\n", imp.round(4))
imp[::-1].plot.barh(color="#0ea5a4", figsize=(6, 4))
plt.title("Feature importance (macro-F1 girawat)")
plt.tight_layout()
plt.savefig("model/feature_importance.png", dpi=130)
plt.close()

# Labels ka asal rule: har class mein lambai kitni hai?
summary["length_range_per_class"] = {
    NAMES[c]: [int(X.loc[y == c, "length"].min()), int(X.loc[y == c, "length"].max())] for c in (0, 1, 2)}
print("Length per class:", summary["length_range_per_class"])

# =====================================================================
# 7) SAVE
# =====================================================================
joblib.dump({"model": model, "features": FEATURE_COLS, "classes": NAMES, "name": chosen},
            "model/password_model.joblib", compress=3)
with open("model/summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print("\nSaved: model/password_model.joblib, model/summary.json, model/*.png")
