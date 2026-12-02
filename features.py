"""Feature extraction: har password ko numbers mein badalna.

Yeh SAME function training (train.py) mein bhi use hota hai aur web app (app.py) mein bhi,
taake model ko prediction ke waqt bilkul wahi features milen jo training mein mile the.
"""
import string

import pandas as pd

SPECIAL = set(string.punctuation)          # !"#$%&'()*+,-./:;<=>?@[\]^_`{|}~

FEATURE_COLS = [
    "length",       # password ki lambai
    "n_upper",      # uppercase letters (A-Z) ki ginti
    "n_lower",      # lowercase letters (a-z) ki ginti
    "n_digit",      # numeric values (0-9) ki ginti
    "n_special",    # special characters (@ # $ ! ...) ki ginti
    "has_upper",    # 1 agar kam az kam ek uppercase hai, warna 0
    "has_lower",
    "has_digit",
    "has_special",
]


def extract_features(password: str) -> list:
    """Ek password ke liye feature list (FEATURE_COLS ki tarteeb mein)."""
    n_upper = sum(c.isupper() for c in password)
    n_lower = sum(c.islower() for c in password)
    n_digit = sum(c.isdigit() for c in password)
    n_special = sum(c in SPECIAL for c in password)
    return [
        len(password), n_upper, n_lower, n_digit, n_special,
        int(n_upper > 0), int(n_lower > 0), int(n_digit > 0), int(n_special > 0),
    ]


def features_frame(passwords) -> pd.DataFrame:
    """Bohat se passwords ke features ek table (DataFrame) mein."""
    return pd.DataFrame([extract_features(p) for p in passwords], columns=FEATURE_COLS)
