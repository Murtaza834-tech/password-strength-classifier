"""Tests. Chalane ka tareeqa:   python -m pytest -v      (pehle python train.py chalayen)"""
import json
import warnings

import pytest

warnings.filterwarnings("ignore")
import app as backend                                   # noqa: E402
from features import FEATURE_COLS, extract_features, features_frame  # noqa: E402


@pytest.fixture()
def client():
    return backend.app.test_client()


# ---------- 1) feature extraction ----------
def test_character_counts():
    f = dict(zip(FEATURE_COLS, extract_features("Ab1!xyZ9")))
    assert f["length"] == 8
    assert (f["n_upper"], f["n_lower"], f["n_digit"], f["n_special"]) == (2, 3, 2, 1)
    assert f["n_upper"] + f["n_lower"] + f["n_digit"] + f["n_special"] == f["length"]
    assert (f["has_upper"], f["has_lower"], f["has_digit"], f["has_special"]) == (1, 1, 1, 1)


def test_has_flags_zero_when_missing():
    f = dict(zip(FEATURE_COLS, extract_features("abc")))
    assert (f["has_upper"], f["has_digit"], f["has_special"]) == (0, 0, 0)


# ---------- 2) model: haath se likhe passwords ----------
@pytest.mark.parametrize("pw,want", [
    ("a", "Weak"), ("abc123", "Weak"), ("1234567", "Weak"),
    ("abcd1234", "Medium"), ("Tr0ub4dor99", "Medium"), ("abcdefghijklm", "Medium"),
    ("abcdefghijklmn", "Strong"), ("correcthorsebatterystaple", "Strong"),
    ("ABCDEFGHIJKLMNOPQRST", "Strong"), ("Xk9#mP2$vL7@qR4!", "Strong"),
])
def test_known_passwords(pw, want):
    X = features_frame([pw])
    assert backend.NAMES[int(backend.clf.predict(X)[0])] == want


def test_stress_set_new_seed():
    """Naye random passwords (alag lambai / characters) bhi sahi hon."""
    import random, string
    rng = random.Random(777)
    pools = [string.ascii_lowercase, string.ascii_letters + string.digits,
             string.ascii_letters + string.digits + string.punctuation, string.digits]
    pw = ["".join(rng.choice(rng.choice(pools)) for _ in range(rng.randint(1, 40))) for _ in range(3000)]
    want = [0 if len(p) <= 7 else (1 if len(p) <= 13 else 2) for p in pw]
    got = backend.clf.predict(features_frame(pw))
    assert (got == want).mean() >= 0.99


# ---------- 3) train.py ki saved metrics ----------
def test_saved_metrics():
    s = json.load(open("model/summary.json"))
    assert s["test_accuracy"] >= 0.99
    assert s["cleaning"]["rows_after_cleaning"] > 600000
    for cls in ("Weak", "Medium", "Strong"):
        assert s["classification_report"][cls]["recall"] >= 0.99


# ---------- 4) backend API ----------
def test_predict_ok(client):
    r = client.post("/predict", json={"password": "Xk9#mP2$vL7@qR4!"})
    d = r.get_json()
    assert r.status_code == 200 and d["strength"] == "Strong" and d["length"] == 16
    assert d["features"] == {"uppercase": 4, "lowercase": 4, "numeric": 4, "special": 4}
    assert abs(sum(d["probabilities"].values()) - 100) < 0.5


@pytest.mark.parametrize("body", [{}, {"password": ""}, {"password": 123}, {"password": "has space"},
                                  {"password": "café123234"}, {"password": "a" * 129}])
def test_predict_rejects_bad_input(client, body):
    r = client.post("/predict", json=body)
    assert r.status_code == 400 and "error" in r.get_json()


def test_predict_rejects_non_json(client):
    assert client.post("/predict", data="password=abc").status_code == 400


def test_page_and_health(client):
    assert b"Password Strength Classifier" in client.get("/").data
    assert client.get("/health").get_json()["status"] == "ok"
