"""Prediction logic for the Customer Satisfaction Classifier.

No Streamlit code lives here, so this file can be tested on its own.
Everything the model needs to turn a raw input into a prediction is in this file:
the scaling values, the payment_type mapping, and the VADER sentiment score.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"

# Values learned by StandardScaler on the 2,583 training records
DELIVERY_MEAN, DELIVERY_STD = 11.92766064, 6.79460805
PRICE_MEAN, PRICE_STD = 97.43803717, 67.97098988

# Upper IQR limits used when outliers were removed (inputs above these are
# outside the range the model has seen)
DELIVERY_MAX = 32.6
PRICE_MAX = 312.16

# Same mapping used in the preprocessing step
PAYMENT_MAP = {
    "Credit card": 0,
    "Boleto (bank slip)": 1,
    "Voucher": 2,
    "Debit card": 3,
}
_PAYMENT_ALIASES = {
    "credit card": 0, "credit_card": 0,
    "boleto": 1, "boleto (bank slip)": 1,
    "voucher": 2,
    "debit card": 3, "debit_card": 3,
}

FRIENDLY = {
    "delivery_days": "Delivery days",
    "price": "Price",
    "payment_type": "Payment type",
    "sentiment_score": "Review sentiment",
}

_analyzer = None


def get_sentiment(text):
    """VADER compound score (-1 to +1) for an English review."""
    global _analyzer
    if _analyzer is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        _analyzer = SentimentIntensityAnalyzer()
    return float(_analyzer.polarity_scores(str(text))["compound"])


def sentiment_label(score):
    if score >= 0.05:
        return "Positive"
    if score <= -0.05:
        return "Negative"
    return "Neutral"


def load_bundle():
    return joblib.load(MODEL_PATH)


def scale_delivery(days):
    return (days - DELIVERY_MEAN) / DELIVERY_STD


def scale_price(price):
    return (price - PRICE_MEAN) / PRICE_STD


def build_features(bundle, delivery_days, price, payment_code, sentiment):
    row = {
        "delivery_days": scale_delivery(delivery_days),
        "price": scale_price(price),
        "payment_type": int(payment_code),
        "sentiment_score": float(sentiment),
    }
    return pd.DataFrame([row], columns=bundle["features"])


def predict_one(bundle, review, delivery_days, price, payment_label):
    sentiment = get_sentiment(review)
    X = build_features(bundle, delivery_days, price, PAYMENT_MAP[payment_label], sentiment)
    model = bundle["model"]
    proba = dict(zip(model.classes_, model.predict_proba(X)[0]))
    label = model.predict(X)[0]

    contributions = {}
    if hasattr(model, "coef_"):
        # coefficients describe the second class (Satisfied)
        for name, coef, value in zip(bundle["features"], model.coef_[0], X.iloc[0].values):
            contributions[FRIENDLY.get(name, name)] = float(coef * value)

    return {
        "label": label,
        "p_satisfied": float(proba.get("Satisfied", 0.0)),
        "p_not_satisfied": float(proba.get("Not Satisfied", 0.0)),
        "sentiment": sentiment,
        "contributions": contributions,
    }


def _payment_code(value):
    key = str(value).strip().lower()
    if key in _PAYMENT_ALIASES:
        return _PAYMENT_ALIASES[key]
    raise ValueError(f"Unknown payment_type: {value!r}")


def predict_batch(bundle, df):
    """df needs the columns: review, delivery_days, price, payment_type."""
    needed = ["review", "delivery_days", "price", "payment_type"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError("Missing column(s): " + ", ".join(missing))

    d = df.copy()
    d["sentiment_score"] = d["review"].fillna("").apply(get_sentiment)
    codes = d["payment_type"].apply(_payment_code)
    X = pd.DataFrame({
        "delivery_days": scale_delivery(pd.to_numeric(d["delivery_days"])),
        "price": scale_price(pd.to_numeric(d["price"])),
        "payment_type": codes.astype(int),
        "sentiment_score": d["sentiment_score"],
    }, columns=bundle["features"])
    model = bundle["model"]
    d["prediction"] = model.predict(X)
    d["probability_satisfied"] = model.predict_proba(X)[:, list(model.classes_).index("Satisfied")].round(3)
    d["sentiment_score"] = d["sentiment_score"].round(3)
    return d
