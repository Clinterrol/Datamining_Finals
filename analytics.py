import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split


def test_scores(bundle, df):
    """Return (y_is_satisfied, p_satisfied) for the held-out test set."""
    X = df[bundle["features"]]
    y = np.where(df["satisfaction"] == "Satisfied", "Satisfied", "Not Satisfied")
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = bundle["model"]
    col = list(model.classes_).index("Satisfied")
    return (y_te == "Satisfied"), model.predict_proba(X_te)[:, col]


def _div(a, b):
    return a / b if b else 0.0


def metrics_at(y_sat, p_sat, threshold=0.5):
    """Confusion matrix and metrics when 'Satisfied' is predicted if p >= threshold."""
    pred = p_sat >= threshold
    tn = int((~pred & ~y_sat).sum())   # Not Satisfied, predicted Not Satisfied
    fp = int((pred & ~y_sat).sum())    # Not Satisfied, predicted Satisfied
    fn = int((~pred & y_sat).sum())    # Satisfied, predicted Not Satisfied
    tp = int((pred & y_sat).sum())     # Satisfied, predicted Satisfied

    prec_ns, rec_ns = _div(tn, tn + fn), _div(tn, tn + fp)
    prec_s, rec_s = _div(tp, tp + fp), _div(tp, tp + fn)
    f1_ns = _div(2 * prec_ns * rec_ns, prec_ns + rec_ns)
    f1_s = _div(2 * prec_s * rec_s, prec_s + rec_s)
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": _div(tn + tp, tn + fp + fn + tp),
        "precision_ns": prec_ns, "recall_ns": rec_ns, "f1_ns": f1_ns,
        "precision_s": prec_s, "recall_s": rec_s, "f1_s": f1_s,
        "macro_f1": (f1_ns + f1_s) / 2,
        "fpr": _div(fp, fp + tn), "tpr": _div(tp, tp + fn),
    }


def roc(y_sat, p_sat):
    fpr, tpr, _ = roc_curve(y_sat, p_sat)
    return fpr, tpr, float(roc_auc_score(y_sat, p_sat))