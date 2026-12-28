"""Metrics that matter for intent routing with a reject class."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from .data import LABEL2ID

OOS = LABEL2ID["out_of_scope"]


def compute_metrics(y_true, y_pred, scripts=None) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    present = sorted(set(y_true.tolist()))

    def macro_f1(t, p):
        return float(f1_score(t, p, labels=sorted(set(t.tolist())), average="macro", zero_division=0))

    oos, in_scope = y_true == OOS, y_true != OOS
    result = {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": macro_f1(y_true, y_pred),
        "classes_present": len(present),
        "oos_recall": float((y_pred[oos] == OOS).mean()) if oos.any() else None,
        "false_fallback_rate": float((y_pred[in_scope] == OOS).mean()) if in_scope.any() else None,
    }
    if scripts is not None:
        scripts = np.asarray(scripts)
        result["by_script"] = {
            str(s): {"n": int((scripts == s).sum()),
                     "macro_f1": macro_f1(y_true[scripts == s], y_pred[scripts == s])}
            for s in sorted(set(scripts.tolist()))
        }
    return result


def apply_threshold(probs: np.ndarray, threshold: float) -> np.ndarray:
    """Send low-confidence predictions to out_of_scope."""
    preds = probs.argmax(axis=1)
    preds[probs.max(axis=1) < threshold] = OOS
    return preds
