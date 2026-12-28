"""Blend of two trained models: alpha * transformer + (1 - alpha) * baseline.

alpha is chosen on validation only. Member folders come from cfg["ensemble"].
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from . import baseline, transformer


def train(train_df, val_df, cfg, out_dir):
    members = cfg["ensemble"]
    texts = val_df["text"].tolist()
    p_base = baseline.load(members["baseline_dir"])(texts)
    p_trf = transformer.load(members["transformer_dir"])(texts)

    scores = []
    for alpha in np.linspace(0, 1, 21):
        preds = (alpha * p_trf + (1 - alpha) * p_base).argmax(1)
        scores.append((f1_score(val_df["label"], preds, average="macro", zero_division=0), float(alpha)))
    best_f1, alpha = max(scores)
    print(f"alpha={alpha:.2f} val_macro_f1={best_f1:.4f}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ensemble.json").write_text(json.dumps({**members, "alpha": alpha}))


def load(out_dir):
    meta = json.loads((Path(out_dir) / "ensemble.json").read_text())
    base = baseline.load(meta["baseline_dir"])
    trf = transformer.load(meta["transformer_dir"])
    alpha = meta["alpha"]

    def predict_proba(texts):
        return alpha * trf(texts) + (1 - alpha) * base(texts)

    return predict_proba
