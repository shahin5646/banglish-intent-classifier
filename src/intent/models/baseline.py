"""TF-IDF (character + word n-grams) with logistic regression."""
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from ..data import LABELS
from ..preprocess import normalize


def train(train_df, val_df, cfg, out_dir):
    c = cfg["baseline"]
    features = FeatureUnion([
        # character n-grams cope with inconsistent Banglish spelling
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=tuple(c["char_ngrams"]),
                                 preprocessor=normalize, sublinear_tf=True)),
        ("word", TfidfVectorizer(ngram_range=tuple(c["word_ngrams"]), preprocessor=normalize,
                                 token_pattern=r"\S+", sublinear_tf=True)),
    ])
    model = Pipeline([
        ("features", features),
        ("clf", LogisticRegression(C=c["C"], max_iter=2000, class_weight="balanced")),
    ])
    model.fit(train_df["text"], train_df["label"])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / "model.joblib")


def load(out_dir):
    # joblib files can run code when loaded: only load models you trained yourself
    model = joblib.load(Path(out_dir) / "model.joblib")

    def predict_proba(texts):
        probs = np.zeros((len(texts), len(LABELS)))
        probs[:, model.classes_] = model.predict_proba(list(texts))
        return probs

    return predict_proba
