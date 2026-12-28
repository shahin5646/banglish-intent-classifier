"""Fast tests on a tiny in-memory fixture: no download and no torch."""
import pandas as pd
import pytest

from intent.augment import augment_banglish
from intent.check_data import find_problems
from intent.data import LABEL2ID, standardize
from intent.metrics import compute_metrics
from intent.models import get_model
from intent.preprocess import normalize, tokenize


def test_normalize():
    assert normalize("  PLZZZZ   koto???  ") == "plzz koto?"
    assert normalize("10000 taka") == "10000 taka"


def test_tokenize_keeps_bangla_words_whole():
    assert tokenize("আমার অর্ডার কোথায়?") == normalize("আমার অর্ডার কোথায়").split()


def test_unknown_label_is_rejected():
    with pytest.raises(KeyError):
        standardize(pd.DataFrame({"text": ["x"], "intent": ["greting"]}))


def test_reject_class_metrics():
    oos, hi = LABEL2ID["out_of_scope"], LABEL2ID["greeting"]
    result = compute_metrics([oos, oos, hi, hi], [oos, hi, hi, oos])
    assert result["oos_recall"] == 0.5
    assert result["false_fallback_rate"] == 0.5


def test_baseline_round_trip(tmp_path):
    df = standardize(pd.DataFrame({
        "text": ["hello", "hi there", "order kothay", "where is my order"],
        "intent": ["greeting", "greeting", "order_status", "order_status"],
    }))
    model = get_model("baseline")
    model.train(df, df, {"baseline": {"C": 4.0, "char_ngrams": [2, 4], "word_ngrams": [1, 1]}}, tmp_path)
    probs = model.load(tmp_path)(["amar order kothay"])
    assert probs.shape == (1, 15)
    assert probs[0].argmax() == LABEL2ID["order_status"]


def test_leakage_is_detected():
    a = standardize(pd.DataFrame({"text": ["Order kothay?"], "intent": ["order_status"]}))
    b = standardize(pd.DataFrame({"text": ["order kothay"], "intent": ["order_status"]}))
    assert any("leakage" in p for p in find_problems({"train": a, "test": b}))


def test_augmentation_only_adds_banglish_rows():
    df = standardize(pd.DataFrame({
        "text": ["kothay amar parcel ekhono", "where is my order"],
        "intent": ["order_status", "order_status"], "script": ["bl", "en"],
    }))
    out = augment_banglish(df, seed=1, word_prob=1.0)
    assert len(out) == 3
    assert out.iloc[2]["script"] == "bl"
    assert out.iloc[:2].equals(df)


def test_low_confidence_routes_to_handoff_not_oos():
    import numpy as np

    from api.app import route_prediction

    probs = np.zeros((1, 15))
    probs[0, LABEL2ID["order_status"]] = 0.30
    res = route_prediction(probs, threshold=0.40)
    assert res["intent"] == "handoff"
    assert res["intent"] != "out_of_scope"
    assert res["handoff"] is True
    assert res["predicted_intent"] == "order_status"

    res_hi = route_prediction(probs, threshold=0.25)
    assert res_hi["intent"] == "order_status"
    assert res_hi["handoff"] is False
