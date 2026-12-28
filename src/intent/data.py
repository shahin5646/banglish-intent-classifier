"""Dataset loading. Local CSVs take priority over the Hugging Face download."""
from pathlib import Path

import pandas as pd

LABELS = [
    "greeting", "goodbye", "thanks", "product_search", "product_availability",
    "price_inquiry", "order_status", "order_cancel", "return_refund",
    "shipping_delivery", "payment_issue", "discount_offer", "complaint",
    "agent_request", "out_of_scope",
]
LABEL2ID = {name: i for i, name in enumerate(LABELS)}
HF_SPLITS = {"train", "validation", "test"}


def _to_id(value) -> int:
    if isinstance(value, str) and not value.strip().isdigit():
        return LABEL2ID[value.strip()]          # KeyError = typo in a label
    idx = int(value)
    if not 0 <= idx < len(LABELS):
        raise ValueError(f"intent id out of range: {value}")
    return idx


def standardize(df: pd.DataFrame) -> pd.DataFrame:
    """Return columns: text, label (int), script."""
    source = "intent_name" if "intent_name" in df else "intent"
    out = pd.DataFrame({
        "text": df["text"].astype(str),
        "label": df[source].map(_to_id),
        "script": df.get("script", "unknown"),
    })
    return out[out["text"].str.strip() != ""].reset_index(drop=True)


def load_split(split: str, cfg: dict) -> pd.DataFrame:
    path = Path(cfg["data_dir"]) / f"{split}.csv"
    if path.exists():
        return standardize(pd.read_csv(path, encoding="utf-8-sig"))
    if split not in HF_SPLITS:
        raise FileNotFoundError(f"Create {path} with columns: text,intent,script")
    from datasets import load_dataset  # gated: run `hf auth login`
    return standardize(load_dataset(cfg["dataset"], split=split).to_pandas())
