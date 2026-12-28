"""Fine-tune a pretrained Transformer with a classification head."""
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ..data import LABEL2ID, LABELS
from ..preprocess import normalize
from .torch_utils import device, fit, set_seed


def make_cleaner(use_buet_normalizer: bool):
    if not use_buet_normalizer:
        return normalize
    # pip install git+https://github.com/csebuetnlp/normalizer
    from normalizer import normalize as buet_normalize
    return lambda text: buet_normalize(normalize(text))


def _forward(model, batch):
    batch = {k: v.to(device()) for k, v in batch.items()}
    labels = batch.pop("labels")
    return model(**batch).logits, labels


def train(train_df, val_df, cfg, out_dir):
    c = cfg["transformer"]
    set_seed(cfg["seed"])
    use_buet = c.get("use_buet_normalizer", False)
    clean = make_cleaner(use_buet)
    tokenizer = AutoTokenizer.from_pretrained(c["model_name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        c["model_name"], num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id=LABEL2ID)

    def collate(rows):
        texts, labels = zip(*rows)
        enc = tokenizer([clean(t) for t in texts], padding=True, truncation=True,
                        max_length=c["max_len"], return_tensors="pt")
        enc["labels"] = torch.tensor(labels)
        return dict(enc)

    def loader(df, shuffle):
        rows = list(zip(df["text"], df["label"].tolist()))
        return DataLoader(rows, batch_size=c["batch_size"], shuffle=shuffle, collate_fn=collate)

    model = fit(model, loader(train_df, True), loader(val_df, False), _forward,
                c["epochs"], c["lr"], c["patience"], c["warmup_ratio"])
    model.save_pretrained(out_dir)
    tokenizer.model_max_length = c["max_len"]        # same truncation at inference
    tokenizer.save_pretrained(out_dir)
    (Path(out_dir) / "preprocess.json").write_text(json.dumps({"use_buet_normalizer": use_buet}))


def load(out_dir):
    tokenizer = AutoTokenizer.from_pretrained(out_dir)
    model = AutoModelForSequenceClassification.from_pretrained(out_dir).eval()
    meta = Path(out_dir) / "preprocess.json"
    clean = make_cleaner(meta.exists() and json.loads(meta.read_text())["use_buet_normalizer"])

    def predict_proba(texts):
        enc = tokenizer([clean(t) for t in texts], padding=True, truncation=True,
                        return_tensors="pt")
        with torch.no_grad():
            return model(**enc).logits.softmax(1).numpy()

    return predict_proba
