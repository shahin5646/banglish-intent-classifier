"""Small BiLSTM with its own word vocabulary, built from training data only."""
import json
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader

from ..data import LABELS
from ..preprocess import tokenize
from .torch_utils import device, fit, set_seed

PAD, UNK = 0, 1


class BiLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, dropout, word_dropout=0.0):
        super().__init__()
        self.word_dropout = word_dropout
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim * 2, len(LABELS))

    def forward(self, ids):
        if self.training and self.word_dropout:     # teaches the model to handle <unk>
            drop = (torch.rand(ids.shape, device=ids.device) < self.word_dropout) & (ids != PAD)
            ids = ids.masked_fill(drop, UNK)
        # packing stops the backward LSTM from reading padding before the real words
        lengths = (ids != PAD).sum(dim=1).cpu()
        packed = pack_padded_sequence(self.embedding(ids), lengths, batch_first=True,
                                      enforce_sorted=False)
        out, _ = pad_packed_sequence(self.lstm(packed)[0], batch_first=True,
                                     padding_value=float("-inf"))
        pooled = out.max(dim=1).values   # max-pool over real words only
        return self.head(self.dropout(pooled))


def encode(texts, vocab, max_len):
    rows = []
    for text in texts:
        ids = [vocab.get(t, UNK) for t in tokenize(text)][:max_len] or [UNK]
        rows.append(ids + [PAD] * (max_len - len(ids)))
    return torch.tensor(rows)


def _forward(model, batch):
    ids, labels = batch
    return model(ids.to(device())), labels.to(device())


def train(train_df, val_df, cfg, out_dir):
    c = cfg["bilstm"]
    set_seed(cfg["seed"])
    counts = Counter(t for text in train_df["text"] for t in tokenize(text))
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for token in counts:
        vocab[token] = len(vocab)

    def loader(df, shuffle):
        data = list(zip(encode(df["text"], vocab, c["max_len"]), torch.tensor(df["label"].values)))
        return DataLoader(data, batch_size=c["batch_size"], shuffle=shuffle)

    model = BiLSTM(len(vocab), c["embed_dim"], c["hidden_dim"], c["dropout"],
                   c.get("word_dropout", 0.0))
    model = fit(model, loader(train_df, True), loader(val_df, False), _forward,
                c["epochs"], c["lr"], c["patience"])

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    (out_dir / "meta.json").write_text(
        json.dumps({"vocab": vocab, "config": c}, ensure_ascii=False), encoding="utf-8")


def load(out_dir):
    meta = json.loads((Path(out_dir) / "meta.json").read_text(encoding="utf-8"))
    vocab, c = meta["vocab"], meta["config"]
    model = BiLSTM(len(vocab), c["embed_dim"], c["hidden_dim"], c["dropout"])
    model.load_state_dict(torch.load(Path(out_dir) / "model.pt", map_location="cpu", weights_only=True))
    model.eval()

    def predict_proba(texts):
        with torch.no_grad():
            return model(encode(texts, vocab, c["max_len"])).softmax(1).numpy()

    return predict_proba
