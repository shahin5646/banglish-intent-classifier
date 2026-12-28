"""Training loop shared by the BiLSTM and the Transformer."""
import copy
import random

import numpy as np
import torch
from sklearn.metrics import f1_score


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def fit(model, train_loader, val_loader, forward, epochs, lr, patience, warmup_ratio=0.0):
    """forward(model, batch) -> (logits, labels). Keeps the best validation macro F1."""
    model.to(device())
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": [p for p in params if p.ndim > 1], "weight_decay": 0.01},
         {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0}],  # bias, norms
        lr=lr)
    total_steps = epochs * len(train_loader)
    warmup = int(warmup_ratio * total_steps)

    def schedule(step):   # linear warmup, then linear decay; constant if warmup is off
        if not warmup:
            return 1.0
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    loss_fn = torch.nn.CrossEntropyLoss()
    best_f1, best_state, bad_epochs = -1.0, None, 0

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            logits, labels = forward(model, batch)
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item()

        model.eval()
        preds, gold = [], []
        with torch.no_grad():
            for batch in val_loader:
                logits, labels = forward(model, batch)
                preds += logits.argmax(1).tolist()
                gold += labels.tolist()
        f1 = f1_score(gold, preds, average="macro", zero_division=0)
        print(f"epoch {epoch}: train_loss={total / len(train_loader):.4f} val_macro_f1={f1:.4f}")

        if f1 > best_f1:
            best_f1, best_state, bad_epochs = f1, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    return model
