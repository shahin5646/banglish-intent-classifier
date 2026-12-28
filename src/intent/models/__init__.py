"""Every model exposes train(train_df, val_df, cfg, out_dir) and load(out_dir).

load() returns a function: list[str] -> probabilities of shape (n, 15).
"""
from importlib import import_module

MODELS = ("baseline", "bilstm", "transformer", "ensemble")


def get_model(name: str):
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {MODELS}")
    return import_module(f"{__name__}.{name}")   # torch is imported only when needed
