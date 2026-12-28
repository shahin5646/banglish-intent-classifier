"""Banglish spelling variants. Applied to TRAINING rows only."""
import random
import re

import pandas as pd

SWAPS = [("oi", "oy"), ("ay", "ai"), ("o", "u"), ("e", "i"), ("bh", "v"), ("ph", "f"),
         ("ch", "c"), ("sh", "s")]


def respell(word: str, rng: random.Random) -> str:
    if len(word) < 4 or not re.fullmatch(r"[a-z]+", word):
        return word                              # leave short, Bangla and numeric tokens alone
    options = [(a, b) for a, b in SWAPS if a in word]
    if options and rng.random() < 0.7:
        a, b = rng.choice(options)
        return word.replace(a, b, 1)
    vowels = [i for i in range(1, len(word) - 1) if word[i] in "aeiou"]
    if vowels:
        i = rng.choice(vowels)
        return word[:i] + word[i + 1:]           # kemon -> kmon
    return word


def augment_banglish(df: pd.DataFrame, seed: int, word_prob: float = 0.3) -> pd.DataFrame:
    """Append one respelled copy of Banglish / code-mixed rows that actually changed."""
    rng = random.Random(seed)
    rows = []
    for row in df[df["script"].isin(["bl", "mx"])].itertuples(index=False):
        words = row.text.split()
        new = " ".join(respell(w, rng) if rng.random() < word_prob else w for w in words)
        if new != row.text:
            rows.append({"text": new, "label": row.label, "script": row.script})
    return pd.concat([df, pd.DataFrame(rows)], ignore_index=True) if rows else df
