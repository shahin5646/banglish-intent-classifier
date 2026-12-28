"""python -m intent.check_data   (run before training; never prints test messages)"""
import argparse
from pathlib import Path

import yaml

from .data import LABELS, load_split
from .preprocess import tokenize


def keys(df):
    return df["text"].map(lambda t: " ".join(tokenize(t)))


def find_problems(splits: dict) -> list[str]:
    problems = []
    names = list(splits)
    # tokenize each split once instead of once per pair
    key_series = {name: keys(df) for name, df in splits.items()}
    key_sets = {name: set(s) for name, s in key_series.items()}
    for i, name in enumerate(names):
        frame = splits[name].assign(key=key_series[name])
        conflicts = int((frame.groupby("key")["label"].nunique() > 1).sum())
        if conflicts:
            problems.append(f"{name}: {conflicts} messages carry more than one label")
        for other in names[i + 1:]:
            shared = len(key_sets[name] & key_sets[other])
            if shared:
                problems.append(f"leakage: {shared} messages appear in both {name} and {other}")
    return problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    cfg = yaml.safe_load(Path(parser.parse_args().config).read_text())

    splits = {}
    for name in ["train", "validation", "test", "human_dev", "human_test"]:
        try:
            splits[name] = load_split(name, cfg)
        except FileNotFoundError:
            print(f"{name}: not created yet")
    for name, df in splits.items():
        counts = df["label"].value_counts()
        missing = [label for i, label in enumerate(LABELS) if i not in counts]
        print(f"{name}: {len(df)} rows, {df['script'].value_counts().to_dict()}, missing={missing}")

    problems = find_problems(splits)
    print("\n".join(problems) or "no duplicates across splits and no label conflicts")
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
