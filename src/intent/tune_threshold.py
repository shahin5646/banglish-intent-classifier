"""python -m intent.tune_threshold --model baseline --split human_dev"""
import argparse
from pathlib import Path

import yaml

from .data import load_split
from .metrics import apply_threshold, compute_metrics
from .models import MODELS, get_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--split", choices=["validation", "human_dev"], default="validation")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    df = load_split(args.split, cfg)
    probs = get_model(args.model).load(Path(cfg["artifacts_dir"]) / args.model)(df["text"].tolist())

    rows = []
    for step in range(19):
        threshold = step * 0.05
        m = compute_metrics(df["label"], apply_threshold(probs, threshold))
        rows.append((m["macro_f1"], -threshold, m))
        print(f"{threshold:.2f} macro_f1={m['macro_f1']:.3f} oos_recall={m['oos_recall']} "
              f"false_fallback={m['false_fallback_rate']}")
    best = max(rows, key=lambda r: r[:2])
    print(f"best threshold: {-best[1]:.2f}")


if __name__ == "__main__":
    main()
