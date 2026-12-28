"""python -m intent.evaluate --model baseline --split validation"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import yaml

from .data import LABELS, load_split
from .metrics import apply_threshold, compute_metrics
from .models import MODELS, get_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--split", default="validation",
                        help="validation, test, human_dev or human_test")
    parser.add_argument("--threshold", type=float, default=0.0,
                        help="below this confidence, predict out_of_scope")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    df = load_split(args.split, cfg)
    predict = get_model(args.model).load(Path(cfg["artifacts_dir"]) / args.model)

    preds = apply_threshold(predict(df["text"].tolist()), args.threshold)
    result = compute_metrics(df["label"], preds, df["script"])

    # single-message latency on this machine
    sample = df["text"].head(100).tolist()
    start = time.perf_counter()
    for text in sample:
        predict([text])
    result["ms_per_message"] = round((time.perf_counter() - start) * 1000 / len(sample), 2)
    result["threshold"] = args.threshold

    reports = Path(cfg["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    stem = f"{args.model}_{args.split}"
    (reports / f"{stem}.json").write_text(json.dumps(result, indent=2))

    errors = df.assign(predicted=[LABELS[i] for i in preds],
                       actual=df["label"].map(lambda i: LABELS[i]))
    errors = errors[errors["predicted"] != errors["actual"]]
    errors[["text", "script", "actual", "predicted"]].to_csv(
        reports / f"{stem}_errors.csv", index=False, encoding="utf-8-sig")
    pd.crosstab(errors["actual"], errors["predicted"]).to_csv(reports / f"{stem}_confusions.csv")

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
