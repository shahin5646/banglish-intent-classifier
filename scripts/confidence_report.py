"""Confidence / handoff report on VALIDATION only (never touches test).

Low-confidence messages (max_prob < threshold) are counted as "handoff",
NOT relabelled as out_of_scope.

Usage:
    python scripts/confidence_report.py --split validation --seeds 42 123 2027
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from intent.data import LABEL2ID, load_split
from intent.models import baseline, ensemble, transformer

OOS = LABEL2ID["out_of_scope"]
THRESHOLDS = [round(i * 0.05, 2) for i in range(19)]


def evaluate_probs(probs: np.ndarray, y_true: np.ndarray, threshold: float) -> dict:
    max_p = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    answered = max_p >= threshold
    handoff = ~answered

    n = len(y_true)
    n_ans = int(answered.sum())
    oos_mask = y_true == OOS
    n_oos = int(oos_mask.sum())

    return {
        "coverage": float(n_ans / n) if n else 0.0,
        "answered_acc": float((pred[answered] == y_true[answered]).mean()) if n_ans else np.nan,
        "handoff": float(handoff.mean()) if n else 0.0,
        "oos_pred_oos": float((answered[oos_mask] & (pred[oos_mask] == OOS)).mean()) if n_oos else np.nan,
        "oos_handoff": float(handoff[oos_mask].mean()) if n_oos else np.nan,
        "oos_wrong": float((answered[oos_mask] & (pred[oos_mask] != OOS)).mean()) if n_oos else np.nan,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "human_dev"], default="validation")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2027])
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    df = load_split(args.split, cfg)
    texts = df["text"].tolist()
    y_true = df["label"].to_numpy()
    scripts = df["script"].to_numpy()

    prob_cache = {"baseline": {}, "banglishbert": {}, "ensemble": {}}
    for seed in args.seeds:
        prob_cache["baseline"][seed] = baseline.load(f"artifacts/base_s{seed}/baseline")(texts)
        prob_cache["banglishbert"][seed] = transformer.load(f"artifacts/base_s{seed}/transformer")(texts)
        prob_cache["ensemble"][seed] = ensemble.load(f"artifacts/ensemble_s{seed}/ensemble")(texts)

    rows = []
    for model_name, seed_map in prob_cache.items():
        for seed, probs in seed_map.items():
            for thr in THRESHOLDS:
                m = evaluate_probs(probs, y_true, thr)
                rows.append({"model": model_name, "seed": seed, "threshold": thr, **m})

    raw = pd.DataFrame(rows)
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(reports_dir / f"confidence_handoff_{args.split}_raw.csv", index=False)

    metrics = ["coverage", "answered_acc", "handoff", "oos_pred_oos", "oos_handoff", "oos_wrong"]
    agg = raw.groupby(["model", "threshold"])[metrics].agg(["mean", "std"])
    for model_name in ["baseline", "banglishbert", "ensemble"]:
        print(f"\n=== {model_name.upper()} ({args.split}, mean ± std over seeds {args.seeds}) ===")
        print(agg.loc[model_name].round(3).to_string())

    # Script breakdown at chosen operating threshold (default printed for ensemble @ 0.40 & 0.50)
    script_rows = []
    for thr in [0.35, 0.40, 0.45, 0.50, 0.55]:
        for model_name in ["baseline", "banglishbert", "ensemble"]:
            for seed, probs in prob_cache[model_name].items():
                for s in sorted(set(scripts.tolist())):
                    mask = scripts == s
                    m = evaluate_probs(probs[mask], y_true[mask], thr)
                    script_rows.append({"model": model_name, "threshold": thr, "script": s,
                                        "n": int(mask.sum()), "seed": seed, **m})
    sdf = pd.DataFrame(script_rows)
    sdf.to_csv(reports_dir / f"confidence_handoff_{args.split}_by_script.csv", index=False)
    print(f"\n=== BY SCRIPT (ensemble, {args.split}, mean over seeds {args.seeds}) ===")
    s_agg = sdf[sdf["model"] == "ensemble"].groupby(["threshold", "script"])[["n"] + metrics].mean()
    print(s_agg.round(3).to_string())


if __name__ == "__main__":
    main()
