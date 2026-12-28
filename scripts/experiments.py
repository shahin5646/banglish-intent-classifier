"""Run experiments and compare them on VALIDATION only (the test split is never read).

    python scripts/experiments.py                        # all, seed 42
    python scripts/experiments.py --only xlmr ensemble
    python scripts/experiments.py --only base xlmr --seeds 123 2027
"""
import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

# name: (models, config changes)
EXPERIMENTS = {
    "base": (["baseline", "bilstm", "transformer"], {}),
    "word_dropout": (["bilstm"], {"bilstm": {"word_dropout": 0.1}}),
    "xlmr": (["transformer"], {"transformer": {"model_name": "xlm-roberta-base"}}),
    "muril": (["transformer"], {"transformer": {"model_name": "google/muril-base-cased"}}),
    "normalizer": (["transformer"], {"transformer": {"use_buet_normalizer": True}}),
    "augment": (["baseline", "transformer"], {"augment_bl": True}),
    "ensemble": (["ensemble"], {}),     # needs "base" first; change members in the config below
}


def run(*args):
    subprocess.run([sys.executable, "-m", *args], check=True)


def make_config(base, name, seed, changes):
    cfg = copy.deepcopy(base)
    for key, value in changes.items():
        if isinstance(value, dict):
            cfg[key].update(value)
        else:
            cfg[key] = value
    tag = f"{name}_s{seed}"
    cfg["seed"] = seed
    cfg["artifacts_dir"] = f"artifacts/{tag}"
    cfg["reports_dir"] = f"reports/{tag}"
    cfg["ensemble"] = {"baseline_dir": f"artifacts/base_s{seed}/baseline",
                       "transformer_dir": f"artifacts/base_s{seed}/transformer"}
    path = Path("configs/runs") / f"{tag}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg))
    return str(path)


def summarize():
    rows = []
    for path in sorted(Path("reports").glob("*/*_validation.json")):
        m = json.loads(path.read_text())
        scripts = {k: round(v["macro_f1"], 3) for k, v in m["by_script"].items()}
        rows.append({"run": path.parent.name, "model": path.stem.rsplit("_", 1)[0],
                     "macro_f1": round(m["macro_f1"], 3), "oos_recall": round(m["oos_recall"] or 0, 3),
                     "false_fallback": round(m["false_fallback_rate"] or 0, 3), **scripts})
    if rows:
        table = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
        table.to_csv("reports/summary.csv", index=False)
        print(table.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", choices=list(EXPERIMENTS), default=list(EXPERIMENTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    base = yaml.safe_load(Path(args.config).read_text())

    failed = []
    for seed in args.seeds:
        for name in args.only:
            models, changes = EXPERIMENTS[name]
            config = make_config(base, name, seed, changes)
            for model in models:
                print(f"\n=== {name} / {model} / seed {seed}", flush=True)
                try:
                    run("intent.train", "--model", model, "--config", config)
                    run("intent.evaluate", "--model", model, "--split", "validation", "--config", config)
                except subprocess.CalledProcessError:
                    failed.append(f"{name}/{model}/seed {seed}")
    summarize()
    if failed:
        print("FAILED:", ", ".join(failed))


if __name__ == "__main__":
    main()
