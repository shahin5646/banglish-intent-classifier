"""python -m intent.train --model baseline"""
import argparse
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd
import yaml

from .augment import augment_banglish
from .check_data import keys
from .data import load_split, standardize
from .models import MODELS, get_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    train_df, val_df = load_split("train", cfg), load_split("validation", cfg)
    out_dir = Path(cfg["artifacts_dir"]) / args.model
    if cfg.get("extra_train"):          # your own additional rows: text,intent,script
        extra = standardize(pd.read_csv(cfg["extra_train"], encoding="utf-8-sig"))
        extra_keys = keys(extra)
        overlap = set(extra_keys) & set(keys(val_df))
        extra = extra[~extra_keys.isin(overlap)]
        print(f"adding {len(extra)} extra rows ({len(overlap)} duplicates of validation removed)")
        train_df = pd.concat([train_df, extra], ignore_index=True)
    if cfg.get("augment_bl"):
        train_df = augment_banglish(train_df, cfg["seed"])
    print(f"training {args.model} on {len(train_df)} rows, validating on {len(val_df)}")
    get_model(args.model).train(train_df, val_df, cfg, out_dir)
    versions = {"python": platform.python_version()}
    for package in ["scikit-learn", "torch", "transformers"]:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    (out_dir / "run.json").write_text(json.dumps(
        {"config": cfg, "versions": versions, "train_rows": len(train_df)}, indent=2))
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
