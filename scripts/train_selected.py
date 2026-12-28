"""Rebuild the selected model: TF-IDF baseline + MuRIL ensemble (validation only).

    python scripts/train_selected.py                  # seed 42
    python scripts/train_selected.py --seeds 42 123 2027
"""
import argparse
import subprocess
import sys
from pathlib import Path

import yaml


def run(module, *args):
    subprocess.run([sys.executable, "-m", module, *args], check=True)


def write_config(cfg, name):
    path = Path("configs/runs") / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg))
    return str(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model-name", default="google/muril-base-cased")
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()

    for seed in args.seeds:
        cfg = yaml.safe_load(Path(args.config).read_text())
        cfg["seed"] = seed
        cfg["transformer"].update(model_name=args.model_name, epochs=args.epochs)

        base = dict(cfg, artifacts_dir=f"artifacts/base_s{seed}", reports_dir=f"reports/base_s{seed}")
        muril = dict(cfg, artifacts_dir=f"artifacts/muril_e12_s{seed}",
                     reports_dir=f"reports/muril_e12_s{seed}")
        ens = dict(cfg, artifacts_dir=f"artifacts/ens_muril_e12_s{seed}",
                   reports_dir=f"reports/ens_muril_e12_s{seed}",
                   ensemble={"baseline_dir": f"artifacts/base_s{seed}/baseline",
                             "transformer_dir": f"artifacts/muril_e12_s{seed}/transformer"})

        for model, config, name in [("baseline", base, "base"), ("transformer", muril, "muril_e12"),
                                    ("ensemble", ens, "ens_muril_e12")]:
            path = write_config(config, f"{name}_s{seed}")
            run("intent.train", "--model", model, "--config", path)
            run("intent.evaluate", "--model", model, "--split", "validation", "--config", path)


if __name__ == "__main__":
    main()
