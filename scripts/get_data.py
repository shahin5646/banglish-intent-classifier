"""Download the three CSV files into data/ (log in first: hf auth login)."""
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

FILES = {"train.csv": "train.csv", "val.csv": "validation.csv", "test.csv": "test.csv"}

Path("data").mkdir(exist_ok=True)
for remote, local in FILES.items():
    source = hf_hub_download("Badhon/BanglaEComIntent", remote, repo_type="dataset")
    shutil.copy(source, Path("data") / local)
    print(f"saved data/{local}")
