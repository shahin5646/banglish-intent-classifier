# Banglish Intent Classifier

A program that reads an e-commerce customer's message in **Bangla, English, Banglish, or code-mixed text**, classifies it into one of **15 intents**, and hands low-confidence messages to a human instead of guessing.

Dataset: [Badhon/BanglaEComIntent](https://huggingface.co/datasets/Badhon/BanglaEComIntent) (synthetic, gated, **CC BY-NC-SA 4.0** non-commercial).

## Contents

- [What it is](#what-it-is)
- [What it does](#what-it-does)
- [How it works](#how-it-works)
- [Models](#models)
- [Results](#results)
- [Limitations](#limitations)
- [Setup & commands](#setup--commands)
- [Project map](#project-map)
- [Deliverables & roadmap](#deliverables--roadmap)

## What it is

An **intent classification** system. *Intent* means the purpose behind a message.

| Code | Writing style | Example |
|---|---|---|
| `bn` | Bangla script | আমার অর্ডার কোথায় |
| `en` | English | where is my order |
| `bl` | Banglish (Bangla in English letters) | amar order kothay |
| `mx` | Code-mixed | taka katlo kintu confirmation ashe নাই |

**Why this is hard:**
- Banglish has no fixed spelling.
- People mix two languages in one sentence.
- Messages are often very short, such as `koto?`.
- Some intents overlap, such as `order_status` and `shipping_delivery`.

## What it does

**Input:** one message. **Output:** one of 15 intents (or `"handoff"` when confidence is below the threshold) plus a confidence score.

| Group | Intents |
|---|---|
| Social | `greeting` · `goodbye` · `thanks` |
| Before buying | `product_search` · `product_availability` · `price_inquiry` · `discount_offer` |
| After ordering | `order_status` · `order_cancel` · `return_refund` · `shipping_delivery` |
| Problems | `payment_issue` · `complaint` · `agent_request` |
| Not about the shop | `out_of_scope` |

It labels; it does not reply. Another system decides what to answer. Keeping `out_of_scope` as its own class stops the model from forcing a shop intent on off-topic messages like *"tomar basa kothay?"*. Low-confidence predictions are routed to **`"handoff"`** and are never relabelled as `out_of_scope`.

## How it works

```mermaid
flowchart TD
    A["Labelled messages"] --> Q["Check for leakage and label problems"]
    Q --> B["Clean the text"]
    B --> C["Turn text into numbers"]
    C --> D["Train on the train split"]
    D --> E["Tune settings and threshold on development data"]
    E --> F["Final test, once"]
    F --> G["Study the mistakes"]
    G --> H["Serve with an API"]
```

### 1. Data

[BanglaEComIntent](https://huggingface.co/datasets/Badhon/BanglaEComIntent): synthetic messages built from templates (gated, CC BY-NC-SA 4.0).

| Split | Rows | Used for |
|---|--:|---|
| Train | 5,432 | Learning |
| Validation | 794 | Choosing settings |
| Test | 806 | Final score |

*(Note: downloaded directly from the dataset CSVs via `scripts/get_data.py`; the Hugging Face card metadata still lists 5,404 / 817.)*

Two hand-written files are planned for real-world evaluation: `data/human_dev.csv` (for tuning) and `data/human_test.csv` (read once, at the end).

### 2. Cleaning

| Step | Before → After |
|---|---|
| Lowercase | `Order` → `order` |
| Shorten stretched letters | `plzzzz` → `plzz` |
| Collapse repeated punctuation | `koto???` → `koto?` |
| Remove extra spaces | `ami chai` → `ami chai` |

Also applies NFC normalization, strips ZWNJ/ZWJ, and replaces URLs with `<url>`.

### 3. Serving

```http
POST /predict
{"text": "amar order kothay"}
```

When `confidence >= THRESHOLD` (illustrative values):

```json
{
  "intent": "order_status",
  "predicted_intent": "order_status",
  "handoff": false,
  "confidence": 0.91
}
```

When `confidence < THRESHOLD`, the API returns `"handoff"` and never relabels the message as `out_of_scope` (illustrative values):

```json
{
  "intent": "handoff",
  "predicted_intent": "order_status",
  "handoff": true,
  "confidence": 0.34
}
```

## Models

- **Baseline: TF-IDF + Logistic Regression (`src/intent/models/baseline.py`)** — Combines character (`2–5`, `char_wb`) and word (`1–2`) n-grams with balanced `LogisticRegression(C=4.0)`. Character n-grams handle inconsistent Banglish spelling (e.g. `kothay` vs `kothai`). Library: scikit-learn.
- **BiLSTM (`src/intent/models/bilstm.py`)** — Reads the sentence forwards and backwards (`word ids → embedding → BiLSTM → max pooling → dropout → 15 scores`). Trained from scratch on the training split only; optional `word_dropout` trains the `<unk>` token. Library: PyTorch.
- **BanglishBERT (`src/intent/models/transformer.py`)** — Fine-tunes `csebuetnlp/banglishbert` (ELECTRA-based) with a 15-class classification head. Also tested with `xlm-roberta-base`. Library: PyTorch + Transformers.
- **MuRIL (`src/intent/models/transformer.py`)** — Fine-tunes `google/muril-base-cased` (multilingual BERT pretrained on Indian/South Asian languages including Bangla and transliterated text). Trained for `12` epochs with `patience=2` and `lr=3e-5`. Library: PyTorch + Transformers.
- **Ensemble: Baseline + Transformer (`src/intent/models/ensemble.py`)** — Probability blend `alpha * p_transformer + (1 - alpha) * p_baseline`, where `alpha` is tuned on `validation` only. The selected frozen model pairs `baseline` with `muril_e12`.

## Results

Dataset card reference: a small fastText model reports **0.754** test accuracy, **0.749** macro F1, and **0.455** out-of-scope recall.

### Frozen Model Decision
- **Selected & frozen:** **`ens_muril_e12`** (`TF-IDF Baseline + google/muril-base-cased`, `epochs=12`, `patience=2`, `lr=3e-5`, `alpha` tuned on validation).
- **Routing policy:** Low confidence (`confidence < threshold`) returns **`"handoff"`** in `api/app.py` and is never relabelled as `out_of_scope`.
- **Provisional threshold:** **`0.50`** is the average of the per-seed ~75% coverage thresholds (`0.53`, `0.52`, `0.44` → mean `0.497`); it has **not yet been checked as a single fixed value**. Confirm on `human_dev.csv`.

### 1. Final 3-Seed Validation Comparison (`n=794`, seeds `42, 123, 2027`, matched ~75% coverage, Kaggle)

*Note: **MuRIL had 12 epochs**; **BanglishBERT ensemble had 5 epochs**. All selection was done on `validation` only — `test` was not read.*

| Model | Epochs | Macro F1 | `bl` F1 | Coverage | Answered Acc | `bl` Ans Acc | OOS → `out_of_scope` | OOS → `handoff` | OOS → Wrong | ms/msg (CPU) | Thr (~75%) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Baseline (TF-IDF + LogReg) | — | 0.780 ± 0.000 | 0.821 ± 0.000 | 0.752 ± 0.000 | 0.898 ± 0.000 | 0.901 ± 0.000 | 0.262 ± 0.000 | 0.623 ± 0.000 | 0.115 ± 0.000 | 2.61 ± 0.11 | 0.350 ± 0.000 |
| BanglishBERT | 5 | 0.785 ± 0.008 | 0.710 ± 0.013 | 0.752 ± 0.001 | 0.914 ± 0.011 | 0.851 ± 0.054 | 0.388 ± 0.090 | 0.546 ± 0.066 | 0.066 ± 0.075 | 52.54 ± 0.49 | 0.820 ± 0.167 |
| Ensemble (Baseline + BanglishBERT) | 5 | 0.834 ± 0.002 | **0.835 ± 0.019** | 0.748 ± 0.003 | 0.921 ± 0.003 | 0.914 ± 0.004 | 0.257 ± 0.010 | 0.656 ± 0.033 | 0.087 ± 0.025 | 55.91 ± 0.77 | 0.407 ± 0.021 |
| MuRIL (`google/muril-base-cased`) | 12 | 0.836 ± 0.010 | 0.794 ± 0.003 | 0.748 ± 0.007 | 0.899 ± 0.004 | 0.854 ± 0.004 | **0.568 ± 0.068** | 0.344 ± 0.028 | 0.087 ± 0.081 | 50.32 ± 0.74 | 0.810 ± 0.061 |
| **Ensemble (Baseline + MuRIL)** | **12** | **0.851 ± 0.009** | 0.827 ± 0.011 | 0.750 ± 0.003 | **0.942 ± 0.005** | **0.922 ± 0.004** | 0.295 ± 0.057 | 0.656 ± 0.043 | **0.049 ± 0.016** | **53.44 ± 0.69** | **0.497 ± 0.049** |

Why **`ens_muril_e12`** was kept over `muril_e12` alone and `ens_banglishbert_e5`:
- Answered accuracy (~75% coverage): **`0.942 ± 0.005`** (`+0.043` over `muril_e12`, `+0.022` over `ens_banglishbert_e5`).
- Banglish answered accuracy (~75% coverage): **`0.922 ± 0.004`** (`+0.068` over `muril_e12`, `+0.008` over `ens_banglishbert_e5`).
- Off-topic wrongly answered: **`0.049 ± 0.016`** (vs `0.087` for both `muril_e12` and `ens_banglishbert_e5`).
- Unthresholded macro F1: **`0.851 ± 0.009`** (`+0.015` over `muril_e12`, `+0.017` over `ens_banglishbert_e5`).
- CPU latency: **`53.44 ± 0.69 ms/msg`** (`+3.1 ms` over `muril_e12` alone).

### 2. Earlier Test Results (`n=806`, pre-freeze `e5` models; thresholds tuned on `validation`, Colab)

| Model | Seeds | Thr | Accuracy | Macro F1 | Human-test F1 | OOS recall | False fallback | ms/message (CPU) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Baseline (TF-IDF + LogReg) | 1 | 0.15 | 0.793 | 0.790 | — | 0.531 | 0.042 | 2.38 |
| BiLSTM (from scratch) | 1 | 0.50 | 0.574 | 0.590 | — | 0.633 | 0.215 | 1.17 |
| BanglishBERT (`e5`) | 1 | 0.70 | 0.835 | 0.836 | — | 0.531 | 0.067 | 92.90 |
| Ensemble (Baseline + BanglishBERT `e5`) | 3 | 0.25 | 0.833 ± 0.008 | 0.834 ± 0.004 | — | 0.735 ± 0.089 | 0.065 ± 0.021 | 97.96 ± 1.05 |

The test split had been viewed before MuRIL was selected, so a later MuRIL test score is not a fully clean measure.

**Ensemble (`e5`) per-script test macro F1 (3-seed mean ± std):** `bl` `0.778 ± 0.021` · `bn` `0.838 ± 0.021` · `en` `0.853 ± 0.010` · `mx` `0.925 ± 0.010`.

### 3. Ablations & Dropped Experiments

- **BiLSTM word dropout (`p=0.1`, 3 seeds):** Improved val macro F1 from `0.570 ± 0.005` to **`0.665 ± 0.008`** (`+0.096`) — **kept** for BiLSTM.
- **BanglishBERT `epochs: 5 → 12` (Colab, 3 seeds before reset):** `0.803 ± 0.008` val macro F1 (`s42` `0.809`, `s123` `0.804`, `s2027` `0.794`).
- **Banglish spelling augmentation (3 seeds):** Inconsistent — `0.790 ± 0.017` vs `0.785 ± 0.008` on BanglishBERT; hurt baseline (`0.780 → 0.772`) and ensemble (`0.834 → 0.826`) — **dropped**.
- **`xlm-roberta-base` (1 seed):** `0.803` val macro F1 (`en` `0.845`, `bl` `0.690`, `false_fallback` `0.010`) — kept as a recorded experiment.
- **BUET normalizer (`csebuetnlp/normalizer`):** Changed **`0 of 5,432`** training messages after `preprocess.normalize()` (`0.793` exact tie) — **dropped**.
- **MuRIL `epochs=5` (1 seed):** Under-converged (`train_loss=1.394`, `val_macro_f1=0.709`) — superseded by `epochs=12`.

## Limitations

- **Synthetic training data:** `Badhon/BanglaEComIntent` is built from templates, so real-world generalization is unmeasured until `human_test.csv` is evaluated.
- **Epoch mismatch in comparison:** In the 3-seed Kaggle validation table, MuRIL was trained for `12` epochs while the BanglishBERT ensemble was trained for `5`.
- **Provisional threshold:** `0.50` is the mean of three per-seed thresholds (`0.53`, `0.52`, `0.44`), not yet evaluated as a single fixed value.
- **Test split exposure:** The test split had been viewed before MuRIL was selected, so a later MuRIL test score is not a fully clean measure.
- **Non-commercial licence:** `Badhon/BanglaEComIntent` is gated under **CC BY-NC-SA 4.0**. Do not commit dataset CSVs, raw error CSVs, or derived checkpoints publicly.
- **Small seed count:** Final comparisons use 3 seeds (`42, 123, 2027`); differences should be confirmed on human-written data.

## Setup & commands

Install dependencies (editable install):

```bash
pip install -e ".[dl,dev]"
```

Run tests, download data, and verify splits:

```bash
pytest -q
hf auth login
python scripts/get_data.py
python -m intent.check_data
```

Rebuild the selected model (`ens_muril_e12`), run the confidence/handoff report, or start the API:

```bash
python scripts/train_selected.py --seeds 42 123 2027
python scripts/confidence_report.py --split validation --seeds 42 123 2027
MODEL=ensemble ARTIFACTS_DIR=artifacts/ens_muril_e12_s42 THRESHOLD=0.50 uvicorn api.app:app
```

PowerShell form for starting the API:

```powershell
$env:MODEL="ensemble"; $env:ARTIFACTS_DIR="artifacts/ens_muril_e12_s42"; $env:THRESHOLD="0.50"; uvicorn api.app:app
```

## Project map

```text
banglish-intent-classifier/
├── .github/workflows/
│   └── ci.yml                    # GitHub Actions CI (ruff + pytest)
├── .gitignore                    # ignores data CSVs, models, zips, caches
├── pyproject.toml                # package metadata and optional extras
├── configs/
│   └── default.yaml              # default settings
├── data/
│   └── README.md                 # dataset info and human collection rules (CSVs gitignored)
├── notebook/
│   ├── scratchpad_final_version.ipynb  # Kaggle GPU runner template
│   └── notebook828f896265.ipynb        # completed Kaggle 3-seed run (outputs cleared)
├── scripts/
│   ├── get_data.py               # download CSV splits directly from Hugging Face
│   ├── experiments.py            # multi-seed validation experiment runner
│   ├── train_selected.py         # rebuilds selected Baseline + MuRIL e12 ensemble
│   └── confidence_report.py      # coverage / answered acc / handoff report
├── src/intent/
│   ├── augment.py                # Banglish spelling augmentation (train only)
│   ├── check_data.py             # leakage and label conflict checks
│   ├── data.py                   # split loading and label mapping
│   ├── evaluate.py               # metrics, error CSVs, confusion matrices, CPU latency
│   ├── metrics.py                # accuracy, macro F1, OOS recall, false fallback
│   ├── preprocess.py             # text cleaning and Bangla-safe tokenization
│   ├── train.py                  # training CLI (supports extra_train & augment_bl)
│   ├── tune_threshold.py         # confidence cut-off sweep
│   └── models/
│       ├── baseline.py           # TF-IDF + Logistic Regression
│       ├── bilstm.py             # PyTorch BiLSTM (with word_dropout)
│       ├── transformer.py        # BanglishBERT / MuRIL / XLM-R fine-tuning
│       ├── ensemble.py           # baseline + transformer probability blend
│       └── torch_utils.py        # shared PyTorch training loop
├── api/
│   └── app.py                    # FastAPI service with handoff routing
├── tests/
│   └── test_pipeline.py          # 8 unit tests (incl. handoff routing)
└── README.md
```

## Deliverables & roadmap

- [x] Clean repo with leakage checks, preprocessing, unit tests (`8 passed`), and multi-seed runner
- [x] Baseline, BiLSTM (+ `word_dropout`), BanglishBERT, XLM-R, MuRIL, and Baseline + MuRIL ensemble experiments
- [x] Confidence / handoff report on `validation` (separate `"handoff"` outcome)
- [x] FastAPI service (`api/app.py`) returning `"handoff"` below threshold
- [ ] Add `data/extra_train.csv` and update `check_data.py` to check it against all eval splits
- [ ] Create `data/human_dev.csv` and `data/human_test.csv`
- [ ] Confirm a single fixed `handoff` threshold on `human_dev.csv`
- [ ] Run one-time `human_test.csv` evaluation and written error analysis
- [ ] Test `api/app.py` locally with the winning `ens_muril_e12` checkpoint
