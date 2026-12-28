# Data

CSV files here are ignored by git.

## Public dataset
[BanglaEComIntent](https://huggingface.co/datasets/Badhon/BanglaEComIntent): synthetic, gated,
CC BY-NC-SA 4.0 (non-commercial). Downloaded automatically after `hf auth login`,
or place `train.csv`, `validation.csv`, `test.csv` here.

## Your human-written set
Create `human_dev.csv` (for tuning) and `human_test.csv` (read once, at the end):

    text,intent,script
    <message>,order_status,bl

`script`: bn (Bangla), en (English), bl (Banglish), mx (mixed).

Rules:
- Read the dataset's LABELING.md first and follow its tie-break rules.
- Collect messages people write fresh. Do not copy or lightly edit dataset rows.
- No names, phone numbers, addresses, order IDs or real customer chats.
- Keep each writer's messages in only one of the two files.
- Aim for at least 10 messages per intent in each file.
