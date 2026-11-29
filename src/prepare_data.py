"""
Prepare the UCI credit card default data for modeling.

Steps:
1. Load raw data
2. Rename columns and drop duplicate records
3. Merge undocumented category codes
4. Add simple behavior features
5. One-hot encode categorical variables
6. Stratified train / validation / test split (70 / 15 / 15)
7. Save processed files to data/processed/

Run from the repo root:  python src/prepare_data.py
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# ----- Settings -----
RANDOM_STATE = 42   # fixed seed so every teammate gets the same split
TEST_SIZE = 0.15
VAL_SIZE = 0.15

# Paths are built from this file's location, so the script works from any folder
ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "UCI_Credit_Card.csv"
OUT_DIR = ROOT / "data" / "processed"

PAY_COLS = [f"PAY_{i}" for i in range(1, 7)]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
CAT_COLS = ["SEX", "EDUCATION", "MARRIAGE"]
TARGET = "default"


def clean(df):
    """Rename columns, drop duplicate records, and merge undocumented codes."""
    df = df.rename(columns={"PAY_0": "PAY_1", "default.payment.next.month": TARGET})

    # Drop rows identical in every column except ID (done before recoding
    # so the count matches the data quality audit)
    before = len(df)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "ID"], keep="first")
    print(f"Dropped {before - len(df)} duplicate rows")

    # Merge undocumented codes into the existing 'others' category
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def add_features(df):
    """Add behavior features built only from Apr-Sep 2005 data (no leakage)."""
    df = df.copy()
    # Share of the credit limit used in the most recent month (September)
    df["UTIL_1"] = df["BILL_AMT1"] / df["LIMIT_BAL"]
    # Average share of the credit limit used over six months
    df["UTIL_AVG"] = df[BILL_COLS].mean(axis=1) / df["LIMIT_BAL"]
    # Number of months (out of six) with a payment delay
    df["N_MONTHS_DELAYED"] = (df[PAY_COLS] > 0).sum(axis=1)
    # Worst repayment status over six months
    df["MAX_DELAY"] = df[PAY_COLS].max(axis=1)
    return df


def encode(df):
    """One-hot encode categorical variables (first level dropped as baseline)."""
    return pd.get_dummies(df, columns=CAT_COLS, drop_first=True, dtype=int)


def split(df):
    """Stratified 70/15/15 split so each part keeps the same default rate."""
    train_val, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=RANDOM_STATE
    )
    # Validation share of the remaining data, so it is 15% of the full data
    val_share = VAL_SIZE / (1 - TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=val_share, stratify=train_val[TARGET],
        random_state=RANDOM_STATE
    )
    return train, val, test


def main():
    df = pd.read_csv(RAW_PATH)
    print(f"Raw data: {df.shape}")

    df = clean(df)
    df = add_features(df)
    df = encode(df)

    train, val, test = split(df)

    # Save the three parts
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(OUT_DIR / f"{name}.csv", index=False)
        print(f"{name:5s}: {len(part):6d} rows, default rate = {part[TARGET].mean():.4f}")

    print(f"Columns ({df.shape[1]}): {list(df.columns)}")


if __name__ == "__main__":
    main()