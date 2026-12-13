
import pandas as pd
from pathlib import Path

# Create output folder
Path("dataset/processed").mkdir(
    parents=True, exist_ok=True
)

splits = ["train", "validation", "test"]

combined = {}

for split in splits:

    # Load Arabic dataset
    ar = pd.read_json(
        f"dataset/data/arabic/{split}.jsonl",
        lines=True
    )

    # Load English dataset
    en = pd.read_json(
        f"dataset/data/english/{split}.jsonl",
        lines=True
    )

    # Add language column
    ar["language"] = "ar"
    en["language"] = "en"

    # Combine Arabic and English
    df = pd.concat(
        [ar, en], ignore_index=True
    )

    # Add sentiment names
    df["sentiment"] = df["label"].map({
        0: "negative",
        1: "neutral",
        2: "positive"
    })

    # Shuffle the dataset
    df = df.sample(
        frac=1, random_state=42
    ).reset_index(drop=True)

    combined[split] = df

    # Save combined dataset
    df.to_csv(
        f"dataset/processed/{split}.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Display information
    print(f"\n{split.upper()} DATASET")
    print("Total samples:", len(df))
    print(df["sentiment"].value_counts())

    print("Missing values:")
    print(df.isnull().sum())

    print("Sample records:")
    print(df.head())

# Check overlapping text between splits
print("\nDATA LEAKAGE CHECK")

for first, second in [
    ("train", "validation"),
    ("train", "test"),
    ("validation", "test")
]:
    overlap = set(combined[first]["text"]) & \
              set(combined[second]["text"])

    print(f"{first} vs {second}: {len(overlap)}")

print("\nDatasets prepared successfully!")
