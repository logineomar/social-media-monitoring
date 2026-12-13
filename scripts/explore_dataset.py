
import pandas as pd

# Load Arabic datasets
ar_train = pd.read_json(
    "dataset/data/arabic/train.jsonl", lines=True
)
ar_val = pd.read_json(
    "dataset/data/arabic/validation.jsonl", lines=True
)
ar_test = pd.read_json(
    "dataset/data/arabic/test.jsonl", lines=True
)

# Load English datasets
en_train = pd.read_json(
    "dataset/data/english/train.jsonl", lines=True
)
en_val = pd.read_json(
    "dataset/data/english/validation.jsonl", lines=True
)
en_test = pd.read_json(
    "dataset/data/english/test.jsonl", lines=True
)

# Display dataset sizes
print("Arabic Dataset:")
print("Training:", len(ar_train))
print("Validation:", len(ar_val))
print("Testing:", len(ar_test))

print("\nEnglish Dataset:")
print("Training:", len(en_train))
print("Validation:", len(en_val))
print("Testing:", len(en_test))

# Display sample records
print("\nArabic Samples:")
print(ar_train.head())

print("\nEnglish Samples:")
print(en_train.head())

# Display column names
print("\nArabic Columns:")
print(ar_train.columns.tolist())

print("\nEnglish Columns:")
print(en_train.columns.tolist())

# Check sentiment labels
print("\nArabic Labels:")
print(ar_train["label"].value_counts())

print("\nEnglish Labels:")
print(en_train["label"].value_counts())

# Check missing values
print("\nArabic Missing Values:")
print(ar_train.isnull().sum())

print("\nEnglish Missing Values:")
print(en_train.isnull().sum())

# Check duplicates
print("\nArabic Duplicates:", ar_train.duplicated().sum())
print("English Duplicates:", en_train.duplicated().sum())
