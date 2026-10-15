
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent
LABELS_FILE = PROJECT_DIR / "data" / "labels.csv"
OUTPUT_DIR = PROJECT_DIR / "data" / "splits"

# Reproducible split proportions
RANDOM_STATE = 42
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15


def main():
    # 1. Read the labels
    if not LABELS_FILE.is_file():
        raise FileNotFoundError(
            f"Labels file not found: {LABELS_FILE}"
        )

    df = pd.read_csv(LABELS_FILE)

    # 2. Validate the CSV structure
    required_columns = {"filename", "label"}
    if not required_columns.issubset(df.columns):
        raise ValueError(
            "CSV must contain 'filename' and 'label' columns."
        )

    df["filename"] = df["filename"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.lower()

    if df.empty:
        raise ValueError("labels.csv contains no recordings.")

    if df["filename"].duplicated().any():
        raise ValueError("Duplicate filenames found in labels.csv.")

    if not set(df["label"]).issubset({"normal", "abnormal"}):
        raise ValueError(
            "Labels must be 'normal' or 'abnormal'."
        )

    # 3. Verify that audio files exist
    missing = [
        filename for filename in df["filename"]
        if not Path(filename).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} audio files are missing. "
            f"Example: {missing[0]}"
        )

    # 4. Split off the test set (15%)
    train_val, test = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )

    # 5. Split the remaining data into train and validation
    # Validation is 15% of the complete dataset.
    validation_fraction = VALIDATION_SIZE / (1 - TEST_SIZE)

    train, validation = train_test_split(
        train_val,
        test_size=validation_fraction,
        random_state=RANDOM_STATE,
        stratify=train_val["label"],
    )

    # 6. Save the split CSV files
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    splits = {
        "train.csv": train,
        "validation.csv": validation,
        "test.csv": test,
    }

    for filename, split_df in splits.items():
        output_file = OUTPUT_DIR / filename
        split_df.to_csv(output_file, index=False)

        print(f"\n{filename}: {len(split_df)} recordings")
        print(split_df["label"].value_counts().to_string())
        print(f"Saved to: {output_file}")

    print("\nDataset split completed successfully.")


if __name__ == "__main__":
    main()
