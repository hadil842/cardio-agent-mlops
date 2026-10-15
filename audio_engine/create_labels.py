
from pathlib import Path
import csv

# Dataset location
DATA_DIR = Path("data/ourdataset/train")

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg"}

FOLDERS = {
    "normal": "normal",
    "abnormal": "abnormal",
}

rows = []

for folder_name, label in FOLDERS.items():
    folder = DATA_DIR / folder_name

    if not folder.is_dir():
        raise FileNotFoundError(
            f"Folder not found: {folder.resolve()}"
        )

    for file_path in sorted(folder.rglob("*")):
        if file_path.is_file() and file_path.suffix.lower() in AUDIO_EXTENSIONS:
            rows.append({
                "filename": file_path.resolve().as_posix(),
                "label": label,
            })

if not rows:
    raise ValueError("No audio files found in the dataset folders.")

output_file = Path("data/labels.csv")

with output_file.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["filename", "label"])
    writer.writeheader()
    writer.writerows(rows)

print(f"CSV created: {output_file.resolve()}")
print(f"Normal files: {sum(r['label'] == 'normal' for r in rows)}")
print(f"Abnormal files: {sum(r['label'] == 'abnormal' for r in rows)}")
print(f"Total files: {len(rows)}")
