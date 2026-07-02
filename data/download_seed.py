from __future__ import annotations

import argparse
from pathlib import Path

from hw_cnn_eeg_emotion.config import REPO_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description="Show where to place the SEED-VII dataset files.")
    parser.add_argument(
        "--expected-zip",
        type=Path,
        default=REPO_ROOT / "SEED-VII.zip",
        help="Expected location for the official feature zip.",
    )
    parser.add_argument(
        "--expected-eeg-dir",
        type=Path,
        default=REPO_ROOT / "SEED-VII_EEG_preprocessed" / "SEED-VII" / "EEG_preprocessed",
        help="Expected location for preprocessed EEG trial .mat files.",
    )
    args = parser.parse_args()

    print("SEED-VII is not publicly redistributable in this repository.")
    print(f"Place the official feature zip here: {args.expected_zip}")
    print(f"Place the preprocessed EEG trial directory here: {args.expected_eeg_dir}")
    print("If the cached features already exist under artifacts/seed_vii/feature_cache/de,")
    print("you can skip raw-data setup and use preprocess.py directly.")


if __name__ == "__main__":
    main()

