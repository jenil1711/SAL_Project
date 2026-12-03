
from pathlib import Path
import tarfile
import urllib.request

from datasets import load_dataset, Audio, load_from_disk


# ============================================================
# CONFIGURATION
# ============================================================

PARENT_DIR = Path("/home/jenil/lma/sal/datasets/")

DATASETS = {
    "tiny_stress": "slprl/TinyStress-15K",
    "expresso": "shangeth/expresso",
}

EMPHASSESS_URL = (
    "https://dl.fbaipublicfiles.com/"
    "speech_expressivity_evaluation/EmphAssess/"
    "EmphAssess_Dataset.tar.gz"
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def download_hf_dataset(dataset_id, output_dir, config=None):
    """
    Download a Hugging Face dataset and save it locally.

    Existing datasets are loaded from disk instead of
    downloading them again.
    """

    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print(f"DATASET: {dataset_id}")
    print("=" * 60)

    if config:
        print(f"Configuration: {config}")

    # Skip download if dataset already exists.
    if (output_dir / "dataset_dict.json").exists():

        print(f"Dataset already exists: {output_dir}")
        print("Loading existing dataset from disk...")

        dataset = load_from_disk(str(output_dir))

    else:

        print("Downloading dataset...")

        if config:
            dataset = load_dataset(
                dataset_id,
                name=config,
            )
        else:
            dataset = load_dataset(dataset_id)

        print("Saving dataset to disk...")

        dataset.save_to_disk(str(output_dir))

        print(f"Saved to: {output_dir}")

    # Print dataset information.
    print("\nDataset information:")

    total_rows = 0

    for split_name, split in dataset.items():

        total_rows += len(split)

        print(
            f"{split_name}: {len(split):,} samples | "
            f"Columns: {split.column_names}"
        )

    print(f"\nTotal samples: {total_rows:,}")

    return dataset


def inspect_tiny_stress(dataset):
    """
    Validate TinyStress and inspect one example.

    Audio decoding is disabled to avoid requiring torchcodec.
    """

    print("\n" + "=" * 60)
    print("TINY STRESS VALIDATION")
    print("=" * 60)

    required_columns = {
        "audio",
        "transcription",
        "emphasis_indices",
    }

    # Validate columns.
    for split_name, split in dataset.items():

        missing = required_columns - set(split.column_names)

        if missing:
            raise RuntimeError(
                f"TinyStress {split_name} missing columns: "
                f"{sorted(missing)}"
            )

    print("Required columns verified.")

    # Validate standard split sizes.
    if "train" in dataset and "test" in dataset:

        train_size = len(dataset["train"])
        test_size = len(dataset["test"])

        print(f"Train samples: {train_size:,}")
        print(f"Test samples:  {test_size:,}")

        if train_size != 15000 or test_size != 1000:
            print("WARNING: Published split sizes differ.")

    # Disable automatic audio decoding.
    train_dataset = dataset["train"].cast_column(
        "audio",
        Audio(decode=False),
    )

    # Inspect one example.
    if len(train_dataset) > 0:

        example = train_dataset[0]

        transcription = example["transcription"]
        indices = example["emphasis_indices"]

        words = transcription.split()

        emphasized_words = [
            words[i]
            for i in indices
            if isinstance(i, int) and 0 <= i < len(words)
        ]

        print("\nExample:")
        print("Transcription:", transcription)
        print("Emphasis indices:", indices)
        print("Emphasized words:", emphasized_words)

        print("Audio information:", example["audio"])

    print("\nTinyStress validation completed.")


def download_emphassess(output_dir):
    """
    Download and safely extract the official EmphAssess dataset.
    """

    output_dir.mkdir(parents=True, exist_ok=True)

    archive_path = output_dir / "EmphAssess_Dataset.tar.gz"

    print("\n" + "=" * 60)
    print("EMPHASSESS DOWNLOAD")
    print("=" * 60)

    # Download archive if not already present.
    if not archive_path.exists():

        print("Downloading official EmphAssess dataset...")

        urllib.request.urlretrieve(
            EMPHASSESS_URL,
            archive_path,
        )

        print("Download completed.")

    else:

        print("Archive already exists. Skipping download.")

    # Check whether extraction is already complete.
    extracted_files = [
        p for p in output_dir.rglob("*")
        if p.is_file() and p != archive_path
    ]

    if extracted_files:

        print("Extracted files already exist. Skipping extraction.")

    else:

        print("Extracting EmphAssess archive...")

        root = output_dir.resolve()

        with tarfile.open(archive_path, "r:gz") as tar:

            # Validate all archive members before extraction.
            for member in tar.getmembers():

                target = (output_dir / member.name).resolve()

                if not target.is_relative_to(root):
                    raise RuntimeError(
                        f"Unsafe archive path: {member.name}"
                    )

                if member.issym() or member.islnk():
                    raise RuntimeError(
                        f"Links are not allowed in archive: "
                        f"{member.name}"
                    )

            tar.extractall(output_dir)

        print("Extraction completed.")

    print(f"\nEmphAssess saved to: {output_dir}")

    print("\nEmphAssess files:")

    for path in sorted(output_dir.rglob("*")):

        if path.is_file() and path != archive_path:

            print(f"  {path.relative_to(output_dir)}")


# ============================================================
# MAIN
# ============================================================

def main():

    PARENT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("SPEECH DATASET DOWNLOAD")
    print("=" * 60)

    print(f"Dataset root: {PARENT_DIR.resolve()}")

    # --------------------------------------------------------
    # 1. TinyStress-15K
    # --------------------------------------------------------

    tiny_dir = PARENT_DIR / "TinyStress-15K"

    tiny_dataset = download_hf_dataset(
        dataset_id=DATASETS["tiny_stress"],
        output_dir=tiny_dir,
    )

    inspect_tiny_stress(tiny_dataset)

    # --------------------------------------------------------
    # 2. EmphAssess
    # --------------------------------------------------------

    emphassess_dir = PARENT_DIR / "EmphAssess"

    download_emphassess(emphassess_dir)

    # --------------------------------------------------------
    # 3. Expresso - READ
    # --------------------------------------------------------

    expresso_read_dir = (
        PARENT_DIR / "Expresso" / "read"
    )

    download_hf_dataset(
        dataset_id=DATASETS["expresso"],
        config="read",
        output_dir=expresso_read_dir,
    )

    # --------------------------------------------------------
    # 4. Expresso - CONVERSATIONAL
    # --------------------------------------------------------

    expresso_conv_dir = (
        PARENT_DIR / "Expresso" / "conversational"
    )

    download_hf_dataset(
        dataset_id=DATASETS["expresso"],
        config="conversational",
        output_dir=expresso_conv_dir,
    )

    # --------------------------------------------------------
    # COMPLETION
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("ALL DATASETS PROCESSED SUCCESSFULLY")
    print("=" * 60)

    print(f"\nDataset root: {PARENT_DIR.resolve()}")

    print("""
Expected directory structure:

datasets/
|
|-- TinyStress-15K/
|   |-- train/
|   |-- test/
|   |-- dataset_dict.json
|
|-- EmphAssess/
|   |-- EmphAssess_Dataset.tar.gz
|   |-- gold_df.json
|   |-- speech audio files
|
|-- Expresso/
    |
    |-- read/
    |   |-- train/
    |   |-- dev/
    |   |-- test/
    |   |-- dataset_dict.json
    |
    |-- conversational/
        |-- train/
        |-- dev/
        |-- test/
        |-- dataset_dict.json
""")

    print("Download complete!")


if __name__ == "__main__":
    main()
