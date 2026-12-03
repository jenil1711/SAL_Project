#!/usr/bin/env python3
"""Local ProWhiStress English reproduction runner.

Runs the official ProWhistress-en training entry point on the local TinyStress-15K
Arrow DatasetDict, then evaluates each trained seed on TinyStress test, EmphAssess,
and the labeled Expresso read/default-emphasis subset.

The public repository currently needs small compatibility fixes for undefined
model-constructor variables, one malformed checkpoint-resume indentation, and
local audio/data loading. This script backs up the affected files before making
idempotent patches. It uses soundfile to decode WAV/FLAC bytes and avoids a
TorchCodec dependency.

Run from the ProWhistress-en directory or pass --repo.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import traceback
from pathlib import Path
from typing import Any

BASE_DEFAULT = Path("/home/jenil/lma/sal")
RUN_LOG_PATH: Path | None = None
RUN_ROOT_PATH: Path | None = None


def resolve_repo(base: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        selected = explicit.expanduser().resolve()
        if (selected / "whistress").is_dir():
            return selected
        for child in (selected / "ProWhistress-en", selected / "ProWhistress/ProWhistress-en"):
            if (child / "whistress").is_dir():
                return child.resolve()
        return selected
    candidates = [base / "ProWhistress/ProWhistress-en", base / "ProWhistress"]
    for candidate in candidates:
        if (candidate / "whistress").is_dir():
            return candidate.resolve()
    return candidates[0].resolve()

def cast_audio_16k(dataset):
    from datasets import Audio, DatasetDict
    if isinstance(dataset, DatasetDict):
        return DatasetDict({k: v.cast_column("audio", Audio(sampling_rate=16000, decode=False))
                            if "audio" in v.column_names else v for k, v in dataset.items()})
    if "audio" in dataset.column_names:
        return dataset.cast_column("audio", Audio(sampling_rate=16000, decode=False))
    return dataset


def parse_expresso_emphasis(text: str):
    """Remove *markup* and return whitespace-word indices overlapped by marked spans."""
    matches = list(re.finditer(r"\*([^*]+)\*", text or ""))
    if not matches:
        return " ".join((text or "").split()), []
    output = []
    marked_ranges = []
    cursor = 0
    clean_len = 0
    for match in matches:
        before = text[cursor:match.start()]
        output.append(before)
        clean_len += len(before)
        marked_text = match.group(1)
        start = clean_len
        output.append(marked_text)
        clean_len += len(marked_text)
        marked_ranges.append((start, clean_len))
        cursor = match.end()
    output.append(text[cursor:])
    clean = "".join(output)
    word_spans = list(re.finditer(r"\S+", clean))
    indices = [i for i, word in enumerate(word_spans)
               if any(word.start() < end and word.end() > start for start, end in marked_ranges)]
    return clean.strip(), indices


def load_expresso_dataset(root: Path):
    from datasets import Audio, Dataset, DatasetDict, Features, Sequence as HFSequence, Value, load_from_disk
    read_root = root / "read" if (root / "read").is_dir() else root
    if not (read_root / "dataset_dict.json").is_file():
        raise FileNotFoundError(f"Expresso read DatasetDict not found: {read_root / 'dataset_dict.json'}")
    read_ds = load_from_disk(str(read_root))
    if hasattr(read_ds, "items"):
        read_ds = DatasetDict({k: v.cast_column("audio", Audio(sampling_rate=16000, decode=False))
                               if "audio" in v.column_names else v for k, v in read_ds.items()})
    if not hasattr(read_ds, "keys"):
        raise TypeError(f"Expected Expresso read DatasetDict at {read_root}, got {type(read_ds)}")
    records_by_split = {}
    for split in ("train", "dev", "test"):
        if split not in read_ds:
            continue
        source = read_ds[split]
        if "audio" not in source.column_names or "text" not in source.column_names:
            raise ValueError(f"Expresso {split} split must contain audio and text; columns={source.column_names}")
        selected = []
        for row in source:
            text = str(row.get("text", ""))
            substyle = str(row.get("substyle", ""))
            clean, emphasis_indices = parse_expresso_emphasis(text)
            # Only the default-emphasis task has word-level targets; other styles are not stress labels.
            if "emphasis" not in substyle.lower() and not emphasis_indices:
                continue
            if not emphasis_indices:
                continue
            selected.append({
                "id": str(row.get("id", f"expresso_{split}_{len(selected)}")),
                "transcription": clean,
                "emphasis_indices": emphasis_indices,
                "audio": row["audio"],
            })
        records_by_split[split] = Dataset.from_list(selected, features=Features({
            "id": Value("string"), "transcription": Value("string"),
            "emphasis_indices": HFSequence(Value("int64")),
            "audio": Audio(sampling_rate=16000, decode=False),
        }))
    if "train" not in records_by_split or len(records_by_split["train"]) == 0:
        raise RuntimeError("No marked default-emphasis examples found in Expresso read/train. Check whether text retains *emphasis* markers.")
    if "test" not in records_by_split or len(records_by_split["test"]) == 0:
        raise RuntimeError("No marked default-emphasis examples found in Expresso read/test; cannot report a held-out score.")
    return DatasetDict(records_by_split)


def log(msg: str) -> None:
    line = f"[{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if RUN_LOG_PATH is not None:
        RUN_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with RUN_LOG_PATH.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")


def backup_once(path: Path) -> None:
    backup = path.with_name(path.name + ".pre_prowhistress_runner.bak")
    if not backup.exists():
        shutil.copy2(path, backup)
        log(f"Backup created: {backup}")


def replace_once(path: Path, old: str, new: str, description: str) -> None:
    source = path.read_text(encoding="utf-8")
    if new in source:
        log(f"Already patched: {description}")
        return
    if old not in source:
        raise RuntimeError(
            f"Could not find expected source block for patch: {description}\n"
            f"File: {path}\nPlease compare this repository version with the official source."
        )
    backup_once(path)
    path.write_text(source.replace(old, new, 1), encoding="utf-8")
    log(f"Patched: {description}")


def patch_decoder_source_layer(path: Path) -> None:
    """Define and clamp source_layer_idx before the decoder-layer lookup.

    Match the actual lookup rather than a brittle complete source block. If an
    older guard referring to the undefined variable appears between the layer
    count and lookup, replace that guard as well.
    """
    source = path.read_text(encoding="utf-8")
    marker = "source_layer_idx = int(self.layer_for_head)"
    if marker in source:
        log("Already patched: define decoder source layer before copying the pretrained decoder block")
        return

    lookup = re.compile(
        r"(?m)^(?P<indent>[ \t]*)source_layer\s*=\s*"
        r"self\.whisper_model\.model\.decoder\.layers\[\s*source_layer_idx\s*\]\s*$"
    )
    match = lookup.search(source)
    if not match:
        nearby = [line for line in source.splitlines() if "source_layer" in line or "additional_decoder_block" in line]
        raise RuntimeError(
            "Could not locate the decoder source-layer lookup in model.py. "
            "Expected a statement equivalent to `source_layer = "
            "self.whisper_model.model.decoder.layers[source_layer_idx]`.\n"
            f"File: {path}\nRelevant lines:\n" + "\n".join(nearby[:20])
        )

    indent = match.group("indent")
    # Prefer reusing the existing decoder-layer-count line, then replace all
    # intervening lines (typically the invalid if source_layer_idx guard).
    count_pattern = re.compile(
        r"(?m)^(?P<indent>[ \t]*)num_decoder_layers\s*=\s*"
        r"len\(self\.whisper_model\.model\.decoder\.layers\)\s*$"
    )
    counts = [m for m in count_pattern.finditer(source, 0, match.start())]
    index_code = (
        f"{indent}source_layer_idx = int(self.layer_for_head)\n"
        f"{indent}if source_layer_idx < 0:\n"
        f"{indent}    source_layer_idx += num_decoder_layers\n"
        f"{indent}source_layer_idx = max(0, min(source_layer_idx, num_decoder_layers - 1))\n"
    )
    if counts:
        count_match = counts[-1]
        count_indent = count_match.group("indent")
        # The index lines should align with the num_decoder_layers assignment.
        index_code = (
            f"{count_indent}source_layer_idx = int(self.layer_for_head)\n"
            f"{count_indent}if source_layer_idx < 0:\n"
            f"{count_indent}    source_layer_idx += num_decoder_layers\n"
            f"{count_indent}source_layer_idx = max(0, min(source_layer_idx, num_decoder_layers - 1))\n"
        )
        # Replace the old guard / whitespace between count and lookup. This
        # prevents an undefined source_layer_idx from being read before assign.
        updated = source[:count_match.end()] + "\n" + index_code + source[match.start():]
    else:
        full_code = (
            f"{indent}num_decoder_layers = len(self.whisper_model.model.decoder.layers)\n"
            + index_code
        )
        updated = source[:match.start()] + full_code + source[match.start():]

    backup_once(path)
    path.write_text(updated, encoding="utf-8")
    log("Patched: define and clamp decoder source layer before the pretrained decoder block (format-independent)")


def write_run_report(run_root: Path | None, status: str, error: str | None = None) -> None:
    """Write one human-readable report and a consolidated copy of all run logs."""
    if run_root is None or not run_root.exists():
        return
    log_files = sorted(p for p in run_root.rglob("*") if p.is_file() and
                       (p.suffix.lower() in {".log", ".txt"}) and p.name not in {"ALL_LOGS.txt", "SUMMARY.md"})
    all_logs = []
    for path in log_files:
        try:
            rel = path.relative_to(run_root)
            all_logs.append(f"\n{'=' * 90}\nFILE: {rel}\n{'=' * 90}\n")
            all_logs.append(path.read_text(encoding="utf-8", errors="replace"))
        except Exception as exc:
            all_logs.append(f"\n[Could not read {path}: {exc}]\n")
    (run_root / "ALL_LOGS.txt").write_text("".join(all_logs) or "No log files were generated.\n", encoding="utf-8")

    config_path = run_root / "metadata/config.json"
    summary_path = run_root / "summary.json"
    config_text = config_path.read_text(encoding="utf-8") if config_path.exists() else "{}"
    try:
        config = json.loads(config_text)
    except Exception:
        config = {}
    summary_text = summary_path.read_text(encoding="utf-8") if summary_path.exists() else ""
    report = [
        "# ProWhiStress reproduction run report", "",
        f"- **Status:** {status}",
        f"- **Run directory:** `{run_root}`",
        f"- **Generated:** {dt.datetime.now().isoformat(timespec='seconds')}",
        "- **Full collected logs:** `ALL_LOGS.txt`",
        "- **Live runner log:** `logs/runner.log`",
        "", "## Run configuration", "",
        "```json", json.dumps(config, indent=2), "```", "",
    ]
    if error:
        report += ["## Failure", "", "```text", error.rstrip(), "```", ""]
    if summary_text:
        report += ["## Machine-readable metrics summary", "", "```json", summary_text, "```", ""]
    if log_files:
        report += ["## Log files", ""] + [f"- `{p.relative_to(run_root)}`" for p in log_files] + [""]
    report += ["## Protocol notes", "",
               "- EmphAssess metrics are direct word-level classification against the local gold emphasis annotations; they should not be described as the paper's separate S2S-transfer/EmphaClass protocol.",
               "- Expresso scoring uses the read/default-emphasis examples with word targets parsed from marked spans. Conversational Expresso has no corresponding word-level targets and is not included in supervised metrics.",
               "- A successful preflight validates loading/feature preparation for sample rows; it does not establish that a complete training run or paper-level reproduction has succeeded.", ""]
    (run_root / "SUMMARY.md").write_text("\n".join(report), encoding="utf-8")


def patch_repository(repo: Path) -> None:
    model_py = repo / "whistress/model/model.py"
    train_py = repo / "whistress/training/train.py"
    loader_py = repo / "whistress/training/data_loader.py"
    processor_py = repo / "whistress/training/processor.py"
    for path in (model_py, train_py, loader_py, processor_py):
        if not path.is_file():
            raise FileNotFoundError(f"Expected ProWhiStress source file not found: {path}")

    # The public model.py references source_layer_idx and output_dim without
    # defining them. The intended decoder source is the configured head layer;
    # the stress head is binary (non-emphasis/emphasis).
    patch_decoder_source_layer(model_py)
    replace_once(
        model_py,
        "self.classifier = FCNN(input_dim, output_dim)",
        "self.classifier = FCNN(input_dim, 2)",
        "define the binary classifier output dimension",
    )

    # Use an explicitly configurable Whisper checkpoint. Prefer the repository's
    # local model directory if present; otherwise the caller sets the HF model ID.
    replace_once(
        train_py,
        'whisper_backbone_name = str(CURRENT_DIR.parent / "whisper_model" / "whisper-small.en")',
        'whisper_backbone_name = os.environ.get("PROWHISTRESS_WHISPER_BACKBONE", str(CURRENT_DIR.parent / "whisper_model" / "whisper-small.en"))',
        "allow selecting local/Hugging Face Whisper-small.en checkpoint",
    )
    replace_once(
        train_py,
        'dataset_name=f"{args.dataset_eval}-final-word_level",',
        "dataset_name=f\"{os.environ.get('PROWHISTRESS_EVAL_LABEL', args.dataset_eval)}-final-word_level\",",
        "label evaluation output with the actual local benchmark name",
    )

    # Fix the malformed indentation in the public checkpoint auto-resume block.
    train_source = train_py.read_text(encoding="utf-8")
    if "print(f\"🔍 Checkpoint detected automatically:" in train_source:
        bad = re.compile(
            r'(?m)^(?P<i>[ \t]*)if last_checkpoint is not None:\n'
            r'[ \t]*print\(f"🔍 Checkpoint detected automatically: \{last_checkpoint\}\. Training will resume from it\."\)\n'
            r'[ \t]*resume_from_checkpoint = last_checkpoint'
        )
        match = bad.search(train_source)
        if match:
            indent = match.group("i")
            fixed = (
                f"{indent}if last_checkpoint is not None:\n"
                f"{indent}    print(f\"🔍 Checkpoint detected automatically: {{last_checkpoint}}. Training will resume from it.\")\n"
                f"{indent}    resume_from_checkpoint = last_checkpoint"
            )
            backup_once(train_py)
            train_py.write_text(bad.sub(fixed, train_source, count=1), encoding="utf-8")
            log("Patched: checkpoint-resume indentation")
        else:
            # If the block has already been repaired, this branch is harmless.
            compile(train_source, str(train_py), "exec")

    # Keep a few periodic checkpoints instead of retaining only one.
    replace_once(
        train_py,
        "save_total_limit=1,  # Keep only the most recent checkpoint(s).",
        "save_total_limit=3,  # Retain recent/best checkpoints for reproducibility.",
        "retain up to three Trainer checkpoints per seed",
    )

    # The upstream loader treats dataset_path as an already-preprocessed
    # load_from_disk directory. Raw local datasets are supplied separately via
    # PROWHISTRESS_SOURCE_DATASET; dataset_path remains the processed output.
    replace_once(
        loader_py,
        """        if os.path.exists(save_path):\n            ds_hf_train = save_path  # Use local preprocessed dataset path\n        else:\n            ds_hf_train = \"slprl/TinyStress-15K\"  # Use HuggingFace dataset name\n""",
        """        source_override = os.environ.get(\"PROWHISTRESS_SOURCE_DATASET\")\n        if source_override:\n            ds_hf_train = source_override\n        elif os.path.exists(save_path):\n            ds_hf_train = save_path  # Use local preprocessed dataset path\n        else:\n            ds_hf_train = \"slprl/TinyStress-15K\"  # Use HuggingFace dataset name\n""",
        "allow local raw TinyStress/EmphAssess source paths",
    )

    # Replace the official audio preprocessing method with one that reads the
    # raw Parquet bytes or audio paths using soundfile. For the official
    # transcription-column experiment, Whisper decoding here is unnecessary:
    # this method is only needed to create Whisper log-mel input_features; the
    # subsequent training labels come from the supplied transcription column.
    processor_source = processor_py.read_text(encoding="utf-8")
    if "PROWHISTRESS_SOUNDFile_AUDIO_PATCH_V2" not in processor_source:
        method = textwrap.indent(textwrap.dedent(
            '''\
                def aligned_whisper_transcriptions(self, example, model):
                    # PROWHISTRESS_SOUNDFile_AUDIO_PATCH_V2
                    import io
                    import numpy as np
                    import soundfile as sf
                    from scipy.signal import resample

                    audio = example["audio"]
                    if isinstance(audio, dict) and audio.get("array") is not None:
                        audio_array = np.asarray(audio["array"], dtype=np.float32)
                        sampling_rate = int(audio.get("sampling_rate", 16000))
                    elif isinstance(audio, dict) and audio.get("bytes") is not None:
                        audio_array, sampling_rate = sf.read(
                            io.BytesIO(bytes(audio["bytes"])), dtype="float32"
                        )
                    elif isinstance(audio, dict) and audio.get("path"):
                        audio_path = str(audio["path"])
                        if not os.path.isabs(audio_path):
                            source_root = os.environ.get("PROWHISTRESS_SOURCE_DATASET", "")
                            candidates = [
                                os.path.join(source_root, audio_path),
                                os.path.join(source_root, "data", audio_path),
                                os.path.join(source_root, "read", audio_path),
                            ] if source_root else []
                            audio_path = next((p for p in candidates if os.path.isfile(p)), audio_path)
                        audio_array, sampling_rate = sf.read(audio_path, dtype="float32")
                    elif isinstance(audio, str):
                        audio_array, sampling_rate = sf.read(audio, dtype="float32")
                    else:
                        raise ValueError(
                            "Cannot decode audio example: expected array, bytes, or path; "
                            f"received keys={list(audio) if isinstance(audio, dict) else type(audio)}"
                        )

                    if audio_array.ndim == 2:
                        audio_array = audio_array.mean(axis=1)
                    if audio_array.ndim != 1 or audio_array.size == 0:
                        raise ValueError("Audio must be a non-empty mono waveform after channel mixing")
                    if sampling_rate != 16000:
                        num_samples = int(len(audio_array) * 16000 / sampling_rate)
                        if num_samples < 1:
                            raise ValueError(f"Invalid resampled audio length for sampling rate {sampling_rate}")
                        audio_array = resample(audio_array, num_samples).astype(np.float32)

                    example["input_features"] = self.processor(
                        audio_array,
                        return_tensors="pt",
                        sampling_rate=16000,
                        truncation=True,
                    ).input_features

                    # The standard run uses --transcription_column_name transcription.
                    # The repository does not filter rows by aligned_whisper_transcriptions,
                    # so generating a second Whisper transcript here is not required.
                    example["aligned_whisper_transcriptions"] = ""
                    if os.environ.get("PROWHISTRESS_COMPUTE_ALIGNMENT", "0") == "1":
                        device = next(model.whisper_model.parameters()).device
                        with torch.inference_mode():
                            token_ids = model.whisper_model.generate(
                                input_features=example["input_features"].to(device)
                            )
                        transcription_whisper = self.processor.tokenizer.batch_decode(
                            token_ids, skip_special_tokens=True
                        )[0]
                        import re
                        whisper_clean = re.sub(r"[^a-zA-Z\\'\\- ]", "", transcription_whisper)
                        source_clean = re.sub(r"[^a-zA-Z\\'\\- ]", "", example["transcription"])
                        if len(whisper_clean.lstrip().lower().split()) == len(source_clean.lstrip().lower().split()):
                            example["aligned_whisper_transcriptions"] = transcription_whisper
                    return example
            '''
        ), "    ")
        pattern = re.compile(
            r"(?m)^    def aligned_whisper_transcriptions\(self, example, model\):\n"
            r".*?(?=^    def filter_misaligned_samples\()",
            re.DOTALL,
        )
        if not pattern.search(processor_source):
            raise RuntimeError("Could not locate DSProcessor.aligned_whisper_transcriptions in processor.py")
        backup_once(processor_py)
        processor_source = pattern.sub(method + "\n", processor_source, count=1)
        processor_py.write_text(processor_source, encoding="utf-8")
        log("Patched: soundfile-based audio decoding (TorchCodec not required)")
    else:
        log("Already patched: soundfile-based audio decoding")

    # Empty emphasis-index lists are valid (no stressed word) in some benchmark
    # records. The original implementation indexes [-1] and crashes on them.
    processor_source = processor_py.read_text(encoding="utf-8")
    if "PROWHISTRESS_EMPTY_EMPHASIS_PATCH" not in processor_source:
        method = textwrap.indent(textwrap.dedent(
            '''\
                def emphasized_tokens(self, example, transcription_column_name,
                                      emphasis_indices_column_name="emphasis_indices"):
                    # PROWHISTRESS_EMPTY_EMPHASIS_PATCH
                    curr_tokenized_sentence = self.processor.tokenizer(
                        example[transcription_column_name]
                    ).input_ids
                    curr_values = example[f"map_dict_{transcription_column_name}"]["values"]
                    raw_indices = example.get(emphasis_indices_column_name, []) or []
                    valid_indices = []
                    for value in raw_indices:
                        try:
                            index = int(value)
                        except (TypeError, ValueError):
                            continue
                        if 0 <= index < len(curr_values):
                            valid_indices.append(index)
                    concatenated_values = [
                        token_id
                        for word_index in valid_indices
                        for token_id in curr_values[word_index]
                    ]
                    j = 0
                    emphasized_words = []
                    for token_id in curr_tokenized_sentence:
                        binary = 0
                        if j < len(concatenated_values) and token_id == concatenated_values[j]:
                            binary = 1
                            j += 1
                        emphasized_words.append(binary)
                    example[f"labels_head_{transcription_column_name}"] = torch.tensor(
                        emphasized_words, dtype=torch.long
                    )
                    return example
            '''
        ), "    ")
        pattern = re.compile(
            r"(?m)^    def emphasized_tokens\(self, example,.*?(?=^    def prepare_dataset\()",
            re.DOTALL,
        )
        if not pattern.search(processor_source):
            raise RuntimeError("Could not locate DSProcessor.emphasized_tokens in processor.py")
        backup_once(processor_py)
        processor_source = pattern.sub(method + "\n", processor_source, count=1)
        processor_py.write_text(processor_source, encoding="utf-8")
        log("Patched: empty/out-of-range emphasis indices")
    else:
        log("Already patched: empty/out-of-range emphasis indices")

    # Compile modified project modules before attempting model download/training.
    for path in (model_py, train_py, loader_py, processor_py):
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
    log("Repository patch + Python syntax checks passed")


def parse_json_records(path: Path) -> list[dict[str, Any]]:
    raw_text = path.read_text(encoding="utf-8-sig").strip()
    try:
        obj = json.loads(raw_text)
        if isinstance(obj, list):
            records = obj
        elif isinstance(obj, dict):
            for key in ("data", "records", "examples", "gold_df"):
                if isinstance(obj.get(key), list):
                    records = obj[key]
                    break
            else:
                if "id" in obj and "src_sentence" in obj:
                    records = [obj]
                else:
                    raise ValueError("gold_df.json parsed as an object, not a recognized record/list")
    except json.JSONDecodeError:
        records = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    if not records:
        raise ValueError(f"No annotation records found in {path}")
    return records


def locate_emphassess_audio(root: Path, record: dict[str, Any], audio_by_stem: dict[str, Path]) -> Path:
    rid = str(record.get("id", "")).strip()
    if rid in audio_by_stem:
        return audio_by_stem[rid]

    voice = str(record.get("voice", ""))
    voice_parts = voice.split("_")
    speaker_prefix = voice_parts[-1] if voice_parts else ""
    candidates = list(root.rglob(f"*{rid}*.wav")) if rid else []
    if not candidates and rid:
        suffix = rid.split("_")[-1]
        candidates = list(root.rglob(f"*{suffix}.wav"))
    if speaker_prefix:
        preferred = [p for p in candidates if p.name.startswith(speaker_prefix + "_")]
        if preferred:
            candidates = preferred
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise RuntimeError(f"Ambiguous audio match for EmphAssess id={rid}: {candidates[:5]}")
    raise FileNotFoundError(f"Could not locate WAV for EmphAssess id={rid!r} under {root}")


def load_emphassess_dataset(root: Path):
    from datasets import Audio, Dataset, DatasetDict, Features, Sequence as HFSequence, Value

    json_files = list(root.rglob("gold_df.json"))
    if len(json_files) != 1:
        raise RuntimeError(f"Expected exactly one gold_df.json under {root}; found {json_files}")
    annotations = parse_json_records(json_files[0])
    audio_by_stem = {p.stem: p for p in root.rglob("*.wav")}
    if not audio_by_stem:
        raise FileNotFoundError(f"No .wav files found under EmphAssess root: {root}")

    records = []
    missing = []
    for idx, row in enumerate(annotations):
        rid = str(row.get("id", f"emphassess_{idx:06d}"))
        sentence = row.get("src_sentence", "")
        if isinstance(sentence, (list, tuple)):
            transcription = " ".join(str(x) for x in sentence).strip()
        else:
            transcription = " ".join(str(sentence).split()).strip()
        if not transcription:
            raise ValueError(f"Empty src_sentence in EmphAssess record {rid}")
        emphasis = row.get("gold_emphasis", []) or []
        if isinstance(emphasis, str):
            try:
                emphasis = json.loads(emphasis)
            except json.JSONDecodeError:
                emphasis = [int(x) for x in re.findall(r"-?\d+", emphasis)]
        emphasis = [int(x) for x in emphasis]
        try:
            audio_path = locate_emphassess_audio(root, row, audio_by_stem)
        except FileNotFoundError:
            missing.append(rid)
            continue
        records.append({
            "id": rid,
            "transcription": transcription,
            "emphasis_indices": emphasis,
            "audio": str(audio_path),
        })
    if missing:
        raise RuntimeError(
            f"Missing audio for {len(missing)} EmphAssess records; examples: {missing[:10]}"
        )
    if len(records) != len(annotations):
        raise RuntimeError(f"EmphAssess rows/audio mismatch: {len(records)} vs {len(annotations)}")

    features = Features({
        "id": Value("string"),
        "transcription": Value("string"),
        "emphasis_indices": HFSequence(Value("int64")),
        "audio": Audio(sampling_rate=16000, decode=False),
    })
    ds = Dataset.from_list(records, features=features)
    # Evaluation mode still expects a DatasetDict with train and test splits.
    # A small train split is enough for the loader's unused 2% split operation;
    # the complete benchmark remains in test.
    small_train = ds.select(range(min(100, len(ds))))
    return DatasetDict({"train": small_train, "test": ds})


def load_raw_local_dataset(source_root: str):
    from datasets import Audio, DatasetDict, load_dataset, load_from_disk
    root = Path(source_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Local dataset source does not exist: {root}")

    if (root / "read" / "dataset_dict.json").is_file():
        log(f"Loading Expresso read/default-emphasis data from {root / 'read'}")
        return load_expresso_dataset(root)
    if list(root.rglob("gold_df.json")):
        log("Loading EmphAssess gold_df.json and associated WAV files")
        return load_emphassess_dataset(root)

    # TinyStress is now a datasets.save_to_disk DatasetDict: train/ and test/
    # contain Arrow shards, with dataset_dict.json at the dataset root.
    if (root / "dataset_dict.json").is_file():
        ds = load_from_disk(str(root))
        if isinstance(ds, DatasetDict) and "audio" in ds["train"].column_names:
            ds = DatasetDict({k: v.cast_column("audio", Audio(sampling_rate=16000, decode=False))
                              if "audio" in v.column_names else v for k, v in ds.items()})
        return ds

    # Backward compatibility with the earlier Parquet download layout.
    data_dir = root / "data"
    train_files = sorted(data_dir.glob("train-*.parquet")) if data_dir.is_dir() else []
    test_files = sorted(data_dir.glob("test-*.parquet")) if data_dir.is_dir() else []
    if train_files and test_files:
        ds = load_dataset("parquet", data_files={"train": [str(p) for p in train_files], "test": [str(p) for p in test_files]})
        return ds.cast_column("audio", Audio(sampling_rate=16000, decode=False))
    try:
        return load_from_disk(str(root))
    except Exception as exc:
        raise RuntimeError(f"Could not identify local dataset at {root} as TinyStress Arrow/Parquet, Expresso, or EmphAssess") from exc


def patch_runtime_loaders(repo: Path) -> None:
    processor_py = repo / "whistress/training/processor.py"
    helper_py = repo / "whistress/training/prowhistress_data.py"
    helper_source = r'''from __future__ import annotations
import json, re
from pathlib import Path
from collections import Counter
from datasets import Audio, Dataset, DatasetDict, Features, Sequence as HFSequence, Value, load_dataset, load_from_disk


def _parse_records(path):
    raw = path.read_text(encoding="utf-8-sig").strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, list): return obj
        if isinstance(obj, dict):
            if "id" in obj and "src_sentence" in obj: return [obj]
            for key in ("data", "records", "examples", "gold_df"):
                if isinstance(obj.get(key), list): return obj[key]
    except json.JSONDecodeError:
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    raise ValueError(f"Unsupported annotations: {path}")


def _parse_markup(text):
    matches = list(re.finditer(r"\*([^*]+)\*", text or ""))
    if not matches: return " ".join((text or "").split()), []
    chunks, spans, cursor, clean_len = [], [], 0, 0
    for match in matches:
        before = text[cursor:match.start()]; chunks.append(before); clean_len += len(before)
        marked = match.group(1); start = clean_len; chunks.append(marked); clean_len += len(marked)
        spans.append((start, clean_len)); cursor = match.end()
    chunks.append(text[cursor:]); clean = "".join(chunks)
    words = list(re.finditer(r"\S+", clean))
    ids = [i for i, w in enumerate(words) if any(w.start() < b and w.end() > a for a, b in spans)]
    return clean.strip(), ids


def _speaker(text):
    m = re.search(r"ex0([1-4])", str(text), re.I)
    return f"ex0{m.group(1)}" if m else None


def _audio_cast(ds):
    if isinstance(ds, DatasetDict):
        return DatasetDict({k: v.cast_column("audio", Audio(sampling_rate=16000, decode=False)) if "audio" in v.column_names else v for k, v in ds.items()})
    return ds.cast_column("audio", Audio(sampling_rate=16000, decode=False)) if "audio" in ds.column_names else ds


def _expresso(root):
    read_root = root / "read" if (root / "read").is_dir() else root
    read_ds = _audio_cast(load_from_disk(str(read_root)))
    rows = {}
    for split in ("train", "dev", "test"):
        if split not in read_ds: continue
        src = _audio_cast(read_ds[split]); selected = []
        for r in src:
            clean, ids = _parse_markup(str(r.get("text", "")))
            if not ids: continue
            selected.append({"id": str(r.get("id", f"expresso_{split}_{len(selected)}")), "transcription": clean,
                             "emphasis_indices": ids, "audio": r["audio"]})
        rows[split] = Dataset.from_list(selected, features=Features({"id": Value("string"), "transcription": Value("string"),
            "emphasis_indices": HFSequence(Value("int64")), "audio": Audio(sampling_rate=16000, decode=False)}))
    if "train" not in rows or len(rows["train"]) == 0 or "test" not in rows or len(rows["test"]) == 0:
        raise RuntimeError("Expresso needs marked *emphasis* examples in both read/train and read/test.")
    return DatasetDict(rows)


def _emphassess(root, json_path):
    annotations = _parse_records(json_path); wavs = sorted(root.rglob("*.wav")); by_stem = {p.stem:p for p in wavs}
    train_rows, test_rows, counts = [], [], Counter()
    for i, r in enumerate(annotations):
        rid = str(r.get("id", i)); wav = by_stem.get(rid)
        voice = str(r.get("voice", "")); speaker = _speaker(voice) or _speaker(rid)
        if wav is None:
            digits = re.search(r"(\d+)$", Path(rid).stem); target = str(int(digits.group(1))) if digits else None
            candidates = [p for p in wavs if speaker and p.name.lower().startswith(speaker) and target and (re.search(r"(\d+)$", p.stem) and str(int(re.search(r"(\d+)$", p.stem).group(1))) == target)]
            if len(candidates) != 1: raise FileNotFoundError(f"Cannot uniquely match EmphAssess id={rid}: {candidates[:5]}")
            wav = candidates[0]
        speaker = _speaker(wav.name) or speaker
        if speaker not in {"ex01", "ex02", "ex03", "ex04"}: raise ValueError(f"Cannot infer EmphAssess speaker: {wav}")
        sent = r.get("src_sentence", ""); sent = " ".join(map(str, sent)) if isinstance(sent, (list,tuple)) else " ".join(str(sent).split())
        emph = r.get("gold_emphasis", []) or []
        if isinstance(emph, str):
            try: emph=json.loads(emph)
            except json.JSONDecodeError: emph=[int(x) for x in re.findall(r"-?\d+", emph)]
        rec={"id":rid,"transcription":sent,"emphasis_indices":[int(x) for x in emph],"audio":str(wav)}
        counts[speaker]+=1
        (train_rows if speaker in {"ex03","ex04"} else test_rows).append(rec)
    if not train_rows or not test_rows: raise RuntimeError(f"EmphAssess speaker split empty: {dict(counts)}")
    features=Features({"id":Value("string"),"transcription":Value("string"),"emphasis_indices":HFSequence(Value("int64")),"audio":Audio(sampling_rate=16000,decode=False)})
    return DatasetDict({"train":Dataset.from_list(train_rows,features=features),"test":Dataset.from_list(test_rows,features=features)})


def load_raw_local_dataset(source_root):
    root=Path(source_root).expanduser().resolve()
    if not root.exists(): raise FileNotFoundError(root)
    if (root/"read"/"dataset_dict.json").is_file(): return _expresso(root)
    gold=list(root.rglob("gold_df.json"))
    if gold:
        if len(gold)!=1: raise RuntimeError(f"Expected one gold_df.json: {gold}")
        return _emphassess(root,gold[0])
    if (root/"dataset_dict.json").is_file(): return _audio_cast(load_from_disk(str(root)))
    data=root/"data"; train=sorted(data.glob("train-*.parquet")) if data.is_dir() else []; test=sorted(data.glob("test-*.parquet")) if data.is_dir() else []
    if train and test:
        return _audio_cast(load_dataset("parquet",data_files={"train":[str(p) for p in train],"test":[str(p) for p in test]}))
    try: return _audio_cast(load_from_disk(str(root)))
    except Exception as e: raise RuntimeError(f"Unsupported local dataset: {root}") from e
'''
    if helper_py.exists() and helper_py.read_text(encoding="utf-8") != helper_source:
        backup_once(helper_py)
    helper_py.write_text(helper_source, encoding="utf-8")

    source = processor_py.read_text(encoding="utf-8")
    method = """    def load_intonation_dataset(self):
        # PROWHISTRESS_LOCAL_SOURCE_DATASET_V2
        if os.path.isdir(str(self.ds_name)):
            from .prowhistress_data import load_raw_local_dataset
            return load_raw_local_dataset(str(self.ds_name))
        return load_dataset(self.ds_name, token=self.hf_token)
"""
    pattern = re.compile(r"(?m)^    def load_intonation_dataset\(self\):\n.*?(?=^    def map_words_to_tokens\()", re.DOTALL)
    if not pattern.search(source):
        raise RuntimeError("Could not locate DSProcessor.load_intonation_dataset in processor.py")
    if "PROWHISTRESS_LOCAL_SOURCE_DATASET_V2" not in source:
        backup_once(processor_py)
        source = pattern.sub(method + "\n", source, count=1)
        processor_py.write_text(source, encoding="utf-8")
    compile(helper_source, str(helper_py), "exec")
    log("Installed local dataset helper: TinyStress Arrow/Parquet, EmphAssess, Expresso read-emphasis")


def patch_all(repo: Path) -> None:
    patch_repository(repo)
    patch_runtime_loaders(repo)
    processor_py = repo / "whistress/training/processor.py"
    for p in (repo / "whistress/model/model.py", repo / "whistress/training/train.py",
              repo / "whistress/training/data_loader.py", processor_py):
        compile(p.read_text(encoding="utf-8"), str(p), "exec")
    log("All patched repository modules compile successfully")


def run_logged(command: list[str], cwd: Path, env: dict[str, str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log(f"Running: {' '.join(command)}")
    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write("COMMAND: " + " ".join(command) + "\n")
        log_file.write(f"WORKING_DIRECTORY: {cwd}\n\n")
        log_file.flush()
        proc = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            log_file.write(line)
            log_file.flush()
            print(line, end="", flush=True)
        return_code = proc.wait()
    if return_code != 0:
        raise RuntimeError(
            f"Command failed with exit code {return_code}. See complete log: {log_path}"
        )
    log(f"Completed successfully. Log: {log_path}")


def extract_last_metrics(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    text_data = path.read_text(encoding="utf-8", errors="replace")
    decoder = json.JSONDecoder()
    position = 0
    found = None
    while position < len(text_data):
        while position < len(text_data) and text_data[position].isspace():
            position += 1
        if position >= len(text_data):
            break
        try:
            item, end = decoder.raw_decode(text_data, position)
        except json.JSONDecodeError:
            position += 1
            continue
        if isinstance(item, dict) and any(k.endswith("_f1") for k in item):
            found = item
        position = max(end, position + 1)
    return found


def make_train_command(args: argparse.Namespace, output_dir: Path, dataset_path: Path, seed: int) -> list[str]:
    return [
        sys.executable, "-m", "whistress.training.train",
        "--is_train", "true",
        "--dataset_train", "tinyStress-15K",
        "--dataset_eval", "tinyStress-15K",
        "--dataset_path", str(dataset_path),
        "--output_path", str(output_dir),
        "--transcription_column_name", "transcription",
        "--d_ctx", "256",
        "--stress_encoder_layers", "3",
        "--stress_encoder_input_layer", "9",
        "--decoder_input_layer", "12",
        "--train_batch_size", str(args.train_batch_size),
        "--eval_batch_size", str(args.eval_batch_size),
        "--gradient_accumulation_steps", str(args.gradient_accumulation_steps),
        "--seed", str(seed),
        "--stress_reg_coeff", "0",
        "--dropout", "0.0",
        "--resume_from_checkpoint", "False",
    ]


def make_eval_command(args: argparse.Namespace, model_path: Path, output_dir: Path,
                      dataset_path: Path) -> list[str]:
    return [
        sys.executable, "-m", "whistress.training.train",
        "--is_train", "false",
        "--model_path", str(model_path),
        # The upstream CLI factory currently only accepts this identifier.
        # The actual local source/split is supplied through the patched loader.
        "--dataset_eval", "tinyStress-15K",
        "--dataset_path", str(dataset_path),
        "--output_path", str(output_dir),
        "--transcription_column_name", "transcription",
        "--d_ctx", "256",
        "--stress_encoder_layers", "3",
        "--stress_encoder_input_layer", "9",
        "--decoder_input_layer", "12",
        "--eval_batch_size", str(args.eval_batch_size),
        "--seed", "42",
        "--stress_reg_coeff", "0",
        "--dropout", "0.0",
    ]


def run_preflight(repo: Path, tiny_root: Path, emph_root: Path, expresso_root: Path) -> None:
    import soundfile as sf
    from datasets import load_from_disk

    tiny = load_raw_local_dataset(str(tiny_root))
    if set(("train", "test")) - set(tiny.keys()):
        raise RuntimeError(f"TinyStress DatasetDict missing train/test: {list(tiny.keys())}")
    if len(tiny["train"]) != 15000 or len(tiny["test"]) != 1000:
        raise RuntimeError(f"Unexpected TinyStress sizes: train={len(tiny['train'])}, test={len(tiny['test'])}")
    waveform, sample_rate = decode_audio_for_preflight(tiny["train"][0]["audio"], tiny_root)
    if len(waveform) == 0: raise RuntimeError("TinyStress audio decode returned an empty waveform")
    log(f"TinyStress Arrow preflight: train={len(tiny['train'])}, test={len(tiny['test'])}; audio decode OK ({sample_rate} Hz)")

    emph = load_emphassess_dataset(emph_root)
    waveform, sample_rate = decode_audio_for_preflight(emph["test"][0]["audio"], emph_root)
    if len(waveform) == 0: raise RuntimeError("EmphAssess audio decode returned an empty waveform")
    log(f"EmphAssess preflight: train={len(emph['train'])}, test={len(emph['test'])}; audio decode OK ({sample_rate} Hz)")

    expresso = load_expresso_dataset(expresso_root)
    waveform, sample_rate = decode_audio_for_preflight(expresso["test"][0]["audio"], expresso_root)
    if len(waveform) == 0: raise RuntimeError("Expresso audio decode returned an empty waveform")
    log(f"Expresso read/default-emphasis preflight: train={len(expresso['train'])}, test={len(expresso['test'])}; audio decode OK ({sample_rate} Hz)")
    conversational_root = expresso_root / "conversational"
    if (conversational_root / "dataset_dict.json").is_file():
        conversational = load_from_disk(str(conversational_root))
        log(f"Expresso conversational corpus detected (train/dev/test available; no word-level emphasis targets, so excluded from supervised metrics): { {k: len(v) for k,v in conversational.items()} }")

    for module in (repo / "whistress/model/model.py", repo / "whistress/training/train.py", repo / "whistress/training/data_loader.py", repo / "whistress/training/processor.py", repo / "whistress/training/prowhistress_data.py"):
        compile(module.read_text(encoding="utf-8"), str(module), "exec")
    log("Preflight passed: repository source files compile")


def decode_audio_for_preflight(audio, source_root: Path | None = None):
    import io
    import os
    import soundfile as sf
    if isinstance(audio, dict):
        if audio.get("bytes") is not None:
            return sf.read(io.BytesIO(bytes(audio["bytes"])), dtype="float32")
        if audio.get("path"):
            audio_path = str(audio["path"])
            if not os.path.isabs(audio_path) and source_root is not None:
                candidates = [source_root / audio_path, source_root / "data" / audio_path,
                              source_root / "read" / audio_path]
                audio_path = str(next((candidate for candidate in candidates if candidate.is_file()), Path(audio_path)))
            return sf.read(audio_path, dtype="float32")
        if audio.get("array") is not None:
            return audio["array"], int(audio.get("sampling_rate", 16000))
    if isinstance(audio, (str, Path)):
        audio_path = Path(audio)
        if not audio_path.is_absolute() and source_root is not None:
            candidates = [source_root / audio_path, source_root / "data" / audio_path,
                          source_root / "read" / audio_path]
            audio_path = next((candidate for candidate in candidates if candidate.is_file()), audio_path)
        return sf.read(str(audio_path), dtype="float32")
    raise ValueError(f"Unsupported audio payload: {type(audio)}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train ProWhiStress on TinyStress; evaluate on TinyStress, EmphAssess, and Expresso")
    p.add_argument("--base", type=Path, default=BASE_DEFAULT, help="Project parent: /home/jenil/lma/sal")
    p.add_argument("--repo", type=Path, default=None, help="Repo path; accepts BASE/ProWhistress or BASE/ProWhistress/ProWhistress-en")
    p.add_argument("--seeds", type=str, default="42,43,44,45,46", help="Comma-separated seeds; paper setup uses 42-46")
    p.add_argument("--train-batch-size", type=int, default=8, help="Per-device batch size; default 8 for 24GB GPUs")
    p.add_argument("--gradient-accumulation-steps", type=int, default=4, help="Effective train batch = batch size x accumulation")
    p.add_argument("--eval-batch-size", type=int, default=8, help="Per-device evaluation batch size")
    p.add_argument("--run-name", type=str, default=None, help="Optional output run name")
    p.add_argument("--skip-emphassess", action="store_true", help="Skip EmphAssess evaluation")
    p.add_argument("--skip-expresso", action="store_true", help="Skip Expresso read/default-emphasis evaluation")
    p.add_argument("--preflight-only", action="store_true", help="Validate local datasets, audio decoding, GPU and repository patches without training")
    p.add_argument("--rebuild-preprocessed", action="store_true", help="Move existing processed datasets aside and rebuild")
    p.add_argument("--whisper-backbone", type=str, default=None, help="HF model ID or local Whisper-small.en directory")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    base = args.base.expanduser().resolve()
    repo = resolve_repo(base, args.repo)
    tiny_root = base / "datasets/TinyStress-15K"
    emph_root = base / "datasets/EmphAssess"
    expresso_root = base / "datasets/Expresso"
    processed_root = base / "processed"
    tiny_processed = processed_root / "tinystress/prowhistress_hf_processed"
    emph_processed = processed_root / "emphassess/prowhistress_hf_processed"
    expresso_processed = processed_root / "expresso/prowhistress_hf_processed"
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if not seeds:
        raise ValueError("No seeds supplied")
    if args.train_batch_size < 1 or args.eval_batch_size < 1 or args.gradient_accumulation_steps < 1:
        raise ValueError("Batch sizes and gradient accumulation must be >= 1")

    if not torch_cuda_available():
        raise RuntimeError("CUDA is not available in this Python environment. Activate prowhistress first.")

    tiny_dataset = load_raw_local_dataset(str(tiny_root))
    if len(tiny_dataset["train"]) != 15000 or len(tiny_dataset["test"]) != 1000:
        raise RuntimeError(f"Expected 15,000/1,000 TinyStress train/test rows; got {len(tiny_dataset['train'])}/{len(tiny_dataset['test'])}")
    if not emph_root.exists() or not list(emph_root.rglob("gold_df.json")):
        raise FileNotFoundError(f"EmphAssess gold_df.json was not found under {emph_root}")
    if not (expresso_root / "read" / "dataset_dict.json").is_file():
        raise FileNotFoundError(f"Expresso read DatasetDict not found: {expresso_root / 'read' / 'dataset_dict.json'}")

    # Choose local Whisper directory if it exists, otherwise use the public HF ID.
    local_whisper = repo / "whistress/whisper_model/whisper-small.en"
    if args.whisper_backbone:
        whisper_backbone = args.whisper_backbone
    elif (local_whisper / "config.json").is_file():
        whisper_backbone = str(local_whisper)
    else:
        whisper_backbone = "openai/whisper-small.en"

    # Avoid overwriting an existing experiment directory.
    run_name = args.run_name or dt.datetime.now().strftime("prowhistress_%Y%m%d_%H%M%S")
    run_root = base / "checkpoints/prowhistress_runs" / run_name
    run_root.mkdir(parents=True, exist_ok=False)
    (run_root / "metadata").mkdir()
    (run_root / "logs").mkdir()
    global RUN_LOG_PATH, RUN_ROOT_PATH
    RUN_ROOT_PATH = run_root
    RUN_LOG_PATH = run_root / "logs/runner.log"
    processed_root.mkdir(parents=True, exist_ok=True)

    config = {
        "repo": str(repo),
        "tiny_stress_raw": str(tiny_root),
        "emphassess_raw": str(emph_root),
        "expresso_raw": str(expresso_root),
        "tiny_processed": str(tiny_processed),
        "emphassess_processed": str(emph_processed),
        "expresso_processed": str(expresso_processed),
        "seeds": seeds,
        "train_batch_size": args.train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_batch_size": args.train_batch_size * args.gradient_accumulation_steps,
        "eval_batch_size": args.eval_batch_size,
        "d_ctx": 256,
        "stress_encoder_layers": 3,
        "stress_encoder_input_layer": 9,
        "decoder_input_layer": 12,
        "transcription_column_name": "transcription",
        "epochs": 2,
        "learning_rate": 5e-4,
        "dropout": 0.0,
        "stress_reg_coeff": 0.0,
        "whisper_backbone": whisper_backbone,
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "note": "Official architecture/settings: 2 epochs, lr 5e-4, d_ctx=256, 3 stress-encoder layers, encoder layer 9, decoder input layer 12. Effective batch is 32 (8x4); microbatch is reduced for a 24-GB GPU.",
        "emphassess_protocol": "Direct word-level stress classification on original EmphAssess reference audio against gold_emphasis indices; this is not the EmphAssess S2S-transfer/EmphaClass benchmark protocol.",
        "expresso_protocol": "Zero-shot evaluation on Expresso read/default_emphasis examples only; word-level gold labels are parsed from the official *marked emphasis* spans. Conversational Expresso is retained as an unlabeled corpus and is not scored.",
    }
    (run_root / "metadata/config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    try:
        freeze = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            cwd=str(repo), capture_output=True, text=True, check=True,
        ).stdout
        (run_root / "metadata/pip_freeze.txt").write_text(freeze, encoding="utf-8")
    except Exception as exc:
        log(f"Could not save pip freeze: {exc}")
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo), capture_output=True, text=True, check=True,
        ).stdout.strip()
        (run_root / "metadata/repository_commit.txt").write_text(commit + "\n", encoding="utf-8")
    except Exception as exc:
        log(f"Could not record Git commit: {exc}")
    (run_root / "RUNNING").write_text(dt.datetime.now().isoformat() + "\n", encoding="utf-8")

    log(f"Repository: {repo}")
    log(f"TinyStress: saved Arrow DatasetDict, train={len(tiny_dataset['train'])}, test={len(tiny_dataset['test'])}")
    log(f"GPU: {get_gpu_name()}")
    log(f"Whisper backbone: {whisper_backbone}")
    log(f"Run output: {run_root}")

    # A rough lower bound: 16k fixed-length Whisper log-Mel tensors can require
    # many GB after preprocessing. Warn rather than silently filling the disk.
    free_gb = shutil.disk_usage(base).free / (1024 ** 3)
    log(f"Free disk space at project parent: {free_gb:.1f} GB")
    if free_gb < 35 and not args.preflight_only:
        raise RuntimeError(
            "Less than 35 GB free. The preprocessed TinyStress dataset stores fixed-size Whisper "
            "log-Mel features and the Hugging Face mapping cache may temporarily duplicate data. "
            "Free disk space or move the project/cache to a larger filesystem before proceeding."
        )

    patch_all(repo)
    if args.preflight_only:
        try:
            run_preflight(repo, tiny_root, emph_root, expresso_root)
        except Exception as exc:
            (run_root / "RUNNING").unlink(missing_ok=True)
            (run_root / "PREFLIGHT_FAILED.txt").write_text(
                f"{type(exc).__name__}: {exc}\n", encoding="utf-8"
            )
            raise
        log("PRE-FLIGHT ONLY: no training was started")
        (run_root / "RUNNING").unlink(missing_ok=True)
        (run_root / "PREFLIGHT_OK").write_text(dt.datetime.now().isoformat() + "\n", encoding="utf-8")
        write_run_report(run_root, "PREFLIGHT PASSED")
        log(f"Markdown report: {run_root / 'SUMMARY.md'}")
        log(f"Consolidated logs: {run_root / 'ALL_LOGS.txt'}")
        return

    # Ensure repo is importable and call from the project root so relative paths
    # and package imports resolve consistently.
    env = os.environ.copy()
    env["PROWHISTRESS_WHISPER_BACKBONE"] = whisper_backbone
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    # Keep model and Arrow preprocessing caches under the project parent rather
    # than relying on a possibly quota-limited default ~/.cache directory.
    hf_home = base / "hf_cache"
    (hf_home / "datasets").mkdir(parents=True, exist_ok=True)
    env["HF_HOME"] = str(hf_home)
    env["HF_DATASETS_CACHE"] = str(hf_home / "datasets")
    old_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(repo) + (os.pathsep + old_pythonpath if old_pythonpath else "")

    if args.rebuild_preprocessed:
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        for path in (tiny_processed, emph_processed, expresso_processed):
            if path.exists():
                moved = path.with_name(path.name + f".backup_{stamp}")
                shutil.move(str(path), str(moved))
                log(f"Moved existing processed dataset to {moved}")

    results: list[dict[str, Any]] = []
    for seed in seeds:
        seed_root = run_root / f"seed_{seed}"
        tiny_output = seed_root / "tinyStress_train"
        emph_output = seed_root / "emphassess_eval"
        seed_log_dir = seed_root / "logs"
        tiny_output.mkdir(parents=True, exist_ok=False)
        seed_log_dir.mkdir(parents=True, exist_ok=True)

        train_env = env.copy()
        train_env["PROWHISTRESS_SOURCE_DATASET"] = str(tiny_root)
        train_env["PROWHISTRESS_COMPUTE_ALIGNMENT"] = "0"
        train_env["PROWHISTRESS_EVAL_LABEL"] = "TinyStress-15K-validation/test"
        cmd = make_train_command(args, tiny_output, tiny_processed, seed)
        # Keep the console log OUTSIDE Trainer's output_dir. Transformers may
        # reject a non-empty output_dir when overwrite_output_dir=False.
        run_logged(cmd, repo, train_env, seed_log_dir / "training.log")

        best_model = tiny_output / "best_model"
        if not best_model.is_dir():
            raise FileNotFoundError(
                f"Best model directory not found: {best_model}. "
                "Check the training.log for the original failure before retrying."
            )

        tiny_metrics = extract_last_metrics(tiny_output / "log_eval_word_level.txt")
        if tiny_metrics is None:
            log(f"Warning: could not parse TinyStress word-level metrics for seed {seed}; see log_eval_word_level.txt")

        result_row: dict[str, Any] = {
            "seed": seed,
            "tiny_stress_best_model": str(best_model),
            "tiny_stress_test_metrics": tiny_metrics,
        }

        if not args.skip_emphassess:
            emph_output.mkdir(parents=True, exist_ok=False)
            emph_env = env.copy()
            emph_env["PROWHISTRESS_SOURCE_DATASET"] = str(emph_root)
            emph_env["PROWHISTRESS_COMPUTE_ALIGNMENT"] = "0"
            emph_env["PROWHISTRESS_EVAL_LABEL"] = "EmphAssess-direct"
            cmd = make_eval_command(args, best_model, emph_output, emph_processed)
            run_logged(cmd, repo, emph_env, seed_log_dir / "emphassess_evaluation.log")
            emph_metrics = extract_last_metrics(emph_output / "log_eval_word_level.txt")
            if emph_metrics is None:
                log(f"Warning: could not parse EmphAssess word-level metrics for seed {seed}; see output log")
            result_row["emphassess_metrics"] = emph_metrics

        if not args.skip_expresso:
            expresso_output = seed_root / "expresso_eval"
            expresso_output.mkdir(parents=True, exist_ok=False)
            expresso_env = env.copy()
            expresso_env["PROWHISTRESS_SOURCE_DATASET"] = str(expresso_root)
            expresso_env["PROWHISTRESS_COMPUTE_ALIGNMENT"] = "0"
            expresso_env["PROWHISTRESS_EVAL_LABEL"] = "Expresso-read-default-emphasis-zero-shot"
            cmd = make_eval_command(args, best_model, expresso_output, expresso_processed)
            run_logged(cmd, repo, expresso_env, seed_log_dir / "expresso_evaluation.log")
            expresso_metrics = extract_last_metrics(expresso_output / "log_eval_word_level.txt")
            if expresso_metrics is None:
                log(f"Warning: could not parse Expresso word-level metrics for seed {seed}; see output log")
            result_row["expresso_metrics"] = expresso_metrics

        (seed_root / "metrics.json").write_text(json.dumps(result_row, indent=2), encoding="utf-8")
        results.append(result_row)
        log(f"Finished seed {seed}")

    # Aggregate all seeds for the paper-style mean +/- population standard deviation.
    metric_fields = ("eval_precision", "eval_recall", "eval_f1", "eval_accuracy")
    aggregate: dict[str, dict[str, dict[str, float | int]]] = {}
    for dataset_name, metric_key in (("TinyStress-15K", "tiny_stress_test_metrics"), ("EmphAssess-direct", "emphassess_metrics"), ("Expresso-read-default-emphasis-zero-shot", "expresso_metrics")):
        aggregate[dataset_name] = {}
        for field in metric_fields:
            values = [
                float(item[metric_key][field])
                for item in results
                if item.get(metric_key) and item[metric_key].get(field) is not None
            ]
            if values:
                import statistics
                aggregate[dataset_name][field] = {
                    "n": len(values),
                    "mean": statistics.mean(values),
                    "population_std": statistics.pstdev(values),
                }

    summary_object = {
        "per_seed": results,
        "aggregate_mean_and_population_std": aggregate,
        "emphassess_protocol_note": config["emphassess_protocol"],
        "expresso_protocol_note": config["expresso_protocol"],
    }
    (run_root / "summary.json").write_text(json.dumps(summary_object, indent=2), encoding="utf-8")
    csv_path = run_root / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["row_type", "seed", "dataset", "precision", "recall", "f1", "accuracy"])
        for item in results:
            for dataset_name, metric_key in (("TinyStress-15K", "tiny_stress_test_metrics"), ("EmphAssess-direct", "emphassess_metrics"), ("Expresso-read-default-emphasis-zero-shot", "expresso_metrics")):
                metrics = item.get(metric_key)
                if metrics:
                    writer.writerow([
                        "seed", item["seed"], dataset_name,
                        metrics.get("eval_precision"), metrics.get("eval_recall"),
                        metrics.get("eval_f1"), metrics.get("eval_accuracy"),
                    ])
        for dataset_name, metric_values in aggregate.items():
            means = [metric_values.get(field, {}).get("mean") for field in metric_fields]
            stds = [metric_values.get(field, {}).get("population_std") for field in metric_fields]
            writer.writerow(["mean", "", dataset_name, *means])
            writer.writerow(["population_std", "", dataset_name, *stds])

    (run_root / "RUNNING").unlink(missing_ok=True)
    (run_root / "COMPLETED").write_text(dt.datetime.now().isoformat() + "\n", encoding="utf-8")
    log("All requested runs completed")
    log(f"Summary JSON: {run_root / 'summary.json'}")
    log(f"Summary CSV:  {csv_path}")
    for dataset_name, fields in aggregate.items():
        f1_stats = fields.get("eval_f1")
        if f1_stats:
            log(f"{dataset_name} F1: {f1_stats['mean']:.4f} +/- {f1_stats['population_std']:.4f} (population SD, n={f1_stats['n']})")
    log("Each seed directory contains training logs, checkpoint-* directories, best_model/, and evaluation outputs.")
    write_run_report(run_root, "TRAINING COMPLETED")
    log(f"Markdown report: {run_root / 'SUMMARY.md'}")
    log(f"Consolidated logs: {run_root / 'ALL_LOGS.txt'}")


def torch_cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def get_gpu_name() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return "CUDA unavailable"


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"FAILED: {exc}")
        stack = traceback.format_exc()
        traceback.print_exc()
        if RUN_ROOT_PATH is not None:
            (RUN_ROOT_PATH / "ERROR.txt").write_text(stack, encoding="utf-8")
            write_run_report(RUN_ROOT_PATH, "FAILED", stack)
            log(f"Failure report: {RUN_ROOT_PATH / 'SUMMARY.md'}")
        sys.exit(1)
