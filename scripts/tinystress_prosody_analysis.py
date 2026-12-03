#!/usr/bin/env python3
"""Small-scale prosodic cue analysis for TinyStress-15K.

This is an analysis-only script: it does not train a model or run Whisper.
It extracts word-level F0, RMS-energy and a timestamp-derived duration proxy
from a deterministic subset of the official TinyStress test split.

Important: TinyStress exposes word_start_timestamps, not word end timestamps.
Therefore interval_duration_s is the time from the current word's start to the
next word's start (or audio end for the final word). It is an onset-to-onset
interval proxy, not a true word-duration measurement.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import re
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import resample_poly
from scipy.stats import rankdata, wilcoxon

try:
    import parselmouth
except ImportError as exc:
    raise SystemExit(
        "Missing Praat-Parselmouth. Install it in the prowhistress environment with:\n"
        "  pip install praat-parselmouth"
    ) from exc

try:
    from datasets import Audio, Dataset, DatasetDict, load_from_disk
except ImportError as exc:
    raise SystemExit(
        "Missing Hugging Face datasets. Activate your prowhistress environment first."
    ) from exc


DEFAULT_BASE = Path("/home/jenil/lma/sal")
FEATURES = [
    "pitch_median_rel_st",
    "pitch_range_st",
    "energy_mean_rel_db",
    "interval_duration_s",
    "interval_duration_log_ratio",
]
FEATURE_LABELS = {
    "pitch_median_rel_st": "Median F0 relative to utterance (semitones)",
    "pitch_range_st": "F0 p90-p10 range (semitones)",
    "energy_mean_rel_db": "Mean RMS energy relative to utterance (dB)",
    "interval_duration_s": "Onset-to-next-onset interval (s; duration proxy)",
    "interval_duration_log_ratio": "Log interval duration / utterance median",
}


def log(msg: str) -> None:
    print(msg, flush=True)


def as_float_list(value: Any) -> list[float]:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        value = value.tolist()
    try:
        return [float(x) for x in value]
    except (TypeError, ValueError):
        return []


def as_index_set(value: Any) -> set[int]:
    if value is None:
        return set()
    if isinstance(value, np.ndarray):
        value = value.tolist()
    result: set[int] = set()
    try:
        for x in value:
            try:
                result.add(int(x))
            except (TypeError, ValueError):
                continue
    except TypeError:
        pass
    return result


def decode_audio(audio_obj: Any, fallback_sr: int = 48000) -> tuple[np.ndarray, int]:
    """Decode Audio(decode=False) or already-decoded HF audio dictionaries."""
    if isinstance(audio_obj, dict):
        if audio_obj.get("array") is not None:
            y = np.asarray(audio_obj["array"], dtype=np.float32)
            sr = int(audio_obj.get("sampling_rate") or fallback_sr)
        else:
            raw = audio_obj.get("bytes")
            path = audio_obj.get("path")
            if raw is not None:
                if isinstance(raw, memoryview):
                    raw = raw.tobytes()
                with sf.SoundFile(io.BytesIO(raw)) as f:
                    y = f.read(dtype="float32", always_2d=False)
                    sr = int(f.samplerate)
            elif path:
                with sf.SoundFile(str(path)) as f:
                    y = f.read(dtype="float32", always_2d=False)
                    sr = int(f.samplerate)
            else:
                raise ValueError("Audio row has neither decoded array, bytes nor path")
    elif isinstance(audio_obj, (str, Path)):
        with sf.SoundFile(str(audio_obj)) as f:
            y = f.read(dtype="float32", always_2d=False)
            sr = int(f.samplerate)
    else:
        raise TypeError(f"Unsupported audio object: {type(audio_obj)}")

    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 2:
        # SoundFile's default stereo layout is samples x channels.
        y = np.mean(y, axis=1, dtype=np.float32)
    if y.size == 0:
        raise ValueError("Decoded audio is empty")
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(y)))
    if peak > 1.5:  # Some integer PCM arrays may be returned without normalization.
        y = y / 32768.0
    return y, sr


def resample_for_analysis(y: np.ndarray, sr: int, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    if sr == target_sr:
        return y.astype(np.float32, copy=False), sr
    from math import gcd
    g = gcd(sr, target_sr)
    out = resample_poly(y, target_sr // g, sr // g).astype(np.float32)
    return out, target_sr


def frame_rms(y: np.ndarray, sr: int, frame_ms: float = 25.0, hop_ms: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    frame = max(64, int(round(sr * frame_ms / 1000.0)))
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    if len(y) < frame:
        padded = np.zeros(frame, dtype=np.float32)
        padded[: len(y)] = y
        y = padded
    starts = np.arange(0, max(1, len(y) - frame + 1), hop, dtype=np.int64)
    win = np.hanning(frame).astype(np.float32)
    vals = np.empty(len(starts), dtype=np.float32)
    for i, st in enumerate(starts):
        seg = y[st : st + frame]
        vals[i] = float(np.sqrt(np.mean((seg * win) ** 2) + 1e-12))
    times = (starts + frame / 2.0) / sr
    return times.astype(np.float32), vals


def extract_contours(y: np.ndarray, sr: int) -> dict[str, np.ndarray]:
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)
    pitch = snd.to_pitch_ac(
        time_step=0.01,
        pitch_floor=60.0,
        pitch_ceiling=500.0,
        very_accurate=False,
        silence_threshold=0.03,
        voicing_threshold=0.45,
        octave_cost=0.01,
        octave_jump_cost=0.35,
        voiced_unvoiced_cost=0.14,
    )
    pitch_hz = np.asarray(pitch.selected_array["frequency"], dtype=np.float32)
    pitch_times = np.asarray(pitch.xs(), dtype=np.float32)
    pitch_hz[~np.isfinite(pitch_hz)] = 0.0
    pitch_hz[pitch_hz < 0] = 0.0
    energy_times, rms = frame_rms(y, sr)
    energy_db = 20.0 * np.log10(np.maximum(rms, 1e-8))
    return {
        "pitch_times": pitch_times,
        "pitch_hz": pitch_hz,
        "energy_times": energy_times,
        "rms": rms,
        "energy_db": energy_db.astype(np.float32),
    }


def get_dataset_split(root: Path, split_name: str):
    if not root.exists():
        raise FileNotFoundError(f"TinyStress dataset directory not found: {root}")
    loaded = load_from_disk(str(root))
    if isinstance(loaded, DatasetDict):
        if split_name not in loaded:
            raise KeyError(f"Split '{split_name}' not found. Available: {list(loaded.keys())}")
        ds = loaded[split_name]
    elif isinstance(loaded, Dataset):
        ds = loaded
    else:
        raise TypeError(f"Expected Dataset or DatasetDict, got {type(loaded)}")

    # Avoid requiring TorchCodec; retrieve encoded bytes/path and decode with SoundFile.
    try:
        ds = ds.cast_column("audio", Audio(sampling_rate=48000, decode=False))
    except TypeError:
        # Older datasets versions may not expose decode=False; then their existing
        # Audio feature is left as-is and decode_audio supports decoded arrays.
        pass
    return ds


def calc_word_features(
    row: dict[str, Any], row_idx: int, contours: dict[str, np.ndarray], audio_duration: float
) -> list[dict[str, Any]]:
    text = str(row.get("transcription") or "").strip()
    words = text.split()  # Dataset card defines emphasis_indices against split() words.
    starts = as_float_list(row.get("word_start_timestamps"))
    emphasis = as_index_set(row.get("emphasis_indices"))
    if not words or not starts or len(words) != len(starts):
        raise ValueError(f"word/timestamp mismatch: words={len(words)}, starts={len(starts)}")

    starts_arr = np.asarray(starts, dtype=np.float64)
    if np.any(~np.isfinite(starts_arr)):
        raise ValueError("non-finite word timestamps")
    if np.any(np.diff(starts_arr) < 0):
        raise ValueError("word timestamps are not monotonic")

    ends = np.concatenate([starts_arr[1:], np.asarray([audio_duration])])
    intervals = np.maximum(ends - starts_arr, 0.0)
    positive_intervals = intervals[intervals > 0.02]
    utterance_interval_median = float(np.median(positive_intervals)) if positive_intervals.size else float("nan")

    p_t = contours["pitch_times"]
    p_hz = contours["pitch_hz"]
    e_t = contours["energy_times"]
    e_db = contours["energy_db"]
    utterance_voiced = p_hz[p_hz > 0]
    utterance_f0_median = float(np.median(utterance_voiced)) if utterance_voiced.size else float("nan")
    utterance_energy_median = float(np.median(e_db)) if e_db.size else float("nan")

    voice = row.get("metadata") or {}
    voice_name = voice.get("voice_name", "") if isinstance(voice, dict) else ""
    sentence_id = row.get("id", row_idx)
    results: list[dict[str, Any]] = []

    for wi, (word, st, en) in enumerate(zip(words, starts_arr, ends)):
        st = float(max(0.0, st))
        en = float(min(audio_duration, en))
        if en <= st:
            continue
        pmask = (p_t >= st) & (p_t < en) & (p_hz > 0)
        emask = (e_t >= st) & (e_t < en)
        f0 = p_hz[pmask]
        en_vals = e_db[emask]

        if f0.size:
            f0_med = float(np.median(f0))
            f0_p10 = float(np.percentile(f0, 10))
            f0_p90 = float(np.percentile(f0, 90))
            pitch_rel = (
                12.0 * math.log2(f0_med / utterance_f0_median)
                if np.isfinite(utterance_f0_median) and utterance_f0_median > 0
                else float("nan")
            )
            pitch_range = 12.0 * math.log2(f0_p90 / f0_p10) if f0_p10 > 0 else float("nan")
            voiced_fraction = float(f0.size / max(1, np.sum((p_t >= st) & (p_t < en))))
        else:
            f0_med = pitch_rel = pitch_range = voiced_fraction = float("nan")

        energy_mean = float(np.mean(en_vals)) if en_vals.size else float("nan")
        energy_rel = energy_mean - utterance_energy_median if np.isfinite(energy_mean) and np.isfinite(utterance_energy_median) else float("nan")
        interval = float(en - st)
        duration_log_ratio = (
            math.log(max(interval, 1e-6) / utterance_interval_median)
            if np.isfinite(utterance_interval_median) and utterance_interval_median > 0
            else float("nan")
        )

        results.append({
            "utterance_id": str(sentence_id),
            "row_index": int(row_idx),
            "word_index": int(wi),
            "word": word,
            "gold_emphasis": int(wi in emphasis),
            "voice_name": str(voice_name),
            "word_start_s": st,
            "next_word_start_or_audio_end_s": en,
            "interval_duration_s": interval,
            "interval_duration_log_ratio": duration_log_ratio,
            "pitch_median_hz": f0_med,
            "pitch_median_rel_st": pitch_rel,
            "pitch_range_st": pitch_range,
            "voiced_fraction": voiced_fraction,
            "energy_mean_db": energy_mean,
            "energy_mean_rel_db": energy_rel,
        })
    return results


def auc_rank(y_true: np.ndarray, scores: np.ndarray) -> float:
    ok = np.isfinite(scores)
    y = y_true[ok].astype(int)
    s = scores[ok]
    n1 = int(np.sum(y == 1))
    n0 = int(np.sum(y == 0))
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(s, method="average")
    return float((np.sum(ranks[y == 1]) - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def bh_adjust(p_values: list[float]) -> list[float]:
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adjusted = np.empty(n, dtype=float)
    running = 1.0
    for rank_rev in range(n - 1, -1, -1):
        idx = order[rank_rev]
        rank = rank_rev + 1
        running = min(running, p[idx] * n / rank)
        adjusted[idx] = running
    return adjusted.tolist()


def paired_sentence_analysis(df: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for feature in FEATURES:
        diffs = []
        for _, g in df.groupby("utterance_id"):
            pos = pd.to_numeric(g.loc[g.gold_emphasis == 1, feature], errors="coerce").dropna().to_numpy()
            neg = pd.to_numeric(g.loc[g.gold_emphasis == 0, feature], errors="coerce").dropna().to_numpy()
            if pos.size and neg.size:
                diffs.append(float(np.median(pos) - np.median(neg)))
        d = np.asarray(diffs, dtype=float)
        if d.size == 0:
            rows.append({"feature": feature, "label": FEATURE_LABELS[feature], "paired_utterances": 0,
                         "mean_within_utterance_difference": np.nan, "median_difference": np.nan,
                         "ci95_low": np.nan, "ci95_high": np.nan, "wilcoxon_p": np.nan})
            continue
        if np.allclose(d, 0):
            pval = 1.0
        else:
            try:
                pval = float(wilcoxon(d, alternative="two-sided", zero_method="wilcox").pvalue)
            except ValueError:
                pval = 1.0
        boot = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            sample = rng.choice(d, size=len(d), replace=True)
            boot[b] = float(np.mean(sample))
        rows.append({
            "feature": feature,
            "label": FEATURE_LABELS[feature],
            "paired_utterances": int(d.size),
            "mean_within_utterance_difference": float(np.mean(d)),
            "median_difference": float(np.median(d)),
            "ci95_low": float(np.percentile(boot, 2.5)),
            "ci95_high": float(np.percentile(boot, 97.5)),
            "wilcoxon_p": pval,
        })
    result = pd.DataFrame(rows)
    result["wilcoxon_q_bh"] = bh_adjust(result["wilcoxon_p"].fillna(1.0).tolist())
    return result


def feature_auc_analysis(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    y = df["gold_emphasis"].to_numpy(dtype=int)
    for feature in FEATURES:
        x = pd.to_numeric(df[feature], errors="coerce").to_numpy(dtype=float)
        auc = auc_rank(y, x)
        direction = "higher for emphasized" if np.isfinite(auc) and auc >= 0.5 else "lower for emphasized"
        best_auc = max(auc, 1.0 - auc) if np.isfinite(auc) else np.nan
        rows.append({"feature": feature, "label": FEATURE_LABELS[feature],
                     "auc_higher_is_emphasized": auc, "best_direction": direction,
                     "directional_auc": best_auc})
    return pd.DataFrame(rows)


def plot_feature_distributions(df: pd.DataFrame, out_dir: Path) -> None:
    for feature in FEATURES:
        sub = df[["gold_emphasis", feature]].copy()
        sub[feature] = pd.to_numeric(sub[feature], errors="coerce")
        groups = [sub.loc[sub.gold_emphasis == 0, feature].dropna().values,
                  sub.loc[sub.gold_emphasis == 1, feature].dropna().values]
        if not groups[0].size or not groups[1].size:
            continue
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.boxplot(groups, labels=["Non-emphasized", "Emphasized"], showfliers=False)
        ax.set_title(FEATURE_LABELS[feature])
        ax.set_ylabel(feature)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / f"distribution_{feature}.png", dpi=170)
        plt.close(fig)


def plot_examples(examples: list[dict[str, Any]], out_dir: Path) -> None:
    for ix, ex in enumerate(examples, start=1):
        c = ex["contours"]
        fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
        axes[0].plot(c["pitch_times"], np.where(c["pitch_hz"] > 0, c["pitch_hz"], np.nan), linewidth=1.1)
        axes[0].set_ylabel("F0 (Hz)")
        axes[0].set_title(f"TinyStress utterance {ex['utterance_id']} — pitch and RMS energy")
        axes[1].plot(c["energy_times"], c["energy_db"], linewidth=1.0)
        axes[1].set_ylabel("RMS energy (dB)")
        axes[1].set_xlabel("Time (s)")
        for ax in axes:
            ax.grid(alpha=0.2)
        for wi, (word, st, en, is_gold) in enumerate(ex["segments"]):
            for ax in axes:
                ax.axvline(st, color="grey", alpha=0.35, linewidth=0.7)
                if is_gold:
                    ax.axvspan(st, en, color="green", alpha=0.13)
            mid = (st + en) / 2.0
            axes[1].text(mid, axes[1].get_ylim()[1] - 1.0, word,
                         ha="center", va="top", fontsize=7,
                         color="darkgreen" if is_gold else "black", rotation=45)
        fig.tight_layout()
        fig.savefig(out_dir / f"example_contour_{ix}.png", dpi=170)
        plt.close(fig)


def markdown_table(frame: pd.DataFrame) -> str:
    try:
        return frame.to_markdown(index=False)
    except ImportError:
        return "```text\n" + frame.to_string(index=False) + "\n```"


def write_report(out_dir: Path, args: argparse.Namespace, df: pd.DataFrame,
                 paired: pd.DataFrame, auc: pd.DataFrame, counters: dict[str, int]) -> None:
    class_rows = []
    for cls, label in [(0, "Non-emphasized"), (1, "Emphasized")]:
        g = df[df.gold_emphasis == cls]
        rec = {"class": label, "word_tokens": int(len(g))}
        for feat in FEATURES:
            vals = pd.to_numeric(g[feat], errors="coerce").dropna()
            rec[f"{feat}_median"] = float(vals.median()) if len(vals) else np.nan
            rec[f"{feat}_mean"] = float(vals.mean()) if len(vals) else np.nan
        class_rows.append(rec)
    class_summary = pd.DataFrame(class_rows)
    class_summary.to_csv(out_dir / "class_feature_summary.csv", index=False)
    paired.to_csv(out_dir / "paired_utterance_statistics.csv", index=False)
    auc.to_csv(out_dir / "feature_discrimination_auc.csv", index=False)

    def fmt(v: Any, digits: int = 4) -> str:
        try:
            if pd.isna(v):
                return "NA"
            return f"{float(v):.{digits}f}"
        except Exception:
            return str(v)

    lines = [
        "# TinyStress prosodic-cue analysis",
        "",
        f"- Dataset: `{args.dataset_dir}`",
        f"- Split: `{args.split}` (official held-out test split recommended)",
        f"- Utterances requested: {args.max_utterances}",
        f"- Utterances successfully analysed: {df.utterance_id.nunique()}",
        f"- Word tokens analysed: {len(df)}",
        f"- Emphasized tokens: {int(df.gold_emphasis.sum())}",
        f"- Non-emphasized tokens: {int((df.gold_emphasis == 0).sum())}",
        f"- Skipped rows: {counters['skipped']}",
        "",
        "## Research motivation",
        "",
        "This analysis follows prior work that studies acoustic correlates of word-level prominence/stress. "
        "Wang and Narayanan (2007) compare duration, intensity and pitch-related acoustic features for "
        "word-prominence detection in spontaneous speech. Mousikou et al. (2024) investigate how duration, "
        "pitch and intensity jointly influence listeners' stress judgments. Guo (2022) examines F0, duration "
        "and intensity as acoustic correlates of English lexical stress.",
        "",
        "The TinyStress labels represent sentence-level word emphasis/prominence, not lexical stress on a "
        "syllable inside a word. The studies above motivate the acoustic measurements, but the linguistic "
        "annotation level is not identical.",
        "",
        "## Measurements",
        "",
        "- Pitch: median F0 relative to the utterance median (semitones), plus within-word F0 p90-p10 range.",
        "- Energy: mean frame-level RMS energy in dB, relative to the utterance median energy.",
        "- Duration proxy: time from the current word start to the next word start (or audio end for the final word). "
        "TinyStress provides word-start timestamps but not word-end timestamps, so this is an onset-to-onset "
        "interval proxy and includes any pause before the next word; it must not be described as exact word duration.",
        "- Pitch and energy are normalized within utterances to reduce between-recording loudness and speaker-pitch effects.",
        "",
        "## Class-level descriptive statistics",
        "",
        markdown_table(class_summary),
        "",
        "## Within-utterance paired analysis",
        "",
        "For each utterance containing at least one emphasized and one non-emphasized word, the median feature "
        "for emphasized words was compared with the median for non-emphasized words. Positive differences mean "
        "higher values for emphasized words. Wilcoxon signed-rank tests are paired by utterance; q-values use "
        "Benjamini-Hochberg correction across the five features. Confidence intervals are bootstrap intervals "
        "over utterance-level paired differences.",
        "",
        markdown_table(paired),
        "",
        "## Single-feature discrimination",
        "",
        "AUC is computed from individual word values with the higher feature value treated as the positive direction. "
        "Directional AUC reports max(AUC, 1-AUC), with the direction shown separately. This is descriptive and "
        "does not train a predictive model.",
        "",
        markdown_table(auc),
        "",
        "## Interpretation cautions",
        "",
        "1. The analysis is correlational; it does not show that a cue causes emphasis or that the model uses it.",
        "2. Word samples are nested within utterances; inferential comparison uses paired utterance-level summaries.",
        "3. The duration variable is only a timestamp-derived interval proxy because the public metadata gives word starts, not ends.",
        "4. TinyStress is synthetic speech; results should not automatically be generalized to spontaneous or human speech.",
        "5. The subset size and random seed should be reported with any results. Do not tune choices on the test split.",
        "",
        "## References",
        "",
        "- Wang, D., & Narayanan, S. (2007). An Acoustic Measure for Word Prominence in Spontaneous Speech. "
        "IEEE Transactions on Audio, Speech, and Language Processing, 15(2), 690–701. "
        "https://doi.org/10.1109/TASL.2006.881703",
        "- Mousikou, P., Strycharczuk, P., & Rastle, K. (2024). Acoustic correlates of stress in speech perception. "
        "Journal of Memory and Language, 136, 104509. https://doi.org/10.1016/j.jml.2024.104509",
        "- Guo, X. (2022). Acoustic Correlates of English Lexical Stress Produced by Chinese Dialect Speakers Compared to Native English Speakers. "
        "Frontiers in Psychology, 13, 796252. https://doi.org/10.3389/fpsyg.2022.796252",
        "- Yosha, I., Shteyman, D., & Adi, Y. (2025). WhiStress: Enriching Transcriptions with Sentence Stress Detection. "
        "https://arxiv.org/abs/2505.19103",
        "",
        "## Files generated",
        "",
        "- `word_prosody_features.csv`: one row per aligned word.",
        "- `class_feature_summary.csv`: feature summaries by emphasis label.",
        "- `paired_utterance_statistics.csv`: paired effects, confidence intervals and corrected p-values.",
        "- `feature_discrimination_auc.csv`: univariate AUC results.",
        "- `figures/`: class-distribution plots and real utterance pitch/energy contours.",
        "",
    ]
    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast acoustic prosody analysis on TinyStress-15K")
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--split", type=str, default="test", choices=["train", "test"])
    parser.add_argument("--max-utterances", type=int, default=500,
                        help="Deterministic subset size; default 500. Use 1000 for the full test split.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    args.dataset_dir = args.dataset_dir or (args.base / "datasets" / "TinyStress-15K")
    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    args.output_dir = args.output_dir or (args.base / "analysis" / f"tinystress_prosody_{args.split}_{args.max_utterances}_{stamp}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = args.output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    log(f"Dataset: {args.dataset_dir}")
    log(f"Split: {args.split}")
    log(f"Loading saved Arrow DatasetDict...")
    ds = get_dataset_split(args.dataset_dir, args.split)
    if len(ds) == 0:
        raise RuntimeError("Selected split is empty")

    rng = random.Random(args.seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    if args.max_utterances > 0:
        indices = sorted(indices[: min(args.max_utterances, len(indices))])
    else:
        indices = list(range(len(ds)))
    log(f"Selected {len(indices)} / {len(ds)} utterances (seed={args.seed})")

    all_records: list[dict[str, Any]] = []
    examples: list[dict[str, Any]] = []
    counters = {"processed": 0, "skipped": 0, "timestamp_mismatch": 0, "audio_errors": 0}

    for j, row_idx in enumerate(indices, start=1):
        try:
            row = ds[int(row_idx)]
            audio, sr = decode_audio(row["audio"])
            audio, sr = resample_for_analysis(audio, sr, 16000)
            duration = len(audio) / sr
            contours = extract_contours(audio, sr)
            records = calc_word_features(row, int(row_idx), contours, duration)
            if not records:
                counters["skipped"] += 1
                continue
            all_records.extend(records)
            counters["processed"] += 1
            if len(examples) < 3 and any(r["gold_emphasis"] == 1 for r in records):
                words = str(row.get("transcription") or "").split()
                starts = as_float_list(row.get("word_start_timestamps"))
                emphasis = as_index_set(row.get("emphasis_indices"))
                ends = starts[1:] + [duration]
                segments = [(w, float(st), float(en), wi in emphasis)
                            for wi, (w, st, en) in enumerate(zip(words, starts, ends))]
                examples.append({"utterance_id": str(row.get("id", row_idx)),
                                 "contours": contours, "segments": segments})
        except Exception as exc:
            counters["skipped"] += 1
            if "word/timestamp mismatch" in str(exc):
                counters["timestamp_mismatch"] += 1
            elif "Audio" in str(exc) or "audio" in str(exc).lower():
                counters["audio_errors"] += 1
            if counters["skipped"] <= 5:
                log(f"[WARN] row {row_idx} skipped: {type(exc).__name__}: {exc}")
        if j % 50 == 0 or j == len(indices):
            log(f"Processed {j}/{len(indices)} selected utterances; usable={counters['processed']}, skipped={counters['skipped']}")

    if not all_records:
        raise RuntimeError("No word-level records were extracted. Check audio decoding and word_start_timestamps.")

    df = pd.DataFrame(all_records)
    df.to_csv(args.output_dir / "word_prosody_features.csv", index=False)
    paired = paired_sentence_analysis(df, n_boot=max(100, args.bootstrap), seed=args.seed)
    auc = feature_auc_analysis(df)
    plot_feature_distributions(df, fig_dir)
    plot_examples(examples, fig_dir)
    write_report(args.output_dir, args, df, paired, auc, counters)

    metadata = {
        "dataset_dir": str(args.dataset_dir), "split": args.split,
        "requested_utterances": len(indices), "processed_utterances": counters["processed"],
        "skipped_rows": counters["skipped"], "timestamp_mismatch_rows": counters["timestamp_mismatch"],
        "audio_error_rows": counters["audio_errors"], "word_tokens": int(len(df)),
        "emphasized_tokens": int(df.gold_emphasis.sum()), "seed": args.seed,
        "bootstrap_replicates": max(100, args.bootstrap), "duration_definition":
        "word_start_i to word_start_(i+1), or audio end for last word; interval proxy, not true word duration",
        "output_dir": str(args.output_dir),
    }
    (args.output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    log("\nANALYSIS COMPLETE")
    log(f"Report: {args.output_dir / 'REPORT.md'}")
    log(f"Word features: {args.output_dir / 'word_prosody_features.csv'}")
    log(f"Figures: {fig_dir}")
    log(f"Processed {counters['processed']} utterances, {len(df)} words; skipped {counters['skipped']} rows")


if __name__ == "__main__":
    main()
