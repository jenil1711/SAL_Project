#!/usr/bin/env python3
"""Layer-wise prosody probing for Whisper and the ProWhiStress acoustic branch.

The model stays frozen. We extract temporally aligned representations from:
  * selected Whisper encoder hidden-state layers;
  * the input to ProWhiStress's StressEncoder;
  * every Transformer layer inside the StressEncoder;
  * the final StressEncoder output.

Each representation is mean-pooled over the same audio windows. Grouped Ridge
regression predicts log-F0, RMS energy, and duration-related targets. If TinyStress
has no word-end annotations, the duration target is explicitly an onset-to-next-
onset interval proxy (which includes pauses and is NOT true articulatory duration).

Evaluation utterances are grouped so windows from the same utterance cannot appear
in both probe-training and probe-test sets. This is a diagnostic representation
probe, not a benchmark stress-classification score.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import random
import re
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import parselmouth
except ImportError as exc:
    raise SystemExit("Install Praat-Parselmouth: pip install praat-parselmouth") from exc

try:
    from datasets import Audio, Dataset, DatasetDict, load_from_disk
    from transformers import WhisperConfig
except ImportError as exc:
    raise SystemExit("Activate the prowhistress environment and install datasets/transformers") from exc

DEFAULT_BASE = Path('/home/jenil/lma/sal')


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def read_audio(obj: Any) -> tuple[np.ndarray, int]:
    if isinstance(obj, dict):
        if obj.get('array') is not None:
            y = np.asarray(obj['array'], dtype=np.float32)
            sr = int(obj.get('sampling_rate') or 48000)
        elif obj.get('bytes') is not None:
            raw = obj['bytes']
            if isinstance(raw, memoryview):
                raw = raw.tobytes()
            with sf.SoundFile(io.BytesIO(raw)) as f:
                y = f.read(dtype='float32', always_2d=False)
                sr = int(f.samplerate)
        elif obj.get('path'):
            with sf.SoundFile(str(obj['path'])) as f:
                y = f.read(dtype='float32', always_2d=False)
                sr = int(f.samplerate)
        else:
            raise ValueError('Audio struct has neither array, bytes nor path')
    elif isinstance(obj, (str, Path)):
        with sf.SoundFile(str(obj)) as f:
            y = f.read(dtype='float32', always_2d=False)
            sr = int(f.samplerate)
    else:
        raise TypeError(f'Unsupported audio value: {type(obj)}')
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 2:
        y = y.mean(axis=1)
    if y.size == 0:
        raise ValueError('Empty audio')
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    if np.max(np.abs(y)) > 1.5:
        y = y / 32768.0
    return y, sr


def resample_audio(y: np.ndarray, sr: int, target_sr: int = 16000) -> np.ndarray:
    if sr == target_sr:
        return y.astype(np.float32, copy=False)
    g = math.gcd(sr, target_sr)
    return resample_poly(y, target_sr // g, sr // g).astype(np.float32)


def acoustic_targets(y: np.ndarray, sr: int, frame_times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Frame-aligned log2(F0) (NaN if unvoiced) and RMS dB."""
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)
    pitch = snd.to_pitch_ac(
        time_step=0.01, pitch_floor=60.0, pitch_ceiling=500.0,
        very_accurate=False, silence_threshold=0.03, voicing_threshold=0.45,
    )
    p_times = np.asarray(pitch.xs(), dtype=np.float64)
    p_hz = np.asarray(pitch.selected_array['frequency'], dtype=np.float64)
    p_hz[~np.isfinite(p_hz)] = 0.0
    p_hz[p_hz <= 0] = 0.0
    f0 = np.interp(frame_times, p_times, p_hz, left=0.0, right=0.0)
    log_f0 = np.full(frame_times.shape, np.nan, dtype=np.float32)
    voiced = f0 > 0
    log_f0[voiced] = np.log2(f0[voiced]).astype(np.float32)

    frame = max(64, int(round(sr * 0.025)))
    hop = max(1, int(round(sr * 0.010)))
    if len(y) < frame:
        y = np.pad(y, (0, frame - len(y)))
    starts = np.arange(0, max(1, len(y) - frame + 1), hop, dtype=np.int64)
    win = np.hanning(frame).astype(np.float32)
    rms = np.empty(len(starts), dtype=np.float32)
    for i, st in enumerate(starts):
        seg = y[st:st + frame]
        rms[i] = np.sqrt(np.mean((seg * win) ** 2) + 1e-12)
    rms_times = (starts + frame / 2.0) / sr
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-8))
    energy = np.interp(frame_times, rms_times, rms_db, left=float(rms_db[0]), right=float(rms_db[-1]))
    return log_f0, energy.astype(np.float32)


def _scalar_time(value: Any, keys: tuple[str, ...]) -> float | None:
    if isinstance(value, dict):
        for key in keys:
            if key in value:
                try:
                    return float(value[key])
                except (TypeError, ValueError):
                    pass
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_time_sequence(value: Any, keys: tuple[str, ...]) -> list[float]:
    """Read numeric timestamp/duration lists and common list-of-dict schemas."""
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        try:
            value = json.loads(stripped)
        except Exception:
            # Simple comma/space separated numeric values.
            parts = re.split(r'[\s,;]+', stripped.strip('[]()'))
            out = []
            for part in parts:
                try:
                    out.append(float(part))
                except ValueError:
                    continue
            return out
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (int, float, np.number, dict)):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    out: list[float] = []
    for item in value:
        v = _scalar_time(item, keys)
        if v is not None and np.isfinite(v):
            out.append(float(v))
    return out


def extract_word_timing(row: dict[str, Any], audio_duration: float) -> tuple[list[float], list[float] | None, str]:
    """Return starts and optional exact durations; proxy durations are derived separately."""
    start_keys = ('start', 'start_time', 'start_s', 'timestamp', 'time')
    end_keys = ('end', 'end_time', 'end_s')
    dur_keys = ('duration', 'duration_s', 'word_duration')

    starts = parse_time_sequence(row.get('word_start_timestamps'), start_keys)
    ends = parse_time_sequence(row.get('word_end_timestamps'), end_keys)
    durs = parse_time_sequence(row.get('word_durations'), dur_keys)

    # Also support explicit per-word records if a dataset version uses them.
    word_records = row.get('word_timestamps')
    if not starts and word_records is not None:
        records = word_records if isinstance(word_records, (list, tuple, np.ndarray)) else [word_records]
        starts_from_records, ends_from_records = [], []
        for rec in records:
            if isinstance(rec, dict):
                s = _scalar_time(rec, start_keys)
                e = _scalar_time(rec, end_keys)
                if s is not None:
                    starts_from_records.append(s)
                    ends_from_records.append(e if e is not None else np.nan)
        starts = starts_from_records
        if starts and all(np.isfinite(v) for v in ends_from_records):
            ends = [float(v) for v in ends_from_records]

    # Keep finite starts in temporal order and trim malformed/out-of-range values.
    clean = [(float(s), i) for i, s in enumerate(starts) if np.isfinite(s) and 0 <= float(s) < audio_duration]
    clean.sort(key=lambda x: x[0])
    if not clean:
        return [], None, 'unavailable'
    sorted_starts = [s for s, _ in clean]
    original_indices = [i for _, i in clean]

    exact_durations: list[float] | None = None
    if len(ends) == len(starts):
        candidate = [float(ends[i]) - float(starts[i]) for i in original_indices]
        if all(np.isfinite(d) and d > 0 for d in candidate):
            exact_durations = candidate
    elif len(durs) == len(starts):
        candidate = [float(durs[i]) for i in original_indices]
        if all(np.isfinite(d) and d > 0 for d in candidate):
            exact_durations = candidate

    source = 'exact_word_end_or_duration' if exact_durations is not None else 'onset_interval_proxy'
    return sorted_starts, exact_durations, source


def duration_targets_for_windows(
    starts: list[float], exact_durations: list[float] | None,
    audio_duration: float, window_bounds: list[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Assign log2 duration or log2 onset-interval proxy to windows containing word onsets."""
    proxy = np.full(len(window_bounds), np.nan, dtype=np.float32)
    exact = np.full(len(window_bounds), np.nan, dtype=np.float32)
    if not starts:
        return exact, proxy
    proxy_durs = [
        (starts[i + 1] - starts[i]) if i + 1 < len(starts) else (audio_duration - starts[i])
        for i in range(len(starts))
    ]
    for wi, (ws, we) in enumerate(window_bounds):
        word_ids = [i for i, s in enumerate(starts) if ws <= s < we]
        if not word_ids:
            continue
        pdurs = [proxy_durs[i] for i in word_ids if np.isfinite(proxy_durs[i]) and proxy_durs[i] > 0]
        if pdurs:
            proxy[wi] = float(np.log2(np.median(pdurs)))
        if exact_durations is not None:
            edurs = [exact_durations[i] for i in word_ids if np.isfinite(exact_durations[i]) and exact_durations[i] > 0]
            if edurs:
                exact[wi] = float(np.log2(np.median(edurs)))
    return exact, proxy


def build_model(repo: Path, model_path: Path, backbone: str, device: torch.device):
    if not repo.exists():
        raise FileNotFoundError(f'Repository not found: {repo}')
    if not model_path.exists():
        raise FileNotFoundError(f'Model checkpoint not found: {model_path}')
    meta_path = model_path / 'metadata.json'
    if not meta_path.exists():
        raise FileNotFoundError(f'Missing checkpoint metadata: {meta_path}')
    metadata = json.loads(meta_path.read_text(encoding='utf-8'))
    sys.path.insert(0, str(repo.resolve()))
    from whistress.model.model import WhiStress  # type: ignore

    config = WhisperConfig.from_pretrained(backbone)
    model = WhiStress(
        config,
        layer_for_head=int(metadata.get('layer_for_head', 9)),
        whisper_backbone_name=backbone,
        d_ctx=int(metadata.get('d_ctx', 256)),
        stress_encoder_layers=int(metadata.get('stress_encoder_layers', 3)),
        stress_encoder_input_layer=int(metadata.get('stress_encoder_input_layer', 9)),
        decoder_input_layer=int(metadata.get('decoder_input_layer', 12)),
        stress_reg_coeff=float(metadata.get('stress_reg_coeff', 0.0)),
        dropout=float(metadata.get('dropout', 0.0)),
        freeze_stress_encoder=False,
    ).to(device)
    model.load_model(str(model_path), device=str(device))
    model.eval()
    model.whisper_model.eval()
    model.stress_encoder.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, metadata


def get_stress_encoder_layers(model: torch.nn.Module):
    """Support both wrapper-based and direct TransformerEncoder implementations."""
    encoder = getattr(model.stress_encoder, 'encoder', model.stress_encoder)
    layers = getattr(encoder, 'layers', None)
    if layers is None or len(layers) == 0:
        raise RuntimeError('Could not locate Transformer layers at stress_encoder.encoder.layers')
    return list(layers)


def load_split(dataset_dir: Path, split: str):
    loaded = load_from_disk(str(dataset_dir))
    if isinstance(loaded, DatasetDict):
        if split not in loaded:
            raise KeyError(f"Split {split!r} absent; available={list(loaded.keys())}")
        ds = loaded[split]
    elif isinstance(loaded, Dataset):
        ds = loaded
    else:
        raise TypeError(f'Unexpected saved dataset type: {type(loaded)}')
    try:
        ds = ds.cast_column('audio', Audio(sampling_rate=16000, decode=False))
    except Exception:
        pass
    return ds


def make_probe(n_jobs: int = 4) -> GridSearchCV:
    pipe = Pipeline([('scale', StandardScaler()), ('ridge', Ridge())])
    return GridSearchCV(
        pipe,
        param_grid={'ridge__alpha': [0.1, 1.0, 10.0, 100.0]},
        scoring='r2', cv=GroupKFold(n_splits=3), n_jobs=n_jobs, refit=True,
    )


def safe_pearson(y: np.ndarray, pred: np.ndarray) -> float:
    if len(y) < 3 or np.std(y) < 1e-10 or np.std(pred) < 1e-10:
        return float('nan')
    return float(pearsonr(y, pred).statistic)


def cluster_bootstrap_r2(y: np.ndarray, pred: np.ndarray, groups: np.ndarray,
                          n_boot: int, seed: int) -> tuple[float, float]:
    """Percentile CI from resampling utterances, not individual windows."""
    if n_boot <= 0:
        return float('nan'), float('nan')
    unique = np.unique(groups)
    if len(unique) < 3:
        return float('nan'), float('nan')
    by_group = {g: np.flatnonzero(groups == g) for g in unique}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([by_group[g] for g in sampled])
        if len(idx) >= 3 and np.std(y[idx]) > 1e-10:
            values.append(float(r2_score(y[idx], pred[idx])))
    if len(values) < max(20, int(0.25 * n_boot)):
        return float('nan'), float('nan')
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def create_visualizations(results: pd.DataFrame, predictions: pd.DataFrame,
                          output_dir: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig_dir = output_dir / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)
    rep_order = list(dict.fromkeys(results['representation'].tolist()))
    target_order = list(dict.fromkeys(results['target'].tolist()))
    labels = [r.replace('Whisper_encoder_layer_', 'Whisper L')
                .replace('ProWhiStress_StressEncoder_layer_', 'StressEnc block ')
                .replace('ProWhiStress_StressEncoder_input', 'StressEnc input')
                .replace('ProWhiStress_StressEncoder_output', 'StressEnc final')
              for r in rep_order]

    # Layer-wise R2 bar charts with utterance-cluster bootstrap confidence intervals.
    n_targets = len(target_order)
    fig, axes = plt.subplots(n_targets, 1, figsize=(max(11, len(rep_order) * 1.25), 4.2 * n_targets), squeeze=False)
    for ax, target in zip(axes[:, 0], target_order):
        sub = results[results.target == target].set_index('representation').reindex(rep_order).dropna(subset=['test_R2'])
        x = np.arange(len(sub))
        lows = np.maximum(0, sub['test_R2'].to_numpy() - sub['test_R2_ci_low'].to_numpy())
        highs = np.maximum(0, sub['test_R2_ci_high'].to_numpy() - sub['test_R2'].to_numpy())
        yerr = np.vstack([np.nan_to_num(lows), np.nan_to_num(highs)])
        ax.bar(x, sub['test_R2'].to_numpy(), yerr=yerr, capsize=3)
        ax.axhline(0, linewidth=0.9)
        ax.set_xticks(x, [labels[rep_order.index(r)] for r in sub.index], rotation=35, ha='right')
        ax.set_ylabel('Held-out R²')
        ax.set_title(target.replace('_', ' ') + ' — higher is better')
        ax.grid(axis='y', alpha=0.25)
    fig.suptitle('Prosodic information recoverability by representation\n95% utterance-cluster bootstrap intervals', y=1.005)
    fig.tight_layout()
    fig.savefig(fig_dir / 'r2_barplots_with_ci.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

    # Heatmaps: one for R2 and one for MAE, with explicit numeric annotations.
    for metric, title, filename, fmt in [
        ('test_R2', 'Held-out R² (higher is better)', 'r2_heatmap.png', '.3f'),
        ('test_MAE', 'Held-out MAE (lower is better)', 'mae_heatmap.png', '.3f'),
        ('test_Pearson_r', 'Held-out Pearson correlation (higher is better)', 'pearson_heatmap.png', '.3f'),
    ]:
        pivot = results.pivot(index='representation', columns='target', values=metric).reindex(index=rep_order, columns=target_order)
        vals = pivot.to_numpy(dtype=float)
        fig, ax = plt.subplots(figsize=(max(8, len(target_order) * 2.4), max(5, len(rep_order) * 0.62)))
        im = ax.imshow(vals, aspect='auto')
        ax.set_xticks(np.arange(len(target_order)), [t.replace('_', '\n') for t in target_order])
        ax.set_yticks(np.arange(len(rep_order)), labels)
        ax.set_title(title)
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                text = '—' if not np.isfinite(vals[i, j]) else format(vals[i, j], fmt)
                ax.text(j, i, text, ha='center', va='center', fontsize=9)
        fig.colorbar(im, ax=ax, shrink=0.82)
        fig.tight_layout()
        fig.savefig(fig_dir / filename, dpi=200, bbox_inches='tight')
        plt.close(fig)

    # Gold-vs-predicted for the strongest representation, Whisper input layer, and StressEncoder final.
    focus_reps = []
    for candidate in ['ProWhiStress_StressEncoder_input', 'ProWhiStress_StressEncoder_output']:
        if candidate in rep_order and candidate not in focus_reps:
            focus_reps.append(candidate)
    for target in target_order:
        sub = results[results.target == target]
        if not sub.empty:
            best = sub.sort_values('test_R2', ascending=False).iloc[0]['representation']
            if best not in focus_reps:
                focus_reps.append(best)
    focus_reps = focus_reps[:4]
    nrows = len(target_order)
    ncols = max(1, len(focus_reps))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows), squeeze=False)
    for ri, target in enumerate(target_order):
        for ci, rep in enumerate(focus_reps):
            ax = axes[ri, ci]
            sub = predictions[(predictions.target == target) & (predictions.representation == rep)]
            if sub.empty:
                ax.axis('off')
                continue
            gold = sub['gold_value'].to_numpy()
            pred = sub['predicted_value'].to_numpy()
            if len(gold) > 2500:
                idx = np.linspace(0, len(gold) - 1, 2500).astype(int)
                gold, pred = gold[idx], pred[idx]
            ax.scatter(gold, pred, s=9, alpha=0.28)
            lo = float(min(np.min(gold), np.min(pred)))
            hi = float(max(np.max(gold), np.max(pred)))
            ax.plot([lo, hi], [lo, hi], linestyle='--', linewidth=1)
            metric_row = results[(results.target == target) & (results.representation == rep)].iloc[0]
            ax.set_title(f"{target}\n{rep.replace('ProWhiStress_', '').replace('Whisper_encoder_', 'Whisper ')}\nR²={metric_row.test_R2:.3f}")
            ax.set_xlabel('Gold target')
            ax.set_ylabel('Predicted target')
            ax.grid(alpha=0.2)
    fig.suptitle('Held-out gold vs predicted values', y=1.01)
    fig.tight_layout()
    fig.savefig(fig_dir / 'gold_vs_predicted.png', dpi=190, bbox_inches='tight')
    plt.close(fig)

    # Absolute-error boxplots by representation and target.
    fig, axes = plt.subplots(n_targets, 1, figsize=(max(11, len(rep_order) * 1.25), 4.0 * n_targets), squeeze=False)
    for ax, target in zip(axes[:, 0], target_order):
        sub = predictions[predictions.target == target]
        data, tick_labels = [], []
        for rep in rep_order:
            vals = sub[sub.representation == rep]
            if not vals.empty:
                errors = np.abs(vals['gold_value'].to_numpy() - vals['predicted_value'].to_numpy())
                data.append(errors)
                tick_labels.append(labels[rep_order.index(rep)])
        if data:
            ax.boxplot(data, showfliers=False, showmeans=True)
            ax.set_xticks(np.arange(1, len(tick_labels) + 1), tick_labels, rotation=35, ha='right')
        ax.set_ylabel('Absolute error')
        ax.set_title(target.replace('_', ' ') + ' — lower is better')
        ax.grid(axis='y', alpha=0.25)
    fig.suptitle('Held-out prediction error by representation', y=1.005)
    fig.tight_layout()
    fig.savefig(fig_dir / 'absolute_error_boxplots.png', dpi=190, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description='Layer-wise prosody probing for Whisper and ProWhiStress')
    ap.add_argument('--base', type=Path, default=DEFAULT_BASE)
    ap.add_argument('--repo', type=Path, default=DEFAULT_BASE / 'ProWhistress-baseline' / 'ProWhistress-en')
    ap.add_argument('--dataset-dir', type=Path, default=None)
    ap.add_argument('--model-path', type=Path, required=True, help='Trained ProWhiStress best_model directory')
    ap.add_argument('--whisper-backbone', default='openai/whisper-small.en')
    ap.add_argument('--split', default='test', choices=['train', 'test'])
    ap.add_argument('--max-utterances', type=int, default=500)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--layers', default='3,6,9,12', help='Whisper encoder hidden-state indices to probe')
    ap.add_argument('--window-ms', type=int, default=300)
    ap.add_argument('--hop-ms', type=int, default=300, help='Use 300 for non-overlapping windows')
    ap.add_argument('--test-size', type=float, default=0.25)
    ap.add_argument('--bootstrap-iters', type=int, default=200, help='Utterance-cluster bootstrap iterations for R2 CIs')
    ap.add_argument('--output-dir', type=Path, default=None)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--n-jobs', type=int, default=4)
    args = ap.parse_args()

    if args.window_ms <= 0 or args.hop_ms <= 0:
        raise ValueError('--window-ms and --hop-ms must be positive')
    if not 0 < args.test_size < 1:
        raise ValueError('--test-size must be between 0 and 1')
    args.dataset_dir = args.dataset_dir or (args.base / 'datasets' / 'TinyStress-15K')
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    args.output_dir = args.output_dir or (args.base / 'analysis' / f'prowhistress_prosody_probe_v2_{args.split}_{args.max_utterances}_{stamp}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    log(f'Loading trained ProWhiStress checkpoint: {args.model_path}')
    model, metadata = build_model(args.repo, args.model_path, args.whisper_backbone, device)
    input_layer = int(metadata.get('stress_encoder_input_layer', 9))
    whisper_layers = sorted(set(int(x.strip()) for x in args.layers.split(',') if x.strip()))
    if input_layer not in whisper_layers:
        whisper_layers.append(input_layer)
    whisper_layers = sorted(set(whisper_layers))
    if any(x < 1 or x > 12 for x in whisper_layers):
        raise ValueError('Whisper layer indices must be 1..12 (index 0 is embedding output)')

    stress_layers = get_stress_encoder_layers(model)
    reps: dict[str, list[np.ndarray]] = {f'Whisper_encoder_layer_{l}': [] for l in whisper_layers}
    reps['ProWhiStress_StressEncoder_input'] = []
    for i in range(len(stress_layers)):
        reps[f'ProWhiStress_StressEncoder_layer_{i + 1}'] = []
    reps['ProWhiStress_StressEncoder_output'] = []

    log(f'Whisper layers={whisper_layers}; StressEncoder input=Whisper layer {input_layer}; internal blocks={len(stress_layers)}')
    ds = load_split(args.dataset_dir, args.split)
    rng = random.Random(args.seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    indices = sorted(indices[:min(args.max_utterances, len(indices))])
    log(f'Selected {len(indices)} / {len(ds)} utterances from split={args.split}')

    target_lists: dict[str, list[float]] = {
        'log2_F0': [], 'RMS_energy_dB': [],
        'log2_onset_interval_proxy_s': [], 'log2_word_duration_s': [],
    }
    groups: list[str] = []
    window_starts: list[float] = []
    window_ends: list[float] = []
    extraction_records: list[dict[str, Any]] = []
    skipped = 0
    timing_source_counts: dict[str, int] = {}
    t0 = time.time()

    encoder = model.whisper_model.model.encoder
    feature_extractor = model.processor.feature_extractor
    hop_s = 0.020
    win_frames = max(2, int(round(args.window_ms / 20.0)))
    hop_frames = max(1, int(round(args.hop_ms / 20.0)))

    hook_cache: dict[int, torch.Tensor] = {}
    def make_hook(layer_idx: int):
        def capture(_module, _inputs, output):
            value = output[0] if isinstance(output, (tuple, list)) else output
            hook_cache[layer_idx] = value
        return capture
    hook_handles = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(stress_layers)]

    try:
        for count, row_idx in enumerate(indices, start=1):
            try:
                row = ds[int(row_idx)]
                y, sr = read_audio(row['audio'])
                y = resample_audio(y, sr, 16000)
                sr = 16000
                duration_s = len(y) / sr
                if duration_s < args.window_ms / 1000.0:
                    skipped += 1
                    continue
                inputs = feature_extractor(y, sampling_rate=sr, return_tensors='pt')
                input_features = inputs.input_features.to(device)
                hook_cache.clear()
                with torch.inference_mode():
                    enc_out = encoder(input_features=input_features, output_hidden_states=True, return_dict=True)
                    hidden = enc_out.hidden_states
                    if hidden is None:
                        raise RuntimeError('Whisper encoder returned no hidden_states')
                    raw_layers = {l: hidden[l][0].float().cpu().numpy() for l in whisper_layers}
                    stress_input = hidden[input_layer]
                    stress_output_t = model.stress_encoder(stress_input)
                    captured_layers = {
                        i: hook_cache[i][0].float().cpu().numpy()
                        for i in range(len(stress_layers)) if i in hook_cache
                    }
                    stress_output = stress_output_t[0].float().cpu().numpy()
                if len(captured_layers) != len(stress_layers):
                    raise RuntimeError(f'Captured {len(captured_layers)} / {len(stress_layers)} StressEncoder block outputs')

                n_valid = min(next(iter(raw_layers.values())).shape[0], int(math.ceil(duration_s / hop_s)))
                if n_valid < win_frames:
                    skipped += 1
                    continue
                frame_times = (np.arange(n_valid, dtype=np.float32) + 0.5) * hop_s
                log_f0, energy_db = acoustic_targets(y, sr, frame_times)

                utterance_id = str(row.get('id', row_idx))
                starts, exact_durations, timing_source = extract_word_timing(row, duration_s)
                timing_source_counts[timing_source] = timing_source_counts.get(timing_source, 0) + 1
                window_bounds: list[tuple[float, float]] = []
                local_specs: list[tuple[int, int, float, float]] = []
                for st in range(0, n_valid - win_frames + 1, hop_frames):
                    en = st + win_frames
                    ws, we = float(st * hop_s), float(min(en * hop_s, duration_s))
                    window_bounds.append((ws, we))
                    local_specs.append((st, en, ws, we))
                exact_dur_win, proxy_dur_win = duration_targets_for_windows(starts, exact_durations, duration_s, window_bounds)
                made = 0
                for wi, (st, en, ws, we) in enumerate(local_specs):
                    f0_seg = log_f0[st:en]
                    energy_seg = energy_db[st:en]
                    voiced = f0_seg[np.isfinite(f0_seg)]
                    f0_value = float(np.median(voiced)) if len(voiced) >= max(3, int(0.30 * win_frames)) else float('nan')
                    energy_value = float(np.mean(energy_seg))
                    for l in whisper_layers:
                        reps[f'Whisper_encoder_layer_{l}'].append(raw_layers[l][st:en].mean(axis=0).astype(np.float32))
                    reps['ProWhiStress_StressEncoder_input'].append(stress_input[0, st:en].float().mean(dim=0).cpu().numpy().astype(np.float32))
                    for li in range(len(stress_layers)):
                        reps[f'ProWhiStress_StressEncoder_layer_{li + 1}'].append(captured_layers[li][st:en].mean(axis=0).astype(np.float32))
                    reps['ProWhiStress_StressEncoder_output'].append(stress_output[st:en].mean(axis=0).astype(np.float32))

                    target_lists['log2_F0'].append(f0_value)
                    target_lists['RMS_energy_dB'].append(energy_value)
                    target_lists['log2_onset_interval_proxy_s'].append(float(proxy_dur_win[wi]))
                    target_lists['log2_word_duration_s'].append(float(exact_dur_win[wi]))
                    groups.append(utterance_id)
                    window_starts.append(ws)
                    window_ends.append(we)
                    made += 1
                extraction_records.append({
                    'utterance_id': utterance_id, 'row_index': int(row_idx),
                    'duration_s': duration_s, 'windows': made,
                    'word_timing_source': timing_source, 'word_onsets': len(starts),
                    'exact_word_durations_available': exact_durations is not None,
                })
            except Exception as exc:
                skipped += 1
                if skipped <= 10:
                    log(f'[WARN] row {row_idx} skipped: {type(exc).__name__}: {exc}')
            if count % 25 == 0 or count == len(indices):
                log(f'Extracted {count}/{len(indices)} utterances; windows={len(groups)}; skipped={skipped}; elapsed={time.time()-t0:.1f}s')
    finally:
        for handle in hook_handles:
            handle.remove()

    if len(groups) < 100:
        raise RuntimeError(f'Only {len(groups)} windows extracted; need >=100. Check audio and word timestamps.')

    group_arr = np.asarray(groups)
    starts_arr = np.asarray(window_starts, dtype=np.float32)
    ends_arr = np.asarray(window_ends, dtype=np.float32)
    target_arrays = {k: np.asarray(v, dtype=np.float32) for k, v in target_lists.items()}

    all_idx = np.arange(len(group_arr))
    splitter = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=args.seed)
    train_idx, test_idx = next(splitter.split(all_idx, groups=group_arr))
    log(f'Grouped probe split: train={len(train_idx)} windows, test={len(test_idx)} windows; utterances={len(set(group_arr))}')

    result_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for rep_i, (rep_name, x_list) in enumerate(reps.items()):
        X = np.vstack(x_list).astype(np.float32)
        for target_name, y_all in target_arrays.items():
            finite = np.isfinite(y_all)
            tr = train_idx[finite[train_idx]]
            te = test_idx[finite[test_idx]]
            if len(tr) < 50 or len(te) < 20 or len(set(group_arr[tr])) < 3:
                log(f'[INFO] Not enough aligned examples for {rep_name}/{target_name}; skipping (train={len(tr)}, test={len(te)})')
                continue
            probe = make_probe(args.n_jobs)
            probe.fit(X[tr], y_all[tr], groups=group_arr[tr])
            pred = probe.predict(X[te])
            score_r2 = float(r2_score(y_all[te], pred))
            mae = float(mean_absolute_error(y_all[te], pred))
            rmse = float(np.sqrt(mean_squared_error(y_all[te], pred)))
            corr = safe_pearson(y_all[te], pred)
            ci_low, ci_high = cluster_bootstrap_r2(
                y_all[te], pred, group_arr[te], args.bootstrap_iters,
                args.seed + rep_i * 101 + len(result_rows),
            )
            best_alpha = float(probe.best_params_['ridge__alpha'])
            result_rows.append({
                'representation': rep_name, 'target': target_name,
                'n_train_windows': int(len(tr)), 'n_test_windows': int(len(te)),
                'n_train_utterances': int(len(set(group_arr[tr]))),
                'n_test_utterances': int(len(set(group_arr[te]))),
                'best_ridge_alpha': best_alpha,
                'test_R2': score_r2, 'test_R2_ci_low': ci_low, 'test_R2_ci_high': ci_high,
                'test_MAE': mae, 'test_RMSE': rmse, 'test_Pearson_r': corr,
            })
            for k, idx in enumerate(te):
                prediction_rows.append({
                    'representation': rep_name, 'target': target_name,
                    'utterance_id': group_arr[idx],
                    'window_start_s': float(starts_arr[idx]),
                    'window_end_s': float(ends_arr[idx]),
                    'gold_value': float(y_all[idx]), 'predicted_value': float(pred[k]),
                })
            log(f'{rep_name} -> {target_name}: R2={score_r2:.4f}, MAE={mae:.4f}, alpha={best_alpha:g}')

    results = pd.DataFrame(result_rows)
    predictions = pd.DataFrame(prediction_rows)
    if results.empty:
        raise RuntimeError('No probe results generated')
    results.to_csv(args.output_dir / 'probe_metrics.csv', index=False)
    predictions.to_csv(args.output_dir / 'probe_predictions.csv', index=False)
    pd.DataFrame(extraction_records).to_csv(args.output_dir / 'extracted_utterances.csv', index=False)
    create_visualizations(results, predictions, args.output_dir)

    try:
        results_md = results.to_markdown(index=False)
    except Exception:
        results_md = results.to_string(index=False)
    duration_coverage = {
        'exact_word_duration_windows': int(np.isfinite(target_arrays['log2_word_duration_s']).sum()),
        'onset_interval_proxy_windows': int(np.isfinite(target_arrays['log2_onset_interval_proxy_s']).sum()),
        'timing_source_utterances': timing_source_counts,
    }
    report = [
        '# ProWhiStress layer-wise prosody representation probing', '',
        f'- Dataset: `{args.dataset_dir}`', f'- Dataset split: `{args.split}`',
        f'- Sampled utterances: {len(indices)}',
        f'- Successfully processed utterances: {len(extraction_records)}',
        f'- Windows extracted: {len(groups)}', f'- Skipped utterances: {skipped}',
        f'- ProWhiStress checkpoint: `{args.model_path}`',
        f'- StressEncoder input: Whisper encoder hidden-state index {input_layer}',
        f'- StressEncoder blocks probed: {len(stress_layers)} (each block output plus final output)',
        f'- Window length / hop: {args.window_ms} ms / {args.hop_ms} ms',
        f'- Probe split: utterance-grouped; train fraction {1-args.test_size:.2f}, test fraction {args.test_size:.2f}',
        '', '## Research question',
        'How linearly recoverable are pitch, energy, and word-timing-related cues from Whisper encoder layers and the successive representations inside the ProWhiStress acoustic StressEncoder?',
        '', '## Duration target caveat',
        '- `log2_word_duration_s` is evaluated only when explicit word-end timestamps or word-duration annotations exist in the row.',
        '- `log2_onset_interval_proxy_s` is calculated as the time from one word onset to the next (last word: onset to audio end). It includes inter-word pauses and must NOT be described as true word duration.',
        '- Each duration-related target is assigned to the 300-ms window containing that word onset. Windows without an onset have no duration target.',
        f'- Duration target coverage: `{json.dumps(duration_coverage)}`',
        '', '## Results', results_md,
        '', '## Interpretation guidance',
        '- Higher held-out R² and Pearson r indicate stronger linear recoverability; lower MAE/RMSE indicate more accurate prediction.',
        '- Confidence intervals are 95% percentile intervals from resampling utterances (cluster bootstrap), not individual windows.',
        '- The ProWhiStress StressEncoder is optimized for stress discrimination, not reconstruction of raw F0, RMS or duration. It is not guaranteed to win this probe.',
        '- The StressEncoder input is also the corresponding Whisper encoder layer; the separately named input entry is included to make the branch transition visible.',
        '- This version probes the temporally aligned acoustic branch. The additional decoder/fusion branch is not mixed into these frame-window comparisons because it operates on text-token positions, not audio-frame positions.',
        '- This is a diagnostic representation probe, not a new stress-classification result, not a causal analysis, and not the official TinyStress benchmark score.',
        '- The sampled held-out test utterances are split again into probe-train and probe-test groups; model weights remain frozen.',
        '', '## Literature motivation',
        'Yosha, I., Shteyman, D., & Adi, Y. (2025). WHiSTRESS: Enriching Transcriptions with Sentence Stress Detection. Interspeech 2025. Their representation analysis probes Whisper for pitch and energy and uses decoder-side representations with forced alignment for duration.',
        'Gu, H., Tao, L., Jiang, F., Wang, Y., Qu, J., & Yang, Z. (2026). ProWhistress: An Enhanced Dual-Stream Transcription Architecture for Prosody-Aware Sentence Stress Detection. Interspeech 2026. The model contains an explicit StressEncoder acoustic branch and an additional decoder/fusion path.',
        '', '## Figures',
        '- `figures/r2_barplots_with_ci.png`: R² bar charts with utterance-cluster bootstrap intervals.',
        '- `figures/r2_heatmap.png`, `figures/mae_heatmap.png`, `figures/pearson_heatmap.png`: metric heatmaps across all representations and targets.',
        '- `figures/gold_vs_predicted.png`: held-out target/prediction scatterplots.',
        '- `figures/absolute_error_boxplots.png`: error distributions by representation.',
        '', '## Output files',
        '- `probe_metrics.csv`: primary results, confidence intervals, and selected Ridge alpha.',
        '- `probe_predictions.csv`: held-out predictions for every representation and target.',
        '- `extracted_utterances.csv`: per-utterance timing and extraction audit.',
        '- `run_metadata.json`: exact run configuration and checkpoint metadata.',
        '',
    ]
    (args.output_dir / 'REPORT.md').write_text('\n'.join(report), encoding='utf-8')
    run_meta = {
        'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'checkpoint_metadata': metadata, 'python_torch_version': torch.__version__,
        'device': str(device), 'generated_at': datetime.now().isoformat(timespec='seconds'),
        'windows': int(len(groups)), 'processed_utterances': int(len(extraction_records)),
        'skipped_utterances': int(skipped), 'duration_target_coverage': duration_coverage,
        'whisper_layers_probed': whisper_layers, 'stress_encoder_blocks_probed': len(stress_layers),
    }
    (args.output_dir / 'run_metadata.json').write_text(json.dumps(run_meta, indent=2), encoding='utf-8')
    log(f'Finished. Report: {args.output_dir / "REPORT.md"}')
    log(f'Metrics: {args.output_dir / "probe_metrics.csv"}')
    log(f'Figures: {args.output_dir / "figures"}')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        log(f'FAILED: {type(exc).__name__}: {exc}')
        traceback.print_exc()
        raise
