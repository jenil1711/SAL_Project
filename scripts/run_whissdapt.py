#!/usr/bin/env python3
"""Patch ProWhistress-en into a WhiSSDapt-style implementation and run experiments.

Experiments:
  * TinyStress-15K: train on the saved Arrow train split and evaluate on test; tau=0.01.
  * EmphAssess: train on ex03/ex04, evaluate on ex01/ex02; tau=0.1.
  * Expresso: exploratory read/default-emphasis train/test using *marked spans*;
    conversational speech has no word-level stress targets and is not scored.

This is a paper-guided reimplementation, not the authors' released code.
"""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any

DEFAULT_BASE = Path('/home/jenil/lma/sal')
RUN_LOG: Path | None = None
RUN_ROOT_PATH: Path | None = None


def resolve_repo(base: Path, explicit: Path | None):
    if explicit is not None:
        selected = explicit.expanduser().resolve()
        if (selected / 'whistress').is_dir(): return selected
        for child in (selected / 'ProWhistress-en', selected / 'ProWhistress/ProWhistress-en'):
            if (child / 'whistress').is_dir(): return child.resolve()
        return selected
    candidates = [base / 'ProWhistress/ProWhistress-en', base / 'ProWhistress']
    for candidate in candidates:
        if (candidate / 'whistress').is_dir(): return candidate.resolve()
    return candidates[0].resolve()

def log(message: str) -> None:
    line = f'[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {message}'
    print(line, flush=True)
    if RUN_LOG is not None:
        RUN_LOG.parent.mkdir(parents=True, exist_ok=True)
        with RUN_LOG.open('a', encoding='utf-8') as f:
            f.write(line + '\n')


def write_run_report(run_root: Path | None, status: str, error: str | None = None) -> None:
    """Write a readable experiment summary and concatenate all log/text outputs."""
    if run_root is None or not run_root.exists():
        return
    log_files = sorted(p for p in run_root.rglob('*') if p.is_file() and
                       p.suffix.lower() in {'.log', '.txt'} and p.name not in {'ALL_LOGS.txt', 'SUMMARY.md'})
    chunks = []
    for path in log_files:
        try:
            chunks.append(f"\n{'=' * 90}\nFILE: {path.relative_to(run_root)}\n{'=' * 90}\n")
            chunks.append(path.read_text(encoding='utf-8', errors='replace'))
        except Exception as exc:
            chunks.append(f"\n[Could not read {path}: {exc}]\n")
    (run_root / 'ALL_LOGS.txt').write_text(''.join(chunks) or 'No log files were generated.\n', encoding='utf-8')

    config_path = run_root / 'metadata/config.json'
    try:
        config = json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else {}
    except Exception:
        config = {}
    summary_path = run_root / 'summary.json'
    summary_text = summary_path.read_text(encoding='utf-8') if summary_path.exists() else ''
    report = [
        '# WhiSSDapt experiment run report', '',
        f'- **Status:** {status}',
        f'- **Run directory:** `{run_root}`',
        f'- **Generated:** {dt.datetime.now().isoformat(timespec="seconds")}',
        '- **Full collected logs:** `ALL_LOGS.txt`',
        '- **Live runner log:** `logs/runner.log`',
        '', '## Run configuration', '', '```json', json.dumps(config, indent=2), '```', ''
    ]
    if error:
        report += ['## Failure', '', '```text', error.rstrip(), '```', '']
    if summary_text:
        report += ['## Machine-readable metrics summary', '', '```json', summary_text, '```', '']
    if log_files:
        report += ['## Log files', ''] + [f'- `{p.relative_to(run_root)}`' for p in log_files] + ['']
    report += [
        '## Protocol notes', '',
        '- EmphAssess uses the runner split: train on ex03/ex04 speakers and evaluate on ex01/ex02 speakers.',
        '- Expresso results cover only the read/default-emphasis subset whose targets are obtained from marked spans. Conversational Expresso is unlabelled for word-level emphasis and is not included in supervised metrics.',
        '- Preflight success verifies dataset loading, one-row audio/feature processing, labels, and CUDA visibility. It is not a training result and does not validate full-run metrics.', ''
    ]
    (run_root / 'SUMMARY.md').write_text('\n'.join(report), encoding='utf-8')


def backup(path: Path) -> None:
    bak = path.with_name(path.name + '.pre_whissdapt.bak')
    if not bak.exists():
        shutil.copy2(path, bak)
        log(f'Backup: {bak}')


def write_once(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = path.read_text(encoding='utf-8')
        if old == content:
            return
        backup(path)
    path.write_text(content, encoding='utf-8')
    log(f'Wrote: {path}')


def replace_required(path: Path, old: str, new: str, label: str) -> None:
    src = path.read_text(encoding='utf-8')
    if new in src:
        return
    if old not in src:
        raise RuntimeError(f'Cannot patch {label}: expected code not found in {path}')
    backup(path)
    path.write_text(src.replace(old, new, 1), encoding='utf-8')
    log(f'Patched {label}')


WHISSDAPT_MODEL = r'''from __future__ import annotations
import os
import copy
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel, WhisperConfig, WhisperForConditionalGeneration, WhisperProcessor
from transformers.modeling_outputs import ModelOutput
from transformers.models.whisper.modeling_whisper import WhisperDecoderLayer


@dataclass
class WhiSSDaptOutput(ModelOutput):
    # Keep output small: Trainer does not need full Whisper vocabulary logits.
    loss: Optional[torch.Tensor] = None
    logits: Optional[torch.Tensor] = None
    preds: Optional[torch.Tensor] = None


class WhiStress(PreTrainedModel):
    """WhiSSDapt-style adaptive encoder/decoder layer fusion head.

    The Whisper-small.en backbone is frozen. Every hidden state (embedding
    output plus each transformer layer output) gets an independent learnable
    scalar in the encoder and decoder streams. Each stream is normalized with
    a temperature-scaled softmax, then summed. The aggregated decoder states
    pass through one extra Whisper decoder block cross-attending to aggregated
    encoder states, followed by a 768 -> 1536 -> 2 classifier.
    """
    config_class = WhisperConfig
    base_model_prefix = 'whissdapt'
    model_input_names = ['input_features', 'labels_head', 'whisper_labels']

    def __init__(self, config: WhisperConfig, layer_for_head: int = 9,
                 whisper_backbone_name: str = 'openai/whisper-small.en',
                 d_ctx: int = 256, stress_encoder_layers: int = 3,
                 stress_encoder_input_layer: int = 9, decoder_input_layer: int = 12,
                 stress_reg_coeff: float = 0.0, dropout: float = 0.0,
                 freeze_stress_encoder: bool = False, temperature: float | None = None):
        super().__init__(config)
        self.whisper_backbone_name = whisper_backbone_name
        self.whisper_model = WhisperForConditionalGeneration.from_pretrained(whisper_backbone_name)
        self.processor = WhisperProcessor.from_pretrained(whisper_backbone_name)

        whisper_config = self.whisper_model.config
        d_model = int(whisper_config.d_model)
        self.layer_for_head = int(layer_for_head)
        self.d_ctx = int(d_ctx)  # kept for compatibility with ProWhistress metadata
        self.stress_encoder_layers = int(stress_encoder_layers)
        self.stress_encoder_input_layer = int(stress_encoder_input_layer)
        self.decoder_input_layer = int(decoder_input_layer)
        self.stress_reg_coeff = 0.0

        env_tau = os.environ.get('WHISSDAPT_TAU')
        self.temperature = float(temperature if temperature is not None else (env_tau or '0.01'))
        if self.temperature <= 0:
            raise ValueError(f'WhiSSDapt temperature must be > 0, got {self.temperature}')

        # Whisper returns hidden_states=(embedding output, layer 1, ..., layer N).
        n_encoder_states = len(self.whisper_model.model.encoder.layers) + 1
        n_decoder_states = len(self.whisper_model.model.decoder.layers) + 1
        self.encoder_layer_logits = nn.Parameter(torch.zeros(n_encoder_states))
        self.decoder_layer_logits = nn.Parameter(torch.zeros(n_decoder_states))

        # Paper uses an additional decoder block. Initialize it from decoder
        # layer 9 (index 8 in Python's zero-based ModuleList).
        decoder_layers = self.whisper_model.model.decoder.layers
        source_index = max(0, min(self.layer_for_head - 1, len(decoder_layers) - 1))
        self.additional_decoder_block = WhisperDecoderLayer(whisper_config)
        self.additional_decoder_block.load_state_dict(copy.deepcopy(decoder_layers[source_index].state_dict()))

        self.classifier = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.ReLU(),
            nn.Linear(2 * d_model, 2),
        )
        # Reported paper weights: [1.0, 2.33] for unstressed/stressed.
        self.loss_fct = nn.CrossEntropyLoss(
            weight=torch.tensor([1.0, 2.33], dtype=torch.float32),
            ignore_index=-100,
        )

        # Freeze every parameter in the pretrained Whisper backbone.
        self.whisper_model.requires_grad_(False)
        self.whisper_model.eval()
        # Only layer logits, the copied decoder block, and classifier train.
        for p in self.additional_decoder_block.parameters():
            p.requires_grad = True
        for p in self.classifier.parameters():
            p.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        # The pretrained Whisper backbone must stay in eval mode and frozen.
        self.whisper_model.eval()
        return self

    def _weighted_sum(self, hidden_states, logits):
        if hidden_states is None or len(hidden_states) != logits.numel():
            raise RuntimeError(
                f'Hidden-state count mismatch: got {None if hidden_states is None else len(hidden_states)}, '
                f'expected {logits.numel()}'
            )
        weights = torch.softmax(logits / self.temperature, dim=0)
        # Sum one hidden state at a time; avoids materializing an extra LxBxTxD stack.
        result = torch.zeros_like(hidden_states[0])
        for weight, state in zip(weights, hidden_states):
            result = result + weight.to(dtype=state.dtype) * state
        return result, weights

    def forward(self, input_features, attention_mask=None, decoder_input_ids=None,
                labels_head=None, whisper_labels=None, sentence_index=None, **kwargs):
        device = input_features.device
        # No gradients through Whisper, but ordinary no_grad (not inference_mode)
        # allows autograd to differentiate the learned scalar fusion weights.
        with torch.no_grad():
            backbone = self.whisper_model(
                input_features=input_features,
                attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids,
                labels=whisper_labels if decoder_input_ids is None else None,
                output_hidden_states=True,
                return_dict=True,
            )
            encoder_states = backbone.encoder_hidden_states
            decoder_states = backbone.decoder_hidden_states

        encoder_agg, encoder_weights = self._weighted_sum(encoder_states, self.encoder_layer_logits)
        decoder_agg, decoder_weights = self._weighted_sum(decoder_states, self.decoder_layer_logits)

        # Decoder query stream attends to the adaptively aggregated encoder stream.
        extra_outputs = self.additional_decoder_block(
            hidden_states=decoder_agg,
            encoder_hidden_states=encoder_agg,
        )
        fused = extra_outputs[0]
        logits = self.classifier(fused)
        preds = logits.argmax(dim=-1)

        loss = None
        if labels_head is not None:
            labels_head = labels_head.to(device)
            if labels_head.shape != logits.shape[:2]:
                raise ValueError(
                    f'labels_head shape {tuple(labels_head.shape)} does not match token logits '
                    f'{tuple(logits.shape[:2])}. Check Whisper tokenizer/collator alignment.'
                )
            loss = self.loss_fct(logits.reshape(-1, 2), labels_head.reshape(-1))
            preds = preds.masked_fill(labels_head.eq(-100), -100)

        return WhiSSDaptOutput(loss=loss, logits=logits, preds=preds)

    @torch.no_grad()
    def generate(self, input_features, max_length=128, labels_head=None,
                 whisper_labels=None, **generate_kwargs):
        generated = self.whisper_model.generate(
            input_features=input_features, max_length=max_length,
            do_sample=False, **generate_kwargs
        )
        output = self.forward(input_features=input_features, decoder_input_ids=generated)
        return {'whisper_outputs': generated, 'preds': output.preds}

    def load_model(self, save_dir=None, device=None):
        if not save_dir:
            return self
        device = device or next(self.parameters()).device
        classifier_path = os.path.join(save_dir, 'classifier.pt')
        decoder_path = os.path.join(save_dir, 'additional_decoder_block.pt')
        fusion_path = os.path.join(save_dir, 'layer_fusion.pt')
        if os.path.isfile(classifier_path):
            self.classifier.load_state_dict(torch.load(classifier_path, map_location=device, weights_only=False))
        if os.path.isfile(decoder_path):
            self.additional_decoder_block.load_state_dict(torch.load(decoder_path, map_location=device, weights_only=False))
        if not os.path.isfile(fusion_path):
            raise FileNotFoundError(f'Missing {fusion_path}; this is not a saved WhiSSDapt model.')
        fusion = torch.load(fusion_path, map_location=device, weights_only=False)
        self.encoder_layer_logits.data.copy_(fusion['encoder_layer_logits'].to(self.encoder_layer_logits.device))
        self.decoder_layer_logits.data.copy_(fusion['decoder_layer_logits'].to(self.decoder_layer_logits.device))
        self.temperature = float(fusion.get('temperature', self.temperature))
        return self

    def layer_weight_dict(self):
        enc = torch.softmax(self.encoder_layer_logits.detach().float().cpu() / self.temperature, dim=0)
        dec = torch.softmax(self.decoder_layer_logits.detach().float().cpu() / self.temperature, dim=0)
        return {
            'temperature': self.temperature,
            'encoder': {f'layer_{i}': float(x) for i, x in enumerate(enc)},
            'decoder': {f'layer_{i}': float(x) for i, x in enumerate(dec)},
        }
'''

WHISSDAPT_DATA = r'''
import json
import re
from pathlib import Path
from collections import Counter
from datasets import Audio, Dataset, DatasetDict, Features, Sequence as HFSequence, Value, load_dataset, load_from_disk


def _read_json_records(path: Path):
    raw = path.read_text(encoding='utf-8-sig').strip()
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    if isinstance(obj, list): return obj
    if isinstance(obj, dict):
        if 'id' in obj and 'src_sentence' in obj: return [obj]
        for key in ('data', 'records', 'examples', 'gold_df'):
            if isinstance(obj.get(key), list): return obj[key]
    raise ValueError(f'Unsupported gold_df.json structure: {path}')


def _speaker(text: str):
    match = re.search(r'ex0([1-4])', str(text), flags=re.IGNORECASE)
    return f'ex0{match.group(1)}' if match else None


def _audio_cast(ds):
    if isinstance(ds, DatasetDict):
        return DatasetDict({k: v.cast_column('audio', Audio(sampling_rate=16000, decode=False))
                            if 'audio' in v.column_names else v for k, v in ds.items()})
    return ds.cast_column('audio', Audio(sampling_rate=16000, decode=False)) if 'audio' in ds.column_names else ds


def _parse_expresso_markup(text: str):
    # Remove official *emphasis* markup and return whitespace-token word indices.
    matches = list(re.finditer(r'\*([^*]+)\*', text or ''))
    if not matches: return ' '.join((text or '').split()), []
    chunks, marked_ranges, cursor, clean_len = [], [], 0, 0
    for match in matches:
        before = text[cursor:match.start()]
        chunks.append(before); clean_len += len(before)
        marked = match.group(1)
        start = clean_len
        chunks.append(marked); clean_len += len(marked)
        marked_ranges.append((start, clean_len))
        cursor = match.end()
    chunks.append(text[cursor:])
    clean = ''.join(chunks)
    words = list(re.finditer(r'\S+', clean))
    indices = [i for i, word in enumerate(words)
               if any(word.start() < b and word.end() > a for a, b in marked_ranges)]
    return clean.strip(), indices


def _load_expresso(root: Path):
    read_root = root / 'read' if (root / 'read').is_dir() else root
    if not (read_root / 'dataset_dict.json').is_file():
        raise FileNotFoundError(f'Expresso read DatasetDict not found: {read_root / "dataset_dict.json"}')
    source = _audio_cast(load_from_disk(str(read_root)))
    if not isinstance(source, DatasetDict):
        raise TypeError(f'Expresso read must be a DatasetDict, got {type(source)}')
    converted = {}
    for split in ('train', 'dev', 'test'):
        if split not in source: continue
        rows = []
        if not {'audio', 'text'}.issubset(set(source[split].column_names)):
            raise ValueError(f'Expresso read/{split} must contain audio and text; got {source[split].column_names}')
        for row in source[split]:
            clean, emphasis = _parse_expresso_markup(str(row.get('text', '')))
            # Only marked read-emphasis examples are valid stress/emphasis targets.
            if not emphasis: continue
            rows.append({'id': str(row.get('id', f'expresso_{split}_{len(rows)}')),
                         'transcription': clean, 'emphasis_indices': emphasis,
                         'audio': row['audio']})
        converted[split] = Dataset.from_list(rows, features=Features({
            'id': Value('string'), 'transcription': Value('string'),
            'emphasis_indices': HFSequence(Value('int64')),
            'audio': Audio(sampling_rate=16000, decode=False),
        }))
    if 'train' not in converted or len(converted['train']) == 0:
        raise RuntimeError('No marked *emphasis* examples in Expresso read/train. Verify text markup is retained.')
    if 'test' not in converted or len(converted['test']) == 0:
        raise RuntimeError('No marked *emphasis* examples in Expresso read/test; cannot compute held-out metrics.')
    return DatasetDict(converted)


def _find_audio(row, root: Path, audio_files: list[Path], by_stem: dict[str, Path]):
    rid = str(row.get('id', '')).strip()
    stem = Path(rid).stem
    if stem in by_stem: return by_stem[stem]
    voice_hint = _speaker(row.get('voice', '')) or _speaker(rid)
    digits_match = re.search(r'(\d+)$', stem)
    digits = str(int(digits_match.group(1))) if digits_match else None
    candidates = []
    for path in audio_files:
        if voice_hint and not path.name.lower().startswith(voice_hint): continue
        if digits is not None:
            m = re.search(r'(\d+)$', path.stem)
            if m and str(int(m.group(1))) == digits: candidates.append(path)
    if len(candidates) == 1: return candidates[0]
    if rid:
        candidates = [p for p in audio_files if stem.lower() in p.stem.lower()]
        if voice_hint: candidates = [p for p in candidates if p.name.lower().startswith(voice_hint)]
    if len(candidates) == 1: return candidates[0]
    raise FileNotFoundError(f'Cannot uniquely match EmphAssess id={rid!r}, voice={row.get("voice")!r}; candidates={candidates[:8]}')


def _load_emphassess(root: Path, json_path: Path):
    annotations = _read_json_records(json_path)
    audio_files = sorted(root.rglob('*.wav'))
    if not audio_files: raise FileNotFoundError(f'No EmphAssess WAVs under {root}')
    by_stem = {p.stem: p for p in audio_files}
    train_records, test_records, counts = [], [], Counter()
    for idx, row in enumerate(annotations):
        audio_path = _find_audio(row, root, audio_files, by_stem)
        speaker = _speaker(audio_path.name) or _speaker(row.get('voice', '')) or _speaker(row.get('id', ''))
        if speaker not in {'ex01', 'ex02', 'ex03', 'ex04'}:
            raise ValueError(f'Cannot infer EmphAssess speaker configuration from {audio_path.name!r}')
        raw_sentence = row.get('src_sentence', '')
        sentence = ' '.join(str(x) for x in raw_sentence) if isinstance(raw_sentence, (list, tuple)) else ' '.join(str(raw_sentence).split())
        if not sentence.strip(): raise ValueError(f'Empty src_sentence for EmphAssess id={row.get("id", idx)}')
        emphasis = row.get('gold_emphasis', []) or []
        if isinstance(emphasis, str):
            try: emphasis = json.loads(emphasis)
            except json.JSONDecodeError: emphasis = [int(x) for x in re.findall(r'-?\d+', emphasis)]
        rec = {'id': str(row.get('id', idx)), 'transcription': sentence,
               'emphasis_indices': [int(x) for x in emphasis], 'audio': str(audio_path)}
        counts[speaker] += 1
        (train_records if speaker in {'ex03', 'ex04'} else test_records).append(rec)
    if not train_records or not test_records:
        raise RuntimeError(f'EmphAssess split empty; speaker counts={dict(counts)}')
    if set(counts) != {'ex01', 'ex02', 'ex03', 'ex04'}:
        raise RuntimeError(f'Expected all four EmphAssess speakers, found {dict(counts)}')
    features = Features({'id': Value('string'), 'transcription': Value('string'),
                         'emphasis_indices': HFSequence(Value('int64')),
                         'audio': Audio(sampling_rate=16000, decode=False)})
    train_ds = Dataset.from_list(train_records, features=features)
    test_ds = Dataset.from_list(test_records, features=features)
    print(f'EmphAssess speaker counts: {dict(counts)}', flush=True)
    print(f'EmphAssess split: train ex03/ex04={len(train_ds)}, test ex01/ex02={len(test_ds)}', flush=True)
    return DatasetDict({'train': train_ds, 'test': test_ds})


def load_raw_local_dataset(source_root: str):
    # Load TinyStress Arrow/Parquet, Expresso read emphasis, or EmphAssess.
    root = Path(source_root).expanduser().resolve()
    if not root.exists(): raise FileNotFoundError(root)
    if (root / 'read' / 'dataset_dict.json').is_file(): return _load_expresso(root)
    if (root / 'dataset_dict.json').is_file(): return _audio_cast(load_from_disk(str(root)))
    json_files = list(root.rglob('gold_df.json'))
    if json_files:
        if len(json_files) != 1: raise RuntimeError(f'Expected one gold_df.json under {root}, found {json_files}')
        return _load_emphassess(root, json_files[0])
    data_dir = root / 'data'
    train_files = sorted(data_dir.glob('train-*.parquet')) if data_dir.is_dir() else []
    test_files = sorted(data_dir.glob('test-*.parquet')) if data_dir.is_dir() else []
    if train_files and test_files:
        return _audio_cast(load_dataset('parquet', data_files={'train': [str(p) for p in train_files], 'test': [str(p) for p in test_files]}))
    try: return _audio_cast(load_from_disk(str(root)))
    except Exception as exc: raise RuntimeError(f'Cannot interpret local dataset directory: {root}') from exc
''' 


PROCESS_AUDIO_METHOD = r'''    def aligned_whisper_transcriptions(self, example, model):
        # WHISSDAPT_SOUNDFILE_AUDIO_PREPROCESS_V2
        # The selected transcription is the provided reference text. We only need
        # Whisper log-Mel features; decoding a second transcript is unnecessary.
        import io
        import math
        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly

        audio = example['audio']
        if isinstance(audio, dict):
            if audio.get('bytes') is not None:
                waveform, sample_rate = sf.read(io.BytesIO(bytes(audio['bytes'])), dtype='float32')
            elif audio.get('path'):
                audio_path = str(audio['path'])
                if not os.path.isabs(audio_path):
                    source_root = os.environ.get('WHISSDAPT_SOURCE_DATASET') or os.environ.get('PROWHISTRESS_SOURCE_DATASET', '')
                    candidates = [os.path.join(source_root, audio_path),
                                  os.path.join(source_root, 'data', audio_path),
                                  os.path.join(source_root, 'read', audio_path)] if source_root else []
                    audio_path = next((candidate for candidate in candidates if os.path.isfile(candidate)), audio_path)
                waveform, sample_rate = sf.read(audio_path, dtype='float32')
            elif audio.get('array') is not None:
                waveform = np.asarray(audio['array'], dtype=np.float32)
                sample_rate = int(audio.get('sampling_rate', 16000))
            else:
                raise ValueError(f'Unsupported audio dictionary keys: {list(audio.keys())}')
        elif isinstance(audio, (str, Path)):
            audio_path = str(audio)
            if not os.path.isabs(audio_path):
                source_root = os.environ.get('WHISSDAPT_SOURCE_DATASET') or os.environ.get('PROWHISTRESS_SOURCE_DATASET', '')
                candidates = [os.path.join(source_root, audio_path),
                              os.path.join(source_root, 'data', audio_path),
                              os.path.join(source_root, 'read', audio_path)] if source_root else []
                audio_path = next((candidate for candidate in candidates if os.path.isfile(candidate)), audio_path)
            waveform, sample_rate = sf.read(audio_path, dtype='float32')
        else:
            waveform = np.asarray(audio, dtype=np.float32)
            sample_rate = 16000

        if waveform.ndim == 2:
            waveform = waveform.mean(axis=1)
        if waveform.ndim != 1 or waveform.size == 0:
            raise ValueError('Expected non-empty mono audio after channel mixing')
        if int(sample_rate) != 16000:
            gcd = math.gcd(int(sample_rate), 16000)
            waveform = resample_poly(waveform, 16000 // gcd, int(sample_rate) // gcd).astype(np.float32)
        example['input_features'] = self.processor(
            waveform.astype(np.float32), sampling_rate=16000,
            return_tensors='pt', truncation=True,
        ).input_features
        example['aligned_whisper_transcriptions'] = ''
        return example
'''

EMPHASIZED_METHOD = r'''    def emphasized_tokens(self, example, transcription_column_name,
                          emphasis_indices_column_name='emphasis_indices'):
        # WHISSDAPT_EMPTY_LABEL_SAFE
        # Align word-level gold indices to contiguous BPE-token spans. Matching
        # complete per-word sequences avoids marking an earlier repeated word
        # merely because it shares a token id with the emphasized word.
        input_ids = self.processor.tokenizer(example[transcription_column_name]).input_ids
        values = list(example[f'map_dict_{transcription_column_name}']['values'])
        raw_indices = example.get(emphasis_indices_column_name, []) or []
        stressed = set()
        for item in raw_indices:
            try:
                index = int(item)
            except (TypeError, ValueError):
                continue
            if 0 <= index < len(values):
                stressed.add(index)

        special_ids = set(int(x) for x in self.processor.tokenizer.all_special_ids)
        labels = [-100 if int(token_id) in special_ids else 0 for token_id in input_ids]
        cursor = 0
        for word_index, raw_word_tokens in enumerate(values):
            word_tokens = [int(x) for x in raw_word_tokens]
            if not word_tokens:
                continue
            found = -1
            for pos in range(cursor, len(input_ids) - len(word_tokens) + 1):
                if input_ids[pos:pos + len(word_tokens)] == word_tokens:
                    found = pos
                    break
            if found < 0:
                continue
            if word_index in stressed:
                for pos in range(found, found + len(word_tokens)):
                    labels[pos] = 1
            cursor = found + len(word_tokens)

        example[f'labels_head_{transcription_column_name}'] = torch.tensor(labels, dtype=torch.long)
        return example
'''


def patch_processor(repo: Path) -> None:
    path = repo / 'whistress/training/processor.py'
    src = path.read_text(encoding='utf-8')
    if 'from pathlib import Path' not in src:
        src = src.replace('import os\n', 'import os\nfrom pathlib import Path\n', 1)

    load_method = '''    def load_intonation_dataset(self):
        # WHISSDAPT_LOCAL_DATASET_LOADER_V2
        if os.path.isdir(str(self.ds_name)):
            from .whissdapt_data import load_raw_local_dataset
            return load_raw_local_dataset(str(self.ds_name))
        return load_dataset(self.ds_name, token=self.hf_token)
'''
    pattern = re.compile(r'(?m)^    def load_intonation_dataset\(self\):\n.*?(?=^    def map_words_to_tokens\()', re.S)
    if 'WHISSDAPT_LOCAL_DATASET_LOADER_V2' not in src:
        if not pattern.search(src):
            raise RuntimeError(f'Cannot locate DSProcessor.load_intonation_dataset in {path}')
        backup(path)
        src = pattern.sub(load_method + '\n', src, count=1)

    pat_audio = re.compile(r'(?m)^    def aligned_whisper_transcriptions\(self, example, model\):\n.*?(?=^    def filter_misaligned_samples\()', re.S)
    if 'WHISSDAPT_SOUNDFILE_AUDIO_PREPROCESS_V2' not in src:
        if not pat_audio.search(src):
            raise RuntimeError(f'Cannot locate aligned_whisper_transcriptions in {path}')
        backup(path)
        src = pat_audio.sub(PROCESS_AUDIO_METHOD + '\n', src, count=1)

    pat_labels = re.compile(r'(?m)^    def emphasized_tokens\(self,.*?(?=^    def prepare_dataset\()', re.S)
    if 'WHISSDAPT_EMPTY_LABEL_SAFE' not in src:
        if not pat_labels.search(src):
            raise RuntimeError(f'Cannot locate emphasized_tokens in {path}')
        backup(path)
        src = pat_labels.sub(EMPHASIZED_METHOD + '\n', src, count=1)

    path.write_text(src, encoding='utf-8')
    log('Patched processor.py for local Arrow/Parquet, EmphAssess, Expresso, and SoundFile decoding')


def patch_data_loader(repo: Path) -> None:
    path = repo / 'whistress/training/data_loader.py'
    src = path.read_text(encoding='utf-8')
    old_source = '''        if os.path.exists(save_path):
            ds_hf_train = save_path  # Use local preprocessed dataset path
        else:
            ds_hf_train = "slprl/TinyStress-15K"  # Use HuggingFace dataset name
'''
    new_source = '''        source_override = os.environ.get("WHISSDAPT_SOURCE_DATASET") or os.environ.get("PROWHISTRESS_SOURCE_DATASET")
        if source_override:
            ds_hf_train = source_override
        elif os.path.exists(save_path):
            ds_hf_train = save_path  # Use local preprocessed dataset path
        else:
            ds_hf_train = "slprl/TinyStress-15K"  # Use HuggingFace dataset name
'''
    if 'WHISSDAPT_SOURCE_DATASET' not in src:
        backup(path)
        if old_source in src:
            src = src.replace(old_source, new_source, 1)
        elif 'source_override = os.environ.get("PROWHISTRESS_SOURCE_DATASET")' in src:
            src = src.replace('source_override = os.environ.get("PROWHISTRESS_SOURCE_DATASET")',
                              'source_override = os.environ.get("WHISSDAPT_SOURCE_DATASET") or os.environ.get("PROWHISTRESS_SOURCE_DATASET")', 1)
        else:
            raise RuntimeError(f'Cannot patch local source override in {path}; compare repository version.')

    # Normalize processor targets to the names accepted by model.forward.
    # Upstream produces labels_<transcription> and labels_head_<transcription>,
    # while WhiSSDapt consumes whisper_labels and labels_head. This runs on
    # both newly preprocessed data and previously saved caches.
    normalize_marker = 'WHISSDAPT_NORMALIZE_BATCH_COLUMNS_V1'
    if normalize_marker not in src:
        helper = (
            "\ndef _whissdapt_normalize_dataset_columns(dataset, transcription_column_name):\n"
            "    whisper_source = f'labels_{transcription_column_name}'\n"
            "    head_source = f'labels_head_{transcription_column_name}'\n"
            "\n"
            "    def normalize_split(split):\n"
            "        columns = set(split.column_names)\n"
            "        if 'whisper_labels' not in columns:\n"
            "            if whisper_source not in columns:\n"
            "                raise RuntimeError(\n"
            "                    f'Missing Whisper token targets: expected whisper_labels or {whisper_source}; available columns: {sorted(columns)}'\n"
            "                )\n"
            "            split = split.rename_column(whisper_source, 'whisper_labels')\n"
            "            columns = set(split.column_names)\n"
            "        if 'labels_head' not in columns:\n"
            "            if head_source not in columns:\n"
            "                raise RuntimeError(\n"
            "                    f'Missing stress-head targets: expected labels_head or {head_source}; available columns: {sorted(columns)}'\n"
            "                )\n"
            "            split = split.rename_column(head_source, 'labels_head')\n"
            "        return split\n"
            "\n"
            "    if hasattr(dataset, 'items') and callable(dataset.items):\n"
            "        return dataset.__class__({name: normalize_split(split) for name, split in dataset.items()})\n"
            "    return normalize_split(dataset)\n"
        )
        class_anchor = 'class PreprocessedDataLoader():'
        if class_anchor not in src:
            raise RuntimeError(f'Cannot insert WhiSSDapt target normalizer in {path}: class anchor not found')
        src = src.replace(class_anchor, helper + '\n' + class_anchor, 1)

        call_pattern = re.compile(
            r'(?ms)^(?P<indent>[ \\t]*)self\.dataset = self\.load_preproc_datasets\(\s*'
            r'model_with_emphasis_head,\s*preprocessed_dataset_path,\s*columns_to_remove,\s*'
            r'emphasis_indices_column_name,\s*transcription_column_name,\s*ds_hf_train,\s*hf_token\s*\)'
        )
        match = call_pattern.search(src)
        if not match:
            raise RuntimeError(f'Cannot locate preprocessed-dataset assignment in {path}; refusing a partial target fix')
        indent = match.group('indent')
        replacement = match.group(0) + (
            '\n' + indent + '# WHISSDAPT_NORMALIZE_BATCH_COLUMNS_V1\n' +
            indent + 'self.dataset = _whissdapt_normalize_dataset_columns(self.dataset, transcription_column_name)'
        )
        src = src[:match.start()] + replacement + src[match.end():]
        backup(path)
        log('Patched data_loader.py to normalize processor labels to canonical WhiSSDapt batch keys')

    marker = 'WHISSDAPT_EMPHASIS_FACTORY_V2'
    if marker not in src:
        old_factory = '''    if dataset_name == "tinyStress-15K":
        dataset = PreprocessedTinyStress15KLoader(model_with_emphasis_head, transcription_column_name, save_path=save_path)
    else:
        raise ValueError(f"Dataset {dataset_name} is not defined in data_loader.py")
'''
        legacy_factory = '''    # WHISSDAPT_EMPHASIS_FACTORY
    if dataset_name in {"tinyStress-15K", "EmphAssess"}:
        dataset = PreprocessedTinyStress15KLoader(model_with_emphasis_head, transcription_column_name, save_path=save_path)
    else:
        raise ValueError(f"Dataset {dataset_name} is not defined in data_loader.py")
'''
        new_factory = '''    # WHISSDAPT_EMPHASIS_FACTORY_V2
    if dataset_name in {"tinyStress-15K", "EmphAssess", "Expresso"}:
        dataset = PreprocessedTinyStress15KLoader(model_with_emphasis_head, transcription_column_name, save_path=save_path)
    else:
        raise ValueError(f"Dataset {dataset_name} is not defined in data_loader.py")
'''
        if old_factory in src:
            src = src.replace(old_factory, new_factory, 1)
        elif legacy_factory in src:
            src = src.replace(legacy_factory, new_factory, 1)
        else:
            raise RuntimeError(f'Cannot locate dataset factory in {path}; compare repository version.')
    path.write_text(src, encoding='utf-8')
    log('Patched data_loader.py with local TinyStress/EmphAssess/Expresso support')


def patch_train(repo: Path) -> None:
    path = repo / 'whistress/training/train.py'
    src = path.read_text(encoding='utf-8')
    original_import = 'from ..model.model import WhiStress'
    patched_import = 'from ..model.whissdapt_model import WhiStress'
    if patched_import not in src:
        if original_import not in src:
            raise RuntimeError(f'Cannot find WhiStress import in {path}')
        backup(path)
        src = src.replace(original_import, patched_import, 1)

    backbone_line = 'whisper_backbone_name = os.environ.get("WHISSDAPT_WHISPER_BACKBONE", "openai/whisper-small.en")'
    if backbone_line not in src:
        candidates = [line for line in src.splitlines() if 'whisper_backbone_name =' in line]
        if not candidates:
            raise RuntimeError(f'Cannot locate Whisper backbone assignment in {path}')
        old_line = candidates[0]
        replacement = '    ' + backbone_line
        src = src.replace(old_line, replacement, 1)
    src = src.replace('whisper_config = WhisperConfig()', 'whisper_config = WhisperConfig.from_pretrained(whisper_backbone_name)', 1)

    # Set the seed before constructing the randomly initialized classifier.
    train_fn_anchor = 'def train_or_evaluate(args):\n'
    if 'WHISSDAPT_EARLY_SEED' not in src:
        if train_fn_anchor not in src:
            raise RuntimeError('Cannot locate train_or_evaluate() in train.py')
        src = src.replace(train_fn_anchor,
                          train_fn_anchor + '    # WHISSDAPT_EARLY_SEED\n    set_seed(args.seed)\n', 1)

    # The upstream CLI only lists TinyStress. WhiSSDapt also has an EmphAssess
    # experiment, routed through the same generic dataset loader.
    src = src.replace('choices=["tinyStress-15K"]', 'choices=["tinyStress-15K", "EmphAssess", "Expresso"]')
    src = src.replace('choices=["tinyStress-15K", "EmphAssess"]', 'choices=["tinyStress-15K", "EmphAssess", "Expresso"]')

    # The custom word-level evaluator returns eval_accuracy/eval_precision/
    # eval_recall/eval_f1, but deliberately does not return eval_loss. Select
    # the best checkpoint and drive early stopping using the available eval_f1.
    # The paper does not report the maximum epoch count/patience, so these are
    # exposed as runner parameters.
    src = re.sub(r'num_train_epochs\s*=\s*2\s*,[^\n]*',
                 'num_train_epochs=float(os.environ.get("WHISSDAPT_NUM_EPOCHS", "20")),', src, count=1)
    src = src.replace('eval_strategy="steps"', 'eval_strategy="epoch"', 1)
    src = src.replace('save_strategy="steps"', 'save_strategy="epoch"', 1)
    src = src.replace('save_total_limit=1,  # Keep only the most recent checkpoint(s).',
                      'save_total_limit=2,  # Retain best/recent checkpoint state.', 1)
    metric_pattern = re.compile(r'metric_for_best_model\s*=\s*["\'][^"\']+["\']')
    src, metric_count = metric_pattern.subn('metric_for_best_model="eval_f1"', src, count=1)
    if metric_count == 0:
        raise RuntimeError(f'Could not locate metric_for_best_model in {path}')
    direction_pattern = re.compile(r'greater_is_better\s*=\s*(?:True|False)')
    src, direction_count = direction_pattern.subn('greater_is_better=True', src, count=1)
    if direction_count == 0:
        raise RuntimeError(f'Could not locate greater_is_better in {path}')
    src = src.replace('EarlyStoppingCallback(early_stopping_patience=20)',
                      'EarlyStoppingCallback(early_stopping_patience=int(os.environ.get("WHISSDAPT_PATIENCE", "5")))', 1)
    # The model returns its own weighted-CE loss. A raw nn.CrossEntropyLoss is
    # not a valid Trainer compute_loss_func for ModelOutput + label dictionaries.
    src = re.sub(r'(?m)^[ \t]*compute_loss_func=whistress_model\.loss_fct,\n', '', src, count=1)

    # The stress labels are the sole Trainer prediction target. Whisper transcript
    # ids and sentence_index remain forward inputs; forward explicitly accepts
    # sentence_index so Trainer's unused-column pruning does not discard it.
    label_names_pattern = re.compile(r'(?m)^\s*label_names=\[.*sentence_index.*\],\s*$')
    if 'label_names=["labels_head"]' not in src:
        if label_names_pattern.search(src):
            src = label_names_pattern.sub('        label_names=["labels_head"],', src, count=1)
        else:
            raise RuntimeError('Could not locate label_names in train.py; check repository version.')

    # No warm-up schedule is reported in the paper; avoid introducing one.
    src = src.replace('warmup_ratio=0.05,', 'warmup_ratio=0.0,', 1)

    # Use forced decoder ids from generation_config when config does not define them.
    collator_anchor = '    # Build data collator\n'
    if 'WHISSDAPT_FORCED_DECODER_TOKEN' not in src:
        if collator_anchor not in src:
            raise RuntimeError('Could not locate data-collator construction in train.py')
        forced_block = '''    # WHISSDAPT_FORCED_DECODER_TOKEN
    forced_ids = (getattr(whistress_model.whisper_model.config, "forced_decoder_ids", None)
                  or getattr(whistress_model.whisper_model.generation_config, "forced_decoder_ids", None)
                  or [])
    forced_decoder_token_id = forced_ids[0][1] if forced_ids else -1
'''
        src = src.replace(collator_anchor, forced_block + collator_anchor, 1)
        src = re.sub(r'forced_decoder_ids=whistress_model\.whisper_model\.config\.forced_decoder_ids\[\s*0\s*\]\[1\]',
                     'forced_decoder_ids=forced_decoder_token_id', src, count=1)

    # Fix the upstream malformed auto-resume indentation if it exists.
    bad = re.compile(
        r'(?m)^(?P<i>[ \t]*)if last_checkpoint is not None:\n'
        r'(?P<j>[ \t]*)print\(f"🔍 Checkpoint detected automatically: \{last_checkpoint\}\. Training will resume from it\."\)\n'
        r'(?P<k>[ \t]*)resume_from_checkpoint = last_checkpoint'
    )
    match = bad.search(src)
    if match:
        indent = match.group('i')
        fixed = (f'{indent}if last_checkpoint is not None:\n'
                 f'{indent}    print(f"🔍 Checkpoint detected automatically: {{last_checkpoint}}. Training will resume from it.")\n'
                 f'{indent}    resume_from_checkpoint = last_checkpoint')
        src = bad.sub(fixed, src, count=1)

    backup(path)
    path.write_text(src, encoding='utf-8')
    log('Patched train.py to use WhiSSDapt and validation-F1 checkpoint selection/early stopping')


def patch_metrics(repo: Path) -> None:
    path = repo / 'whistress/training/metrics.py'
    src = path.read_text(encoding='utf-8')
    marker = 'WHISSDAPT_LOGITS_SAFE_METRICS'
    if marker not in src:
        start = src.find('    def compute_metrics(self, pred):')
        if start < 0:
            raise RuntimeError(f'Cannot locate compute_metrics in {path}')
        method = '''    def compute_metrics(self, pred):
        # WHISSDAPT_LOGITS_SAFE_METRICS
        pred_ids = pred["predictions"]
        label_ids = pred["label_ids"]
        # HF Trainer can return stress logits, hard predictions, and auxiliary
        # outputs as a tuple. The first item is the [B,T,2] stress-logit tensor.
        if isinstance(pred_ids, (tuple, list)):
            pred_ids = pred_ids[0]
        if isinstance(label_ids, (tuple, list)):
            label_ids = label_ids[0]
        if getattr(pred_ids, "ndim", 0) == 3:
            pred_ids = pred_ids.argmax(axis=-1)
        mask = label_ids != -100
        preds = pred_ids[mask].reshape(-1)
        labels = label_ids[mask].reshape(-1)
        if labels.size == 0:
            raise ValueError("No non-masked labels found while computing stress metrics")
        return {
            "accuracy": accuracy_score(labels, preds),
            "precision": precision_score(labels, preds, pos_label=1, zero_division=0),
            "recall": recall_score(labels, preds, pos_label=1, zero_division=0),
            "f1": f1_score(labels, preds, pos_label=1, zero_division=0),
        }
'''
        backup(path)
        path.write_text(src[:start] + method, encoding='utf-8')
        log('Patched metrics.py to handle Trainer logits and word-level class ids')


def patch_trainer(repo: Path) -> None:
    path = repo / 'whistress/training/trainer.py'
    src = path.read_text(encoding='utf-8')

    marker = 'WHISSDAPT_WORD_LEVEL_EVALUATOR'
    if marker not in src:
        begin = src.find('    def evaluate_at_word_level(')
        finish = src.find('    def align_samples_aux(', begin)
        if begin < 0 or finish < 0:
            raise RuntimeError(f'Cannot locate evaluate_at_word_level in {path}')
        method = r'''    def evaluate_at_word_level(self, eval_dataset=None, ignore_keys=None,
                               metric_key_prefix="eval", dataset_name=''):
        # Map each word's BPE-id sequence to token predictions and labels.
        # WHISSDAPT_WORD_LEVEL_EVALUATOR
        eval_dataloader = self.get_eval_dataloader(eval_dataset)
        self.model.eval()
        map_keys = [c for c in eval_dataset.column_names if c.startswith("map_dict_")]
        if not map_keys:
            raise RuntimeError("No map_dict_* column found; word-level evaluation needs word/token maps")
        map_key = map_keys[-1]
        sid_to_row = {int(sid): i for i, sid in enumerate(eval_dataset["sentence_index"])}
        all_word_preds, all_word_labels = [], []
        total_words, aligned_words = 0, 0

        for batch in tqdm(eval_dataloader):
            input_features = batch["input_features"]
            whisper_labels = batch["whisper_labels"]
            labels_head = batch["labels_head"]
            with torch.no_grad():
                outputs = self.model(input_features=input_features,
                                     labels_head=labels_head,
                                     whisper_labels=whisper_labels)
                predictions = outputs["preds"]

            for i, sid_tensor in enumerate(batch["sentence_index"]):
                sid = int(sid_tensor.item())
                if sid not in sid_to_row:
                    raise KeyError(f"sentence_index {sid} not found in evaluation dataset")
                sample = eval_dataset[sid_to_row[sid]]
                word_values = sample[map_key]["values"]
                token_ids = whisper_labels[i].detach().cpu().tolist()
                token_preds = predictions[i].detach().cpu().tolist()
                token_labels = labels_head[i].detach().cpu().tolist()
                cursor = 0

                for raw_word_tokens in word_values:
                    if hasattr(raw_word_tokens, "detach"):
                        raw_word_tokens = raw_word_tokens.detach().cpu().tolist()
                    word_tokens = [int(x) for x in raw_word_tokens]
                    if not word_tokens:
                        continue
                    total_words += 1
                    found = -1
                    for pos in range(cursor, len(token_ids) - len(word_tokens) + 1):
                        if token_ids[pos:pos + len(word_tokens)] == word_tokens:
                            found = pos
                            break
                    if found < 0:
                        continue
                    positions = range(found, found + len(word_tokens))
                    gold = int(any(token_labels[p] == 1 for p in positions))
                    pred = int(any(token_preds[p] == 1 for p in positions))
                    all_word_labels.append(gold)
                    all_word_preds.append(pred)
                    aligned_words += 1
                    cursor = found + len(word_tokens)

        if not all_word_labels:
            raise RuntimeError("No word tokens aligned during evaluation; refusing to report invalid metrics")
        import numpy as np
        outputs_metrics = {}
        if self.compute_metrics is not None:
            metrics = self.compute_metrics({
                "predictions": np.asarray(all_word_preds, dtype=np.int64),
                "label_ids": np.asarray(all_word_labels, dtype=np.int64),
            })
            outputs_metrics = {f"{metric_key_prefix}_{k}": v for k, v in metrics.items()}
        outputs_metrics[f"{metric_key_prefix}_aligned_words"] = int(aligned_words)
        outputs_metrics[f"{metric_key_prefix}_total_words"] = int(total_words)
        outputs_metrics[f"{metric_key_prefix}_alignment_rate"] = float(aligned_words / max(total_words, 1))
        with open(os.path.join(self.args.output_dir, "log_eval_word_level.txt"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"dataset": dataset_name, **outputs_metrics}) + "\n")
        self.log(outputs_metrics)
        return outputs_metrics
'''
        backup(path)
        src = src[:begin] + method + '\n' + src[finish:]

    save_marker = 'WHISSDAPT_SAVE_LAYER_FUSION'
    if save_marker not in src:
        anchor = '            metadata = {\n'
        if anchor not in src:
            raise RuntimeError(f'Cannot locate final-model metadata block in {path}')
        insert = '''            # WHISSDAPT_SAVE_LAYER_FUSION
            if hasattr(self.model, "encoder_layer_logits"):
                torch.save({
                    "encoder_layer_logits": self.model.encoder_layer_logits.detach().cpu(),
                    "decoder_layer_logits": self.model.decoder_layer_logits.detach().cpu(),
                    "temperature": float(self.model.temperature),
                }, os.path.join(output_dir, "layer_fusion.pt"))
                with open(os.path.join(output_dir, "layer_weights.json"), "w") as wf:
                    json.dump(self.model.layer_weight_dict(), wf, indent=2)

'''
        src = src.replace(anchor, insert + anchor, 1)

    backup(path)
    path.write_text(src, encoding='utf-8')
    log('Patched trainer.py with robust word-level evaluation and adaptive-weight checkpointing')


def patch_repository(repo: Path) -> None:
    required = [
        repo / 'whistress/model',
        repo / 'whistress/training/processor.py',
        repo / 'whistress/training/data_loader.py',
        repo / 'whistress/training/train.py',
        repo / 'whistress/training/trainer.py',
    ]
    for item in required:
        if not item.exists():
            raise FileNotFoundError(f'Expected ProWhiStress path not found: {item}')
    write_once(repo / 'whistress/model/whissdapt_model.py', WHISSDAPT_MODEL)
    write_once(repo / 'whistress/training/whissdapt_data.py', WHISSDAPT_DATA)
    patch_processor(repo)
    patch_data_loader(repo)
    patch_train(repo)
    patch_metrics(repo)
    patch_trainer(repo)
    for rel in [
        'whistress/model/whissdapt_model.py',
        'whistress/training/whissdapt_data.py',
        'whistress/training/processor.py',
        'whistress/training/data_loader.py',
        'whistress/training/train.py',
        'whistress/training/metrics.py',
        'whistress/training/trainer.py',
    ]:
        p = repo / rel
        compile(p.read_text(encoding='utf-8'), str(p), 'exec')
    log('All WhiSSDapt source patches compile successfully')


def decode_audio_obj(audio: Any, source_root: Path | None = None):
    import io
    import os
    import soundfile as sf
    if isinstance(audio, dict):
        if audio.get('bytes') is not None:
            return sf.read(io.BytesIO(bytes(audio['bytes'])), dtype='float32')
        if audio.get('path'):
            audio_path = str(audio['path'])
            if not os.path.isabs(audio_path) and source_root is not None:
                candidates = [source_root / audio_path, source_root / 'data' / audio_path,
                              source_root / 'read' / audio_path]
                audio_path = str(next((candidate for candidate in candidates if candidate.is_file()), Path(audio_path)))
            return sf.read(audio_path, dtype='float32')
        if audio.get('array') is not None:
            return audio['array'], int(audio.get('sampling_rate', 16000))
    if isinstance(audio, (str, Path)):
        audio_path = Path(audio)
        if not audio_path.is_absolute() and source_root is not None:
            candidates = [source_root / audio_path, source_root / 'data' / audio_path,
                          source_root / 'read' / audio_path]
            audio_path = next((candidate for candidate in candidates if candidate.is_file()), audio_path)
        return sf.read(str(audio_path), dtype='float32')
    raise ValueError(f'Unsupported audio object: {type(audio)}')


def preflight(base: Path, repo: Path) -> None:
    import torch
    from datasets import Dataset, load_from_disk
    from whistress.training.whissdapt_data import load_raw_local_dataset
    from transformers import WhisperProcessor
    from whistress.training.processor import DSProcessor
    from whistress.training.data_loader import _whissdapt_normalize_dataset_columns
    from whistress.training.data_collator import DataCollatorSpeechSeq2SeqWithPadding

    tiny_root = base / 'datasets/TinyStress-15K'
    emph_root = base / 'datasets/EmphAssess'
    expresso_root = base / 'datasets/Expresso'
    tiny = load_raw_local_dataset(str(tiny_root))
    if not {'train', 'test'}.issubset(set(tiny.keys())):
        raise RuntimeError(f'TinyStress DatasetDict needs train/test, found {list(tiny.keys())}')
    if (len(tiny['train']), len(tiny['test'])) != (15000, 1000):
        raise RuntimeError(f'TinyStress expected 15,000/1,000 rows, got {len(tiny["train"])}/{len(tiny["test"])}')
    log(f'TinyStress Arrow: train={len(tiny["train"])}, test={len(tiny["test"])}')

    emph = load_raw_local_dataset(str(emph_root))
    if not {'train', 'test'}.issubset(set(emph.keys())) or not len(emph['train']) or not len(emph['test']):
        raise RuntimeError('EmphAssess train/test split is empty or malformed')
    log(f'EmphAssess: train ex03/ex04={len(emph["train"])}, test ex01/ex02={len(emph["test"])}')

    expresso = load_raw_local_dataset(str(expresso_root))
    if not len(expresso['train']) or not len(expresso['test']):
        raise RuntimeError('Expresso read/default-emphasis subset has empty train or test split')
    log(f'Expresso read/default-emphasis: train={len(expresso["train"])}, test={len(expresso["test"])}')
    conv_root = expresso_root / 'conversational'
    if (conv_root / 'dataset_dict.json').is_file():
        conv = load_from_disk(str(conv_root))
        log(f'Expresso conversational corpus detected: { {k: len(v) for k,v in conv.items()} }; no word-level emphasis targets, so not used for supervised metrics')

    processor = WhisperProcessor.from_pretrained('openai/whisper-small.en')
    tiny_probe_row = None
    for name, ds_root, ds in [('TinyStress', tiny_root, tiny), ('EmphAssess', emph_root, emph), ('Expresso-read-emphasis', expresso_root, expresso)]:
        os.environ['WHISSDAPT_SOURCE_DATASET'] = str(ds_root)
        os.environ['PROWHISTRESS_SOURCE_DATASET'] = str(ds_root)
        row = ds['train'][0]
        dp = DSProcessor(processor=processor, hyperparameters={}, ds_name=str(ds_root), hf_token=None)
        row = dp.aligned_whisper_transcriptions(row, model=None)
        row = dp.map_words_to_tokens(row, 'transcription')
        row = dp.emphasized_tokens(row, 'transcription', 'emphasis_indices')
        row = dp.prepare_dataset(row, 'transcription')
        if len(row['input_features'].shape) != 3 or len(row['labels_head_transcription']) != len(row['labels_transcription']):
            raise RuntimeError(f'{name} preprocessing smoke test produced incompatible features/labels')
        log(f'{name}: feature extraction + word/token labels OK; tokens={len(row["labels_transcription"])}')
        if name == 'TinyStress':
            tiny_probe_row = row

    # Verify the exact columns consumed by the model and data collator. The
    # upstream DSProcessor emits suffixed labels; Trainer prunes them because
    # forward() accepts only whisper_labels / labels_head. The loader patch
    # must rename both before the DataLoader is constructed.
    if tiny_probe_row is None:
        raise RuntimeError('TinyStress collator smoke-test row was not created')
    probe_ds = Dataset.from_dict({
        'labels_transcription': [list(tiny_probe_row['labels_transcription'])],
        'labels_head_transcription': [list(tiny_probe_row['labels_head_transcription'])],
        'sentence_index': [0],
    })
    probe_ds = _whissdapt_normalize_dataset_columns(probe_ds, 'transcription')
    normalized = probe_ds[0]
    if not {'whisper_labels', 'labels_head'}.issubset(set(probe_ds.column_names)):
        raise RuntimeError(f'WhiSSDapt target normalization failed: {probe_ds.column_names}')
    collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=processor.tokenizer.convert_tokens_to_ids('<|startoftranscript|>'),
        forced_decoder_ids=-1,
        eos_token_id=processor.tokenizer.eos_token_id,
        transcription_column_name='transcription',
    )
    test_batch = collator([{
        'input_features': tiny_probe_row['input_features'][0],
        'whisper_labels': normalized['whisper_labels'],
        'labels_head': normalized['labels_head'],
        'sentence_index': 0,
    }])
    required_batch_keys = {'input_features', 'whisper_labels', 'labels_head', 'sentence_index'}
    if not required_batch_keys.issubset(set(test_batch)):
        raise RuntimeError(f'Data collator returned unexpected keys: {list(test_batch)}')
    log('WhiSSDapt target normalization + DataCollator smoke test passed: whisper_labels and labels_head present')

    if not torch.cuda.is_available(): raise RuntimeError('CUDA is unavailable in the active Python environment')
    log(f'GPU: {torch.cuda.get_device_name(0)}')
    log('PREFLIGHT PASSED. No training was started.')


def parse_metric_log(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    text = path.read_text(encoding='utf-8', errors='replace')
    dec = json.JSONDecoder()
    found = None
    pos = 0
    while pos < len(text):
        while pos < len(text) and text[pos].isspace():
            pos += 1
        try:
            value, end = dec.raw_decode(text, pos)
        except json.JSONDecodeError:
            pos += 1
            continue
        if isinstance(value, dict) and any(k.endswith('_f1') for k in value):
            found = value
        pos = max(end, pos + 1)
    return found


def run_command(command: list[str], cwd: Path, env: dict[str, str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log(f'RUN: {" ".join(command)}')
    with log_path.open('w', encoding='utf-8') as f:
        f.write('COMMAND: ' + ' '.join(command) + '\n')
        proc = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            f.write(line)
            f.flush()
            print(line, end='', flush=True)
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f'Command failed with exit code {rc}; see {log_path}')


def build_command(args, dataset_path: Path, output_dir: Path, seed: int) -> list[str]:
    dataset_name = ('EmphAssess' if 'emphassess' in str(dataset_path).lower() else ('Expresso' if 'expresso' in str(dataset_path).lower() else 'tinyStress-15K'))
    return [
        sys.executable, '-m', 'whistress.training.train',
        '--is_train', 'true',
        '--dataset_train', dataset_name,
        '--dataset_eval', dataset_name,
        '--dataset_path', str(dataset_path),
        '--output_path', str(output_dir),
        '--transcription_column_name', 'transcription',
        '--d_ctx', '256',
        '--stress_encoder_layers', '3',
        '--stress_encoder_input_layer', '9',
        '--decoder_input_layer', '12',
        '--train_batch_size', str(args.train_batch_size),
        '--gradient_accumulation_steps', str(args.gradient_accumulation_steps),
        '--eval_batch_size', str(args.eval_batch_size),
        '--seed', str(seed),
        '--stress_reg_coeff', '0',
        '--dropout', '0.0',
        '--resume_from_checkpoint', 'False',
    ]


def args_parse():
    p = argparse.ArgumentParser(description='Patch ProWhistress-en and train WhiSSDapt-style experiments.')
    p.add_argument('--base', type=Path, default=DEFAULT_BASE)
    p.add_argument('--repo', type=Path, default=None)
    p.add_argument('--run-name', default=None)
    p.add_argument('--seeds', default='42', help='Pilot default: 42. For multi-seed use 42,43,44,45,46.')
    p.add_argument('--datasets', choices=['all', 'both', 'tiny', 'emph', 'expresso'], default='all', help='all = train separate models on TinyStress, EmphAssess, and Expresso read-emphasis; both = TinyStress + EmphAssess')
    p.add_argument('--train-batch-size', type=int, default=4, help='Microbatch; 4 x 6 accumulation = effective 24.')
    p.add_argument('--gradient-accumulation-steps', type=int, default=6)
    p.add_argument('--eval-batch-size', type=int, default=4)
    p.add_argument('--epochs', type=int, default=20, help='Maximum epochs; early stopping selects by word-level validation F1.')
    p.add_argument('--patience', type=int, default=5, help='Early-stopping patience in validation evaluations (epochs).')
    p.add_argument('--whisper-backbone', default='openai/whisper-small.en')
    p.add_argument('--preflight-only', action='store_true')
    return p.parse_args()


def main():
    args = args_parse()
    base = args.base.expanduser().resolve()
    repo = resolve_repo(base, args.repo)
    seeds = [int(x.strip()) for x in args.seeds.split(',') if x.strip()]
    if not seeds:
        raise ValueError('No seeds specified')
    for v in (args.train_batch_size, args.gradient_accumulation_steps, args.eval_batch_size, args.epochs, args.patience):
        if v < 1:
            raise ValueError('Batch sizes, epochs and patience must be positive')

    if not (base / 'datasets/TinyStress-15K/dataset_dict.json').is_file():
        raise FileNotFoundError(base / 'datasets/TinyStress-15K/dataset_dict.json')
    if not (base / 'datasets/EmphAssess').is_dir():
        raise FileNotFoundError(base / 'datasets/EmphAssess')
    if not (base / 'datasets/Expresso/read/dataset_dict.json').is_file():
        raise FileNotFoundError(base / 'datasets/Expresso/read/dataset_dict.json')
    hf_home = base / 'hf_cache'
    (hf_home / 'datasets').mkdir(parents=True, exist_ok=True)
    os.environ['HF_HOME'] = str(hf_home)
    os.environ['HF_DATASETS_CACHE'] = str(hf_home / 'datasets')
    if not __import__('torch').cuda.is_available():
        raise RuntimeError('CUDA is not available. Activate the prowhistress environment first.')

    run_name = args.run_name or dt.datetime.now().strftime('whissdapt_%Y%m%d_%H%M%S')
    run_root = base / 'checkpoints/whissdapt_runs' / run_name
    run_root.mkdir(parents=True, exist_ok=False)
    global RUN_LOG, RUN_ROOT_PATH
    RUN_ROOT_PATH = run_root
    RUN_LOG = run_root / 'logs/runner.log'
    (run_root / 'metadata').mkdir(parents=True, exist_ok=True)

    config = {
        'variant': 'WhiSSDapt paper-guided implementation on ProWhistress-en',
        'repo': str(repo), 'base': str(base), 'seeds': seeds,
        'datasets': args.datasets,
        'tiny_stress_path': str(base / 'datasets/TinyStress-15K'),
        'emphassess_path': str(base / 'datasets/EmphAssess'),
        'expresso_path': str(base / 'datasets/Expresso'),
        'tiny_tau': 0.01, 'emphassess_tau': 0.1,
        'train_microbatch': args.train_batch_size,
        'gradient_accumulation_steps': args.gradient_accumulation_steps,
        'effective_batch_size': args.train_batch_size * args.gradient_accumulation_steps,
        'eval_microbatch': args.eval_batch_size,
        'max_epochs': args.epochs, 'early_stopping_patience': args.patience,
        'learning_rate': 5e-4, 'weight_decay': 0.01,
        'class_weights_unstressed_stressed': [1.0, 2.33],
        'frozen_backbone': args.whisper_backbone,
        'emphassess_split': 'train ex03/ex04; test ex01/ex02',
        'expresso_protocol': 'In-domain exploratory training/evaluation on the read/default_emphasis subset only. Gold word indices come from *marked spans*. The conversational config has no word-level stress targets and is not scored.',
        'expresso_temperature_note': 'tau=0.01 is an explicit runner choice for Expresso; it is not claimed as a paper-reported dataset-specific temperature.',
        'note': 'Paper does not specify max epochs/patience; runner uses these explicit values and selects the best checkpoint by word-level validation F1, which is returned by the custom evaluator.',
    }
    (run_root / 'metadata/config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    (run_root / 'RUNNING').write_text(dt.datetime.now().isoformat() + '\n')

    log(f'Base directory: {base}')
    log(f'Repository: {repo}')
    log(f'Run directory: {run_root}')
    log(f'GPU: {__import__("torch").cuda.get_device_name(0)}')

    patch_repository(repo)
    if args.preflight_only:
        sys.path.insert(0, str(repo))
        preflight(base, repo)
        (run_root / 'RUNNING').unlink(missing_ok=True)
        (run_root / 'PREFLIGHT_OK').write_text(dt.datetime.now().isoformat() + '\n')
        write_run_report(run_root, 'PREFLIGHT PASSED')
        log(f'Markdown report: {run_root / "SUMMARY.md"}')
        log(f'Consolidated logs: {run_root / "ALL_LOGS.txt"}')
        return

    # Preserve reproducibility metadata.
    try:
        freeze = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True,
                                text=True, check=True).stdout
        (run_root / 'metadata/pip_freeze.txt').write_text(freeze, encoding='utf-8')
    except Exception as e:
        log(f'WARNING: unable to save pip freeze: {e}')
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, capture_output=True,
                                text=True, check=True).stdout.strip()
        (run_root / 'metadata/git_commit.txt').write_text(commit + '\n', encoding='utf-8')
    except Exception:
        pass

    env_base = os.environ.copy()
    env_base['WHISSDAPT_WHISPER_BACKBONE'] = args.whisper_backbone
    env_base['PROWHISTRESS_WHISPER_BACKBONE'] = args.whisper_backbone  # compatibility with prior runner patch
    env_base['WHISSDAPT_NUM_EPOCHS'] = str(args.epochs)
    env_base['WHISSDAPT_PATIENCE'] = str(args.patience)
    env_base['TOKENIZERS_PARALLELISM'] = 'false'
    env_base['PYTHONUNBUFFERED'] = '1'
    env_base['WANDB_DISABLED'] = 'true'
    hf_home = base / 'hf_cache'
    (hf_home / 'datasets').mkdir(parents=True, exist_ok=True)
    env_base['HF_HOME'] = str(hf_home)
    env_base['HF_DATASETS_CACHE'] = str(hf_home / 'datasets')
    env_base['PYTHONPATH'] = str(repo) + (os.pathsep + env_base.get('PYTHONPATH', '') if env_base.get('PYTHONPATH') else '')

    datasets_to_run = []
    if args.datasets in ('all', 'both', 'tiny'):
        datasets_to_run.append(('TinyStress-15K', base / 'datasets/TinyStress-15K',
                                base / 'processed/whissdapt/tinystress', 0.01))
    if args.datasets in ('all', 'both', 'emph'):
        datasets_to_run.append(('EmphAssess', base / 'datasets/EmphAssess',
                                base / 'processed/whissdapt/emphassess', 0.1))
    if args.datasets in ('all', 'expresso'):
        datasets_to_run.append(('Expresso-read-emphasis', base / 'datasets/Expresso',
                                base / 'processed/whissdapt/expresso_read_emphasis', 0.01))

    results = []
    for ds_name, source_path, processed_path, tau in datasets_to_run:
        processed_path.parent.mkdir(parents=True, exist_ok=True)
        # Do not silently reuse an incomplete directory left by a failed preprocessing job.
        if processed_path.exists() and not ((processed_path / 'dataset_dict.json').exists() or (processed_path / 'state.json').exists()):
            if any(processed_path.iterdir()):
                moved = processed_path.with_name(processed_path.name + '.incomplete_' + dt.datetime.now().strftime('%Y%m%d_%H%M%S'))
                shutil.move(str(processed_path), str(moved))
                log(f'Moved incomplete preprocessing cache to {moved}')
            else:
                processed_path.rmdir()

        for seed in seeds:
            exp_dir = run_root / ds_name / f'seed_{seed}'
            output_dir = exp_dir / 'trainer_output'
            logs_dir = exp_dir / 'logs'
            logs_dir.mkdir(parents=True, exist_ok=False)
            env = env_base.copy()
            env['WHISSDAPT_SOURCE_DATASET'] = str(source_path)
            env['PROWHISTRESS_SOURCE_DATASET'] = str(source_path)  # compatibility with prior runner patch
            env['WHISSDAPT_TAU'] = str(tau)
            command = build_command(args, processed_path, output_dir, seed)
            log(f'Starting {ds_name}, seed={seed}, tau={tau}')
            run_command(command, repo, env, logs_dir / 'training.log')

            best_model = output_dir / 'best_model'
            if not best_model.is_dir() or not (best_model / 'layer_fusion.pt').is_file():
                raise RuntimeError(f'Best WhiSSDapt model or layer_fusion.pt missing: {best_model}')
            metrics = parse_metric_log(output_dir / 'log_eval_word_level.txt')
            if metrics is None:
                log(f'WARNING: could not parse word-level metrics for {ds_name} seed={seed}; inspect log_eval_word_level.txt')
            # Export human-readable layer preference weights from best checkpoint.
            import torch
            fusion = torch.load(best_model / 'layer_fusion.pt', map_location='cpu', weights_only=False)
            enc_w = torch.softmax(fusion['encoder_layer_logits'].float() / float(fusion['temperature']), dim=0)
            dec_w = torch.softmax(fusion['decoder_layer_logits'].float() / float(fusion['temperature']), dim=0)
            weights = {
                'temperature': float(fusion['temperature']),
                'encoder_layer_weights': {f'layer_{i}': float(v) for i, v in enumerate(enc_w)},
                'decoder_layer_weights': {f'layer_{i}': float(v) for i, v in enumerate(dec_w)},
            }
            (exp_dir / 'layer_weights.json').write_text(json.dumps(weights, indent=2), encoding='utf-8')
            row = {'dataset': ds_name, 'seed': seed, 'best_model': str(best_model), 'metrics': metrics,
                   'temperature': tau, 'effective_batch_size': args.train_batch_size * args.gradient_accumulation_steps}
            (exp_dir / 'metrics.json').write_text(json.dumps(row, indent=2), encoding='utf-8')
            results.append(row)
            log(f'Finished {ds_name}, seed={seed}; metrics={metrics}')

    # Aggregate across seeds separately for each dataset.
    import statistics
    summary = {'per_seed': results, 'aggregate': {}}
    for ds_name, *_ in datasets_to_run:
        selected = [r for r in results if r['dataset'] == ds_name and r.get('metrics')]
        fields = ('eval_precision', 'eval_recall', 'eval_f1', 'eval_accuracy')
        summary['aggregate'][ds_name] = {}
        for field in fields:
            vals = [float(r['metrics'][field]) for r in selected if field in r['metrics']]
            if vals:
                summary['aggregate'][ds_name][field] = {
                    'n': len(vals), 'mean': statistics.mean(vals),
                    'population_std': statistics.pstdev(vals),
                }
    (run_root / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    with (run_root / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['dataset', 'seed', 'precision', 'recall', 'f1', 'accuracy'])
        for r in results:
            m = r.get('metrics') or {}
            writer.writerow([r['dataset'], r['seed'], m.get('eval_precision'), m.get('eval_recall'),
                             m.get('eval_f1'), m.get('eval_accuracy')])
        for ds, fields in summary['aggregate'].items():
            m = fields.get('eval_f1', {})
            if m:
                writer.writerow([ds, 'mean_f1', '', '', m['mean'], ''])
                writer.writerow([ds, 'population_std_f1', '', '', m['population_std'], ''])
    (run_root / 'RUNNING').unlink(missing_ok=True)
    (run_root / 'COMPLETED').write_text(dt.datetime.now().isoformat() + '\n')
    log(f'Completed all WhiSSDapt experiments. Results: {run_root / "summary.csv"}')
    write_run_report(run_root, 'TRAINING COMPLETED')
    log(f'Markdown report: {run_root / "SUMMARY.md"}')
    log(f'Consolidated logs: {run_root / "ALL_LOGS.txt"}')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        log(f'FAILED: {exc}')
        stack = traceback.format_exc()
        traceback.print_exc()
        if RUN_ROOT_PATH is not None:
            (RUN_ROOT_PATH / 'ERROR.txt').write_text(stack, encoding='utf-8')
            write_run_report(RUN_ROOT_PATH, 'FAILED', stack)
            log(f'Failure report: {RUN_ROOT_PATH / "SUMMARY.md"}')
        sys.exit(1)
