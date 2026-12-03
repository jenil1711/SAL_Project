#!/usr/bin/env python3
"""Matched WhiSSDapt-ProWhiStress hybrid experiment.

This is a hybrid model, not the standalone WhiSSDapt model:
  * Learnable temperature-softmax weights aggregate all Whisper encoder states.
  * Learnable temperature-softmax weights aggregate all Whisper decoder states.
  * The aggregated encoder representation feeds ProWhiStress' StressEncoder
    and is also the memory for its additional decoder block.
  * The aggregated decoder representation feeds ProWhiStress' additional
    decoder block and bottleneck-query path.
  * ProWhiStress' StressEncoder, bottleneck cross-attention, gated residual
    fusion, and FCNN classifier are retained.

The training/evaluation protocol mirrors run_prowhistress_reproduction.py:
  * Train on TinyStress-15K train only; use the same 2% train validation split.
  * Evaluate on the held-out TinyStress-15K test set.
  * Zero-shot evaluate on all EmphAssess records and Expresso read/default-
    emphasis test records, using the same local loaders/protocol as baseline.
  * Seeds 42-46; 2 epochs; LR 5e-4; 8 x 4 effective batch 32; eval batch 8.

Requires run_prowhistress_reproduction.py in the same directory. It reuses
that runner's exact local dataset/audio patches and reporting helpers.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import statistics
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any

import run_prowhistress_reproduction as baseline

BASE_DEFAULT = Path('/home/jenil/lma/sal')

HYBRID_MODEL_SOURCE = r'''from __future__ import annotations
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from .model import WhiStress as ProWhiStress
from .model import CustomModelOutput


class WhiStress(ProWhiStress):
    """WhiSSDapt-style adaptive layer fusion feeding the full ProWhiStress head.

    The original ProWhiStress modules are inherited unchanged:
      StressEncoder -> bottleneck cross-attention -> gated residual fusion -> FCNN.
    The selected fixed Whisper representations are replaced by learned
    weighted sums of all encoder and decoder hidden states.
    """
    def __init__(self, *args, temperature: float | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        n_enc = len(self.whisper_model.model.encoder.layers) + 1
        n_dec = len(self.whisper_model.model.decoder.layers) + 1
        self.encoder_layer_logits = nn.Parameter(torch.zeros(n_enc))
        self.decoder_layer_logits = nn.Parameter(torch.zeros(n_dec))
        env_tau = os.environ.get('WHISSDAPT_TAU', '0.01')
        self.temperature = float(temperature if temperature is not None else env_tau)
        if self.temperature <= 0:
            raise ValueError(f'temperature must be positive, got {self.temperature}')

    def _weighted_layer_sum(self, hidden_states, layer_logits):
        if hidden_states is None or len(hidden_states) != int(layer_logits.numel()):
            raise RuntimeError(
                f'Expected {int(layer_logits.numel())} hidden states, '
                f'got {None if hidden_states is None else len(hidden_states)}'
            )
        weights = torch.softmax(layer_logits / self.temperature, dim=0)
        # Accumulate one layer at a time to avoid a large [layers,batch,time,dim] stack.
        aggregate = torch.zeros_like(hidden_states[0])
        for weight, state in zip(weights, hidden_states):
            aggregate = aggregate + weight.to(dtype=state.dtype) * state
        return aggregate

    def forward(self, input_features, attention_mask=None, decoder_input_ids=None,
                labels_head=None, whisper_labels=None, sentence_index=None, **kwargs):
        # Whisper remains frozen, just as in the ProWhiStress baseline and
        # WhiSSDapt paper. The learned layer weights are applied outside no_grad.
        with torch.no_grad():
            backbone_outputs = self.whisper_model(
                input_features=input_features,
                attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids,
                output_hidden_states=True,
                labels=whisper_labels if decoder_input_ids is None else None,
                return_dict=True,
            )

        # WhiSSDapt-style weighted fusion over embedding output + all transformer layers.
        encoder_adaptive = self._weighted_layer_sum(
            backbone_outputs.encoder_hidden_states, self.encoder_layer_logits
        )
        decoder_adaptive = self._weighted_layer_sum(
            backbone_outputs.decoder_hidden_states, self.decoder_layer_logits
        )

        # Preserve the complete ProWhiStress dual-stream stress head.
        stress_encoder_hidden_states = self.stress_encoder(encoder_adaptive)
        stress_encoder_hidden_states = self.stress_dropout(stress_encoder_hidden_states)

        additional_decoder_outputs = self.additional_decoder_block(
            hidden_states=decoder_adaptive,
            encoder_hidden_states=encoder_adaptive,
        )

        # Original ProWhiStress bottleneck cross-attention and gated residual fusion.
        dec_ctx = self.dec_to_ctx(decoder_adaptive)
        enc_ctx = self.enc_to_ctx(stress_encoder_hidden_states)
        audio_context, _ = self.audio_feature_extractor(
            query=dec_ctx,
            key=enc_ctx,
            value=enc_ctx,
        )
        audio_context_model = self.ctx_to_model(audio_context)
        combined_features = self.fusion_gate(
            main=additional_decoder_outputs[0],
            aux=audio_context_model,
        )
        head_logits = self.classifier(combined_features)
        preds = torch.softmax(head_logits, dim=-1).argmax(dim=-1)

        loss = None
        if labels_head is not None:
            labels_head = labels_head.to(head_logits.device)
            preds = preds.masked_fill(labels_head.eq(-100), -100)
            loss = self.loss_fct(
                head_logits.reshape(-1, head_logits.size(-1)),
                labels_head.reshape(-1),
            )
            if self.stress_reg_coeff > 0:
                loss = loss + self.stress_reg_coeff * torch.mean(audio_context_model ** 2)

        return CustomModelOutput(
            logits=head_logits,
            labels_head=labels_head,
            whisper_logits=backbone_outputs.logits,
            loss=loss,
            preds=preds,
        )

    @torch.no_grad()
    def generate(self, input_features, max_length=128, labels_head=None,
                 whisper_labels=None, **generate_kwargs):
        generated = self.whisper_model.generate(
            input_features=input_features,
            max_length=max_length,
            do_sample=False,
            **generate_kwargs,
        )
        return self.forward(
            input_features=input_features,
            decoder_input_ids=generated,
        ).preds

    def layer_weight_dict(self):
        encoder = torch.softmax(
            self.encoder_layer_logits.detach().float().cpu() / self.temperature, dim=0
        )
        decoder = torch.softmax(
            self.decoder_layer_logits.detach().float().cpu() / self.temperature, dim=0
        )
        return {
            'temperature': float(self.temperature),
            'encoder': {f'layer_{i}': float(v) for i, v in enumerate(encoder)},
            'decoder': {f'layer_{i}': float(v) for i, v in enumerate(decoder)},
        }

    def load_model(self, save_dir=None, device=None):
        super().load_model(save_dir=save_dir, device=device)
        if save_dir:
            fusion_path = os.path.join(save_dir, 'layer_fusion.pt')
            if not os.path.isfile(fusion_path):
                raise FileNotFoundError(
                    f'Missing adaptive layer parameters: {fusion_path}. '
                    'This checkpoint is not a WhiSSDapt-ProWhiStress hybrid checkpoint.'
                )
            fusion = torch.load(
                fusion_path,
                map_location=device or next(self.parameters()).device,
                weights_only=False,
            )
            self.encoder_layer_logits.data.copy_(fusion['encoder_layer_logits'].to(self.encoder_layer_logits.device))
            self.decoder_layer_logits.data.copy_(fusion['decoder_layer_logits'].to(self.decoder_layer_logits.device))
            self.temperature = float(fusion.get('temperature', self.temperature))
        return self
'''


def log(message: str) -> None:
    baseline.log(message)


def patch_hybrid_model(repo: Path) -> None:
    model_path = repo / 'whistress/model/whissdapt_prowhistress_model.py'
    marker = 'class WhiStress(ProWhiStress):'
    if not model_path.exists() or marker not in model_path.read_text(encoding='utf-8'):
        model_path.write_text(HYBRID_MODEL_SOURCE, encoding='utf-8')
        log(f'Wrote hybrid architecture: {model_path}')
    compile(model_path.read_text(encoding='utf-8'), str(model_path), 'exec')


def patch_train_import(repo: Path) -> None:
    path = repo / 'whistress/training/train.py'
    src = path.read_text(encoding='utf-8')
    target = 'from ..model.whissdapt_prowhistress_model import WhiStress'
    if target not in src:
        old = 'from ..model.model import WhiStress'
        if old not in src:
            raise RuntimeError(
                f'Cannot identify model import in {path}. Use a clean ProWhistress checkout.'
            )
        baseline.backup_once(path)
        src = src.replace(old, target, 1)
        path.write_text(src, encoding='utf-8')
        log('Patched train.py to import the hybrid model (adaptive fusion + original ProWhiStress head)')
    compile(path.read_text(encoding='utf-8'), str(path), 'exec')


def patch_trainer_save_fusion(repo: Path) -> None:
    path = repo / 'whistress/training/trainer.py'
    src = path.read_text(encoding='utf-8')
    marker = 'WHISSDAPT_PROWHISTRESS_SAVE_FUSION'
    if marker in src:
        return
    anchor = '            metadata = {'
    if anchor not in src:
        raise RuntimeError(f'Cannot find save_final_model metadata anchor in {path}')
    insertion = '''            # WHISSDAPT_PROWHISTRESS_SAVE_FUSION
            if hasattr(self.model, "encoder_layer_logits") and hasattr(self.model, "decoder_layer_logits"):
                torch.save({
                    "encoder_layer_logits": self.model.encoder_layer_logits.detach().cpu(),
                    "decoder_layer_logits": self.model.decoder_layer_logits.detach().cpu(),
                    "temperature": float(self.model.temperature),
                }, os.path.join(output_dir, "layer_fusion.pt"))
                with open(os.path.join(output_dir, "layer_weights.json"), "w", encoding="utf-8") as wf:
                    json.dump(self.model.layer_weight_dict(), wf, indent=2)

'''
    baseline.backup_once(path)
    path.write_text(src.replace(anchor, insertion + anchor, 1), encoding='utf-8')
    compile(path.read_text(encoding='utf-8'), str(path), 'exec')
    log('Patched trainer.py to save adaptive encoder/decoder layer weights with each final/best checkpoint')


def patch_repo(repo: Path) -> None:
    # Reuse the baseline's exact local dataset, audio, and source compatibility patches.
    baseline.patch_all(repo)
    patch_hybrid_model(repo)
    patch_train_import(repo)
    patch_trainer_save_fusion(repo)
    for rel in (
        'whistress/model/model.py',
        'whistress/model/whissdapt_prowhistress_model.py',
        'whistress/training/train.py',
        'whistress/training/trainer.py',
        'whistress/training/data_loader.py',
        'whistress/training/processor.py',
        'whistress/training/prowhistress_data.py',
    ):
        p = repo / rel
        if p.is_file():
            compile(p.read_text(encoding='utf-8'), str(p), 'exec')
    log('Hybrid repository patches and syntax checks passed')


def resolve_repo(base: Path, explicit: Path | None) -> Path:
    if explicit:
        selected = explicit.expanduser().resolve()
        if (selected / 'whistress').is_dir():
            return selected
        nested = selected / 'ProWhistress-en'
        if (nested / 'whistress').is_dir():
            return nested.resolve()
        raise FileNotFoundError(f'No whistress/ package under --repo {selected}')
    candidate = base / 'ProWhistress-hybrid/ProWhistress-en'
    if (candidate / 'whistress').is_dir():
        return candidate.resolve()
    raise FileNotFoundError(
        f'Hybrid checkout not found at {candidate}. Clone the official repository into '
        f'{base / "ProWhistress-hybrid"}, or pass --repo explicitly.'
    )


def choose_backbone(repo: Path, requested: str | None) -> str:
    if requested:
        return requested
    local = repo / 'whistress/whisper_model/whisper-small.en'
    return str(local) if (local / 'config.json').is_file() else 'openai/whisper-small.en'


def make_train_command(args, output_dir: Path, processed_tiny: Path, seed: int) -> list[str]:
    return [
        sys.executable, '-m', 'whistress.training.train',
        '--is_train', 'true',
        '--dataset_train', 'tinyStress-15K',
        '--dataset_eval', 'tinyStress-15K',
        '--dataset_path', str(processed_tiny),
        '--output_path', str(output_dir),
        '--transcription_column_name', 'transcription',
        '--d_ctx', '256',
        '--stress_encoder_layers', '3',
        '--stress_encoder_input_layer', '9',
        '--decoder_input_layer', '12',
        '--train_batch_size', str(args.train_batch_size),
        '--eval_batch_size', str(args.eval_batch_size),
        '--gradient_accumulation_steps', str(args.gradient_accumulation_steps),
        '--seed', str(seed),
        '--stress_reg_coeff', '0',
        '--dropout', '0.0',
        '--resume_from_checkpoint', 'False',
    ]


def make_eval_command(args, model_path: Path, output_dir: Path, processed_path: Path) -> list[str]:
    return [
        sys.executable, '-m', 'whistress.training.train',
        '--is_train', 'false',
        '--model_path', str(model_path),
        '--dataset_eval', 'tinyStress-15K',
        '--dataset_path', str(processed_path),
        '--output_path', str(output_dir),
        '--transcription_column_name', 'transcription',
        '--d_ctx', '256',
        '--stress_encoder_layers', '3',
        '--stress_encoder_input_layer', '9',
        '--decoder_input_layer', '12',
        '--eval_batch_size', str(args.eval_batch_size),
        '--seed', '42',
        '--stress_reg_coeff', '0',
        '--dropout', '0.0',
    ]


def write_report(run_root: Path, status: str, config: dict, rows: list[dict], error: str | None = None) -> None:
    import csv
    files = sorted(
        p for p in run_root.rglob('*') if p.is_file()
        and p.suffix.lower() in {'.log', '.txt'}
        and p.name not in {'ALL_LOGS.txt', 'SUMMARY.md'}
    )
    chunks = []
    for p in files:
        chunks.append(f"\n{'=' * 88}\nFILE: {p.relative_to(run_root)}\n{'=' * 88}\n")
        chunks.append(p.read_text(encoding='utf-8', errors='replace'))
    (run_root / 'ALL_LOGS.txt').write_text(''.join(chunks) or 'No logs found.\n', encoding='utf-8')

    lines = [
        '# WhiSSDapt-ProWhiStress matched hybrid run', '',
        f'- **Status:** {status}',
        f'- **Generated:** {dt.datetime.now().isoformat(timespec="seconds")}',
        f'- **Run directory:** `{run_root}`',
        '- **Full logs:** `ALL_LOGS.txt`',
        '', '## Architecture', '',
        '- Adaptive temperature-softmax weighting over all Whisper encoder hidden states.',
        '- Adaptive temperature-softmax weighting over all Whisper decoder hidden states.',
        '- Original ProWhiStress StressEncoder (3 layers), bottleneck cross-attention, gated residual fusion, and FCNN classifier retained.',
        '- Whisper backbone frozen; ProWhiStress task head and adaptive layer logits trainable.',
        '', '## Matched experimental protocol', '',
        '- Train only on TinyStress-15K training split; validation is the same 2% internal split produced by the baseline loader.',
        '- Evaluate on held-out TinyStress-15K test, then zero-shot on all EmphAssess records and Expresso read/default-emphasis test records.',
        '- Same seeds, training duration, learning rate, optimizer settings, batch settings, Whisper backbone, loss weighting, and evaluation implementation as the ProWhiStress baseline runner.',
        '', '## Configuration', '', '```json', json.dumps(config, indent=2), '```', '',
    ]
    if error:
        lines += ['## Failure', '', '```text', error, '```', '']
    if rows:
        lines += ['## Per-seed metrics', '', '| Seed | TinyStress F1 | EmphAssess F1 | Expresso F1 |', '|---:|---:|---:|---:|']
        for r in rows:
            def fval(key):
                m = r.get(key) or {}
                return f"{m.get('eval_f1', float('nan')):.4f}" if m.get('eval_f1') is not None else 'NA'
            lines.append(f"| {r['seed']} | {fval('tiny_stress_test_metrics')} | {fval('emphassess_metrics')} | {fval('expresso_metrics')} |")
        lines.append('')
    lines += ['## Important interpretation', '',
              'This is a proposed hybrid: it is not the standalone WhiSSDapt model and not the original ProWhiStress model. It adds WhiSSDapt-style adaptive layer aggregation before the original ProWhiStress dual-stream head.',
              'The comparison with baseline is matched on data, split protocol, seeds, and training configuration. Any observed gain is therefore more directly attributable to the adaptive layer-fusion modification, subject to normal random-seed variation.', '']
    (run_root / 'SUMMARY.md').write_text('\n'.join(lines), encoding='utf-8')


def run_model_preflight(repo: Path, base: Path, tiny_root: Path, whisper_backbone: str) -> None:
    """Check architecture construction and one real TinyStress forward pass."""
    import torch
    from transformers import WhisperConfig
    sys.path.insert(0, str(repo))
    from whistress.model.whissdapt_prowhistress_model import WhiStress
    from whistress.training.processor import DSProcessor
    from whistress.training.data_collator import DataCollatorSpeechSeq2SeqWithPadding
    from whistress.training.prowhistress_data import load_raw_local_dataset

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = WhiStress(
        WhisperConfig(),
        layer_for_head=9,
        whisper_backbone_name=whisper_backbone,
        d_ctx=256,
        stress_encoder_layers=3,
        stress_encoder_input_layer=9,
        decoder_input_layer=12,
        stress_reg_coeff=0.0,
        dropout=0.0,
        temperature=0.01,
    ).to(device)
    expected_enc = len(model.whisper_model.model.encoder.layers) + 1
    expected_dec = len(model.whisper_model.model.decoder.layers) + 1
    if model.encoder_layer_logits.numel() != expected_enc or model.decoder_layer_logits.numel() != expected_dec:
        raise RuntimeError('Adaptive fusion parameter dimensions do not match Whisper hidden-state counts')
    for name in ('stress_encoder', 'audio_feature_extractor', 'fusion_gate', 'additional_decoder_block', 'classifier', 'dec_to_ctx', 'enc_to_ctx', 'ctx_to_model'):
        if not hasattr(model, name):
            raise RuntimeError(f'Original ProWhiStress component missing from hybrid: {name}')
    log(f'Hybrid model construction passed: encoder states={expected_enc}, decoder states={expected_dec}')
    log('Retained ProWhiStress modules: StressEncoder, bottleneck projections/attention, gated residual fusion, FCNN classifier')

    # Use a real locally loaded TinyStress example to catch representation,
    # token-label and custom-head shape errors before any expensive training.
    raw = load_raw_local_dataset(str(tiny_root))
    example = dict(raw['train'][0])
    processor = DSProcessor(
        processor=model.processor,
        hyperparameters={},
        ds_name=str(tiny_root),
        hf_token=None,
    )
    example = processor.aligned_whisper_transcriptions(example, model)
    example = processor.map_words_to_tokens(example, 'transcription')
    example = processor.emphasized_tokens(example, 'transcription')
    example = processor.prepare_dataset(example, 'transcription')

    forced_decoder_ids = model.whisper_model.config.forced_decoder_ids or []
    forced_token = int(forced_decoder_ids[0][1]) if forced_decoder_ids else -1
    collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=model.processor,
        decoder_start_token_id=int(model.whisper_model.config.decoder_start_token_id),
        forced_decoder_ids=forced_token,
        eos_token_id=int(model.whisper_model.config.eos_token_id),
        transcription_column_name='transcription',
    )
    feature = {
        'input_features': example['input_features'][0],
        'labels_transcription': example['labels_transcription'],
        'labels_head_transcription': example['labels_head_transcription'],
        'sentence_index': int(example.get('sentence_index', 0)),
    }
    batch = collator([feature])
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    model.eval()
    with torch.inference_mode():
        output = model(
            input_features=batch['input_features'],
            whisper_labels=batch['whisper_labels'],
            labels_head=batch['labels_head'],
            sentence_index=batch.get('sentence_index'),
        )
    if output.logits.ndim != 3 or output.logits.shape[-1] != 2:
        raise RuntimeError(f'Unexpected hybrid head logits shape: {tuple(output.logits.shape)}')
    if output.preds.shape != batch['labels_head'].shape:
        raise RuntimeError(
            f'Prediction/label shape mismatch: preds={tuple(output.preds.shape)}, '
            f'labels={tuple(batch["labels_head"].shape)}'
        )
    log(f'Real TinyStress forward smoke test passed: logits={tuple(output.logits.shape)}, labels={tuple(batch["labels_head"].shape)}')

    # Also verify that the adaptive fusion parameters and retained ProWhiStress
    # classifier receive gradients, while the Whisper backbone stays frozen.
    model.train()
    model.zero_grad(set_to_none=True)
    train_output = model(
        input_features=batch['input_features'],
        whisper_labels=batch['whisper_labels'],
        labels_head=batch['labels_head'],
        sentence_index=batch.get('sentence_index'),
    )
    if train_output.loss is None or not torch.isfinite(train_output.loss):
        raise RuntimeError(f'Hybrid training smoke test produced invalid loss: {train_output.loss}')
    train_output.loss.backward()
    required_grads = {
        'encoder_layer_logits': model.encoder_layer_logits.grad,
        'decoder_layer_logits': model.decoder_layer_logits.grad,
        'classifier': next(model.classifier.parameters()).grad,
    }
    missing_grads = [name for name, grad in required_grads.items() if grad is None]
    if missing_grads:
        raise RuntimeError(f'No gradients reached trainable hybrid parameters: {missing_grads}')
    backbone_grad_count = sum(p.grad is not None for p in model.whisper_model.parameters())
    if backbone_grad_count:
        raise RuntimeError(f'Whisper backbone should be frozen, but {backbone_grad_count} parameters received gradients')
    log('Real TinyStress backward smoke test passed: adaptive encoder/decoder weights and ProWhiStress classifier receive gradients; Whisper remains frozen')
    del output, train_output, batch, example, raw, processor, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def parse_args():
    p = argparse.ArgumentParser(description='Train the WhiSSDapt-ProWhiStress hybrid under the exact ProWhiStress baseline protocol.')
    p.add_argument('--base', type=Path, default=BASE_DEFAULT)
    p.add_argument('--repo', type=Path, default=None, help='Use a fresh checkout, e.g. BASE/ProWhistress-hybrid/ProWhistress-en')
    p.add_argument('--run-name', default=None)
    p.add_argument('--seeds', default='42,43,44,45,46')
    p.add_argument('--train-batch-size', type=int, default=8)
    p.add_argument('--gradient-accumulation-steps', type=int, default=4)
    p.add_argument('--eval-batch-size', type=int, default=8)
    p.add_argument('--whisper-backbone', default=None)
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--rebuild-preprocessed', action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    base = args.base.expanduser().resolve()
    repo = resolve_repo(base, args.repo)
    seeds = [int(x.strip()) for x in args.seeds.split(',') if x.strip()]
    if not seeds:
        raise ValueError('No seeds specified')
    if min(args.train_batch_size, args.gradient_accumulation_steps, args.eval_batch_size) < 1:
        raise ValueError('Batch sizes and accumulation steps must be positive')

    tiny_root = base / 'datasets/TinyStress-15K'
    emph_root = base / 'datasets/EmphAssess'
    expresso_root = base / 'datasets/Expresso'
    processed_root = base / 'processed/whissdapt_prowhistress_matched'
    tiny_processed = processed_root / 'tinystress'
    emph_processed = processed_root / 'emphassess'
    expresso_processed = processed_root / 'expresso'
    whisper_backbone = choose_backbone(repo, args.whisper_backbone)

    if not (tiny_root / 'dataset_dict.json').is_file():
        raise FileNotFoundError(tiny_root / 'dataset_dict.json')
    if not emph_root.exists() or not list(emph_root.rglob('gold_df.json')):
        raise FileNotFoundError(f'No gold_df.json under {emph_root}')
    if not (expresso_root / 'read/dataset_dict.json').is_file():
        raise FileNotFoundError(expresso_root / 'read/dataset_dict.json')
    if not __import__('torch').cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Activate the prowhistress environment first.')

    run_name = args.run_name or dt.datetime.now().strftime('whissdapt_prowhistress_matched_%Y%m%d_%H%M%S')
    run_root = base / 'checkpoints/whissdapt_prowhistress_runs' / run_name
    run_root.mkdir(parents=True, exist_ok=False)
    (run_root / 'metadata').mkdir(parents=True, exist_ok=True)
    (run_root / 'logs').mkdir(parents=True, exist_ok=True)
    baseline.RUN_LOG_PATH = run_root / 'logs/runner.log'
    baseline.RUN_ROOT_PATH = run_root

    config = {
        'variant': 'WhiSSDapt-ProWhiStress hybrid: adaptive encoder/decoder layer fusion feeding original ProWhiStress head',
        'repo': str(repo),
        'seeds': seeds,
        'training_dataset': 'TinyStress-15K',
        'training_split': 'train (15000 rows)',
        'validation_protocol': '2% random train split using the baseline loader (seed=42); 98% remains training',
        'test_protocol': 'TinyStress official test split (1000 rows)',
        'external_evaluation': {
            'EmphAssess': 'zero-shot; all 3652 annotated records are test examples, matching baseline loader',
            'Expresso': 'zero-shot; read/default-emphasis marked-span test split only; conversational split excluded',
        },
        'whisper_backbone': whisper_backbone,
        'train_batch_size': args.train_batch_size,
        'gradient_accumulation_steps': args.gradient_accumulation_steps,
        'effective_batch_size': args.train_batch_size * args.gradient_accumulation_steps,
        'eval_batch_size': args.eval_batch_size,
        'epochs': 2,
        'learning_rate': 0.0005,
        'weight_decay': 0.01,
        'warmup_ratio': 0.05,
        'eval_strategy': 'steps',
        'eval_steps': 10,
        'save_strategy': 'steps',
        'save_steps': 100,
        'logging_steps': 10,
        'early_stopping_patience': 20,
        'fp16': False,
        'gradient_checkpointing': False,
        'dataloader_num_workers': 8,
        'd_ctx': 256,
        'stress_encoder_layers': 3,
        'stress_reg_coeff': 0.0,
        'dropout': 0.0,
        'additional_decoder_source_layer': 9,
        'adaptive_layer_fusion_temperature': 0.01,
        'adaptive_fusion': 'softmax-normalized learnable scalar weights over embedding output + all Whisper encoder/decoder layers',
        'loss_class_weights': [1.0, 0.7 / 0.3],
        'output_dir': str(run_root),
        'notes': [
            'Same baseline experiment protocol: TinyStress-only training, 2 epochs, seeds 42-46, LR 5e-4, 8 x 4 effective batch 32, eval batch 8.',
            'WhiSSDapt-style fusion is inserted before the ProWhiStress head; the original StressEncoder, bottleneck attention, gated residual fusion and classifier remain.',
            'WhiSSDapt current standalone runner is a different architecture and is not this hybrid.',
            'No EmphAssess or Expresso training is performed; both are zero-shot external evaluations, matching baseline.',
        ],
    }
    (run_root / 'metadata/config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    (run_root / 'RUNNING').write_text(dt.datetime.now().isoformat() + '\n', encoding='utf-8')

    log(f'Base directory: {base}')
    log(f'Repository: {repo}')
    log(f'Run directory: {run_root}')
    log(f'Whisper backbone: {whisper_backbone}')
    log(f'GPU: {__import__("torch").cuda.get_device_name(0)}')

    try:
        patch_repo(repo)
        if args.preflight_only:
            baseline.run_preflight(repo, tiny_root, emph_root, expresso_root)
            run_model_preflight(repo, base, tiny_root, whisper_backbone)
            (run_root / 'RUNNING').unlink(missing_ok=True)
            (run_root / 'PREFLIGHT_OK').write_text(dt.datetime.now().isoformat() + '\n')
            write_report(run_root, 'PREFLIGHT PASSED', config, [])
            log(f'Markdown report: {run_root / "SUMMARY.md"}')
            log(f'Consolidated logs: {run_root / "ALL_LOGS.txt"}')
            return

        # Metadata mirrors the baseline runner.
        try:
            freeze = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True,
                                    text=True, check=True).stdout
            (run_root / 'metadata/pip_freeze.txt').write_text(freeze, encoding='utf-8')
        except Exception as exc:
            log(f'WARNING: Could not save pip freeze: {exc}')
        try:
            commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, capture_output=True,
                                    text=True, check=True).stdout.strip()
            (run_root / 'metadata/git_commit.txt').write_text(commit + '\n', encoding='utf-8')
        except Exception:
            pass

        # Use the same cache conventions and PROWHISTRESS_SOURCE_DATASET override as baseline.
        hf_home = base / 'hf_cache'
        (hf_home / 'datasets').mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env['PROWHISTRESS_WHISPER_BACKBONE'] = whisper_backbone
        env['WHISSDAPT_TAU'] = '0.01'
        env['PROWHISTRESS_COMPUTE_ALIGNMENT'] = '0'
        env['TOKENIZERS_PARALLELISM'] = 'false'
        env['PYTHONUNBUFFERED'] = '1'
        env['HF_HUB_DISABLE_TELEMETRY'] = '1'
        env['WANDB_DISABLED'] = 'true'
        env['HF_HOME'] = str(hf_home)
        env['HF_DATASETS_CACHE'] = str(hf_home / 'datasets')
        env['PYTHONPATH'] = str(repo) + (os.pathsep + env.get('PYTHONPATH', '') if env.get('PYTHONPATH') else '')

        if args.rebuild_preprocessed:
            stamp = dt.datetime.now().strftime('%Y%m%d_%H%M%S')
            for p in (tiny_processed, emph_processed, expresso_processed):
                if p.exists():
                    moved = p.with_name(p.name + '.backup_' + stamp)
                    shutil.move(str(p), str(moved))
                    log(f'Moved preprocessed cache to {moved}')

        free_gb = shutil.disk_usage(base).free / (1024 ** 3)
        log(f'Free disk space at project parent: {free_gb:.1f} GB')
        if free_gb < 35:
            raise RuntimeError('Less than 35 GB free at project parent; refusing to preprocess/train.')

        rows: list[dict[str, Any]] = []
        for seed in seeds:
            seed_root = run_root / f'seed_{seed}'
            tiny_output = seed_root / 'tinyStress_train'
            log_dir = seed_root / 'logs'
            tiny_output.mkdir(parents=True, exist_ok=False)
            log_dir.mkdir(parents=True, exist_ok=True)

            train_env = env.copy()
            train_env['PROWHISTRESS_SOURCE_DATASET'] = str(tiny_root)
            train_env['PROWHISTRESS_EVAL_LABEL'] = 'TinyStress-15K-validation/test'
            command = make_train_command(args, tiny_output, tiny_processed, seed)
            log(f'Starting matched hybrid training: TinyStress-15K seed={seed}')
            baseline.run_logged(command, repo, train_env, log_dir / 'training.log')

            best_model = tiny_output / 'best_model'
            if not best_model.is_dir():
                raise FileNotFoundError(f'best_model directory missing: {best_model}')
            if not (best_model / 'layer_fusion.pt').is_file():
                raise FileNotFoundError(f'adaptive fusion weights were not saved: {best_model / "layer_fusion.pt"}')

            tiny_metrics = baseline.extract_last_metrics(tiny_output / 'log_eval_word_level.txt')
            if tiny_metrics is None:
                raise RuntimeError(f'Could not parse TinyStress metrics for seed {seed}')
            row: dict[str, Any] = {
                'seed': seed,
                'tiny_stress_best_model': str(best_model),
                'tiny_stress_test_metrics': tiny_metrics,
            }

            emph_output = seed_root / 'emphassess_eval'
            emph_output.mkdir(parents=True, exist_ok=False)
            emph_env = env.copy()
            emph_env['PROWHISTRESS_SOURCE_DATASET'] = str(emph_root)
            emph_env['PROWHISTRESS_EVAL_LABEL'] = 'EmphAssess-direct'
            command = make_eval_command(args, best_model, emph_output, emph_processed)
            baseline.run_logged(command, repo, emph_env, log_dir / 'emphassess_evaluation.log')
            emph_metrics = baseline.extract_last_metrics(emph_output / 'log_eval_word_level.txt')
            if emph_metrics is None:
                raise RuntimeError(f'Could not parse EmphAssess metrics for seed {seed}')
            row['emphassess_metrics'] = emph_metrics

            expresso_output = seed_root / 'expresso_eval'
            expresso_output.mkdir(parents=True, exist_ok=False)
            expresso_env = env.copy()
            expresso_env['PROWHISTRESS_SOURCE_DATASET'] = str(expresso_root)
            expresso_env['PROWHISTRESS_EVAL_LABEL'] = 'Expresso-read-default-emphasis-zero-shot'
            command = make_eval_command(args, best_model, expresso_output, expresso_processed)
            baseline.run_logged(command, repo, expresso_env, log_dir / 'expresso_evaluation.log')
            expresso_metrics = baseline.extract_last_metrics(expresso_output / 'log_eval_word_level.txt')
            if expresso_metrics is None:
                raise RuntimeError(f'Could not parse Expresso metrics for seed {seed}')
            row['expresso_metrics'] = expresso_metrics

            # Export interpretable layer preferences alongside test metrics.
            fusion = __import__('torch').load(best_model / 'layer_fusion.pt', map_location='cpu', weights_only=False)
            temperature = float(fusion.get('temperature', 0.01))
            torch = __import__('torch')
            enc = torch.softmax(fusion['encoder_layer_logits'].float() / temperature, dim=0)
            dec = torch.softmax(fusion['decoder_layer_logits'].float() / temperature, dim=0)
            (seed_root / 'layer_weights.json').write_text(json.dumps({
                'temperature': temperature,
                'encoder': {f'layer_{i}': float(v) for i, v in enumerate(enc)},
                'decoder': {f'layer_{i}': float(v) for i, v in enumerate(dec)},
            }, indent=2), encoding='utf-8')
            (seed_root / 'metrics.json').write_text(json.dumps(row, indent=2), encoding='utf-8')
            rows.append(row)
            log(f'Finished seed {seed}; TinyStress F1={tiny_metrics.get("eval_f1")}')

        aggregate = {}
        for dataset_name, metric_key in (
            ('TinyStress-15K', 'tiny_stress_test_metrics'),
            ('EmphAssess-direct', 'emphassess_metrics'),
            ('Expresso-read-default-emphasis-zero-shot', 'expresso_metrics'),
        ):
            aggregate[dataset_name] = {}
            for field in ('eval_precision', 'eval_recall', 'eval_f1', 'eval_accuracy'):
                values = [float(r[metric_key][field]) for r in rows if r.get(metric_key) and r[metric_key].get(field) is not None]
                if values:
                    aggregate[dataset_name][field] = {
                        'n': len(values),
                        'mean': statistics.mean(values),
                        'population_std': statistics.pstdev(values),
                    }
        summary = {'per_seed': rows, 'aggregate': aggregate}
        (run_root / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        with (run_root / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
            import csv
            writer = csv.writer(f)
            writer.writerow(['dataset', 'seed', 'precision', 'recall', 'f1', 'accuracy'])
            for r, metric_key, dataset_name in (
                (r, 'tiny_stress_test_metrics', 'TinyStress-15K') for r in rows
            ):
                m = r[metric_key]
                writer.writerow([dataset_name, r['seed'], m.get('eval_precision'), m.get('eval_recall'), m.get('eval_f1'), m.get('eval_accuracy')])
            for r in rows:
                for key, name in (('emphassess_metrics', 'EmphAssess-direct'), ('expresso_metrics', 'Expresso-read-default-emphasis-zero-shot')):
                    m = r[key]
                    writer.writerow([name, r['seed'], m.get('eval_precision'), m.get('eval_recall'), m.get('eval_f1'), m.get('eval_accuracy')])
            for name, metrics in aggregate.items():
                f1 = metrics.get('eval_f1')
                if f1:
                    writer.writerow([name, 'mean_f1', '', '', f1['mean'], ''])
                    writer.writerow([name, 'population_std_f1', '', '', f1['population_std'], ''])

        (run_root / 'RUNNING').unlink(missing_ok=True)
        (run_root / 'COMPLETED').write_text(dt.datetime.now().isoformat() + '\n')
        write_report(run_root, 'COMPLETED', config, rows)
        for name, metrics in aggregate.items():
            f1 = metrics.get('eval_f1', {})
            if f1:
                log(f'{name} F1: {f1["mean"]:.4f} +/- {f1["population_std"]:.4f} (population SD, n={f1["n"]})')
        log(f'Markdown report: {run_root / "SUMMARY.md"}')
        log(f'Consolidated logs: {run_root / "ALL_LOGS.txt"}')
    except Exception as exc:
        stack = traceback.format_exc()
        (run_root / 'ERROR.txt').write_text(stack, encoding='utf-8')
        (run_root / 'RUNNING').unlink(missing_ok=True)
        write_report(run_root, 'FAILED', config, [], stack)
        raise


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        baseline.log(f'FAILED: {exc}')
        traceback.print_exc()
        sys.exit(1)
