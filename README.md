# ProWHISTRESS Reproduction, WHISSDAPT Adaptation & Prosody Analysis

This repository contains experiments on **English word-level prosodic stress detection**. It brings together (1) reproduction of the English ProWHISTRESS system, (2) WHISSDAPT adaptation experiments using the ProWHISTRESS setup, and (3) acoustic/prosodic probing across TinyStress-15K, EmphAssess, and Expresso.

> **Scope:** All experiments described here use English-language data. The Chinese ProWHISTRESS implementation is present in the repository, but no Chinese experiments are reported or claimed in this project.

## Project components

1. **ProWHISTRESS reproduction** – reproduce and evaluate the English ProWHISTRESS framework as the baseline.
2. **WHISSDAPT adaptation** – adapt the ProWHISTRESS setup and compare its results with the reproduced baseline.
3. **Prosody analysis** – examine acoustic correlates of stress, including fundamental frequency (F0) and RMS energy, and probe representations from Whisper and the stress encoder.

## Repository layout

```text
sal/
├── analysis/                         # Analysis scripts and results
├── datasets/
│   ├── TinyStress-15K/
│   ├── EmphAssess/
│   └── Expresso/
├── hf_cache/                         # Local Hugging Face model cache
├── processed/
│   ├── emphassess/prowhistress_hf_processed/
│   ├── expresso/prowhistress_hf_processed/
│   ├── tinystress/prowhistress_hf_processed/
│   ├── whissdapt/
│   │   ├── emphassess/
│   │   ├── expresso_read_emphasis/
│   │   └── tinystress/
│   └── whissdapt_prowhistress_matched/
│       ├── emphassess/
│       ├── expresso/
│       └── tinystress/
├── ProWhistress/
│   ├── ProWhistress-cn/
│   └── ProWhistress-en/
├── ProWhistress-baseline/
│   ├── ProWhistress-cn/
│   └── ProWhistress-en/
├── run_prowhistress_reproduction.py
├── run_whissdapt.py
├── run_whissdapt_prowhistress_matched.py
├── probing_f0_en.py
├── prowhistress_prosody_probe.py
├── tinystress_prosody_analysis.py
├── dataset_download.py
├── check_packages.py
├── commands.md
└── requirements.txt
```

The `processed/` subdirectories keep the data prepared for the different pipelines separate. Dataset audio, model caches, checkpoints, and generated outputs may need to be obtained or generated locally; they are not necessarily distributed with the code.

## Environment setup

The recorded experimental environment uses Python 3.11.18 and PyTorch with CUDA 12.4.

```bash
conda create -n prowhistress python=3.11.18 -y
conda activate prowhistress
pip install -r requirements.txt
```

Check the installation:

```bash
pip check
python -c "import torch, torchaudio, transformers, datasets, librosa, parselmouth; print('Imports successful'); print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

The pinned package versions are listed in `requirements.txt`. The experiments were developed in an environment with an NVIDIA GeForce RTX 4090; memory requirements depend on the model and experiment.

## Running the experiments

Run commands from the repository root. First make sure the datasets, model checkpoints, and paths expected by each script are available and correctly configured.

```bash
# Inspect supported options before running
python run_prowhistress_reproduction.py --help
python run_whissdapt.py --help
python run_whissdapt_prowhistress_matched.py --help
```

Prosody and acoustic analysis scripts:

```bash
python probing_f0_en.py
python prowhistress_prosody_probe.py
python tinystress_prosody_analysis.py
```

Dataset preparation/download utilities are in `dataset_download.py`. Additional project-specific commands and configuration notes are maintained in `commands.md`. The exact arguments and paths should be taken from the scripts and that command reference rather than assumed from these examples.

## Results

### 1. ProWHISTRESS paper results

The following values are transcribed from the paper-results table used in the project presentation. They are reference results, not the results of the current reproduction.

| Dataset | Model / setting | F1 |
|---|---|---:|
| TinyStress-15K | BLSTM (+GT alignment) | 0.858 |
| TinyStress-15K | BLSTM (+MFA) | 0.815 |
| TinyStress-15K | Whistress | 0.909 |
| TinyStress-15K | **ProWHISTRESS** | **0.959 ± 0.007** |
| Expresso | EmphaClass | 0.654 |
| Expresso | BLSTM (+MFA) [0-shot] | 0.482 |
| Expresso | Whistress [0-shot] | 0.689 |
| Expresso | **ProWHISTRESS [0-shot]** | **0.820 ± 0.018** |
| EmphAssess | EmphaClass | 0.938 |
| EmphAssess | Whistress | 0.943 |
| EmphAssess | **ProWHISTRESS** | **0.981 ± 0.002** |
| EmphAssess | BLSTM (+MFA) [0-shot] | 0.587 |
| EmphAssess | Whistress [0-shot] | 0.797 |
| EmphAssess | **ProWHISTRESS [0-shot]** | **0.852 ± 0.018** |

The paper table notes that `[0-shot]` denotes zero-shot evaluation; unmarked models are supervised on the target dataset. The values above are included as reported in the provided results slide.

### 2. Current ProWHISTRESS reproduction and WHISSDAPT-adapted results

The following are the project's reported F1 scores, each evaluated over five seeds.

| Model | TinyStress-15K | EmphAssess-direct |
|---|---:|---:|
| ProWHISTRESS reproduction | **0.9431** | **0.8043** |
| WHISSDAPT-adapted ProWHISTRESS | **0.9349** | **0.8127** |
| Adapted minus reproduction | -0.0082 | +0.0084 |

**Initial comparison:** On TinyStress-15K, the adapted model's reported F1 is 0.0082 lower than the reproduction result. On EmphAssess-direct, it is 0.0084 higher. These results therefore show a small dataset-dependent change rather than a consistent improvement across both datasets. The table reports the F1 values shown in the experiment summary; it does not provide standard deviations or confidence intervals for these two rows.

### 3. Prosodic representation analysis

The analysis slide reports held-out Pearson correlations between layer representations and two acoustic features: `log2 F0` and `RMS energy (dB)`. Higher correlation indicates a stronger linear association in this analysis.

| Representation | log2 F0 | RMS energy (dB) |
|---|---:|---:|
| Whisper layer 3 | 0.961 | 0.992 |
| Whisper layer 6 | 0.933 | 0.993 |
| Whisper layer 9 | 0.869 | 0.990 |
| Whisper layer 12 | 0.754 | 0.989 |
| StressEnc input | 0.869 | 0.990 |
| StressEnc block 1 | 0.893 | 0.992 |
| StressEnc block 2 | 0.898 | 0.991 |
| StressEnc block 3 | 0.892 | 0.990 |
| StressEnc final | 0.892 | 0.990 |

**Interpretation:** In the reported analysis, Whisper layer 3 has the highest F0 correlation among the listed Whisper layers, while F0 correlation decreases in the deeper Whisper layers. The StressEnc blocks show F0 correlations around 0.89, higher than the StressEnc input value. RMS-energy correlations remain high and relatively stable across all listed representations (0.989–0.993). This is evidence of association in the held-out analysis; correlation alone does not establish that a representation causally encodes a feature.

The analysis motivates the hypothesis that intermediate Whisper representations retain useful acoustic–linguistic information and that stress-task training may shape representations toward prosodic information. These are interpretations of the reported probing results, not claims of causal mechanism.

## Notes on interpretation and reproducibility

- Keep paper-reported results separate from the project's reproduced and adapted results, as shown above.
- The current reproduction/adaptation comparison reports F1 for TinyStress-15K and EmphAssess-direct only. No Expresso reproduction/adaptation score is supplied in the current result summary.
- The current results described here are for English data only. No conclusion about Chinese performance is drawn.
- For a fair comparison, use the same dataset split and evaluation procedure for the baseline and adapted models.
- Record the exact data split, checkpoint, configuration, and random seeds alongside future result updates.

### final checkpoints of the best performing model -> https://drive.google.com/drive/folders/19Ep_lIGscUwyTB3khRXCL4haVHf5eiZd?usp=sharing
