# Causal AERO-Style Speech Bandwidth Extension

Research code for causal speech bandwidth extension from **8 kHz to 16 kHz**.
The project operates in the complex STFT domain and combines a causal
AERO-style encoder-decoder, fixed-state Mamba sequence blocks, and an aligned
low-band residual bypass for telephone-band speech.

> This repository contains source code and configuration only. It does not
> include VCTK audio, pretrained checkpoints, experiment outputs, or a hosted
> demo.

## Overview

The default `v2.1.0` configuration implements:

- 8 kHz input and 16 kHz output;
- causal STFT processing with `center: false`;
- causal Mamba blocks in the deeper encoder/decoder stages;
- a polarity-corrected residual bypass that preserves the reliable
  300–3,200 Hz telephone band;
- residual generation below 200 Hz and above 4 kHz, with raised-cosine
  transition bands;
- multi-resolution STFT reconstruction loss;
- MelGAN multi-scale discriminator, hinge adversarial loss, and feature
  matching.

The implementation is intended for research and reproducibility. Causal model
structure does not by itself guarantee real-time performance on every device.

## Repository Layout

```text
aero/                       model, dataset, losses, metrics, and STFT code
configs/main_config.yaml    default 8-to-16 kHz experiment
data_prep/                  resampling and metadata-generation scripts
egs/vctk/8-16/              train/validation metadata
train.py                    training entry point
infer_file.py               single-file inference
plot_spectrogram.py         LR/prediction/HR spectrogram comparison
requirements*.txt           Python dependencies
```

Generated datasets, checkpoints, samples, logs, and evaluation results are
excluded from the repository.

## Installation

Python, PyTorch, and a CUDA environment compatible with `mamba-ssm` are
recommended for training.

```bash
git clone https://github.com/itsjiyunbro/Real_time_BWE.git
cd Real_time_BWE

python -m pip install -r requirements.txt
python -m pip install -r requirements-mamba.txt --no-build-isolation
```

The default configuration uses `mamba-ssm==2.3.2.post1`. Installation depends
on the local PyTorch, CUDA, compiler, and platform combination.

## Dataset Preparation

Obtain VCTK separately and follow its license and distribution terms. Audio is
expected under the following local layout:

```text
data_prep/VCTK48/
  8k/<speaker>/*_mic1.wav
  16k/<speaker>/*_mic1.wav
```

Create the metadata used by the default experiment:

```bash
python data_prep/create_meta_files.py \
  --data_dir data_prep/VCTK48/8k \
  --target_dir egs/vctk/8-16 \
  --json_filename lr

python data_prep/create_meta_files.py \
  --data_dir data_prep/VCTK48/16k \
  --target_dir egs/vctk/8-16 \
  --json_filename hr
```

The metadata paths are relative to the repository root. The default split uses
`p299` and `p363` for validation.

To produce an 8 kHz telephone-band input set from higher-rate speech:

```bash
python data_prep/resample_data.py \
  --data_dir /path/to/wav48_silence_trimmed \
  --out_dir data_prep/VCTK48/8k \
  --target_sr 8000
```

For an 8 kHz target, the script applies a 300–3,400 Hz telephone band-pass
before downsampling. See `python data_prep/resample_data.py --help` for
alternative options.

## Training

Run the default experiment from the repository root:

```bash
python train.py --config configs/main_config.yaml
```

The default configuration trains for 125 epochs, evaluates every 10 epochs,
and uses 2-second non-overlapping training segments. Validation runs on full
utterances. Training automatically resumes from `last.pt` in the configured
checkpoint directory when it exists.

Force a clean run:

```bash
python train.py --config configs/main_config.yaml --restart
```

Run a short pipeline check before a full experiment:

```bash
python train.py \
  --config configs/main_config.yaml \
  --epochs 1 \
  --max-train-steps 2 \
  --max-val-batches 1 \
  --restart
```

Checkpoints and metrics are written to local ignored directories configured in
`configs/main_config.yaml`.

## Single-File Inference

A compatible trained checkpoint is required and is not included in this
repository.

```bash
python infer_file.py \
  --config configs/main_config.yaml \
  --checkpoint /path/to/best.pt \
  --input data_prep/VCTK48/8k/p299/p299_001_mic1.wav \
  --output samples
```

When the HR file follows the expected `8k`/`16k` directory layout, the script
locates it automatically. Otherwise, pass it explicitly with `--hr`.

## Spectrogram Comparison

```bash
python plot_spectrogram.py \
  --lr samples/p299_001_mic1_lr.wav \
  --pred samples/p299_001_mic1_pr.wav \
  --hr samples/p299_001_mic1_hr.wav \
  --output samples/p299_001_mic1_compare_spec.png
```

## Google Colab

Use a GPU runtime, clone the repository, install the dependencies, and make the
dataset available under the expected layout. For training speed, copy the WAV
dataset to Colab's local `/content` storage before starting a run. Reading tens
of thousands of small WAV files directly from a mounted Google Drive can leave
the GPU idle while data is loaded.

Colab is suitable for experiments and temporary interactive demonstrations,
but it is not a persistent hosting service: runtimes can disconnect and public
tunnel URLs are temporary.

## Limitations

- No pretrained checkpoint is distributed.
- No VCTK audio is distributed.
- The default `mamba-ssm` dependency requires a compatible CUDA/PyTorch build
  environment.
- Real-time latency must be measured on the intended deployment hardware.
- ViSQOL evaluation and the previously developed web demo are not included in
  this minimal public repository.

## Acknowledgement

This implementation is based on the spectral-domain bandwidth-extension ideas
introduced by **AERO: Audio Super Resolution in the Spectral Domain**. If this
repository is used in academic work, cite the original AERO publication and
the relevant dataset publications.

