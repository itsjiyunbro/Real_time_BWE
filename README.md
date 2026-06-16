# Mini AERO BWE Tool

This repository contains a minimal, readable causal AERO-style bandwidth
extension tool. The current project step converts the generator from
non-causal AERO to causal AERO while keeping training and file inference simple
enough to inspect.

Current framework version: `v1.0.2`

## 1. Data

The expected dataset layout is:

```text
data_prep/VCTK48/
  4k/<speaker>/*_mic1.wav
  16k/<speaker>/*_mic1.wav
```

Create the JSON metadata used by training:

```powershell
python data_prep/create_meta_files.py --data_dir data_prep/VCTK48/4k --target_dir egs/vctk/4-16 --json_filename lr
python data_prep/create_meta_files.py --data_dir data_prep/VCTK48/16k --target_dir egs/vctk/4-16 --json_filename hr
```

The current metadata script uses `*_mic1.wav` and keeps p299, p363 as the
validation/test speakers.

## 2. Train

```powershell
python train.py --config configs/main_config.yaml
```

The default adversarial experiment runs for 70 epochs and evaluates every
5 epochs. Epoch-level metrics are written to:

```text
results/vX/history.json
results/vX/train_log.csv
results/vX/eval/epoch_XXXX/
results/vX/eval/epoch_XXXX/fixed_eval_wavs/
results/vX/eval/epoch_XXXX/fixed_eval_metrics.csv
samples/fixed_eval_latest/
```

Console logs use KST timestamps and print five progress updates per train/eval
epoch, e.g. `[2026-06-13 17:10:29] - Train | Epoch 5 | 48/242 | 1.3 it/sec | Total_loss 4.05889`.

Use debug limits only for code checks, not for reported experiments:

```powershell
python train.py --config configs/main_config.yaml --epochs 1 --max-train-steps 2 --max-val-batches 1
```

Checkpoints are saved under `checkpoints_causal/`. The best checkpoint is also
mirrored automatically to `results/vX/checkpoint.th`, where `vX` is the current
framework version.

Training resumes automatically from `checkpoints_causal/last.pt` when it
exists. To force a clean run from epoch 1:

```powershell
python train.py --config configs/main_config.yaml --restart
```

To resume from a specific checkpoint:

```powershell
python train.py --config configs/main_config.yaml --resume checkpoints_causal/last.pt
```

Training still uses full spectrogram clips. This is intentional: the training
loader reads completed audio files, crops a segment, and calls `model(lr_spec)`
on the whole segment. No real-time input/output buffer is required during
training. Causality is enforced inside the model, so output frame `t` can only
use input frames `0...t` even when the tensor is passed as a full clip.

## Colab

After copying this project to Google Drive, mount Drive in Colab and move to
the project root before running training:

```python
from google.colab import drive
drive.mount("/content/drive")
```

```python
%cd "/content/drive/Othercomputers/내 PC/new_aero"
```

Install dependencies if the Colab runtime does not already provide them:

```python
!pip install -r requirements.txt
```

Then run:

```python
!python train.py --config configs/main_config.yaml
```

The metadata paths under `egs/` are relative paths, so they work on Colab as
long as commands are run from the `new_aero` project root.

## 3. Infer One File

```powershell
python infer_file.py --config configs/main_config.yaml --checkpoint checkpoints_causal/best.pt --input data_prep/VCTK48/4k/p299/p299_001_mic1.wav --output samples
```

The input is treated as low-resolution speech. Inference saves low-resolution,
high-resolution reference, and predicted high-resolution wav/spec files:

```text
samples/p299_001_mic1_lr.wav
samples/p299_001_mic1_lr_spec.png
samples/p299_001_mic1_hr.wav
samples/p299_001_mic1_hr_spec.png
samples/p299_001_mic1_pr.wav
samples/p299_001_mic1_pr_spec.png
```

The HR reference is inferred by replacing `data_prep/VCTK48/4k/...` with
`data_prep/VCTK48/16k/...`. Use `--hr <path>` if the reference file lives
somewhere else.

Single-file inference also runs on the full input clip for now. Use a checkpoint
trained with `model.name: aero_causal` and `audio.center: false`; older
`aero_noncausal` checkpoints are intentionally incompatible with this causal
code path.

## 4. Spectrogram Comparison

To save one combined LR/enhanced/HR comparison image:

```powershell
python plot_spectrogram.py --lr samples/p299_001_mic1_lr.wav --pred samples/p299_001_mic1_pr.wav --hr samples/p299_001_mic1_hr.wav --output samples/p299_001_mic1_compare_spec.png
```

## 5. Result Archives

Use `results/` to keep versioned checkpoints, configs, wav outputs, and
spectrogram images for later comparison. Training and inference save the core
comparison artifacts automatically:

```text
results/vX/checkpoint.th
results/vX/history.json
results/vX/train_log.csv
results/vX/eval/epoch_XXXX/
results/vX/fixed_eval_latest/
results/vX/<sample_id>_pr.wav
results/vX/<sample_id>_pr_spec.png
```

`fixed_eval_latest/` mirrors the newest fixed p299/p363 eval epoch, including
the p363 LR/HR/PR wav files. The same newest fixed-eval bundle is also mirrored
to `samples/fixed_eval_latest/`, so `samples/` always contains the current
experiment's listening outputs. Single-file inference outputs are still saved
under `samples/` as before.

To archive extra context such as all checkpoints, LR/HR sample files, configs,
and project metadata:

```powershell
python archive_results.py
```

By default, this writes to `results/vX_archive/` and reads synced training
artifacts from `results/vX/`, so the live `train_log.csv`, `eval/`, and
`checkpoint.th` files are not overwritten. The archive root `checkpoint.th`
is copied from `results/vX/checkpoint.th` when available, falling back to
`checkpoints_causal/best.pt` only when the synced version checkpoint is missing.

If you want to keep multiple runs from the same framework version, use a
descriptive archive name:

```powershell
python archive_results.py --name v1.0.2_full_val --notes "full validation run"
```

The old v0 baseline has been archived under `results/v0.1.3/`.

## 6. Model

The default model is now the causal AERO-style generator:

```text
4 kHz wav -> LR complex STFT -> drop Nyquist bin -> [real, imag] channels
       -> Aero encoder-decoder
       -> predicted HR complex STFT -> restore Nyquist bin -> HR ISTFT -> 16 kHz wav
```

This version uses AERO-style spectral-domain upsampling. For 4 kHz -> 16 kHz,
the config stores HR iSTFT parameters `H/W=64/512`. The LR STFT parameters
are derived as `H/S, W/S=16/128` for scale `S=4`, while keeping
`n_fft=512` and an internal 256-bin spectrogram after dropping the Nyquist bin.
The STFT uses `center: false` so analysis windows do not borrow future samples
from centered padding.

The generator is causal by construction:

- temporal convolutions use left-only padding;
- the former BLSTM path is now a unidirectional LSTM path;
- LocalState attention masks future frames;
- normalization is per-frame and does not reduce over the time axis;
- input spectrogram mean/std normalization is computed per frame.

The current objective is AERO with multi-resolution STFT reconstruction, MSD
generator hinge loss, and MSD feature matching loss. MR-STFT uses FFT sizes
`{512, 1024, 2048}`, hop sizes `{50, 120, 240}`, window sizes
`{240, 600, 1200}`, and `0.5/0.5` spectral-convergence/log-magnitude factors.
The MSD path uses the MelGAN multi-scale discriminator with feature matching
lambda `100`. MSD is a training discriminator and does not have to be causal for
causal generator inference.

## 7. Causal Validation

The main causal check uses one clip, one model weight set, and two inference
paths:

```text
pred_full = model(full_lr_spec)
pred_stream = model.forward_stream(full_lr_spec)
```

`forward_stream` processes one frame at a time and carries the model's internal
causal buffers. The two outputs should match within numerical tolerance:

```powershell
python verify_frame_by_frame.py --config configs/main_config.yaml --split val --index 0 --max-frames 0 --atol 1e-4
```

The future leakage test changes only future input frames and confirms that past
outputs stay unchanged:

```powershell
python verify_future_leakage.py --config configs/main_config.yaml --split val --index 0 --cutoff 50 --atol 1e-4
```

After training a new causal checkpoint, pass it to either script:

```powershell
python verify_frame_by_frame.py --config configs/main_config.yaml --checkpoint checkpoints_causal/best.pt --atol 1e-4
python verify_future_leakage.py --config configs/main_config.yaml --checkpoint checkpoints_causal/best.pt --cutoff 50 --atol 1e-4
```

## 8. Metrics

Validation reports LSD using the paper's 2048 FFT / 512 hop setup. Every eval
epoch also saves a fixed listening set: 10 p299 samples and 10 p363 samples,
each with LR/HR/PR wav files and per-sample LSD. If the configured ViSQOL
executable is runnable, training logs speech-mode ViSQOL MOS-LQO on those
fixed HR/PR pairs. The bundled `visqol/` folder contains an ELF binary, so it
is intended for Linux/Colab. On Linux/Colab, training copies the configured
binary to a local temp cache and applies `chmod +x` there before running
ViSQOL. This avoids `PermissionError` failures when the project lives on a
Google Drive or synced mount that does not allow direct binary execution.
Native Windows PowerShell still needs a Windows-compatible ViSQOL binary if
ViSQOL evaluation is required.

## 9. Versioning

This project uses simple semantic versions:

```text
v0.x  minimal AERO train/infer tool
v1.x  causal AERO implementation and validation
v2.x  causal AERO quality improvements
v3.x  real-time speed, memory, and latency checks
```

Each checkpoint stores the framework version under `framework_version`.
