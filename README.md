# Mini AERO BWE Tool

This repository contains a minimal, readable causal AERO-style bandwidth
extension tool. The current v2.1 generator uses fixed-state causal Mamba blocks
and an aligned residual bypass for telephone-band input.

Current framework version: `v2.1.0`

The completed 125-epoch aligned-bypass run is **not** a Mamba run. It uses
causal LSTM + LocalState blocks and is archived explicitly as
`v2.0.1_aligned_lowband_lstm_localstate`. A valid trained v2.1.0 Mamba
checkpoint does not exist yet.

See `MODEL_ARTIFACTS.md` for the authoritative mapping between version names,
actual model structures, training status, and artifact locations.

## 1. Data

The expected dataset layout is:

```text
data_prep/VCTK48/
  8k/<speaker>/*_mic1.wav
  16k/<speaker>/*_mic1.wav
```

Create the JSON metadata used by training:

```powershell
python data_prep/create_meta_files.py --data_dir data_prep/VCTK48/8k --target_dir egs/vctk/8-16 --json_filename lr
python data_prep/create_meta_files.py --data_dir data_prep/VCTK48/16k --target_dir egs/vctk/8-16 --json_filename hr
```

The current metadata script uses `*_mic1.wav` and keeps p299, p363 as the
validation/test speakers.

To create an 8 kHz low-resolution dataset that represents the telephone
passband, run:

```powershell
python data_prep/resample_data.py --data_dir D:\BWE\wav48_silence_trimmed --out_dir data_prep\VCTK48\8k_tel --target_sr 8000
```

For an 8 kHz target, the script applies a 300-3,400 Hz sinc band-pass before
downsampling. Use `--disable_telephone_bandpass` only when reproducing AERO's
plain-resampling 8 kHz condition. The script reports completed files, percent,
throughput, and ETA after each speaker directory. Existing outputs are skipped;
use a fresh output directory or pass `--overwrite` to replace them.

## 2. Train

```powershell
python train.py --config configs/main_config.yaml
```

Before creating the optimizer or entering epoch 1, training audits the actual
model structure. A Mamba-configured run aborts immediately unless Mamba
parameters exist and LSTM/LocalState parameters are absent. Unknown model
config keys also raise an error instead of being ignored.

The default experiment runs for 125 epochs and evaluates every 10 epochs. Epochs
1-10 use reconstruction loss only; epochs 11-15 linearly ramp the discriminator,
generator adversarial loss, and feature matching to their configured weights.
Epoch-level metrics are written to:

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

Checkpoints are saved under `checkpoints_causal_8_16_tel_lowband_mamba/`. The best checkpoint is also
mirrored automatically to `results/vX/checkpoint.th`, where `vX` is the current
framework version.

Training resumes automatically from `checkpoints_causal_8_16_tel_lowband_mamba/last.pt` when it
exists. To force a clean run from epoch 1:

```powershell
python train.py --config configs/main_config.yaml --restart
```

To resume from a specific checkpoint:

```powershell
python train.py --config configs/main_config.yaml --resume checkpoints_causal_8_16_tel_lowband_mamba/last.pt
```

Training follows the AERO-style data split in `configs/main_config.yaml`: each
training wav is expanded into 2-second segments with a 2-second stride, and the
final partial segment is zero-padded. Validation and fixed-eval samples keep the
complete wav file, so validation loaders run with `batch_size=1` to support
different file lengths. No real-time input/output buffer is required during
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
!pip install -r requirements-mamba.txt --no-build-isolation
```

The first Colab install may compile a large Mamba wheel. Save that wheel to
Drive once so later fresh runtimes can install it without rebuilding:

```python
from pathlib import Path
import shutil

wheel_dir = Path("wheels")
wheel_dir.mkdir(exist_ok=True)
for wheel in Path("/root/.cache/pip/wheels").rglob("mamba_ssm-2.3.2.post1-*.whl"):
    shutil.copy2(wheel, wheel_dir / wheel.name)
```

On a compatible later Colab runtime, replace the second install command with:

```python
!pip install ./wheels/mamba_ssm-2.3.2.post1-*.whl "protobuf>=6.30.2,<7"
```

Then run:

```python
!python train.py --config configs/main_config.yaml
```

The metadata paths under `egs/` are relative paths, so they work on Colab as
long as commands are run from the `new_aero` project root.

## 3. Infer One File

```powershell
python infer_file.py --config configs/main_config.yaml --checkpoint checkpoints_causal_8_16_tel_lowband_mamba/best.pt --input data_prep/VCTK48/8k/p299/p299_001_mic1.wav --output samples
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

The HR reference is inferred by replacing `data_prep/VCTK48/8k/...` with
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
LR/HR/composite-target/PR wav files and both HR/composite LSD values. The same newest fixed-eval bundle is also mirrored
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
`checkpoints_causal_8_16_tel_lowband_mamba/best.pt` only when the synced version checkpoint is missing.

If you want to keep multiple runs from the same framework version, use a
descriptive archive name:

```powershell
python archive_results.py --name v2.1.0_8_16_tel_lowband_mamba --notes "causal Mamba low-band bypass run"
```

The old v0 baseline has been archived under `results/v0.1.3/`.

## 6. Model

The default model is now the causal AERO-style generator:

```text
8 kHz wav -> LR complex STFT -> drop Nyquist bin -> [real, imag] channels
       -> Aero encoder-decoder -> predicted HR residual spectrum
       -> upsampled-LR HR-grid spectrum + masked residual
       -> restore Nyquist bin -> HR ISTFT -> 16 kHz wav
```

This version uses AERO-style spectral-domain upsampling. For 8 kHz -> 16 kHz,
the config stores HR iSTFT parameters `H/W=64/512`. The LR STFT parameters
are derived as `H/S, W/S=32/256` for scale `S=2`, while keeping
`n_fft=512` and an internal 256-bin spectrogram after dropping the Nyquist bin.
The STFT uses `center: false` so analysis windows do not borrow future samples
from centered padding.

The bypass first applies the configured `-1` polarity correction to the
existing telephone-band LR waveform, then upsamples it to the HR STFT grid.
The generator predicts a residual below 200 Hz and above 4 kHz, with
raised-cosine transitions over 200-300 Hz and 3.2-4.0 kHz. The corrected LR
baseline is preserved exactly from 300 Hz through 3.2 kHz. Reconstruction,
MSD, and feature matching use a composite target with that same baseline in the
preserved band and HR content in generated bands; HR-based LSD and ViSQOL remain
separate measures of actual reference quality.

Verify STFT alignment, mask behavior, and low-band invariance with:

```powershell
python verify_low_band_bypass.py --config configs/main_config.yaml
```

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

Before training v2.1.0 on the A100 runtime, run the synthetic Mamba gate. It
checks the four-block replacement, parameter reduction, future leakage,
full/stream equivalence, fixed state size, and finite gradients:

```bash
python verify_mamba.py --config configs/main_config.yaml --frames 32 --atol 5e-4 --rtol 1e-4
```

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
python verify_frame_by_frame.py --config configs/main_config.yaml --checkpoint checkpoints_causal_8_16_tel_lowband_mamba/best.pt --atol 1e-4
python verify_future_leakage.py --config configs/main_config.yaml --checkpoint checkpoints_causal_8_16_tel_lowband_mamba/best.pt --cutoff 50 --atol 1e-4
```

## 8. Metrics

Validation reports loss and LSD using the paper's 2048 FFT / 512 hop setup. Every eval
epoch also saves a fixed listening set: 10 p299 samples and 10 p363 samples,
each with LR/HR/PR wav files and per-sample LSD. ViSQOL is disabled in the v2.1
default configuration. If it is explicitly enabled and the configured
executable is runnable, training logs speech-mode ViSQOL MOS-LQO on those
fixed HR/PR pairs. The bundled `visqol/` folder contains an ELF binary, so it
is intended for Linux/Colab. On Linux/Colab, training copies the configured
binary to a local temp cache and applies `chmod +x` there before running
ViSQOL. This avoids `PermissionError` failures when the project lives on a
Google Drive or synced mount that does not allow direct binary execution.
Native Windows PowerShell still needs a Windows-compatible ViSQOL binary if
ViSQOL evaluation is required.

## 9. Real-time Benchmark

Use `benchmark_realtime.py` on the deployment GPU after training is complete.
The benchmark reports both model-only frame-step metrics and a streaming
input-window-to-output-hop path. The latter includes CPU/GPU transfer,
incremental STFT, the low-band resampling baseline, the causal model step,
bypass composition, incremental overlap-add iSTFT, and transfer of the output
hop back to CPU. It reports streaming end-to-end compute RTF, p50/p95/p99
compute time, first-output latency, latency after one second of continuous
input, final accumulated latency, parameter/state size, peak GPU memory, and
full/stream agreement. Disk I/O and physical audio-driver buffering are
excluded and must be measured separately for a deployed device.

```bash
python benchmark_realtime.py --device cuda \
  --checkpoint v1.1.0=results/v1.1.0/checkpoints_causal_8_16_tel/best.pt \
  --checkpoint v2.0.0=checkpoints_causal_8_16_tel_lowband/best.pt \
  --checkpoint v2.0.1=checkpoints_causal_8_16_tel_lowband_aligned_legacy/best.pt \
  --checkpoint v2.1.0=checkpoints_causal_8_16_tel_lowband_mamba/best.pt \
  --warmup-frames 100 --measure-frames 1000 \
  --full-warmup-runs 3 --full-runs 20
```

For this 8-16 kHz configuration, one spectrogram hop is 4 ms and the causal
analysis window is 32 ms. The low-band sinc-resampling path adds its required
future context to the reported acquisition time. Treat streaming end-to-end
p95 compute at or below 4 ms and streaming end-to-end RTF at or below 1 as the
real-time gate. Always publish the GPU model, CUDA/PyTorch versions, precision
mode, warm-up count, measured frame count, and the stated latency boundary.

## 10. Versioning

This project uses simple semantic versions:

```text
v0.x  minimal AERO train/infer tool
v1.x  causal AERO implementation and validation
v2.x  causal AERO quality improvements
v3.x  real-time speed, memory, and latency checks
```

Each checkpoint stores the framework version under `framework_version`.
