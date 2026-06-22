# Changelog

## Unreleased

## v2.1.0 - 2026-06-19

- Replaced each E2/E3 DConv `LSTM + LocalState` pair with one residual causal Mamba block.
- Added configurable Mamba `d_state`, `d_conv`, and expansion settings with defaults 16, 4, and 2.
- Added fixed-size incremental Mamba state handling for frame-by-frame streaming.
- Added `verify_mamba.py` for structure, parameter, causality, full/stream, state-size, and gradient checks.
- Calibrated Mamba full/stream validation for the small numerical difference between fused CUDA and recurrent step kernels while keeping a stricter future-leakage threshold.
- Added 10 reconstruction-only pretraining epochs followed by a 5-epoch adversarial/feature-matching ramp.
- Kept the legacy LSTM/LocalState model path available for archived configurations.
- Isolated Mamba checkpoints under `checkpoints_causal_8_16_tel_lowband_mamba/` and results under `results/v2.1.0/`.
- Set the full training target to 125 epochs.
- Added a pre-training architecture audit that requires Mamba parameters and rejects any remaining LSTM/LocalState parameters when Mamba is configured.
- Rejected unknown model config keys instead of silently ignoring them.
- No valid trained v2.1.0 Mamba checkpoint exists yet.

## v2.0.1 - 2026-06-19

- Added config-driven LR polarity correction shared by training, validation, and inference.
- Replaced the high-only bypass mask with a two-sided generation mask that preserves 300-3200 Hz.
- Added a composite objective target that uses the aligned LR baseline in the preserved band and HR elsewhere.
- Applied the composite target consistently to reconstruction, MSD real examples, and feature matching.
- Kept HR-based LSD and ViSQOL evaluation while adding composite-target LSD and target wav artifacts.
- Added high-band energy and feature-matching-share diagnostics.
- Completed 125 epochs with the causal LSTM + LocalState sequence blocks; Mamba was not used.
- Archived checkpoints under `checkpoints_causal_8_16_tel_lowband_aligned_legacy/` and results under `results/v2.0.1/`.
- Relabeled artifacts previously and incorrectly recorded as v2.2.0/Mamba-aligned.

## v2.0.0 - 2026-06-19

- Added a residual low-band bypass for the 8-16 kHz telephone-band task.
- Added an explicit residual generator output mode that restores input scale without adding the LR spectral mean.
- Preserved the upsampled LR spectrum through 3.2 kHz, used a raised-cosine transition from 3.2-4.0 kHz, and applied the full generator residual above 4.0 kHz.
- Added a shared HR-grid baseline path used consistently by datasets, training, validation, inference, and causal verification.
- Isolated bypass checkpoints under `checkpoints_causal_8_16_tel_lowband/` and kept checkpoints without bypass metadata in legacy full-spectrum mode.
- Added `verify_low_band_bypass.py` for STFT alignment, identity, mask, low-band invariance, and gradient checks.
- Changed runtime version loading to read `VERSION` so result paths and checkpoint metadata cannot drift from the declared framework version.
- Changed training data loading to expand each wav into fixed 2-second segments with 2-second stride and padded final segments.
- Changed validation and fixed evaluation to use complete wav files with `batch_size=1`.

## v1.1.0 - 2026-06-19

- Changed the default speech bandwidth-extension task from 4-16 kHz to telephone-band 8-16 kHz.
- Added reproducible 8 kHz/16 kHz metadata under `egs/vctk/8-16`.
- Added 300-3,400 Hz telephone-band filtering to 8 kHz data preparation.
- Isolated new checkpoints under `checkpoints_causal_8_16_tel/` and results under `results/v1.1.0/`.

## v1.0.2 - 2026-06-15

- Added automatic training resume from `checkpoint_dir/last.pt`.
- Added `--resume [path]` for explicit checkpoint resume.
- Added `--restart` to intentionally ignore existing checkpoints and start from epoch 1.
- Stored `global_step` and `best_val` in newly saved checkpoints for more reliable resume behavior.

## v1.0.1 - 2026-06-14
.......ㄷㄷㄴㄷㄷㄷㄷㄴㄷㄷ
- Changed all timestamped logs to KST format: `[YYYY-MM-DD HH:MM:ㄷㄷㄴㄷㄴㄷS - ...`.
- Added automatic `results/vX/history.json` training history logging.
- Replaced fixed 10-step train logs with five progress logs per tㄷrain epoch.
- Added matching five-step progress logs during validation epochs.

## v1.0.0 - 2026-06-14

- Switched the default generator config from `aero_noncausal` to `aero_causal`.
- Changed STFT analysis to causal `center: false` and added zero-padding logic for causal frame alignment.
- Replaced future-looking generator modules with causal alternatives: left-padded temporal convolutions, unidirectional LSTM, future-masked LocalState attention, and per-frame normalization.
- Kept training and single-file inference as full-clip workflows while making the model internals causal.
- Added `forward_stream()` for frame-by-frame generator execution with internal causal buffers.
- Added `verify_frame_by_frame.py` to compare `model(full_lr_spec)` against `model.forward_stream(full_lr_spec)`.
- Added `verify_future_leakage.py` to confirm that changing future input frames does not change past output frames.
- Changed the default causal training checkpoint directory to `checkpoints_causal/` to avoid mixing with old non-causal checkpoints.
- Documented that MSD is a training discri ㅐminator and does not need to be causal for causal generator inference.

## v0.2.9 - 2026-06-12

- Matched official optimizer behavior: no scheduler and Adam betas fixed to `(0.9, beta2)`.
- Removed the misleading `beta1: 0.8` config entry.

## v0.2.8 - 2026-06-12

- Added MelGAN-style MSD adversarial training with hinge discriminator and generator losses.
- Added MSD feature matching loss with `features_loss_lambda=100`.
- Saved discriminator and discriminator optimizer state in adversarial checkpoints.
- Matched MR-STFT reconstruction factors to `0.5` spectral convergence and `0.5` log magnitude.
- Copied the ViSQOL binary to a local temp cache before launch to avoid noexec Google Drive mount failures.
- Mirrored the newest fixed p299/p363 eval artifacts to `results/vX/fixed_eval_latest/` and archive output.
- Changed result archives to avoid overwriting live `results/vX/` directories and to prefer synced `results/vX/checkpoint.th`.
- Mirrored the newest fixed-eval listening bundle to `samples/fixed_eval_latest/` after validation.

## v0.2.7 - 2026-06-12

- Added a fixed p299/p363 evaluation set with 10 validation samples per speaker.
- Saved fixed-eval LR/HR/PR wav triplets and per-sample LSD every evaluation epoch.
- Changed automatic ViSQOL to run on the fixed evaluation HR/PR pairs.

## v0.2.6 - 2026-06-12

- Added the configured ViSQOL `similarity_to_quality_model` argument to automatic validation runs.

## v0.2.5 - 2026-06-12

- Added automatic POSIX `chmod +x` repair before running the configured ViSQOL binary.
- Kept ViSQOL logging on the same `eval_every_epochs` cadence as LSD in `train_log.csv`.

## v0.2.4 - 2026-06-12

- Fixed AERO spectral upsampling to derive LR STFT hop/window as `H/S, W/S` from HR iSTFT `H, W`.
- Replaced the default generator loss with the paper-aligned multi-resolution STFT reconstruction loss.
- Deferred MSD adversarial and feature losses while keeping the run explicitly generator-only.
- Added LSD and optional ViSQOL validation metrics with epoch-level CSV logging.
- Changed the default experiment schedule to 70 epochs with evaluation every 5 epochs.

## v0.2.3 - 2026-06-11

- Added encoder-end rewrite blocks, zero decoder initialization, E0 frequency embedding, and frequency-wise DConv Snake reshaping.
- Matched AERO input normalization to the official per-sample `std(...)` behavior.

## v0.2.2 - 2026-06-11

- Renamed official AERO classes to `Aero`, `EncLayer`, and `DecLayer`.

## v0.2.1 - 2026-06-11

- Removed the legacy `SimpleAERO` baseline and fallback model path.
- Kept `Aero` as the only supported model implementation.

## v0.2.0 - 2026-06-11

- Added the `Aero` generator with official-style FTB, DConv, BLSTM, LocalState-style attention, encoder, and decoder blocks.
- Changed STFT handling to drop the Nyquist bin before the network and restore it before iSTFT.
- Updated the default config to 2-second crops, 256-bin internal spectra, and the official 4-16 kHz 512/64 setup.
- Added config-based model construction and Adam optimizer selection for the AERO path.

## v0.1.7 - 2026-06-11

- Replaced LR time-domain upsampling with AERO-style spectral-domain upsampling.
- Set the default HR hop/window ratio to 64/512 for 4 kHz -> 16 kHz experiments.
- Dataset and inference now compute LR STFT at the native LR sample rate and reconstruct with HR iSTFT settings.

## v0.1.6 - 2026-06-11

- Added detailed line-level comments across the training, inference, model, dataset, STFT, loss, visualization, archive, data preparation, and config code.
- Rewrote broken comments in `data_prep/create_meta_files.py` into readable Korean comments.
- Kept the existing simplified v0 model unchanged while making the code easier to inspect and modify.

## v0.1.5 - 2026-06-11

- Added automatic versioned result saving during training and inference.
- Training now mirrors the best checkpoint to `results/vX/checkpoint.th`.
- Inference now mirrors predicted wav/spec outputs to `results/vX/*_pr.wav` and `results/vX/*_pr_spec.png`.
- Updated `archive_results.py` to include the same required comparison artifacts.

## v0.1.4 - 2026-06-11

- Added `archive_results.py` for versioned result archives under `results/`.
- Archived the then-current v0 baseline into `results/v0.1.3/`.
- Documented the result archive workflow for future version comparisons.

## v0.1.3 - 2026-06-10

- Changed inference samples from `outputs/` to `samples/`.
- Updated `infer_file.py` to save LR, HR reference, and predicted HR wav files.
- Added automatic per-file spectrogram PNG saving during inference.
- Kept legacy `--output outputs/...` input compatible by redirecting to `samples/`.

## v0.1.2 - 2026-06-10

- Added `plot_spectrogram.py` for LR/enhanced/HR spectrogram comparison images.
- Documented spectrogram image generation in the README.
- Added `matplotlib` to requirements.

## v0.1.1 - 2026-06-10

- Updated `egs/` metadata paths to use Colab-safe relative POSIX paths.
- Added the confirmed Google Drive Colab project path to the README.
- Kept dataset paths relative so the project works when run from the project root.

## v0.1.0 - 2026-06-10

- Added the first minimal AERO-style BWE framework.
- Added JSON metadata loading for 4 kHz / 16 kHz VCTK pairs.
- Added complex STFT real/imag channel conversion.
- Added a small non-causal encoder-decoder model.
- Added training and single-file inference entrypoints.
- Added checkpoint saving with framework version metadata.
- Fixed metadata creation compatibility for the current torchaudio environment.
