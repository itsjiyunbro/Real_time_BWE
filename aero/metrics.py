from __future__ import annotations

import csv
import os
import re
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path

import soundfile as sf
import torch


def log_spectral_distance(
    pred_wav: torch.Tensor,
    target_wav: torch.Tensor,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int = 2048,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute the LSD metric used by the AERO paper."""
    if pred_wav.dim() == 1:
        pred_wav = pred_wav.unsqueeze(0)
    if target_wav.dim() == 1:
        target_wav = target_wav.unsqueeze(0)
    if pred_wav.shape != target_wav.shape:
        raise ValueError(f"Waveform shapes must match, got {tuple(pred_wav.shape)} and {tuple(target_wav.shape)}")

    window = torch.hann_window(win_length, device=pred_wav.device, dtype=pred_wav.dtype)
    pred_spec = torch.stft(
        pred_wav,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        return_complex=True,
    )
    target_spec = torch.stft(
        target_wav,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        return_complex=True,
    )
    pred_log_power = torch.log10(pred_spec.abs().square().clamp_min(eps))
    target_log_power = torch.log10(target_spec.abs().square().clamp_min(eps))
    per_frame = torch.sqrt((pred_log_power - target_log_power).square().mean(dim=1).clamp_min(eps))
    return per_frame.mean()


def high_band_energy_ratio(
    wav: torch.Tensor,
    sample_rate: int,
    cutoff_hz: float,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Return the fraction of waveform spectral energy at or above cutoff_hz."""
    spectrum = torch.fft.rfft(wav, dim=-1)
    frequencies = torch.fft.rfftfreq(wav.shape[-1], d=1.0 / sample_rate).to(wav.device)
    energy = spectrum.abs().square()
    high_energy = energy[..., frequencies >= cutoff_hz].sum(dim=-1)
    return (high_energy / energy.sum(dim=-1).clamp_min(eps)).mean()


def _safe_stem(key: str, index: int) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", key).strip("_.")
    return stem or f"sample_{index:04d}"


def save_visqol_pairs(
    output_dir: str | Path,
    keys: list[str],
    reference_wavs: torch.Tensor,
    degraded_wavs: torch.Tensor,
    sample_rate: int,
    start_index: int,
    max_examples: int | None,
) -> tuple[list[tuple[Path, Path]], int]:
    """Save a limited number of reference/degraded pairs for ViSQOL."""
    if max_examples is not None and start_index >= max_examples:
        return [], start_index

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_wavs = reference_wavs.detach().cpu()
    degraded_wavs = degraded_wavs.detach().cpu()

    pairs: list[tuple[Path, Path]] = []
    count = start_index
    for batch_index, key in enumerate(keys):
        if max_examples is not None and count >= max_examples:
            break
        stem = _safe_stem(key, count)
        reference_path = output_dir / f"{count:04d}_{stem}_ref.wav"
        degraded_path = output_dir / f"{count:04d}_{stem}_deg.wav"
        sf.write(reference_path, reference_wavs[batch_index].numpy(), sample_rate)
        sf.write(degraded_path, degraded_wavs[batch_index].numpy(), sample_rate)
        pairs.append((reference_path, degraded_path))
        count += 1
    return pairs, count


def save_eval_triplets(
    output_dir: str | Path,
    keys: list[str],
    lr_wavs: torch.Tensor,
    reference_wavs: torch.Tensor,
    degraded_wavs: torch.Tensor,
    lr_sample_rate: int,
    hr_sample_rate: int,
    start_index: int,
    lsd_values: list[float] | None = None,
    target_wavs: torch.Tensor | None = None,
    composite_lsd_values: list[float] | None = None,
) -> tuple[list[tuple[Path, Path]], list[dict[str, object]], int]:
    """Save fixed LR/HR/target/PR wavs and return HR/PR ViSQOL pairs."""
    output_dir = Path(output_dir)  # Normalize output path.
    output_dir.mkdir(parents=True, exist_ok=True)  # Create fixed-eval directory.
    lr_wavs = lr_wavs.detach().cpu()  # Move LR audio to CPU for writing.
    reference_wavs = reference_wavs.detach().cpu()  # Move HR audio to CPU for writing.
    degraded_wavs = degraded_wavs.detach().cpu()  # Move predicted audio to CPU for writing.
    if target_wavs is not None:
        target_wavs = target_wavs.detach().cpu()

    pairs: list[tuple[Path, Path]] = []  # Store HR/PR pairs for ViSQOL.
    rows: list[dict[str, object]] = []  # Store manifest rows for inspection.
    count = start_index  # Continue fixed sample numbering across batches.
    for batch_index, key in enumerate(keys):  # Save every fixed-eval sample.
        normalized_key = key.replace("\\", "/")  # Keep key handling platform-stable.
        speaker = normalized_key.split("/", 1)[0]  # Read speaker id from key.
        utterance = Path(normalized_key).stem  # Read utterance id without extension.
        stem = _safe_stem(f"{speaker}_{utterance}", count)  # Build filesystem-safe stem.
        lr_path = output_dir / f"{count:04d}_{stem}_lr.wav"  # LR listening file path.
        reference_path = output_dir / f"{count:04d}_{stem}_hr.wav"  # HR reference file path.
        target_path = output_dir / f"{count:04d}_{stem}_target.wav"  # Composite objective target path.
        degraded_path = output_dir / f"{count:04d}_{stem}_pr.wav"  # Predicted file path.
        sf.write(lr_path, lr_wavs[batch_index].numpy(), lr_sample_rate)  # Write LR wav at its configured rate.
        sf.write(reference_path, reference_wavs[batch_index].numpy(), hr_sample_rate)  # Write HR wav.
        if target_wavs is not None:
            sf.write(target_path, target_wavs[batch_index].numpy(), hr_sample_rate)
        sf.write(degraded_path, degraded_wavs[batch_index].numpy(), hr_sample_rate)  # Write prediction.
        pairs.append((reference_path, degraded_path))  # Use HR/PR for ViSQOL.
        rows.append(  # Record sample metadata for repeatable evaluation.
            {
                "index": count,
                "speaker": speaker,
                "key": key,
                "lsd": "" if lsd_values is None else lsd_values[batch_index],
                "lsd_composite": "" if composite_lsd_values is None else composite_lsd_values[batch_index],
                "lr_wav": str(lr_path),
                "hr_wav": str(reference_path),
                "target_wav": "" if target_wavs is None else str(target_path),
                "pr_wav": str(degraded_path),
            }
        )
        count += 1  # Advance fixed sample index.
    return pairs, rows, count


def _ensure_posix_executable(executable: Path, auto_chmod: bool) -> str:
    """Ensure the ViSQOL binary has POSIX execute permission."""
    if os.name == "nt":  # Windows does not use POSIX execute bits.
        return "chmod_skipped_windows"
    if os.access(executable, os.X_OK):  # Keep already-runnable binaries unchanged.
        return "already_executable"
    if not auto_chmod:  # Respect configs that disable automatic permission repair.
        return "not_executable"
    try:
        mode = executable.stat().st_mode  # Read the current filesystem mode.
        execute_bits = stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH  # Build chmod +x bits.
        executable.chmod(mode | execute_bits)  # Apply chmod +x behavior.
    except OSError as exc:
        return f"chmod_failed:{type(exc).__name__}:{exc}"  # Report permission repair failure.
    if os.access(executable, os.X_OK):  # Confirm the repaired binary is executable.
        return "chmod_applied"
    return "chmod_failed:not_executable_after_chmod"  # Report unexpected chmod failure.


def _copy_executable_to_local_tmp(executable: Path, auto_chmod: bool) -> tuple[Path | None, str]:
    """Copy a ViSQOL binary to local tmp so noexec/synced mounts cannot block launch."""
    if os.name == "nt":  # Native Windows needs a Windows-compatible executable instead.
        return executable, "local_copy_skipped_windows"
    try:
        source_stat = executable.stat()
        cache_dir = Path(tempfile.gettempdir()) / "new_aero_visqol"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached_executable = cache_dir / f"{executable.name}_{source_stat.st_size}_{source_stat.st_mtime_ns}"
        if not cached_executable.is_file() or cached_executable.stat().st_size != source_stat.st_size:
            shutil.copy2(executable, cached_executable)
        chmod_status = _ensure_posix_executable(cached_executable, auto_chmod)
    except OSError as exc:
        return None, f"local_copy_failed:{type(exc).__name__}:{exc}"

    if chmod_status.startswith("chmod_failed") or chmod_status == "not_executable":
        return None, f"local_copy_{chmod_status}"
    return cached_executable, f"local_copy:{chmod_status}"


def _prepare_visqol_executable(
    executable: Path,
    auto_chmod: bool,
    copy_to_tmp: bool,
) -> tuple[Path | None, str]:
    """Prepare the ViSQOL executable and return the path that should be launched."""
    chmod_status = _ensure_posix_executable(executable, auto_chmod)
    if copy_to_tmp:
        local_executable, copy_status = _copy_executable_to_local_tmp(executable, auto_chmod)
        if local_executable is not None:
            return local_executable, f"{chmod_status};{copy_status}"
        if chmod_status.startswith("chmod_failed") or chmod_status == "not_executable":
            return None, f"{chmod_status};{copy_status}"
        return executable, f"{chmod_status};{copy_status};using_original"
    if chmod_status.startswith("chmod_failed") or chmod_status == "not_executable":
        return None, chmod_status
    return executable, chmod_status


def run_visqol_batch(
    pairs: list[tuple[Path, Path]],
    visqol_config: dict,
    output_dir: str | Path,
) -> tuple[float | None, str]:
    """Run ViSQOL batch mode when the configured executable is available."""
    if not pairs:
        return None, "no_pairs"
    if not visqol_config.get("enabled", True):
        return None, "disabled"

    executable = Path(visqol_config.get("executable", "visqol/bazel-bin/visqol")).resolve()
    if not executable.is_file():
        return None, f"missing_executable:{executable}"
    auto_chmod = bool(visqol_config.get("auto_chmod", True))
    copy_to_tmp = bool(visqol_config.get("copy_executable_to_tmp", os.name != "nt"))
    launch_executable, executable_status = _prepare_visqol_executable(executable, auto_chmod, copy_to_tmp)
    if launch_executable is None:
        return None, executable_status

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    batch_csv = output_dir / "visqol_batch.csv"
    results_csv = output_dir / "visqol_results.csv"

    with batch_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["reference", "degraded"])
        for reference_path, degraded_path in pairs:
            writer.writerow([str(reference_path.resolve()), str(degraded_path.resolve())])

    command = [
        str(launch_executable),
        "--batch_input_csv",
        str(batch_csv),
        "--results_csv",
        str(results_csv),
    ]
    if visqol_config.get("use_speech_mode", True):
        command.append("--use_speech_mode")
    if visqol_config.get("use_unscaled_speech_mos_mapping", False):
        command.append("--use_unscaled_speech_mos_mapping")
    quality_model = visqol_config.get("similarity_to_quality_model")
    if quality_model:  # Match manual ViSQOL runs that specify the speech quality model.
        command.extend(["--similarity_to_quality_model", str(Path(quality_model).resolve())])

    run_cwd = str(executable.parents[1]) if len(executable.parents) > 1 else None
    try:
        subprocess.run(
            command,
            cwd=run_cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=float(visqol_config.get("timeout_seconds", 300)),
        )
    except Exception as exc:
        return None, f"failed:{type(exc).__name__}:{exc}"

    if not results_csv.is_file():
        return None, f"missing_results:{results_csv}"

    scores: list[float] = []
    with results_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw = row.get("moslqo") or row.get("MOS-LQO") or row.get("mos")
            if raw is not None:
                scores.append(float(raw))

    if not scores:
        return None, "empty_results"
    return sum(scores) / len(scores), f"ok:{executable_status}"
