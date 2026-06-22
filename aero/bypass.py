from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import torchaudio

from .stft import wav_to_channels


def low_band_bypass_enabled(config: dict | None) -> bool:
    """Return whether residual low-band bypass composition is enabled."""
    return bool((config or {}).get("enabled", False))


def apply_input_polarity(lr_wav: torch.Tensor, config: dict | None) -> torch.Tensor:
    """Apply the configured LR polarity correction for the bypass path."""
    if not low_band_bypass_enabled(config):
        return lr_wav
    polarity = float((config or {}).get("input_polarity", 1.0))
    if polarity not in (-1.0, 1.0):
        raise ValueError(f"low_band_bypass.input_polarity must be -1 or 1, got {polarity}")
    return lr_wav * polarity


def make_high_band_mask(
    frequency_bins: int,
    n_fft: int,
    sample_rate: int,
    preserve_below_hz: float,
    generate_above_hz: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build a raised-cosine mask that changes smoothly from zero to one."""
    nyquist = sample_rate / 2
    if frequency_bins <= 0:
        raise ValueError(f"frequency_bins must be positive, got {frequency_bins}")
    if not 0 <= preserve_below_hz < generate_above_hz <= nyquist:
        raise ValueError(
            "Expected 0 <= preserve_below_hz < generate_above_hz <= Nyquist, "
            f"got preserve={preserve_below_hz}, generate={generate_above_hz}, nyquist={nyquist}"
        )

    frequencies = torch.arange(frequency_bins, device=device, dtype=dtype)
    frequencies = frequencies * (sample_rate / n_fft)
    position = ((frequencies - preserve_below_hz) / (generate_above_hz - preserve_below_hz)).clamp(0, 1)
    return 0.5 - 0.5 * torch.cos(math.pi * position)


def make_generation_mask(
    frequency_bins: int,
    n_fft: int,
    sample_rate: int,
    generate_below_hz: float,
    preserve_from_hz: float,
    preserve_to_hz: float,
    generate_above_hz: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build a two-sided mask around the reliable preserved telephone band."""
    nyquist = sample_rate / 2
    if frequency_bins <= 0:
        raise ValueError(f"frequency_bins must be positive, got {frequency_bins}")
    if not 0 <= generate_below_hz < preserve_from_hz < preserve_to_hz < generate_above_hz <= nyquist:
        raise ValueError(
            "Expected 0 <= generate_below_hz < preserve_from_hz < preserve_to_hz "
            "< generate_above_hz <= Nyquist, got "
            f"generate_below={generate_below_hz}, preserve_from={preserve_from_hz}, "
            f"preserve_to={preserve_to_hz}, generate_above={generate_above_hz}, nyquist={nyquist}"
        )

    frequencies = torch.arange(frequency_bins, device=device, dtype=dtype) * (sample_rate / n_fft)
    low_position = ((frequencies - generate_below_hz) / (preserve_from_hz - generate_below_hz)).clamp(0, 1)
    low_mask = 0.5 + 0.5 * torch.cos(math.pi * low_position)
    high_position = ((frequencies - preserve_to_hz) / (generate_above_hz - preserve_to_hz)).clamp(0, 1)
    high_mask = 0.5 - 0.5 * torch.cos(math.pi * high_position)
    return torch.maximum(low_mask, high_mask)


def _mask_from_config(
    reference: torch.Tensor,
    audio_config: dict,
    hr_sample_rate: int,
    bypass_config: dict,
) -> torch.Tensor:
    if bypass_config.get("transition", "raised_cosine") != "raised_cosine":
        raise ValueError(
            f"Only transition='raised_cosine' is supported, got {bypass_config.get('transition')!r}"
        )
    common = {
        "frequency_bins": reference.shape[-2],
        "n_fft": int(audio_config["n_fft"]),
        "sample_rate": hr_sample_rate,
        "device": reference.device,
        "dtype": reference.dtype,
    }
    if "preserve_from_hz" in bypass_config:
        mask = make_generation_mask(
            **common,
            generate_below_hz=float(bypass_config["generate_below_hz"]),
            preserve_from_hz=float(bypass_config["preserve_from_hz"]),
            preserve_to_hz=float(bypass_config["preserve_to_hz"]),
            generate_above_hz=float(bypass_config["generate_above_hz"]),
        )
    else:
        mask = make_high_band_mask(
            **common,
            preserve_below_hz=float(bypass_config["preserve_below_hz"]),
            generate_above_hz=float(bypass_config["generate_above_hz"]),
        )
    broadcast_shape = [1] * reference.dim()
    broadcast_shape[-2] = reference.shape[-2]
    return mask.reshape(broadcast_shape)


def make_low_band_baseline(
    lr_wav: torch.Tensor,
    lr_sample_rate: int,
    hr_sample_rate: int,
    hr_audio_config: dict,
) -> torch.Tensor:
    """Upsample LR audio and analyze it on the same STFT grid as the HR target."""
    if hr_sample_rate % lr_sample_rate != 0:
        raise ValueError(
            f"Low-band bypass expects an integer sample-rate scale, got {lr_sample_rate}->{hr_sample_rate}"
        )
    expected_length = lr_wav.shape[-1] * (hr_sample_rate // lr_sample_rate)
    baseline_wav = torchaudio.functional.resample(lr_wav, lr_sample_rate, hr_sample_rate)
    if baseline_wav.shape[-1] > expected_length:
        baseline_wav = baseline_wav[..., :expected_length]
    elif baseline_wav.shape[-1] < expected_length:
        baseline_wav = F.pad(baseline_wav, (0, expected_length - baseline_wav.shape[-1]))
    return wav_to_channels(baseline_wav, **hr_audio_config)


def compose_low_band_bypass(
    network_output: torch.Tensor,
    baseline_spec: torch.Tensor | None,
    audio_config: dict,
    hr_sample_rate: int,
    bypass_config: dict | None,
) -> torch.Tensor:
    """Interpret network output as a masked residual and add it to the LR baseline."""
    if not low_band_bypass_enabled(bypass_config):
        return network_output
    if baseline_spec is None:
        raise ValueError("low-band bypass is enabled, but no baseline spectrum was provided")
    if baseline_spec.shape != network_output.shape:
        raise ValueError(
            "Baseline and residual spectra must have identical shapes, "
            f"got baseline={tuple(baseline_spec.shape)}, residual={tuple(network_output.shape)}"
        )

    cfg = bypass_config or {}
    mode = cfg.get("mode", "residual")
    if mode != "residual":
        raise ValueError(f"Only low_band_bypass.mode='residual' is supported, got {mode!r}")
    mask = _mask_from_config(network_output, audio_config, hr_sample_rate, cfg)
    return baseline_spec + mask * network_output


def compose_low_band_target(
    hr_spec: torch.Tensor,
    baseline_spec: torch.Tensor | None,
    audio_config: dict,
    hr_sample_rate: int,
    bypass_config: dict | None,
) -> torch.Tensor:
    """Use the aligned LR baseline as the objective target in the preserved band."""
    cfg = bypass_config or {}
    if not low_band_bypass_enabled(cfg) or cfg.get("target_mode") != "composite":
        return hr_spec
    if baseline_spec is None:
        raise ValueError("composite target requires a low-band baseline spectrum")
    if baseline_spec.shape != hr_spec.shape:
        raise ValueError(
            "Baseline and HR target spectra must have identical shapes, "
            f"got baseline={tuple(baseline_spec.shape)}, target={tuple(hr_spec.shape)}"
        )
    mask = _mask_from_config(hr_spec, audio_config, hr_sample_rate, cfg)
    return baseline_spec + mask * (hr_spec - baseline_spec)
