from __future__ import annotations

from collections.abc import Sequence
from typing import overload

import torch
import torch.nn.functional as F

from .stft import channels_to_wav


DEFAULT_MRSTFT_FFT_SIZES = (512, 1024, 2048)
DEFAULT_MRSTFT_HOP_SIZES = (50, 120, 240)
DEFAULT_MRSTFT_WIN_LENGTHS = (240, 600, 1200)


def _as_batch(wav: torch.Tensor) -> torch.Tensor:
    if wav.dim() == 1:
        return wav.unsqueeze(0)
    if wav.dim() == 2:
        return wav
    raise ValueError(f"Expected waveform [T] or [B, T], got {tuple(wav.shape)}")


def _stft_magnitude(wav: torch.Tensor, n_fft: int, hop_length: int, win_length: int) -> torch.Tensor:
    window = torch.hann_window(win_length, device=wav.device, dtype=wav.dtype)
    spec = torch.stft(
        wav,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        return_complex=True,
    )
    return spec.abs()


def multi_resolution_stft_loss(
    pred_wav: torch.Tensor,
    target_wav: torch.Tensor,
    fft_sizes: Sequence[int] = DEFAULT_MRSTFT_FFT_SIZES,
    hop_sizes: Sequence[int] = DEFAULT_MRSTFT_HOP_SIZES,
    win_lengths: Sequence[int] = DEFAULT_MRSTFT_WIN_LENGTHS,
    sc_factor: float = 0.5,
    log_mag_factor: float = 0.5,
    eps: float = 1e-7,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Multi-resolution STFT reconstruction loss used by AERO.

    This follows the common MR-STFT formulation from spectral convergence plus
    log-magnitude losses over the resolutions specified in the AERO paper.
    """
    if not (len(fft_sizes) == len(hop_sizes) == len(win_lengths)):
        raise ValueError(
            "MR-STFT config lengths must match: "
            f"fft={fft_sizes}, hop={hop_sizes}, win={win_lengths}"
        )

    pred_wav = _as_batch(pred_wav)
    target_wav = _as_batch(target_wav)
    if pred_wav.shape != target_wav.shape:
        raise ValueError(f"Waveform shapes must match, got {tuple(pred_wav.shape)} and {tuple(target_wav.shape)}")

    total_sc = pred_wav.new_tensor(0.0)
    total_log_mag = pred_wav.new_tensor(0.0)

    for n_fft, hop_length, win_length in zip(fft_sizes, hop_sizes, win_lengths):
        pred_mag = _stft_magnitude(pred_wav, int(n_fft), int(hop_length), int(win_length))
        target_mag = _stft_magnitude(target_wav, int(n_fft), int(hop_length), int(win_length))

        diff = target_mag - pred_mag
        numerator = torch.linalg.vector_norm(diff.flatten(1), ord=2, dim=1)
        denominator = torch.linalg.vector_norm(target_mag.flatten(1), ord=2, dim=1).clamp_min(eps)
        spectral_convergence = (numerator / denominator).mean()
        log_magnitude = F.l1_loss(torch.log(pred_mag.clamp_min(eps)), torch.log(target_mag.clamp_min(eps)))

        total_sc = total_sc + spectral_convergence
        total_log_mag = total_log_mag + log_magnitude

    count = len(fft_sizes)
    sc_loss = total_sc / count
    log_mag_loss = total_log_mag / count
    total = sc_factor * sc_loss + log_mag_factor * log_mag_loss

    return total, {
        "mrstft": float(total.detach().cpu()),
        "mrstft_sc": float(sc_loss.detach().cpu()),
        "mrstft_log_mag": float(log_mag_loss.detach().cpu()),
        "mrstft_sc_factor": sc_factor,
        "mrstft_log_mag_factor": log_mag_factor,
    }


@overload
def compute_bwe_loss(
    pred_spec: torch.Tensor,
    target_spec: torch.Tensor,
    target_wav: torch.Tensor,
    audio_config: dict,
    loss_config: dict | None = None,
    return_pred_wav: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    ...


@overload
def compute_bwe_loss(
    pred_spec: torch.Tensor,
    target_spec: torch.Tensor,
    target_wav: torch.Tensor,
    audio_config: dict,
    loss_config: dict | None,
    return_pred_wav: bool,
) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
    ...


def compute_bwe_loss(
    pred_spec: torch.Tensor,
    target_spec: torch.Tensor,
    target_wav: torch.Tensor,
    audio_config: dict,
    loss_config: dict | None = None,
    return_pred_wav: bool = False,
) -> tuple[torch.Tensor, dict[str, float]] | tuple[torch.Tensor, dict[str, float], torch.Tensor]:
    """Compute the reconstruction part of the AERO objective.

    The default objective is the paper-aligned MR-STFT reconstruction loss. Plain
    complex STFT L1 and waveform L1 can still be weighted for controlled
    ablations, but their default weights are zero.
    """
    loss_config = loss_config or {}
    pred_wav = channels_to_wav(pred_spec, length=target_wav.shape[-1], **audio_config)

    mrstft_cfg = loss_config.get("mrstft", {})
    if mrstft_cfg is False:
        mrstft_weight = 0.0
        mrstft_loss = pred_spec.new_tensor(0.0)
        mrstft_info = {"mrstft": 0.0, "mrstft_sc": 0.0, "mrstft_log_mag": 0.0}
    else:
        mrstft_weight = float(loss_config.get("mrstft_weight", mrstft_cfg.get("weight", 1.0)))
        mrstft_loss, mrstft_info = multi_resolution_stft_loss(
            pred_wav,
            target_wav,
            fft_sizes=mrstft_cfg.get("fft_sizes", DEFAULT_MRSTFT_FFT_SIZES),
            hop_sizes=mrstft_cfg.get("hop_sizes", DEFAULT_MRSTFT_HOP_SIZES),
            win_lengths=mrstft_cfg.get("win_lengths", DEFAULT_MRSTFT_WIN_LENGTHS),
            sc_factor=float(mrstft_cfg.get("sc_factor", 0.5)),
            log_mag_factor=float(mrstft_cfg.get("log_mag_factor", 0.5)),
            eps=float(mrstft_cfg.get("eps", 1e-7)),
        )

    complex_l1 = F.l1_loss(pred_spec, target_spec)
    waveform_l1 = F.l1_loss(pred_wav, target_wav)
    complex_weight = float(loss_config.get("complex_weight", 0.0))
    waveform_weight = float(loss_config.get("waveform_weight", 0.0))

    total = mrstft_weight * mrstft_loss + complex_weight * complex_l1 + waveform_weight * waveform_l1
    info = {
        "total": float(total.detach().cpu()),
        **mrstft_info,
        "complex_l1": float(complex_l1.detach().cpu()),
        "waveform_l1": float(waveform_l1.detach().cpu()),
        "mrstft_weight": mrstft_weight,
        "complex_weight": complex_weight,
        "waveform_weight": waveform_weight,
    }

    if return_pred_wav:
        return total, info, pred_wav
    return total, info
