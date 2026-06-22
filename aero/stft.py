from __future__ import annotations

import torch
import torch.nn.functional as F


def _stft_config(audio_config: dict) -> dict:
    return {
        "n_fft": audio_config["n_fft"],  # Use the configured FFT size.
        "hop_length": audio_config["hop_length"],  # Use the configured frame hop.
        "win_length": audio_config["win_length"],  # Use the configured window length.
        "center": audio_config.get("center", False),  # Default to causal, non-centered STFT.
        "drop_last_bin": audio_config.get("drop_last_bin", False),  # Keep AERO's optional Nyquist drop.
    }


def spectral_upsampling_configs(
    audio_config: dict,
    lr_sample_rate: int,
    hr_sample_rate: int,
) -> tuple[dict, dict]:
    """Return LR analysis and HR synthesis configs for AERO spectral upsampling."""
    if hr_sample_rate % lr_sample_rate != 0:  # AERO expects an integer upsampling scale.
        raise ValueError(
            f"Expected integer upsampling scale, got lr={lr_sample_rate}, hr={hr_sample_rate}"
        )

    scale = hr_sample_rate // lr_sample_rate  # Compute the sample-rate scale.
    hr_config = _stft_config(audio_config)  # Read HR STFT/iSTFT parameters.
    hr_hop = hr_config["hop_length"]  # Store HR hop for checks.
    hr_win = hr_config["win_length"]  # Store HR window length for checks.
    if hr_hop % scale != 0 or hr_win % scale != 0:  # LR hop/window must stay integral.
        raise ValueError(
            "AERO spectral upsampling expects HR hop/window to be divisible by "
            f"scale={scale}, got hop={hr_hop}, win={hr_win}"
        )

    lr_config = dict(hr_config)  # Start LR config from the HR config.
    lr_config["hop_length"] = hr_hop // scale  # Scale hop down for LR audio.
    lr_config["win_length"] = hr_win // scale  # Scale window down for LR audio.
    if lr_config["hop_length"] <= 0 or lr_config["win_length"] <= 0 or hr_hop <= 0 or hr_win <= 0:
        raise ValueError(f"Invalid spectral upsampling config: lr={lr_config}, hr={hr_config}")

    return lr_config, hr_config  # Return LR analysis config and HR synthesis config.


def _window(win_length: int, device: torch.device) -> torch.Tensor:
    window = torch.hann_window(win_length, device=device)  # Build the Hann analysis/synthesis window.
    return window.clamp_min(1e-4)  # Keep center=False iSTFT stable at signal edges.

## Generalization padding code especially for (n_fft > win_length) situation
## Actually padding does not happen usually
def _causal_window_padding(n_fft: int, win_length: int, center: bool) -> tuple[int, int]:
    if center:  # Centered STFT already pads the waveform internally.
        return 0, 0  # No extra padding is needed.
    total_pad = max(n_fft - win_length, 0)  # Match PyTorch's inner window padding size.
    left_pad = total_pad // 2  # Add past-side zeros before the first real sample.
    right_pad = total_pad - left_pad  # Add tail zeros only after the clip has ended.
    return left_pad, right_pad  # Return explicit causal-safe waveform padding.

## Correction code, when the segment length doesn't match
# Situation1: (length - win_length) % hop_length has rest
# Situation2: length < win_length
def _tail_padding_for_full_frames(length: int, win_length: int, hop_length: int, center: bool) -> int:
    if center:  # Centered STFT can rely on PyTorch's built-in padding behavior.
        return 0  # Do not add manual tail padding.
    if length <= win_length:  # Very short clips still need one complete analysis window.
        return win_length - length  # Pad the tail up to one full window.
    remainder = (length - win_length) % hop_length  # Check whether the last frame is complete.
    if remainder == 0:  # The waveform already ends on a frame boundary.
        return 0  # No tail padding is needed.
    return hop_length - remainder  # Add zeros only after the real waveform ends.

## MAIN STFT
def wav_to_complex(
    wav: torch.Tensor,
    n_fft: int,
    hop_length: int,
    win_length: int,
    center: bool = False,
) -> torch.Tensor:
    """Convert waveform to a complex STFT."""
    left_pad, right_pad = _causal_window_padding(n_fft, win_length, center)  # Align short windows to frame starts.
    tail_pad = _tail_padding_for_full_frames(wav.shape[-1], win_length, hop_length, center)  # Keep the final tail frame.
    if left_pad or right_pad or tail_pad:  # LR alignment or incomplete tail may require padding.
        wav = F.pad(wav, (left_pad, right_pad + tail_pad))  # Add only zero padding outside the real signal.
    return torch.stft(
        wav,  # Input waveform shaped [T] or [B, T].
        n_fft=n_fft,  # FFT size.
        hop_length=hop_length,  # Distance between adjacent frames.
        win_length=win_length,  # Window length.
        window=_window(win_length, wav.device),  # Use a device-matched window.
        center=center,  # center=False prevents future-sample padding.
        return_complex=True,  # Return complex values before real/imag channel split.
    )


def complex_to_channels(spec: torch.Tensor) -> torch.Tensor:
    """Convert complex STFT to real/imag channels."""
    real_imag_last = torch.view_as_real(spec)  # Represent complex values as [..., real/imag].
    channels = real_imag_last.movedim(-1, -3)  # Move real/imag into the channel axis.
    return channels.contiguous()  # Keep tensor memory friendly for convolutions.


def channels_to_complex(channels: torch.Tensor) -> torch.Tensor:
    """Convert real/imag channels back to a complex STFT."""
    if channels.dim() == 3:  # Single sample shape is [2, F, T].
        return torch.complex(channels[0], channels[1])  # Combine real and imaginary channels.

    if channels.dim() == 4:  # Batch shape is [B, 2, F, T].
        return torch.complex(channels[:, 0], channels[:, 1])  # Combine batch real/imag channels.

    raise ValueError(f"Expected [2, F, T] or [B, 2, F, T], got {tuple(channels.shape)}")  # Fail clearly.


def wav_to_channels(
    wav: torch.Tensor,
    n_fft: int,
    hop_length: int,
    win_length: int,
    center: bool = False,
    drop_last_bin: bool = False,
) -> torch.Tensor:
    complex_spec = wav_to_complex(
        wav,  # Input waveform.
        n_fft=n_fft,  # FFT size.
        hop_length=hop_length,  # Frame hop.
        win_length=win_length,  # Window length.
        center=center,  # Use causal non-centered framing by default.
    )
    channels = complex_to_channels(complex_spec)  # Convert complex STFT to [real, imag] channels.
    if drop_last_bin:  # AERO uses 256 bins by removing the Nyquist bin.
        channels = channels[..., :-1, :]  # Drop the last frequency bin.
    return channels  # Return [2, F, T] or [B, 2, F, T].

## MAIN iSTFT
def channels_to_wav(
    channels: torch.Tensor,
    length: int,
    n_fft: int,
    hop_length: int,
    win_length: int,
    center: bool = False,
    drop_last_bin: bool = False,
) -> torch.Tensor:
    if drop_last_bin:  # Restore the Nyquist bin before iSTFT.
        channels = F.pad(channels, (0, 0, 0, 1))  # Add one zero-valued frequency bin.
    spec = channels_to_complex(channels)  # Convert [real, imag] channels back to complex STFT.
    left_pad, right_pad = _causal_window_padding(n_fft, win_length, center)  # Mirror analysis-time padding.
    padded_length = length + left_pad + right_pad  # Ask iSTFT to reconstruct the padded signal first.
    wav = torch.istft(
        spec,  # Complex spectrogram to synthesize.
        n_fft=n_fft,  # FFT size used in analysis.
        hop_length=hop_length,  # Hop size used in analysis.
        win_length=win_length,  # Window length used in analysis.
        window=_window(win_length, channels.device),  # Use the same window as STFT.
        center=center,  # Match the causal non-centered STFT setting.
        length=padded_length,  # Include explicit padding so iSTFT sees the same timeline.
    )
    if left_pad or right_pad:  # Remove padding added only for window alignment.
        wav = wav[..., left_pad : left_pad + length]  # Keep the original signal span.
    if wav.shape[-1] > length:  # Guard against backend length differences.
        wav = wav[..., :length]  # Crop extra samples.
    if wav.shape[-1] < length:  # Guard against backend length differences.
        wav = F.pad(wav, (0, length - wav.shape[-1]))  # Pad missing samples at the end.
    return wav  # Return waveform [T] or [B, T].
