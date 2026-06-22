from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import soundfile as sf
import torchaudio
from torch.utils.data import Dataset

from .bypass import apply_input_polarity, low_band_bypass_enabled, make_low_band_baseline
from .stft import spectral_upsampling_configs, wav_to_channels


def _pair_key(path: str) -> str:
    parts = path.replace("\\", "/").split("/")
    return "/".join(parts[-2:])


def _load_meta(path: Path) -> list[tuple[str, int]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing metadata file: {path}\n"
            "Create metadata first, for example:\n"
            "python data_prep/create_meta_files.py --data_dir data_prep/VCTK48/8k "
            "--target_dir egs/vctk/8-16 --json_filename lr\n"
            "python data_prep/create_meta_files.py --data_dir data_prep/VCTK48/16k "
            "--target_dir egs/vctk/8-16 --json_filename hr"
        )
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@dataclass(frozen=True)
class _Segment:
    key: str
    lr_path: str
    hr_path: str
    lr_start: int
    hr_start: int
    lr_length: int | None
    hr_length: int | None


def _seconds_to_samples(seconds: float | None, sample_rate: int, name: str) -> int | None:
    if seconds is None:
        return None
    samples = int(round(float(seconds) * sample_rate))
    if samples <= 0:
        raise ValueError(f"{name} must be positive, got {seconds}")
    return samples


class BWEDataset(Dataset):
    """Loads paired LR/HR wav files and builds AERO spectral-upsampling examples."""

    def __init__(
        self,
        egs_dir: str,
        split: str,
        lr_json: str,
        hr_json: str,
        lr_sample_rate: int,
        hr_sample_rate: int,
        segment_seconds: float | None,
        audio_config: dict,
        stride_seconds: float | None = None,
        pad_last: bool = True,
        low_band_bypass_config: dict | None = None,
    ) -> None:
        split_dir = Path(egs_dir) / split
        lr_meta = _load_meta(split_dir / lr_json)
        hr_meta = _load_meta(split_dir / hr_json)

        lr_by_key = {_pair_key(path): (path, int(length)) for path, length in lr_meta}
        hr_by_key = {_pair_key(path): (path, int(length)) for path, length in hr_meta}
        keys = sorted(set(lr_by_key) & set(hr_by_key))
        if not keys:
            raise ValueError(f"No matching lr/hr pairs found in {split_dir}")
        if len(keys) != len(lr_by_key) or len(keys) != len(hr_by_key):
            missing_lr = sorted(set(hr_by_key) - set(lr_by_key))[:5]
            missing_hr = sorted(set(lr_by_key) - set(hr_by_key))[:5]
            raise ValueError(
                "lr/hr metadata keys do not match. "
                f"missing lr examples={missing_lr}, missing hr examples={missing_hr}"
            )

        if hr_sample_rate % lr_sample_rate != 0:
            raise ValueError(
                f"Expected integer upsampling scale, got lr={lr_sample_rate}, hr={hr_sample_rate}"
            )

        self.split = split
        self.lr_sample_rate = lr_sample_rate
        self.hr_sample_rate = hr_sample_rate
        self.scale = hr_sample_rate // lr_sample_rate
        self.pad_last = pad_last
        self.low_band_bypass_config = dict(low_band_bypass_config or {})
        self.lr_segment_samples = _seconds_to_samples(segment_seconds, lr_sample_rate, "segment_seconds")
        self.hr_segment_samples = _seconds_to_samples(segment_seconds, hr_sample_rate, "segment_seconds")
        if self.lr_segment_samples is None:
            self.lr_stride_samples = None
        else:
            stride_seconds = segment_seconds if stride_seconds is None else stride_seconds
            self.lr_stride_samples = _seconds_to_samples(stride_seconds, lr_sample_rate, "stride_seconds")
        self.lr_audio_config, self.hr_audio_config = spectral_upsampling_configs(
            audio_config,
            lr_sample_rate=lr_sample_rate,
            hr_sample_rate=hr_sample_rate,
        )
        self.segments = self._build_segments(keys, lr_by_key, hr_by_key)
        self.items = [(segment.key, segment.lr_path, segment.hr_path) for segment in self.segments]

    def _segment_starts(self, length: int) -> list[int]:
        if self.lr_segment_samples is None:
            return [0]
        if self.lr_stride_samples is None:
            raise ValueError("stride_samples is required when segment_seconds is set")
        if self.pad_last:
            return list(range(0, max(length, 1), self.lr_stride_samples))
        max_start = length - self.lr_segment_samples
        if max_start < 0:
            return []
        return list(range(0, max_start + 1, self.lr_stride_samples))

    def _build_segments(
        self,
        keys: list[str],
        lr_by_key: dict[str, tuple[str, int]],
        hr_by_key: dict[str, tuple[str, int]],
    ) -> list[_Segment]:
        segments: list[_Segment] = []
        for key in keys:
            lr_path, lr_length = lr_by_key[key]
            hr_path, _hr_length = hr_by_key[key]
            if self.lr_segment_samples is None:
                segments.append(_Segment(key, lr_path, hr_path, 0, 0, None, None))
                continue
            starts = self._segment_starts(lr_length)
            for segment_index, lr_start in enumerate(starts):
                segment_key = key if len(starts) == 1 else f"{key}#seg{segment_index:04d}"
                segments.append(
                    _Segment(
                        segment_key,
                        lr_path,
                        hr_path,
                        lr_start,
                        lr_start * self.scale,
                        self.lr_segment_samples,
                        self.hr_segment_samples,
                    )
                )
        if not segments:
            raise ValueError(f"No usable segments found for split={self.split}")
        return segments

    def __len__(self) -> int:
        return len(self.segments)

    def _load_wav(self, path: str, target_sr: int) -> torch.Tensor:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        wav = torch.from_numpy(data).mean(dim=1)
        if sr != target_sr:
            wav = torchaudio.functional.resample(wav, sr, target_sr)
        return wav

    def _slice_or_pad(self, wav: torch.Tensor, start: int, length: int) -> torch.Tensor:
        segment = wav[start : start + length]
        if segment.numel() < length:
            segment = F.pad(segment, (0, length - segment.numel()))
        return segment

    def _align_full_pair(self, lr_wav: torch.Tensor, hr_wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        expected_hr_length = lr_wav.numel() * self.scale
        if hr_wav.numel() > expected_hr_length:
            hr_wav = hr_wav[:expected_hr_length]
        elif hr_wav.numel() < expected_hr_length:
            hr_wav = F.pad(hr_wav, (0, expected_hr_length - hr_wav.numel()))
        return lr_wav, hr_wav

    def __getitem__(self, index: int) -> dict:
        segment = self.segments[index]
        lr_wav = self._load_wav(segment.lr_path, self.lr_sample_rate)
        hr_wav = self._load_wav(segment.hr_path, self.hr_sample_rate)
        if segment.lr_length is None or segment.hr_length is None:
            lr_wav, hr_wav = self._align_full_pair(lr_wav, hr_wav)
        else:
            lr_wav = self._slice_or_pad(lr_wav, segment.lr_start, segment.lr_length)
            hr_wav = self._slice_or_pad(hr_wav, segment.hr_start, segment.hr_length)
        lr_wav = apply_input_polarity(lr_wav, self.low_band_bypass_config)
        lr_spec = wav_to_channels(lr_wav, **self.lr_audio_config)
        hr_spec = wav_to_channels(hr_wav, **self.hr_audio_config)

        item = {
            "key": segment.key,
            "lr_wav": lr_wav,
            "hr_wav": hr_wav,
            "lr_spec": lr_spec,
            "hr_spec": hr_spec,
        }
        if low_band_bypass_enabled(self.low_band_bypass_config):
            baseline_spec = make_low_band_baseline(
                lr_wav,
                lr_sample_rate=self.lr_sample_rate,
                hr_sample_rate=self.hr_sample_rate,
                hr_audio_config=self.hr_audio_config,
            )
            if baseline_spec.shape != hr_spec.shape:
                raise ValueError(
                    "Low-band baseline and HR target STFT grids do not align: "
                    f"baseline={tuple(baseline_spec.shape)}, target={tuple(hr_spec.shape)}, key={segment.key}"
                )
            item["lr_bypass_spec"] = baseline_spec
        return item
